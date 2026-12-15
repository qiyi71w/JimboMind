//! The vanilla bridge: a frozen agent plays on the vanilla game run headless (the fork's oracle). The evaluation
//! harness (`jimbomind vanilla`) runs the agent in its own process; this server holds the vanilla game and plays one
//! game at a time, one JSON object per line on its stdin and stdout (protocol `vanilla-bridge-v1`).
//!
//! At every decision point the vanilla state is read back into the simulator (`Game::from_dump`, the fork's
//! `load_state`), and a wrapper (`BalEnv` under the evaluation settings) started at that game writes the agent's
//! inputs: the observation, selection observation, legal mask, selection specs and hand context. The harness projects
//! the read-back's state dump onto the visible state, with vanilla's legal actions as the operations the game allows.
//! The agent's choice is mapped to engine actions by that wrapper (with its moves to order a play), and the vanilla
//! game performs them through its own button callbacks. Steps the wrapper takes on its own (cashing out, the only
//! blind) are performed in vanilla the same way.
//!
//! What the wrapper's observation and the visible state read of a game but a vanilla state dump does not hold is
//! carried from the engine performing the same commands from the previous read-back (from the start, the engine's new
//! run): the last hand's score, chips and mult and the blind chips it was played against (`Run::last_hand_*`, which
//! `from_dump` leaves at 0), and an area's real card limit while vanilla has none (`real_card_limit` is nil until
//! the area changes size; `from_dump` then takes the card limit, the engine keeps its own count). The engine's result
//! of each command is compared with the vanilla state (the round's chips and the card limits included), so these are
//! the values of the game vanilla played.
//!
//! The checks follow the evaluation's fault table:
//!
//! - interface deviations end the game, whose comparison stays unfinished: the read-back differs from the vanilla
//!   state or does not load (`read_back`); the wrapper offers an engine action vanilla's interface does not allow
//!   (`offer_outside_vanilla`), so the agent's legal actions are always vanilla's; the agent's choice maps to an
//!   action vanilla does not allow (`chosen_outside_vanilla`) or the wrapper took another one (`mapping`); vanilla
//!   ended up in the state of another action than the chosen one (`executed_other`);
//! - rule deviations are recorded and the game goes on from the vanilla state: the engine's legal set at the read-back
//!   differs from vanilla's (`legal_set`); the engine performing a command from the read-back does not reach the
//!   vanilla state (`transition`: state or timeline order; a timeline entry on another frame is only counted); or it
//!   deals the first art variant of a pack where vanilla dealt the second (`pack_variant`: the two match in name, cost,
//!   weight and contents, and the canonical comparison does not tell them apart, but the observation encodes the pack
//!   by its key, so the agent's inputs differ from the simulator's);
//! - environment faults (a vanilla command fails, the simulator panics) end the game with a fault reply; the harness
//!   replays it on a new server.

use std::collections::BTreeSet;
use std::error::Error;
use std::io::{self, BufRead, Write};
use std::panic::{self, AssertUnwindSafe};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::{Duration, Instant};

use oracle::command::{Command, Start};
use oracle::difftest::{self, Checks, Comparison};
use serde_json::{Value, json};
use sim::balatro::{
	ACT_PICK, ACT_REORDER_JOKERS, ACT_SKIP_PACK, BalEnv, N_ACTIONS, SPEC_WIDTH, StartPoint, sel_verb_index,
};
use sim::data::Back;
use sim::game::{Game, Phase, State};
use sim::{Action, CardMask, Stake};

use crate::duo::engine_codes;
use crate::hidden::{Reading, eval_config};
use crate::vanilla::{Vanilla, VanillaFault, VanillaTime};
use crate::wrapper::{forced_bits, is_move, meant_and_taken, options, plain_action, selection_action, spec_of};
use crate::wrapper_half::script_action;

pub const PROTOCOL: &str = "vanilla-bridge-v1";

/// Read-backs at one decision point whose wrapper still takes steps on its own before the bridge gives up.
const AUTO_ROUNDS: usize = 8;
/// Codes shown per side of a difference.
const CODES_SHOWN: usize = 8;
/// Characters kept of a deviation's detail.
const DETAIL_CHARS: usize = 4000;

/// What the agent's inputs read of a game but a vanilla state dump does not hold (see the module's documentation).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Carried {
	last_hand: [f64; 4],
	/// The real card limits of the hand, the jokers and the consumables.
	real_limits: [f64; 3],
}

/// The dump keys of the real card limits, in `Carried::real_limits` order.
const REAL_LIMITS: [&str; 3] = ["hand_real_limit", "joker_real_limit", "consumable_real_limit"];

impl Carried {
	fn of(g: &Game) -> Carried {
		let r = &g.run;
		let a = &g.areas;
		Carried {
			last_hand: [
				r.last_hand_score,
				r.last_hand_chips,
				r.last_hand_mult,
				r.last_hand_blind,
			],
			real_limits: [a.hand.limit.real, a.limits.jokers.real, a.limits.consumables.real],
		}
	}

	/// Puts the carried values into `g`, read back from `dump`; a real card limit only where the dump has none.
	fn put(self, g: &mut Game, dump: &Value) {
		let r = &mut g.run;
		[
			r.last_hand_score,
			r.last_hand_chips,
			r.last_hand_mult,
			r.last_hand_blind,
		] = self.last_hand;
		let a = &mut g.areas;
		let reals = [
			&mut a.hand.limit.real,
			&mut a.limits.jokers.real,
			&mut a.limits.consumables.real,
		];
		for ((real, key), carried) in reals.into_iter().zip(REAL_LIMITS).zip(self.real_limits) {
			if dump[key].is_null() {
				*real = carried;
			}
		}
	}
}

/// Faults injected on purpose to show that interface deviations are caught: at the game's decision point `k`
/// (0-based), vanilla performs another legal action than the chosen one, or the read-back is altered.
#[derive(Clone, Copy, Debug, Default)]
struct Inject {
	wrong_action: Option<usize>,
	wrong_state: Option<usize>,
}

/// An interface deviation: the game's comparison cannot go on.
struct Stop {
	kind: &'static str,
	detail: String,
	decision: usize,
}

/// A failure the harness treats as an environment fault.
struct Fault(&'static str, String);

impl From<VanillaFault> for Fault {
	fn from(f: VanillaFault) -> Fault {
		Fault(f.kind(), f.to_string())
	}
}

/// What a request did: the rounds its commands ended, the commands vanilla performed, the rule deviations seen.
#[derive(Default)]
struct StepOut {
	blinds: u32,
	illegal: bool,
	executed: Vec<String>,
	events: Vec<Value>,
}

fn clipped(mut s: String) -> String {
	if let Some((i, _)) = s.char_indices().nth(DETAIL_CHARS) {
		s.truncate(i);
		s.push_str(" ...");
	}
	s
}

fn shown<'a>(codes: impl Iterator<Item = &'a String>) -> Vec<&'a String> {
	codes.take(CODES_SHOWN).collect()
}

fn dump_state(dump: &Value) -> &str {
	dump["state"].as_str().unwrap_or("?")
}

fn dump_ante(dump: &Value) -> i64 {
	dump["ante"].as_f64().map_or(i64::MIN, |a| a as i64)
}

/// A wrapper at `game` under the evaluation settings, recording its steps, as an episode starting there.
fn front_at(game: &Game, back: Back, reorder_mask: bool) -> BalEnv {
	let mut env =
		BalEnv::try_new(eval_config(back, reorder_mask, i32::MAX, true)).expect("the evaluation settings are valid");
	let point = StartPoint {
		game: game.clone(),
		script: String::new(),
		id: None,
	};
	env.set_start(Some(Arc::new(point)), false);
	env.reset("");
	env
}

/// The engine actions of script lines.
fn script_actions(lines: &str) -> Result<Vec<Action>, String> {
	lines
		.lines()
		.map(|l| script_action(l).ok_or_else(|| l.to_string()))
		.collect()
}

/// The reading of a wrapper that has just reordered the jokers: one reorder per decision, so the reorder is not
/// offered again until another action (`BalEnv`'s `jokers_reordered`, which a wrapper started at the read-back
/// does not have).
fn reorder_taken(r: &mut Reading) {
	r.mask[ACT_REORDER_JOKERS] = 0;
	let v = sel_verb_index(ACT_REORDER_JOKERS).expect("the reorder is a selection verb");
	r.specs[v * SPEC_WIDTH..(v + 1) * SPEC_WIDTH].copy_from_slice(&[0, -1, 0]);
}

/// A legal engine action at `prev`, other than `meant`, after which the engine's state is the vanilla state `dump`.
fn explain(prev: &Game, dump: &Value, meant: &str) -> Option<String> {
	engine_codes(prev).into_iter().filter(|c| c != meant).find(|c| {
		let Ok(a) = c.parse::<Action>() else {
			return false;
		};
		let mut q = prev.clone();
		q.step(a).is_ok() && difftest::compare(&q, dump, Checks::StateOnly) == Comparison::Match
	})
}

/// The pack keys where the engine's dump `pred` and the vanilla dump `dump` name different art variants of one pack
/// (`sim::canon::normalize_key`), in the shop and among the packs used this ante.
fn pack_variants(pred: &Value, dump: &Value) -> Vec<String> {
	let key = |c: &Value| c.get("key").unwrap_or(c).as_str().map(str::to_string);
	let mut out = Vec::new();
	for area in ["shop_booster", "used_packs"] {
		let (Some(a), Some(b)) = (pred[area].as_array(), dump[area].as_array()) else {
			continue;
		};
		for (x, y) in a.iter().zip(b).filter_map(|(x, y)| Some((key(x)?, key(y)?))) {
			if x != y && sim::canon::normalize_key(&x) == sim::canon::normalize_key(&y) {
				out.push(format!("{area}: {x} in the engine, {y} in vanilla"));
			}
		}
	}
	out
}

#[cfg(test)]
mod variant_tests {
	use serde_json::json;

	use super::pack_variants;

	#[test]
	fn only_art_variants_of_one_pack_are_pack_variants() {
		let engine = json!({"shop_booster": [{"key": "p_buffoon_normal_1"}, {"key": "p_arcana_jumbo_2"}],
			"used_packs": ["p_arcana_mega_1", null]});
		let vanilla = json!({"shop_booster": [{"key": "p_buffoon_normal_2"}, {"key": "p_arcana_jumbo_2"}],
			"used_packs": ["p_arcana_mega_2", null]});
		assert_eq!(
			pack_variants(&engine, &vanilla),
			[
				"shop_booster: p_buffoon_normal_1 in the engine, p_buffoon_normal_2 in vanilla",
				"used_packs: p_arcana_mega_1 in the engine, p_arcana_mega_2 in vanilla"
			]
		);
		// Another pack is a state difference the canonical comparison reports, not a variant.
		let other = json!({"shop_booster": [{"key": "p_arcana_normal_1"}, {"key": "p_arcana_jumbo_2"}]});
		assert!(pack_variants(&engine, &other).is_empty());
		assert!(pack_variants(&engine, &engine).is_empty());
	}
}

/// The action an injected wrong action performs instead of `meant`: a vanilla-legal one, of another verb if any.
fn other_action(legal: &BTreeSet<String>, meant: Action) -> Option<Action> {
	let meant = meant.to_string();
	let verb = |c: &str| c.split_whitespace().next().unwrap_or_default().to_string();
	let parse = |c: &String| c.parse::<Action>().ok();
	legal
		.iter()
		.filter(|c| verb(c) != verb(&meant))
		.find_map(parse)
		.or_else(|| legal.iter().filter(|c| **c != meant).find_map(parse))
}

fn b64(bytes: &[u8]) -> String {
	const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
	let mut s = String::with_capacity(bytes.len().div_ceil(3) * 4);
	for c in bytes.chunks(3) {
		let n = (u32::from(c[0]) << 16)
			| (u32::from(c.get(1).copied().unwrap_or(0)) << 8)
			| u32::from(c.get(2).copied().unwrap_or(0));
		for k in 0..4 {
			if k <= c.len() {
				s.push(char::from(T[((n >> (18 - 6 * k)) & 63) as usize]));
			} else {
				s.push('=');
			}
		}
	}
	s
}

fn bytes_of<T: Copy, const N: usize>(xs: &[T], le: impl Fn(T) -> [u8; N]) -> String {
	b64(&xs.iter().flat_map(|&x| le(x)).collect::<Vec<u8>>())
}

fn empty_reading() -> Reading {
	let mut env = BalEnv::try_new(eval_config(Back::Red, false, 1, false)).expect("the evaluation settings are valid");
	Reading::of(&mut env)
}

/// One game on the vanilla game.
struct Play {
	back: Back,
	reorder_mask: bool,
	inject: Inject,
	/// The vanilla state after the last command.
	dump: Value,
	/// Its read-back, which the agent's inputs come from.
	read: Game,
	carried: Carried,
	/// Vanilla's legal action codes at the decision point.
	legal: BTreeSet<String>,
	/// The wrapper at the read-back, and the length of its script before the agent's step.
	front: BalEnv,
	offset: usize,
	/// The agent's inputs.
	reading: Reading,
	/// The agent's last step only reordered the jokers.
	carry: bool,
	decisions: usize,
	commands: usize,
	frame_offsets: usize,
	stop: Option<Stop>,
	time0: VanillaTime,
	served: Duration,
}

impl Play {
	fn start(
		v: &mut Vanilla,
		back: Back,
		seed: &str,
		reorder_mask: bool,
		inject: Inject,
		out: &mut StepOut,
	) -> Result<Play, Fault> {
		let time0 = v.time;
		let start = Start {
			seed,
			back,
			stake: Stake::Gold,
		};
		let dump = v.command(&start.to_lua())?;
		let mut p = Play {
			back,
			reorder_mask,
			inject,
			dump,
			carried: Carried::of(&start.new_game()),
			read: start.new_game(),
			legal: BTreeSet::new(),
			front: BalEnv::try_new(eval_config(back, reorder_mask, i32::MAX, true))
				.expect("the evaluation settings are valid"),
			offset: 0,
			reading: empty_reading(),
			carry: false,
			decisions: 0,
			commands: 0,
			frame_offsets: 0,
			stop: None,
			time0,
			served: Duration::ZERO,
		};
		p.settle(v, out)?;
		Ok(p)
	}

	fn halt(&mut self, kind: &'static str, detail: String) {
		if self.stop.is_none() {
			self.stop = Some(Stop {
				kind,
				detail: clipped(detail),
				decision: self.decisions,
			});
		}
	}

	fn rule(&self, out: &mut StepOut, kind: &str, detail: Value) {
		out.events
			.push(json!({"class": "rule", "kind": kind, "decision": self.decisions, "detail": detail}));
	}

	/// Reads the vanilla state back and builds the agent's inputs; steps the wrapper takes on its own there are
	/// performed in vanilla first.
	fn settle(&mut self, v: &mut Vanilla, out: &mut StepOut) -> Result<(), Fault> {
		for _ in 0..AUTO_ROUNDS {
			let mut read = match Game::from_dump(&self.dump) {
				Ok(g) => g,
				Err(e) => {
					self.halt(
						"read_back",
						format!("the vanilla state does not load into the simulator: {e}"),
					);
					return Ok(());
				}
			};
			self.carried.put(&mut read, &self.dump);
			if self.inject.wrong_state == Some(self.decisions) {
				self.inject.wrong_state = None;
				read.run.dollars += 1.0;
			}
			if let Comparison::Diverged(m) = difftest::compare(&read, &self.dump, Checks::StateOnly) {
				self.halt(
					"read_back",
					format!("the read-back differs from the vanilla state: {m}"),
				);
				return Ok(());
			}
			let front = front_at(&read, self.back, self.reorder_mask);
			let auto = match script_actions(front.script()) {
				Ok(a) => a,
				Err(line) => {
					self.halt(
						"wrapper_extension",
						format!("the wrapper took {line:?}, which is no engine action"),
					);
					return Ok(());
				}
			};
			self.offset = front.script().len();
			self.read = read;
			self.front = front;
			if auto.is_empty() {
				return self.decide(v, out);
			}
			self.carry = false;
			self.perform(v, &auto, false, out)?;
			if self.stop.is_some() {
				return Ok(());
			}
		}
		self.halt(
			"wrapper_auto",
			format!("the wrapper still takes steps on its own after {AUTO_ROUNDS} read-backs"),
		);
		Ok(())
	}

	fn decide(&mut self, v: &mut Vanilla, out: &mut StepOut) -> Result<(), Fault> {
		self.legal = v.legal()?;
		let mut r = Reading::of(&mut self.front);
		if self.carry {
			reorder_taken(&mut r);
		}
		let engine = engine_codes(&self.read);
		if engine != self.legal {
			self.rule(
				out,
				"legal_set",
				json!({
					"state": format!("{:?}", self.read.flow.state),
					"engine_only": shown(engine.difference(&self.legal)),
					"vanilla_only": shown(self.legal.difference(&engine)),
				}),
			);
		}
		let opts = options(&self.front, &r.mask, &r.specs);
		let mut outside: Vec<String> = opts
			.ids
			.iter()
			.flat_map(|(_, reached)| reached.iter().map(|(code, _)| code))
			.filter(|code| !self.legal.contains(*code))
			.cloned()
			.collect();
		outside.extend(
			opts.unmapped
				.iter()
				.map(|a| format!("action id {a} (no engine action)")),
		);
		outside.sort();
		outside.dedup();
		self.reading = r;
		if !outside.is_empty() {
			self.halt(
				"offer_outside_vanilla",
				format!(
					"the wrapper offers what vanilla does not allow: {:?}",
					shown(outside.iter())
				),
			);
		}
		Ok(())
	}

	/// Performs `acts` in vanilla, comparing each command with the engine performing it from the read-back.
	fn perform(&mut self, v: &mut Vanilla, acts: &[Action], agent_step: bool, out: &mut StepOut) -> Result<(), Fault> {
		let mut pred = self.read.clone();
		pred.set_tracing(true);
		let mut main_seen = false;
		for &a in acts {
			let mut sent = a;
			if agent_step && !main_seen && !is_move(&a) {
				main_seen = true;
				if self.inject.wrong_action == Some(self.decisions)
					&& let Some(other) = other_action(&self.legal, a)
				{
					self.inject.wrong_action = None;
					sent = other;
				}
			}
			let prev = pred.clone();
			if let Err(e) = pred.step(a) {
				self.halt(
					"sim_refused",
					format!("the engine refused {a}, which the wrapper took from the same state ({e})"),
				);
				return Ok(());
			}
			let before = dump_state(&self.dump).to_string();
			self.dump = v.command(&Command::Act(sent).to_lua())?;
			self.commands += 1;
			out.executed.push(sent.to_string());
			if dump_state(&self.dump) == "ROUND_EVAL" && before != "ROUND_EVAL" {
				out.blinds += 1;
			}
			match difftest::compare(&pred, &self.dump, Checks::Timeline) {
				Comparison::Match => {}
				Comparison::FrameOffset(_) => self.frame_offsets += 1,
				Comparison::Diverged(m) => {
					let meant = a.to_string();
					if let Some(other) = explain(&prev, &self.dump, &meant) {
						self.halt(
							"executed_other",
							format!("vanilla reached the state of {other}, not of the chosen {meant}"),
						);
					} else {
						self.rule(out, "transition", json!(clipped(format!("after {sent}: {m}"))));
					}
					self.carried = Carried::of(&pred);
					return Ok(());
				}
			}
			let variants = pack_variants(&pred.to_dump(), &self.dump);
			if !variants.is_empty() {
				self.rule(out, "pack_variant", json!(variants));
			}
		}
		self.carried = Carried::of(&pred);
		Ok(())
	}

	/// The engine action the agent's choice maps to on the game `pre`, `None` for the joker reorder.
	fn meant(&self, pre: &Game, a: usize, picks: &[i32]) -> Option<String> {
		if a == ACT_REORDER_JOKERS {
			return None;
		}
		let takes_cards = sel_verb_index(a)
			.and_then(|v| spec_of(&self.reading.specs, v))
			.is_some();
		let act = if takes_cards {
			let set = picks.iter().fold(forced_bits(pre), |m, &c| m | (1u32 << c));
			selection_action(a, CardMask::from_bits(set))
		} else {
			plain_action(a)
		};
		act.map(|x| x.to_string())
	}

	fn step(&mut self, v: &mut Vanilla, action: i64, picks: &[i32], out: &mut StepOut) -> Result<(), Fault> {
		let Some(a) = usize::try_from(action)
			.ok()
			.filter(|&a| a < N_ACTIONS && self.reading.mask[a] != 0)
		else {
			out.illegal = true;
			return Ok(());
		};
		let pre = self.front.game().clone();
		let info = self.front.step_select(i32::try_from(a).expect("an action id"), picks);
		if info.illegal {
			out.illegal = true;
			return Ok(());
		}
		let acts = match script_actions(&self.front.script()[self.offset..]) {
			Ok(acts) => acts,
			Err(line) => {
				self.halt(
					"wrapper_extension",
					format!("the wrapper took {line:?}, which is no engine action"),
				);
				return Ok(());
			}
		};
		if let Some(meant) = self.meant(&pre, a, picks) {
			if !self.legal.contains(&meant) {
				self.halt(
					"chosen_outside_vanilla",
					format!("the choice ({a}, {picks:?}) maps to {meant}, which vanilla does not allow"),
				);
				return Ok(());
			}
			let (meant_id, taken_id) = meant_and_taken(&pre, &meant, &acts);
			if taken_id.as_deref() != Some(meant_id.as_str()) {
				self.halt(
					"mapping",
					format!("the choice maps to {meant_id}; the wrapper took {taken_id:?}"),
				);
				return Ok(());
			}
		}
		self.carry = a == ACT_REORDER_JOKERS && acts.iter().all(is_move);
		self.perform(v, &acts, true, out)?;
		self.decisions += 1;
		if self.stop.is_none() {
			self.settle(v, out)?;
		}
		Ok(())
	}

	/// (terminated, dead_end, softlock) of the game at the read-back.
	fn ending(&self) -> (bool, bool, bool) {
		let g = &self.read;
		let over = g.flow.phase == Phase::GameOver;
		let won = g.run_won() && g.flow.state == State::RoundEval;
		let stuck = !over && !won && g.is_stuck();
		let m = &self.reading.mask;
		let dead = !over
			&& !won
			&& !stuck
			&& (m.iter().all(|&x| x == 0)
				|| (g.flow.state.is_pack()
					&& m[ACT_PICK..ACT_SKIP_PACK].iter().all(|&x| x == 0)
					&& m[ACT_SKIP_PACK] == 0));
		(over || won || stuck || dead, dead, stuck || dead)
	}

	fn reply(&self, v: &Vanilla, out: &StepOut, stepped: bool) -> Value {
		let (terminated, dead_end, softlock) = self.ending();
		let decision = (self.stop.is_none() && !terminated).then(|| {
			let r = &self.reading;
			json!({
				"state": self.read.to_dump().to_string(),
				"legal": self.legal,
				"obs": bytes_of(&r.obs, f32::to_le_bytes),
				"sel": bytes_of(&r.sel, f32::to_le_bytes),
				"mask": b64(&r.mask),
				"specs": bytes_of(&r.specs, i32::to_le_bytes),
				"hctx": bytes_of(&r.hctx, i32::to_le_bytes),
			})
		});
		json!({
			"ok": true,
			"ante": dump_ante(&self.dump),
			"blinds": out.blinds,
			"illegal": out.illegal,
			"stepped": stepped,
			"executed": out.executed,
			"events": out.events,
			"terminated": terminated,
			"dead_end": dead_end,
			"softlock": softlock,
			"decision": decision,
			"stop": self.stop.as_ref().map(|s| json!({"kind": s.kind, "detail": s.detail, "decision": s.decision})),
			"time": {
				"engine_s": (v.time.game - self.time0.game).as_secs_f64(),
				"legal_s": (v.time.legal - self.time0.legal).as_secs_f64(),
				"bridge_s": self.served.as_secs_f64(),
			},
			"commands": self.commands,
			"frame_offsets": self.frame_offsets,
		})
	}
}

fn bad(req: &Value, what: &str) -> Fault {
	Fault("bad_request", format!("{what} in {req}"))
}

fn handle(v: &mut Vanilla, play: &mut Option<Play>, req: &Value) -> Result<Value, Fault> {
	let t = Instant::now();
	let mut out = StepOut::default();
	let stepped = match req["op"].as_str() {
		Some("start") => {
			let back = req["deck"]
				.as_str()
				.and_then(Back::from_key)
				.filter(|b| b.is_simulated())
				.ok_or_else(|| bad(req, "no simulated deck"))?;
			let seed = req["seed"].as_str().ok_or_else(|| bad(req, "no seed"))?;
			if seed.is_empty() || seed.len() > sim::MAX_SEED_LEN {
				return Err(bad(req, "a bad seed"));
			}
			let at = |k: &str| req["inject"][k].as_u64().and_then(|x| usize::try_from(x).ok());
			let inject = Inject {
				wrong_action: at("wrong_action"),
				wrong_state: at("wrong_state"),
			};
			*play = None;
			let reorder_mask = req["reorder_mask"].as_bool().unwrap_or(false);
			*play = Some(Play::start(v, back, seed, reorder_mask, inject, &mut out)?);
			false
		}
		Some("step") => {
			let p = play.as_mut().ok_or_else(|| bad(req, "a step without a game"))?;
			if p.stop.is_some() {
				return Err(bad(req, "a step after the game's comparison stopped"));
			}
			let action = req["action"].as_i64().ok_or_else(|| bad(req, "no action"))?;
			let picks: Option<Vec<i32>> = req["picks"]
				.as_array()
				.ok_or_else(|| bad(req, "no picks"))?
				.iter()
				.map(|x| x.as_i64().and_then(|x| i32::try_from(x).ok()))
				.collect();
			p.step(v, action, &picks.ok_or_else(|| bad(req, "bad picks"))?, &mut out)?;
			true
		}
		_ => return Err(bad(req, "an unknown op")),
	};
	let p = play.as_mut().expect("a game is on");
	p.served += t.elapsed();
	Ok(p.reply(v, &out, stepped))
}

fn write_line(out: &mut impl Write, v: &Value) -> io::Result<()> {
	writeln!(out, "{v}")?;
	out.flush()
}

fn fault_reply(kind: &str, detail: &str) -> Value {
	json!({"ok": false, "fault": {"kind": kind, "detail": clipped(detail.to_string())}})
}

/// `jimbomind-parity bridge`: says hello (the protocol and the identity of this build and of the vanilla game), then
/// answers `start` and `step` requests until `quit` or the end of its input. A fault reply leaves no game; the
/// harness starts a new server for the game's replay.
pub fn serve() -> Result<ExitCode, Box<dyn Error>> {
	let mut out = io::stdout().lock();
	let mut v = match Vanilla::new() {
		Ok(v) => v,
		Err(f) => {
			write_line(&mut out, &fault_reply(f.kind(), &f.to_string()))?;
			return Ok(ExitCode::FAILURE);
		}
	};
	write_line(
		&mut out,
		&json!({"protocol": PROTOCOL, "identity": crate::identity(None)?}),
	)?;
	let mut play = None;
	for line in io::stdin().lock().lines() {
		let line = line?;
		if line.trim().is_empty() {
			continue;
		}
		let req: Value = serde_json::from_str(&line)?;
		if req["op"] == "quit" {
			break;
		}
		let reply = match panic::catch_unwind(AssertUnwindSafe(|| handle(&mut v, &mut play, &req))) {
			Ok(Ok(r)) => r,
			Ok(Err(Fault(kind, detail))) => {
				play = None;
				fault_reply(kind, &detail)
			}
			Err(e) => {
				play = None;
				let detail = e
					.downcast_ref::<String>()
					.cloned()
					.or_else(|| e.downcast_ref::<&str>().map(|s| (*s).to_string()))
					.unwrap_or_else(|| "a panic".into());
				fault_reply("sim_panic", &detail)
			}
		};
		write_line(&mut out, &reply)?;
	}
	Ok(ExitCode::SUCCESS)
}

#[cfg(test)]
mod tests {
	use sim::rng::Xorshift;

	use super::*;
	use crate::plan::training_seed;
	use crate::wrapper::choose;

	/// The bridge's read-back path without the vanilla game: a wrapper plays random legal actions; at every
	/// decision point its game goes through a state dump without the real card limits (as vanilla's dumps are until
	/// an area changes size) and back, with the carried values, and must give the same state dump, and a wrapper
	/// started there must write exactly what the playing wrapper writes. The carried values come, as in the bridge,
	/// from the engine's new run and then from the engine performing each step's actions from the previous read-back.
	#[test]
	fn a_wrapper_at_the_read_back_reads_what_the_playing_wrapper_reads() {
		let mut decisions = 0;
		for (k, deck) in [
			"b_red",
			"b_magic",
			"b_plasma",
			"b_ghost",
			"b_erratic",
			"b_zodiac",
			"b_checkered",
		]
		.iter()
		.enumerate()
		{
			for (reorder_mask, n) in [false, true].into_iter().flat_map(|m| (0..4).map(move |n| (m, n))) {
				let back = Back::from_key(deck).expect("a deck");
				let mut w = BalEnv::try_new(eval_config(back, reorder_mask, i32::MAX, true)).expect("valid");
				let seed = training_seed(&format!("bridge-test/{deck}/{n}"));
				w.reset(&seed);
				let mut rng = Xorshift::new(7 + 10 * k as u64 + n);
				let (mut carry, mut carried) = (false, Carried::of(&Game::new_run(&seed, back, Stake::Gold)));
				for step in 0..600 {
					let mut dump = w.game().to_dump();
					for key in REAL_LIMITS {
						dump[key] = Value::Null;
					}
					let mut read = Game::from_dump(&dump).expect("a dump loads");
					carried.put(&mut read, &dump);
					assert_eq!(
						read.to_dump(),
						w.game().to_dump(),
						"{deck} step {step}: the read-back's dump"
					);
					let mut f = front_at(&read, back, reorder_mask);
					assert_eq!(f.script(), "", "{deck} step {step}: a decision point needs no step");
					let mut got = Reading::of(&mut f);
					if carry {
						reorder_taken(&mut got);
					}
					let want = Reading::of(&mut w);
					if let Some(d) = want.first_difference(&got) {
						panic!("{deck} reorder_mask={reorder_mask} step {step}: {d}");
					}
					decisions += 1;
					let opts = options(&w, &want.mask, &want.specs);
					if opts.ids.is_empty() && !opts.reorder {
						break;
					}
					let (choice, _) = choose(&opts, &w, &want.specs, &mut rng);
					let before = w.script().len();
					let info = w.step_select(choice.action, &choice.picks);
					let acts = script_actions(&w.script()[before..]).expect("engine actions");
					let mut pred = read.clone();
					for &a in &acts {
						pred.step(a).expect("the engine takes the wrapper's action");
					}
					carried = Carried::of(&pred);
					carry = usize::try_from(choice.action) == Ok(ACT_REORDER_JOKERS) && acts.iter().all(is_move);
					if info.terminated || info.truncated {
						break;
					}
				}
			}
		}
		assert!(decisions > 600, "only {decisions} decision points");
	}

	/// The checks the bridge classifies with, on engine dumps standing in for vanilla's: the engine performing the
	/// chosen action matches; another action's state is explained as that action (`executed_other`); an altered
	/// read-back differs from the state (`read_back`).
	#[test]
	fn another_action_and_an_altered_read_back_are_told_apart() {
		let mut g = Start {
			seed: "BRIDGE01",
			back: Back::Red,
			stake: Stake::Gold,
		}
		.new_game();
		g.step(Action::SelectBlind).expect("select the small blind");
		let codes: Vec<String> = engine_codes(&g).into_iter().collect();
		let play = codes.iter().find(|c| c.starts_with("play ")).expect("a play");
		let discard = codes.iter().find(|c| c.starts_with("discard ")).expect("a discard");
		let after = |code: &str| {
			let mut q = g.clone();
			q.step(code.parse().expect("an action")).expect("legal");
			q.to_dump()
		};
		let mut pred = g.clone();
		pred.step(play.parse().expect("an action")).expect("legal");
		assert_eq!(
			difftest::compare(&pred, &after(play), Checks::StateOnly),
			Comparison::Match
		);
		let other = after(discard);
		assert!(matches!(
			difftest::compare(&pred, &other, Checks::StateOnly),
			Comparison::Diverged(_)
		));
		let explained = explain(&g, &other, play).expect("explained by another action");
		let mut q = g.clone();
		q.step(explained.parse().expect("an action")).expect("legal");
		assert_eq!(q.to_dump(), other, "{explained} leads to the discard's state");

		let dump = g.to_dump();
		let mut read = Game::from_dump(&dump).expect("loads");
		assert_eq!(difftest::compare(&read, &dump, Checks::StateOnly), Comparison::Match);
		read.run.dollars += 1.0;
		assert!(matches!(
			difftest::compare(&read, &dump, Checks::StateOnly),
			Comparison::Diverged(_)
		));
	}

	#[test]
	fn base64_matches_the_standard_alphabet() {
		assert_eq!(b64(b""), "");
		assert_eq!(b64(b"f"), "Zg==");
		assert_eq!(b64(b"fo"), "Zm8=");
		assert_eq!(b64(b"foo"), "Zm9v");
		assert_eq!(b64(&[0xfb, 0xff, 0xbf]), "+/+/");
	}
}
