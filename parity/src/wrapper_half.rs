//! The wrapper half: the wrapper (`BalEnv` under the evaluation settings) plays random legal actions. Every engine
//! action it takes (its moves to order a play included, read from its recorded script) is performed in lockstep by
//! a shadow engine game and the vanilla game and compared, and after each step the wrapper's own game must equal the
//! shadow. At every decision point:
//!
//! - the engine's legal set is compared with vanilla's, as in the engine half;
//! - every engine action the wrapper offers must be legal in vanilla (an offer outside it is an interface
//!   deviation), and vanilla actions the wrapper cannot express are counted for the diagnostics;
//! - the wrapper's observation is checked against hidden-information resamples (see `hidden`);
//! - after the step, the engine action the wrapper took must be the one its option maps to.

use oracle::command::{Command, Start};
use serde_json::{Map, Value, json};
use sim::balatro::BalEnv;
use sim::game::Game;
use sim::rng::Xorshift;
use sim::{Action, CardMask, Stake};

use crate::diag::{Diag, state_name};
use crate::duo::{Duo, Stop, engine_codes};
use crate::hidden::{HiddenStats, Reading, eval_config};
use crate::plan::PlannedGame;
use crate::vanilla::Vanilla;
use crate::wrapper::{choose, identity, is_move, options};
use crate::{Opts, Played};

/// Mapping mismatches kept per game as examples.
const EXAMPLES: usize = 5;

/// A line of the wrapper's script as the engine action it records (the fork's `script::Step` format: hand
/// positions listed one by one), `None` for a line that is no engine action (`endless`, `dbg_skip_pack`,
/// `dbg_reseed`, which the evaluation settings never take).
pub fn script_action(line: &str) -> Option<Action> {
	use sim::game::HandSort;
	let mut words = line.split_whitespace();
	let verb = words.next()?;
	let rest: Vec<&str> = words.collect();
	let slot = |i: usize| rest.get(i)?.parse::<u8>().ok();
	let positions = |from: usize| -> Option<CardMask> {
		rest[from.min(rest.len())..]
			.iter()
			.map(|w| w.parse::<usize>().ok().filter(|&i| i < CardMask::CAPACITY))
			.collect()
	};
	let only = |n: usize, a: Action| (rest.len() == n).then_some(a);
	match verb {
		"play" => Some(Action::Play(positions(0)?)),
		"discard" => Some(Action::Discard(positions(0)?)),
		"use" => Some(Action::UseConsumable {
			index: slot(0)?,
			targets: positions(1)?,
		}),
		"buy_use" => Some(Action::BuyAndUse {
			index: slot(0)?,
			targets: positions(1)?,
		}),
		"pick" => Some(Action::PickPackCard {
			index: slot(0)?,
			targets: positions(1)?,
		}),
		"move_joker" => only(
			2,
			Action::MoveJoker {
				from: slot(0)?,
				to: slot(1)?,
			},
		),
		"move_hand" => only(
			2,
			Action::MoveHand {
				from: slot(0)?,
				to: slot(1)?,
			},
		),
		"sell_joker" => only(1, Action::SellJoker(slot(0)?)),
		"sell_cons" => only(1, Action::SellConsumable(slot(0)?)),
		"buy" => only(1, Action::BuyShopCard(slot(0)?)),
		"redeem" => only(1, Action::RedeemVoucher(slot(0)?)),
		"open" => only(1, Action::OpenBooster(slot(0)?)),
		"select" => only(0, Action::SelectBlind),
		"skip" => only(0, Action::SkipBlind),
		"reroll_boss" => only(0, Action::RerollBoss),
		"reroll" => only(0, Action::Reroll),
		"end_shop" => only(0, Action::EndShop),
		"cash_out" => only(0, Action::CashOut),
		"skip_pack" => only(0, Action::SkipPack),
		"sort_rank" => only(0, Action::SortHand(HandSort::Rank)),
		"sort_suit" => only(0, Action::SortHand(HandSort::Suit)),
		_ => None,
	}
}

/// Performs the lines the wrapper's script gained since `offset` (its moves and actions) in the shadow and the
/// vanilla game; returns the engine actions.
fn sync(env: &BalEnv, offset: &mut usize, duo: &mut Duo<'_>) -> Result<Vec<Action>, Stop> {
	let script = env.script();
	let new = &script[*offset..];
	*offset = script.len();
	let mut acts = Vec::new();
	for line in new.lines() {
		let a = script_action(line).ok_or_else(|| Stop::Diverged {
			kind: "wrapper_extension",
			detail: format!("the wrapper took {line:?}, which is no engine action"),
		})?;
		duo.apply(Command::Act(a))?;
		acts.push(a);
	}
	Ok(acts)
}

/// Whether the wrapper's game is the shadow's.
fn same_game(shadow: &Game, wrapper: &Game) -> Result<(), Stop> {
	let d = oracle::canon::diff(&oracle::canon::from_sim(shadow), &oracle::canon::from_sim(wrapper));
	if d.is_empty() {
		return Ok(());
	}
	let shown: Vec<String> = d.iter().take(8).map(ToString::to_string).collect();
	Err(Stop::Diverged {
		kind: "wrapper_shadow",
		detail: format!("the wrapper's game differs from the engine's: {}", shown.join("; ")),
	})
}

#[derive(Default)]
struct Mapping {
	checked: usize,
	mismatches: usize,
	examples: Vec<Value>,
}

impl Mapping {
	/// Compares the engine action `meant` (a code, on the game `pre` before the step) with the first non-move of
	/// `taken`, the actions the step took.
	fn check(&mut self, pre: &Game, meant: &str, taken: &[Action], at: usize) {
		self.checked += 1;
		let meant_id = meant
			.parse::<Action>()
			.map(|a| identity(pre, a))
			.unwrap_or_else(|_| meant.to_string());
		let mut g = pre.clone();
		let mut taken_id = None;
		for &a in taken {
			if is_move(&a) {
				let _ = g.step(a);
			} else {
				taken_id = Some(identity(&g, a));
				break;
			}
		}
		if taken_id.as_deref() != Some(meant_id.as_str()) {
			self.mismatches += 1;
			if self.examples.len() < EXAMPLES {
				let taken: Vec<String> = taken.iter().map(ToString::to_string).collect();
				self.examples
					.push(json!({"at": at, "meant": meant_id, "taken": taken_id, "actions": taken}));
			}
		}
	}
}

pub fn play(v: &mut Vanilla, pg: &PlannedGame, opts: &Opts) -> Played {
	let max_steps = i32::try_from(opts.max_steps).unwrap_or(i32::MAX);
	let mut env = BalEnv::try_new(eval_config(pg.deck, pg.reorder_mask, max_steps, true))
		.expect("the evaluation settings are valid");
	env.reset(&pg.seed);
	let start = Start {
		seed: &pg.seed,
		back: pg.deck,
		stake: Stake::Gold,
	};
	let mut duo = match Duo::start(v, start) {
		Ok(d) => d,
		Err(stop) => return Played::stopped_at_start(stop),
	};
	// The script's first line is its header.
	let mut offset = env.script().find('\n').map_or(0, |i| i + 1);
	let mut rng = Xorshift::new(pg.policy_seed);
	let (mut diag, mut hidden, mut mapping) = (Diag::default(), HiddenStats::default(), Mapping::default());
	let mut steps = 0usize;
	let mut hidden_time = std::time::Duration::ZERO;
	let result: Result<&str, Stop> = (|| {
		sync(&env, &mut offset, &mut duo)?;
		same_game(&duo.g, env.game())?;
		loop {
			let reading = Reading::of(&mut env);
			let vanilla = duo.vanilla_legal()?;
			let opts_now = options(&env, &reading.mask, &reading.specs);
			diag.observe(&vanilla, &opts_now, &env, pg.reorder_mask, steps);
			let state = state_name(env.game());
			let t = std::time::Instant::now();
			hidden.check(
				env.game(),
				pg.deck,
				&format!("{}/{steps}", pg.id),
				opts.resamples,
				&state,
			);
			hidden_time += t.elapsed();
			let (choice, meant) = choose(&opts_now, &env, &reading.specs, &mut rng);
			let pre = env.game().clone();
			let info = env.step_select(choice.action, &choice.picks);
			steps += 1;
			if info.illegal {
				return Err(Stop::Diverged {
					kind: "wrapper_refused",
					detail: format!("the wrapper refused its own option {choice:?}"),
				});
			}
			let taken = sync(&env, &mut offset, &mut duo)?;
			if let Some(meant) = meant {
				mapping.check(&pre, &meant, &taken, steps);
			}
			same_game(&duo.g, env.game())?;
			if duo.sim_judge.won {
				// The winning round's evaluation is a decision point too; the game stops there.
				duo.vanilla_legal()?;
				return Ok("won");
			}
			if info.dead_end {
				let vanilla_legal = if duo.over() { 0 } else { duo.v.legal()?.len() };
				diag.end_dead(env.game(), engine_codes(&duo.g).len(), Some(vanilla_legal));
				return Ok("dead_end");
			}
			if info.terminated {
				return Ok(if duo.over() {
					"game_over"
				} else if env.game().is_stuck() {
					"softlock"
				} else {
					"terminated"
				});
			}
			if info.truncated || steps >= opts.max_steps {
				return Ok("step_limit");
			}
		}
	})();
	let mut rec = Map::new();
	rec.insert("wrapper_steps".into(), json!(steps));
	rec.insert("commands".into(), json!(duo.commands));
	rec.insert("max_ante".into(), json!(duo.max_ante));
	rec.insert("judges".into(), duo.judges_json());
	rec.insert("timeline".into(), duo.timeline_json());
	rec.insert("legal".into(), duo.legal.to_json());
	rec.insert("diag".into(), diag.to_json());
	rec.insert("hidden".into(), hidden.to_json());
	rec.insert("hidden_s".into(), json!(hidden_time.as_secs_f64()));
	rec.insert(
		"mapping".into(),
		json!({"checked": mapping.checked, "mismatches": mapping.mismatches, "examples": mapping.examples}),
	);
	let (end, stop) = match result {
		Ok(end) => (end, None),
		Err(stop) => ("stopped", Some(stop)),
	};
	rec.insert("end".into(), Value::from(end));
	Played {
		record: rec,
		stop,
		history: duo.codes,
	}
}
