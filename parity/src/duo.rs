//! One game played in lockstep by the simulator's engine (`Game`) and the vanilla game, compared after every
//! command: the canonical state (card order, hands, jokers, shop, packs, money, scoring, every random stream) and
//! the order of the timeline (random calls, draws, removals) as the fork's difftest compares them; a timeline entry
//! on another frame is only counted. At decision points the legal action sets of both are compared, and each side's
//! judge follows its own states.

use std::collections::BTreeSet;

use oracle::command::{Command, Start};
use oracle::difftest::{self, Checks, Comparison, Mismatch};
use serde_json::{Value, json};
use sim::game::{Game, Phase, State};

use crate::judge::Judge;
use crate::vanilla::{Vanilla, VanillaFault};

/// Mismatched legal sets kept per game as examples (all are counted).
const LEGAL_EXAMPLES: usize = 5;
/// Codes shown per side of a mismatched legal set.
const CODES_SHOWN: usize = 8;

/// Why a game stopped before its natural end.
#[derive(Clone, Debug)]
pub enum Stop {
	/// The engines disagree, or the simulator refused what it offered: the comparison cannot go on.
	Diverged { kind: &'static str, detail: String },
	/// An environment fault (the vanilla side failed, or the simulator panicked).
	Fault { kind: &'static str, detail: String },
}

impl Stop {
	/// The stop as games' records write it.
	pub fn to_json(&self) -> Value {
		match self {
			Stop::Diverged { kind, detail } => json!({"diverged": kind, "detail": detail}),
			Stop::Fault { kind, detail } => json!({"fault": kind, "detail": detail}),
		}
	}
}

impl From<VanillaFault> for Stop {
	fn from(f: VanillaFault) -> Stop {
		Stop::Fault {
			kind: f.kind(),
			detail: f.to_string(),
		}
	}
}

/// The engine's legal action codes (`Game::legal_actions`; joker and hand moves and sorts are not listed).
pub fn engine_codes(g: &Game) -> BTreeSet<String> {
	let mut acts = Vec::new();
	g.legal_actions(&mut acts);
	acts.iter().map(ToString::to_string).collect()
}

fn dump_ante(dump: &Value) -> i32 {
	dump["ante"].as_f64().map_or(i32::MIN, |a| a as i32)
}

fn dump_state(dump: &Value) -> &str {
	dump["state"].as_str().unwrap_or("?")
}

fn shown(codes: impl Iterator<Item = String>) -> Vec<String> {
	codes.take(CODES_SHOWN).collect()
}

#[derive(Default)]
pub struct LegalStats {
	/// Decision points whose legal sets were compared.
	pub checks: usize,
	pub mismatches: usize,
	pub examples: Vec<Value>,
}

impl LegalStats {
	pub fn to_json(&self) -> Value {
		json!({"checks": self.checks, "mismatches": self.mismatches, "examples": self.examples})
	}
}

pub struct Duo<'v> {
	pub v: &'v mut Vanilla,
	pub g: Game,
	pub dump: Value,
	pub sim_judge: Judge,
	pub vanilla_judge: Judge,
	/// The start's code, then each command's: a history the fork's `replay` reads.
	pub codes: Vec<String>,
	pub commands: usize,
	/// Commands the vanilla game performed (the last one may still have diverged in the comparison after it).
	pub vanilla_commands: usize,
	/// Commands whose timeline was compared, and of those, ones with an entry on another frame. The fork's
	/// comparison skips the timeline of a command that ends the game (the game pauses there): those are counted
	/// apart, their canonical state still compared.
	pub timed: usize,
	pub frame_offsets: usize,
	pub untimed_game_over: usize,
	pub max_ante: i32,
	pub legal: LegalStats,
}

impl<'v> Duo<'v> {
	pub fn start(v: &'v mut Vanilla, start: Start<'_>) -> Result<Duo<'v>, Stop> {
		let g = start.new_game();
		let dump = v.command(&start.to_lua())?;
		let mut d = Duo {
			sim_judge: Judge::new(g.run.ante),
			vanilla_judge: Judge::new(dump_ante(&dump)),
			max_ante: g.run.ante,
			v,
			g,
			dump,
			codes: vec![start.to_string()],
			commands: 0,
			vanilla_commands: 0,
			timed: 0,
			frame_offsets: 0,
			untimed_game_over: 0,
			legal: LegalStats::default(),
		};
		d.compare()?;
		Ok(d)
	}

	/// The lockstep from a run the vanilla game loaded from a save (`dump`, its state after loading) and the engine
	/// read back from that state (`g`). The two are compared on their state only here: loading a save leaves a
	/// timeline of its own that a run read from a dump does not have.
	pub fn loaded(v: &'v mut Vanilla, mut g: Game, dump: Value, first: String) -> Result<Duo<'v>, Stop> {
		g.set_tracing(true);
		if let Comparison::Diverged(m) = difftest::compare(&g, &dump, Checks::StateOnly) {
			return Err(Stop::Diverged {
				kind: "readback",
				detail: format!("the engine's read-back of the loaded save differs from it: {m}"),
			});
		}
		Ok(Duo {
			sim_judge: Judge::new(g.run.ante),
			vanilla_judge: Judge::new(dump_ante(&dump)),
			max_ante: g.run.ante,
			v,
			g,
			dump,
			codes: vec![first],
			commands: 0,
			vanilla_commands: 0,
			timed: 0,
			frame_offsets: 0,
			untimed_game_over: 0,
			legal: LegalStats::default(),
		})
	}

	/// Performs `cmd` in both engines and compares them. Each judge sees its side's new state first, so a game
	/// that ends differently on the two sides is recorded with both results.
	pub fn apply(&mut self, cmd: Command) -> Result<(), Stop> {
		self.codes.push(cmd.to_string());
		self.commands += 1;
		cmd.apply(&mut self.g).map_err(|e| Stop::Diverged {
			kind: "sim_rejected",
			detail: format!("the simulator refused {cmd} ({e})"),
		})?;
		self.dump = self.v.command(&cmd.to_lua())?;
		self.vanilla_commands += 1;
		self.max_ante = self.max_ante.max(self.g.run.ante);
		self.sim_judge
			.observe(self.g.run.ante, self.g.flow.state == State::RoundEval);
		let (ante, state) = (dump_ante(&self.dump), dump_state(&self.dump) == "ROUND_EVAL");
		self.vanilla_judge.observe(ante, state);
		self.compare()
	}

	fn compare(&mut self) -> Result<(), Stop> {
		match difftest::compare(&self.g, &self.dump, Checks::Timeline) {
			Comparison::Match if dump_state(&self.dump) == "GAME_OVER" => self.untimed_game_over += 1,
			Comparison::Match => self.timed += 1,
			Comparison::FrameOffset(_) => {
				self.timed += 1;
				self.frame_offsets += 1;
			}
			Comparison::Diverged(m) => {
				let kind = match m {
					Mismatch::State(_) => "state",
					Mismatch::Timeline(_) => "timeline",
				};
				return Err(Stop::Diverged {
					kind,
					detail: m.to_string(),
				});
			}
		}
		Ok(())
	}

	pub fn over(&self) -> bool {
		self.g.flow.phase == Phase::GameOver
	}

	/// Whether the vanilla game performed the last command (so its state after it is the vanilla state dump).
	pub fn last_reached_vanilla(&self) -> bool {
		self.commands > 0 && self.vanilla_commands == self.commands
	}

	/// The vanilla legal codes at this decision point, after comparing them with the engine's.
	pub fn vanilla_legal(&mut self) -> Result<BTreeSet<String>, Stop> {
		let vanilla = self.v.legal()?;
		let engine = engine_codes(&self.g);
		self.legal.checks += 1;
		if vanilla != engine {
			self.legal.mismatches += 1;
			if self.legal.examples.len() < LEGAL_EXAMPLES {
				self.legal.examples.push(json!({
					"command": self.commands,
					"state": format!("{:?}", self.g.flow.state),
					"engine_only": shown(engine.difference(&vanilla).cloned()),
					"vanilla_only": shown(vanilla.difference(&engine).cloned()),
				}));
			}
		}
		Ok(vanilla)
	}

	/// Both judges' results so far.
	pub fn judges_json(&self) -> Value {
		json!({
			"sim": {"won": self.sim_judge.won, "final_ante": self.sim_judge.ante()},
			"vanilla": {"won": self.vanilla_judge.won, "final_ante": self.vanilla_judge.ante()},
			"agree": self.sim_judge == self.vanilla_judge,
		})
	}

	/// The timeline comparison counts.
	pub fn timeline_json(&self) -> Value {
		json!({"timed": self.timed, "frame_offsets": self.frame_offsets, "untimed_game_over": self.untimed_game_over})
	}
}
