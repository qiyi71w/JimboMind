//! The engine half: the engine plays the fork's random test policy (random legal actions, a lookahead play in
//! rounds, occasional joker and hand moves and sorts) with random scenario injections before actions, in lockstep
//! with the vanilla game; at every decision point the engine's legal set must equal vanilla's.

use oracle::command::Start;
use oracle::policy::Policy;
use serde_json::{Map, Value, json};
use sim::Stake;

use crate::duo::{Duo, Stop};
use crate::plan::PlannedGame;
use crate::vanilla::Vanilla;
use crate::{Opts, Played};

pub fn play(v: &mut Vanilla, pg: &PlannedGame, opts: &Opts) -> Played {
	let start = Start {
		seed: &pg.seed,
		back: pg.deck,
		stake: Stake::Gold,
	};
	let mut duo = match Duo::start(v, start) {
		Ok(d) => d,
		Err(stop) => return Played::stopped_at_start(stop),
	};
	let mut policy = Policy::new(pg.policy_seed, opts.inject_rate);
	let result: Result<&str, Stop> = (|| {
		loop {
			if duo.sim_judge.won {
				// The winning round's evaluation is a decision point too; the game stops there.
				duo.vanilla_legal()?;
				return Ok("won");
			}
			if duo.over() {
				return Ok("game_over");
			}
			if duo.commands >= opts.max_steps {
				return Ok("step_limit");
			}
			duo.vanilla_legal()?;
			let Some(cmd) = policy.next(&duo.g) else {
				return Ok("no_command");
			};
			duo.apply(cmd)?;
		}
	})();
	let mut rec = Map::new();
	rec.insert("commands".into(), json!(duo.commands));
	rec.insert("max_ante".into(), json!(duo.max_ante));
	rec.insert("judges".into(), duo.judges_json());
	rec.insert("timeline".into(), duo.timeline_json());
	rec.insert("legal".into(), duo.legal.to_json());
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
