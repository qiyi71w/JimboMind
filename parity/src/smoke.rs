//! The real-client smoke: games of every deck at Gold stake played by the fork's random test policy (random legal
//! actions, a lookahead play in rounds, occasional joker and hand moves and sorts; no scenario injections), in
//! lockstep by the engine and the vanilla game as in admission parity, and written for the real-game replay
//! (`games`), which plays the same actions from the same seed in the real game.

use std::error::Error;
use std::fs;
use std::path::Path;

use oracle::command::Start;
use oracle::policy::Policy;
use serde_json::{Value, json};
use sim::Stake;
use sim::data::Back;

use crate::duo::{Duo, Stop};
use crate::games::{self, Trail};
use crate::plan::{DECKS, policy_seed, training_seed};
use crate::vanilla::Vanilla;

/// Version of the smoke plan: its labels, seeds and policy seeds.
pub const SMOKE_PLAN: &str = "client-smoke-v1";

/// Games per deck of the smoke the spec asks for.
pub const SMOKE_PER_DECK: usize = 2;

/// A game is replayed from the start after a vanilla fault, at most twice.
const ATTEMPTS: usize = 3;

pub struct SmokeGame {
	/// `<deck>/<n>`.
	pub id: String,
	pub deck: Back,
	pub seed: String,
	pub policy_seed: u64,
}

/// `per_deck` games of every deck, cycling through the decks. Seeds are drawn from the training bucket by hashing
/// each game's label, as in the admission plan, so the reserved bucket is never touched.
pub fn plan(per_deck: usize) -> Vec<SmokeGame> {
	let mut out = Vec::with_capacity(per_deck * DECKS.len());
	for n in 0..per_deck {
		for key in DECKS {
			let id = format!("{key}/{n}");
			let label = format!("jimbomind/{SMOKE_PLAN}/{id}");
			out.push(SmokeGame {
				deck: Back::from_key(key).expect("a deck of the panel"),
				seed: training_seed(&label),
				policy_seed: policy_seed(&label),
				id,
			});
		}
	}
	out
}

fn stop_json(stop: &Stop) -> Value {
	match stop {
		Stop::Diverged { kind, detail } => json!({"diverged": kind, "detail": detail}),
		Stop::Fault { kind, detail } => json!({"fault": kind, "detail": detail}),
	}
}

/// One attempt at a game: its record, or the vanilla fault that ended it.
fn attempt(
	v: &mut Vanilla,
	game: &SmokeGame,
	max_steps: usize,
	dir: &Path,
) -> Result<Result<Value, Stop>, Box<dyn Error>> {
	let start = Start {
		seed: &game.seed,
		back: game.deck,
		stake: Stake::Gold,
	};
	let mut duo = match Duo::start(v, start) {
		Ok(d) => d,
		Err(s @ Stop::Fault { .. }) => return Ok(Err(s)),
		Err(s) => return Ok(Ok(json!({"end": "stopped", "stop": stop_json(&s), "commands": 0}))),
	};
	let mut trail = Trail::create(&dir.join(games::VANILLA))?;
	trail.push(&duo.codes[0], &duo.dump)?;
	let mut history = vec![duo.codes[0].clone()];
	let mut policy = Policy::new(game.policy_seed, 0.0);
	let result: Result<&str, Stop> = loop {
		if duo.vanilla_judge.won {
			break Ok("won");
		}
		if duo.over() {
			break Ok("game_over");
		}
		if duo.commands >= max_steps {
			break Ok("step_limit");
		}
		let Some(cmd) = policy.next(&duo.g) else {
			break Ok("no_command");
		};
		if let Err(s) = duo.apply(cmd) {
			break Err(s);
		}
		let code = duo.codes.last().expect("the command just applied").clone();
		trail.push(&code, &duo.dump)?;
		history.push(code);
	};
	trail.finish()?;
	let (end, stop) = match result {
		Ok(end) => (end, Value::Null),
		Err(s @ Stop::Fault { .. }) => return Ok(Err(s)),
		Err(s) => ("stopped", stop_json(&s)),
	};
	games::write_history(dir, &history)?;
	Ok(Ok(json!({
		"end": end, "stop": stop, "commands": duo.commands, "max_ante": duo.max_ante,
		"judges": duo.judges_json(), "timeline": duo.timeline_json(),
	})))
}

/// Plays and writes one game (`record.json` last, so a game without it is played again).
pub fn play(
	vanilla: &mut Option<Vanilla>,
	game: &SmokeGame,
	max_steps: usize,
	run: &Path,
) -> Result<Value, Box<dyn Error>> {
	let dir = games::game_dir(run, &game.id);
	fs::create_dir_all(&dir)?;
	let mut faults = Vec::new();
	let mut rec = None;
	for n in 1..=ATTEMPTS {
		if vanilla.is_none() {
			*vanilla = Some(Vanilla::new().map_err(|e| format!("the vanilla game does not load: {e}"))?);
		}
		let v = vanilla.as_mut().expect("loaded above");
		match attempt(v, game, max_steps, &dir)? {
			Ok(r) => {
				rec = Some(r);
				break;
			}
			Err(s) => {
				faults.push(json!({"attempt": n, "stop": stop_json(&s)}));
				*vanilla = None;
			}
		}
	}
	let mut rec = rec.unwrap_or_else(|| json!({"end": "env_fault", "commands": 0}));
	rec["id"] = json!(game.id);
	rec["deck"] = json!(game.deck.key());
	rec["seed"] = json!(game.seed);
	rec["policy_seed"] = json!(game.policy_seed);
	rec["faults"] = Value::Array(faults);
	fs::write(dir.join("record.json"), serde_json::to_string_pretty(&rec)? + "\n")?;
	Ok(rec)
}

/// Whether game `id` of the run in `run` has its record.
pub fn recorded(run: &Path, id: &str) -> bool {
	games::game_dir(run, id).join("record.json").is_file()
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn the_smoke_plays_distinct_training_seeds_on_every_deck() {
		let p = plan(SMOKE_PER_DECK);
		assert_eq!(p.len(), 30);
		for key in DECKS {
			assert_eq!(p.iter().filter(|g| g.deck.key() == key).count(), SMOKE_PER_DECK);
		}
		assert!(p.iter().all(|g| sim::balatro::is_training_seed(&g.seed)));
		let mut seeds: Vec<&str> = p.iter().map(|g| g.seed.as_str()).collect();
		seeds.sort_unstable();
		seeds.dedup();
		assert_eq!(seeds.len(), 30);
	}
}
