//! The wrapper diagnostics on a JimboMind evaluation run (`jimbomind eval`, for example on the development panel):
//! each game is replayed from its record on the wrapper under the record's settings, whatever its ending (an
//! agent or environment fault replays its actions up to the fault), and at every decision point the engine's legal
//! actions stand in for vanilla's. That stand-in is checked only on admission parity positions, so the result is
//! labelled a proxy.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use serde_json::{Value, json};
use sim::balatro::BalEnv;
use sim::data::Back;

use crate::FORK_COMMIT;
use crate::diag::Diag;
use crate::duo::engine_codes;
use crate::hidden::{Reading, eval_config};
use crate::report::diag_summary;
use crate::wrapper::options;

pub const PROXY_NOTE: &str = "proxy: the engine's legal actions stand in for vanilla's; they were compared with \
	vanilla's only on admission-parity positions";

fn int(v: &Value) -> Result<i64, String> {
	v.as_i64().ok_or_else(|| format!("not an integer: {v}"))
}

/// Replays one record and returns its diagnostics, or why it cannot be replayed.
fn replay(rec: &Value) -> Result<Value, String> {
	let deck = rec["opening"]["deck"].as_str().ok_or("no deck")?;
	let back = Back::from_key(deck).ok_or_else(|| format!("unknown deck {deck}"))?;
	let seed = rec["opening"]["seed"].as_str().ok_or("no seed")?;
	let es = &rec["eval_settings"];
	if es["stake"] != 8 || es["obs_hide_face_down"] != true || es["stop_at_win"] != true {
		return Err(format!("unsupported evaluation settings {es}"));
	}
	let reorder_mask = rec["action_layer"]["reorder_mask"].as_bool().ok_or("no reorder_mask")?;
	let limit = i32::try_from(int(&es["action_limit"])?).map_err(|e| e.to_string())?;
	let mut cfg = eval_config(back, reorder_mask, limit, false);
	cfg.disable_softlocks = es["disable_softlocks"].as_bool().ok_or("no disable_softlocks")?;
	let mut env = BalEnv::try_new(cfg).map_err(|e| format!("{e:?}"))?;
	env.reset(seed);
	let mut diag = Diag::default();
	let actions = rec["actions"].as_array().ok_or("no actions")?;
	// An illegal action ends its game as an agent fault and is the record's last action.
	let illegal_last = rec["fault"]["kind"] == "illegal_action";
	for (i, step) in actions.iter().enumerate() {
		let step = step.as_array().ok_or("an action is not a list")?;
		let (a, picks) = step.split_first().ok_or("an empty action")?;
		let a = i32::try_from(int(a)?).map_err(|e| e.to_string())?;
		let picks: Vec<i32> = picks
			.iter()
			.map(|p| int(p).and_then(|x| i32::try_from(x).map_err(|e| e.to_string())))
			.collect::<Result<_, _>>()?;
		let reading = Reading::of(&mut env);
		let engine = engine_codes(env.game());
		let opts = options(&env, &reading.mask, &reading.specs);
		diag.observe(&engine, &opts, &env, reorder_mask, i);
		let info = env.step_select(a, &picks);
		if info.illegal {
			if illegal_last && i + 1 == actions.len() {
				break;
			}
			return Err(format!("action {} ({a} {picks:?}) is illegal on replay", i + 1));
		}
		if info.dead_end {
			diag.end_dead(env.game(), engine_codes(env.game()).len(), None);
		}
	}
	Ok(diag.to_json())
}

/// The diagnostics of the run in `run_dir`.
pub fn diagnose(run_dir: &Path) -> Result<Value, String> {
	let text = fs::read_to_string(run_dir.join("records.jsonl")).map_err(|e| format!("records.jsonl: {e}"))?;
	let mut seen = BTreeSet::new();
	let mut endings: BTreeMap<String, usize> = BTreeMap::new();
	let (mut games, mut failed) = (Vec::new(), Vec::new());
	for line in text.lines() {
		let Ok(rec) = serde_json::from_str::<Value>(line) else {
			continue;
		};
		let Some(id) = rec["opening"]["id"].as_str() else {
			continue;
		};
		if !seen.insert(id.to_string()) {
			continue;
		}
		let commit = rec["run_version"]["commit"].as_str().unwrap_or("?");
		if commit != FORK_COMMIT {
			return Err(format!(
				"{id} was played on simulator commit {commit}; this build is {FORK_COMMIT}"
			));
		}
		*endings
			.entry(rec["ending"].as_str().unwrap_or("?").to_string())
			.or_default() += 1;
		match replay(&rec) {
			Ok(d) => games.push((
				id.to_string(),
				rec["opening"]["deck"].as_str().unwrap_or("?").to_string(),
				d,
			)),
			Err(e) => failed.push(json!({"id": id, "error": e})),
		}
	}
	let summary = diag_summary(games.iter().map(|(id, deck, d)| (id.as_str(), deck.as_str(), d)));
	Ok(json!({
		"reference": PROXY_NOTE,
		"simulator_commit": FORK_COMMIT,
		"games": games.len(),
		"records_by_ending": endings,
		"replay_failures": failed,
		"diagnostics": summary,
	}))
}
