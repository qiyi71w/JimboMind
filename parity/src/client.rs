//! The real game against the vanilla game run headless: for each game of a run (`games`), the real game's state after
//! the start and after every action (written by the replay) is compared with the vanilla game's, on the canonical
//! state admission parity compares (`oracle::canon`), and each side's game is judged by the independent judge from its
//! own states. Differences are reported, not classified: each is traced to the bridge, a mod or the rules by hand, by
//! the field patterns they fall into (a path with its numbers as `#`, such as `deck.#.added`).

use std::collections::BTreeMap;
use std::error::Error;
use std::fs;
use std::path::Path;

use oracle::canon;
use serde_json::{Value, json};

use crate::fixtures;
use crate::games::{self, Step};
use crate::judge::Judge;

/// Fields shown per differing step, and differing steps listed per game (all are counted).
const FIELDS_SHOWN: usize = 12;
const STEPS_LISTED: usize = 20;

/// A canonical path with its numeric segments (card positions) as `#`.
fn pattern(path: &str) -> String {
	path.split('.')
		.map(|s| {
			if !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()) {
				"#"
			} else {
				s
			}
		})
		.collect::<Vec<_>>()
		.join(".")
}

fn show(d: &canon::Diff) -> String {
	let side = |v: &Option<String>| v.clone().unwrap_or_else(|| "(none)".into());
	format!("{}: vanilla={} client={}", d.path, side(&d.sim), side(&d.game))
}

fn ante(state: &Value) -> i32 {
	state["ante"].as_f64().map_or(i32::MIN, |a| a as i32)
}

/// The independent judge on a game's states: an action wins when it leaves the game in the round evaluation with the
/// ante raised from 8 to 9.
pub fn judge(steps: &[Step]) -> Judge {
	let mut j = Judge::new(steps.first().map_or(i32::MIN, |s| ante(&s.state)));
	for s in steps.iter().skip(1) {
		j.observe(ante(&s.state), s.state["state"] == "ROUND_EVAL");
	}
	j
}

/// The game's own `won` flag (recorded, never used to judge): at the end, and the first step it was true at.
fn won_flag(steps: &[Step]) -> Value {
	let first = steps.iter().position(|s| s.state["won"] == true);
	json!({
		"end": steps.last().map_or(Value::Null, |s| s.state["won"].clone()),
		"first_true": first.map(|i| json!({"step": i, "code": steps[i].code, "state": steps[i].state["state"]})),
	})
}

/// Compares one game; `expected` is the fixture's expected judge result, if the game is a fixture's.
fn compare(dir: &Path, expected: Option<bool>) -> Result<Value, String> {
	let id = dir
		.file_name()
		.map_or_else(String::new, |n| n.to_string_lossy().into_owned());
	let (vanilla, _) = games::read_trail(&dir.join(games::VANILLA))?;
	let client_path = dir.join(games::CLIENT);
	if !client_path.is_file() {
		return Ok(json!({"id": id, "replayed": false}));
	}
	let (client, end) = games::read_trail(&client_path)?;
	let compared = vanilla.len().min(client.len());
	// pattern -> (differing steps, an example)
	let mut patterns: BTreeMap<String, (usize, String)> = BTreeMap::new();
	let mut differing = Vec::new();
	for i in 0..compared {
		if vanilla[i].code != client[i].code {
			return Err(format!(
				"{id}: step {i} is {:?} in the vanilla game and {:?} in the real game",
				vanilla[i].code, client[i].code
			));
		}
		let d = canon::diff(&canon::from_lua(&vanilla[i].state), &canon::from_lua(&client[i].state));
		if !d.is_empty() {
			let mut seen = std::collections::BTreeSet::new();
			for x in &d {
				let p = pattern(&x.path);
				if seen.insert(p.clone()) {
					patterns.entry(p).or_insert((0, show(x))).0 += 1;
				}
			}
			differing.push((i, d));
		}
	}
	let complete = end.as_ref().is_some_and(|e| e["end"] == "complete");
	let (vj, cj) = (judge(&vanilla), judge(&client));
	let identical = complete && client.len() == vanilla.len() && differing.is_empty();
	let listed: Vec<Value> = differing
		.iter()
		.take(STEPS_LISTED)
		.map(|(i, d)| {
			json!({
				"step": i, "code": vanilla[*i].code, "fields": d.len(),
				"shown": d.iter().take(FIELDS_SHOWN).map(show).collect::<Vec<_>>(),
			})
		})
		.collect();
	let mut rec = json!({
		"id": id, "replayed": true, "client_end": end, "complete": complete,
		"steps": {"vanilla": vanilla.len(), "client": client.len(), "compared": compared},
		"differing_steps": differing.len(), "differences": listed, "identical": identical,
		"patterns": patterns.iter().map(|(p, (n, ex))| json!({"pattern": p, "steps": n, "example": ex}))
			.collect::<Vec<_>>(),
		"judges": {
			"vanilla": {"won": vj.won, "final_ante": vj.ante()},
			"client": {"won": cj.won, "final_ante": cj.ante()},
			"agree": vj == cj,
		},
		"won_flag": {"vanilla": won_flag(&vanilla), "client": won_flag(&client)},
	});
	if let Ok(text) = fs::read_to_string(dir.join(games::CLIENT_FIXTURE)) {
		rec["client_fixture"] =
			serde_json::from_str(&text).map_err(|e| format!("{id}: {}: {e}", games::CLIENT_FIXTURE))?;
	}
	if let Some(want) = expected {
		rec["expected_judge_won"] = json!(want);
		rec["fixture_passed"] =
			json!(complete && cj.won == want && vj.won == want && rec["client_fixture"]["edits_match"] == true);
	}
	Ok(rec)
}

/// Compares every game of the run in `run` and writes `client-report.json` and `client-report.txt` there. Returns
/// whether every game was replayed to its end with the same states and judge results on both sides (and, for a
/// fixtures run, the expected ones).
pub fn report(run: &Path) -> Result<bool, Box<dyn Error>> {
	let expected: BTreeMap<String, bool> = fixtures::expected_results(run)
		.unwrap_or_default()
		.into_iter()
		.collect();
	let mut games_out = Vec::new();
	for dir in games::game_dirs(run)? {
		let id = dir
			.file_name()
			.map_or_else(String::new, |n| n.to_string_lossy().into_owned());
		games_out.push(compare(&dir, expected.get(&id).copied())?);
	}
	let count = |key: &str| games_out.iter().filter(|g| g[key] == true).count();
	let replayed = count("replayed");
	let identical = count("identical");
	let disagreements = games_out
		.iter()
		.filter(|g| g["replayed"] == true && g["judges"]["agree"] != true)
		.count();
	let fixtures_failed = games_out.iter().filter(|g| g["fixture_passed"] == false).count();
	let client_meta = fs::read_to_string(run.join("client-meta.json"))
		.ok()
		.and_then(|s| serde_json::from_str::<Value>(&s).ok())
		.unwrap_or(Value::Null);
	let passed = !games_out.is_empty()
		&& replayed == games_out.len()
		&& identical == games_out.len()
		&& disagreements == 0
		&& fixtures_failed == 0;
	// pattern -> (games, differing steps, an example)
	let mut patterns: BTreeMap<String, (usize, u64, String)> = BTreeMap::new();
	for p in games_out
		.iter()
		.flat_map(|g| g["patterns"].as_array().into_iter().flatten())
	{
		let e = patterns
			.entry(p["pattern"].as_str().unwrap_or_default().to_owned())
			.or_insert((0, 0, p["example"].as_str().unwrap_or_default().to_owned()));
		e.0 += 1;
		e.1 += p["steps"].as_u64().unwrap_or(0);
	}
	let rep = json!({
		"games": games_out.len(), "replayed": replayed, "identical": identical,
		"with_differences": games_out.iter().filter(|g| g["differing_steps"].as_u64().is_some_and(|n| n > 0)).count(),
		"incomplete": games_out.iter().filter(|g| g["replayed"] == true && g["complete"] != true).count(),
		"judge_disagreements": disagreements, "fixtures_failed": fixtures_failed,
		"patterns": patterns.iter()
			.map(|(p, (g, n, ex))| json!({"pattern": p, "games": g, "steps": n, "example": ex}))
			.collect::<Vec<_>>(),
		"client": client_meta, "per_game": games_out, "passed": passed,
	});
	fs::write(
		run.join("client-report.json"),
		serde_json::to_string_pretty(&rep)? + "\n",
	)?;
	let text = render(&rep);
	fs::write(run.join("client-report.txt"), &text)?;
	print!("{text}");
	Ok(passed)
}

fn render(rep: &Value) -> String {
	let mut s = format!(
		"{} games: {} replayed, {} identical, {} with differences, {} incomplete; judge disagreements {}, fixtures \
		 failed {}; {}\n",
		rep["games"],
		rep["replayed"],
		rep["identical"],
		rep["with_differences"],
		rep["incomplete"],
		rep["judge_disagreements"],
		rep["fixtures_failed"],
		if rep["passed"] == true { "passed" } else { "NOT PASSED" }
	);
	for p in rep["patterns"].as_array().into_iter().flatten() {
		s.push_str(&format!(
			"  {}: {} games, {} steps; e.g. {}\n",
			p["pattern"].as_str().unwrap_or("?"),
			p["games"],
			p["steps"],
			p["example"].as_str().unwrap_or("?")
		));
	}
	for g in rep["per_game"].as_array().into_iter().flatten() {
		if g["replayed"] != true {
			s.push_str(&format!("{}: not replayed\n", g["id"].as_str().unwrap_or("?")));
			continue;
		}
		s.push_str(&format!(
			"{}: {} steps (client {}, end {}), {} differing; judge vanilla won={} client won={}; won flag at the end \
			 vanilla {} client {}{}{}\n",
			g["id"].as_str().unwrap_or("?"),
			g["steps"]["vanilla"],
			g["steps"]["client"],
			g["client_end"]["end"],
			g["differing_steps"],
			g["judges"]["vanilla"]["won"],
			g["judges"]["client"]["won"],
			g["won_flag"]["vanilla"]["end"],
			g["won_flag"]["client"]["end"],
			g.get("client_fixture").map_or_else(String::new, |f| format!(
				"; client fixture edits match {}",
				f["edits_match"]
			)),
			g.get("fixture_passed").map_or_else(String::new, |p| format!(
				"; fixture {}",
				if p == true { "passed" } else { "FAILED" }
			)),
		));
		for p in g["patterns"].as_array().into_iter().flatten() {
			s.push_str(&format!(
				"  {} ({} steps)\n",
				p["pattern"].as_str().unwrap_or("?"),
				p["steps"]
			));
		}
	}
	s
}

#[cfg(test)]
mod tests {
	use super::*;

	fn step(code: &str, ante: i32, state: &str, won: bool) -> Step {
		Step {
			code: code.into(),
			state: json!({"ante": ante, "state": state, "won": won}),
		}
	}

	#[test]
	fn the_judge_reads_the_states_not_the_won_flag() {
		// Losing to the final boss: the game sets `won` all the same.
		let lost = [
			step("load x", 8, "BLIND_SELECT", false),
			step("select", 8, "SELECTING_HAND", false),
			step("play 1", 8, "GAME_OVER", true),
		];
		assert!(!judge(&lost).won);
		assert_eq!(won_flag(&lost)["end"], true);
		assert_eq!(won_flag(&lost)["first_true"]["step"], 2);
		let won = [
			step("load x", 8, "SELECTING_HAND", false),
			step("play 1", 9, "ROUND_EVAL", true),
			step("cash_out", 9, "SHOP", true),
		];
		assert!(judge(&won).won);
	}
}
