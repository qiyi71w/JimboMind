//! The real game against the vanilla game run headless: for each game of a run (`games`), the real game's state after
//! the start and after every action (written by the replay) is compared with the vanilla game's, on the canonical
//! state admission parity compares (`oracle::canon`), together with the legal action codes each action was chosen
//! from, and each side's game is judged by the independent judge from its own states. The run must hold every game
//! it was meant to: the smoke plan in its `meta.json`, played to its end on the vanilla side, or the four fixtures of
//! a passed fixtures run. Differences are reported, not classified: each is traced to the bridge, a mod or the rules
//! by hand, by the field patterns they fall into (a path with its numbers as `#`, such as `deck.#.added`).

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fs;
use std::path::Path;

use oracle::canon;
use serde_json::{Value, json};

use crate::fixtures;
use crate::games::{self, Step};
use crate::judge::Judge;
use crate::smoke;

/// Fields shown per differing step, differing steps listed per game (all are counted), and codes shown per side of
/// a differing legal set.
const FIELDS_SHOWN: usize = 12;
const STEPS_LISTED: usize = 20;
const CODES_SHOWN: usize = 8;

/// The pattern under which differing legal sets are counted.
const LEGAL_PATTERN: &str = "(legal set)";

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

/// Whether a vanilla trail reaches its game's end: the game is over, or the judge saw it won (games stop at the win).
fn finished(steps: &[Step]) -> bool {
	steps.last().is_some_and(|s| s.state["state"] == "GAME_OVER") || judge(steps).won
}

/// The game's own `won` flag (recorded, never used to judge): at the end, and the first step it was true at.
fn won_flag(steps: &[Step]) -> Value {
	let first = steps.iter().position(|s| s.state["won"] == true);
	json!({
		"end": steps.last().map_or(Value::Null, |s| s.state["won"].clone()),
		"first_true": first.map(|i| json!({"step": i, "code": steps[i].code, "state": steps[i].state["state"]})),
	})
}

/// The games a run must hold.
struct Expected {
	kind: &'static str,
	/// Game directory names, in order.
	ids: Vec<String>,
	/// A fixtures run's fixture per game (this build's, with its expected results).
	fixtures: BTreeMap<String, &'static fixtures::Fixture>,
	/// What is wrong on the run's vanilla side: a smoke game not played to its end, a fixtures run that failed.
	vanilla_problems: Vec<String>,
}

fn dir_name(run: &Path, id: &str) -> String {
	games::game_dir(run, id)
		.file_name()
		.map_or_else(String::new, |n| n.to_string_lossy().into_owned())
}

/// What the run in `run` was meant to hold: a fixtures run (`fixtures-report.json`) or a smoke run (`meta.json`).
fn expected(run: &Path) -> Result<Expected, String> {
	if run.join("fixtures-report.json").exists() {
		let passed = fixtures::run_passed(run)?;
		return Ok(Expected {
			kind: "fixtures",
			ids: fixtures::FIXTURES.iter().map(|f| f.name.to_string()).collect(),
			fixtures: fixtures::FIXTURES.iter().map(|f| (f.name.to_string(), f)).collect(),
			vanilla_problems: if passed {
				Vec::new()
			} else {
				vec!["the fixtures run did not pass".into()]
			},
		});
	}
	let meta_path = run.join("meta.json");
	let meta: Value = fs::read_to_string(&meta_path)
		.ok()
		.and_then(|s| serde_json::from_str(&s).ok())
		.filter(|m: &Value| m["plan"] == smoke::SMOKE_PLAN)
		.ok_or_else(|| format!("{} is neither a fixtures run nor a smoke run", run.display()))?;
	let per_deck = meta["per_deck"]
		.as_u64()
		.and_then(|n| usize::try_from(n).ok())
		.ok_or_else(|| format!("{}: no per_deck", meta_path.display()))?;
	let mut problems = Vec::new();
	if per_deck != smoke::SMOKE_PER_DECK {
		problems.push(format!(
			"the run plays {per_deck} games per deck, the smoke {}",
			smoke::SMOKE_PER_DECK
		));
	}
	let mut ids = Vec::new();
	for g in smoke::plan(per_deck) {
		let record = games::game_dir(run, &g.id).join("record.json");
		let end = fs::read_to_string(&record)
			.ok()
			.and_then(|s| serde_json::from_str::<Value>(&s).ok())
			.map(|r| r["end"].as_str().unwrap_or("?").to_string());
		match end.as_deref() {
			Some("game_over" | "won") => {}
			Some(end) => problems.push(format!("{}: the vanilla game ended {end}", g.id)),
			None => problems.push(format!("{}: no record", g.id)),
		}
		ids.push(dir_name(run, &g.id));
	}
	Ok(Expected {
		kind: "smoke",
		ids,
		fixtures: BTreeMap::new(),
		vanilla_problems: problems,
	})
}

fn codes_shown(codes: impl Iterator<Item = String>) -> Vec<String> {
	codes.take(CODES_SHOWN).collect()
}

/// Compares one game; `fixture` is the game's fixture, if it is one.
fn compare(dir: &Path, id: &str, fixture: Option<&fixtures::Fixture>) -> Result<Value, String> {
	let (vanilla, _) = games::read_trail(&dir.join(games::VANILLA))?;
	// A fixture's vanilla game ends where the fixture says (at the win, or for one that plays on, at the game over).
	let vanilla_finished = match fixture {
		Some(f) => vanilla
			.last()
			.is_some_and(|s| s.state["state"] == f.expected.vanilla_state && ante(&s.state) == f.expected.vanilla_ante),
		None => finished(&vanilla),
	};
	let client_path = dir.join(games::CLIENT);
	if !client_path.is_file() {
		return Ok(json!({"id": id, "replayed": false, "vanilla_finished": vanilla_finished}));
	}
	let (client, end) = games::read_trail(&client_path)?;
	let compared = vanilla.len().min(client.len());
	// pattern -> (differing steps, an example)
	let mut patterns: BTreeMap<String, (usize, String)> = BTreeMap::new();
	let mut differing = Vec::new();
	let mut legal_differing = Vec::new();
	let mut legal_unrecorded = (0, 0);
	for i in 0..compared {
		if vanilla[i].code != client[i].code {
			return Err(format!(
				"{id}: step {i} is {:?} in the vanilla game and {:?} in the real game",
				vanilla[i].code, client[i].code
			));
		}
		let d = canon::diff(&canon::from_lua(&vanilla[i].state), &canon::from_lua(&client[i].state));
		if !d.is_empty() {
			let mut seen = BTreeSet::new();
			for x in &d {
				let p = pattern(&x.path);
				if seen.insert(p.clone()) {
					patterns.entry(p).or_insert((0, show(x))).0 += 1;
				}
			}
			differing.push((i, d));
		}
		match (&vanilla[i].legal, &client[i].legal) {
			(Some(v), Some(c)) if v != c => {
				let (v_only, c_only) = (
					codes_shown(v.difference(c).cloned()),
					codes_shown(c.difference(v).cloned()),
				);
				let example = format!("vanilla only {v_only:?}, client only {c_only:?}");
				patterns.entry(LEGAL_PATTERN.into()).or_insert((0, example)).0 += 1;
				legal_differing
					.push(json!({"step": i, "code": vanilla[i].code, "vanilla_only": v_only, "client_only": c_only}));
			}
			(Some(_), None) => legal_unrecorded.1 += 1,
			// Every action's legal set is recorded on the vanilla side (the start has none).
			(None, _) if i > 0 => legal_unrecorded.0 += 1,
			_ => {}
		}
	}
	let complete = end.as_ref().is_some_and(|e| e["end"] == "complete");
	// Whole games only: the vanilla trail reaches its game's end and the client replayed all of it.
	let whole = complete && vanilla_finished && client.len() == vanilla.len();
	let (vj, cj) = (judge(&vanilla), judge(&client));
	let identical = complete
		&& client.len() == vanilla.len()
		&& differing.is_empty()
		&& legal_differing.is_empty()
		&& legal_unrecorded == (0, 0);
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
	legal_differing.truncate(STEPS_LISTED);
	let mut rec = json!({
		"id": id, "replayed": true, "client_end": end, "complete": complete, "vanilla_finished": vanilla_finished,
		"steps": {"vanilla": vanilla.len(), "client": client.len(), "compared": compared},
		"differing_steps": differing.len(), "differences": listed, "identical": identical,
		"legal": {"differing": legal_differing, "unrecorded": {"vanilla": legal_unrecorded.0, "client": legal_unrecorded.1}},
		"patterns": patterns.iter().map(|(p, (n, ex))| json!({"pattern": p, "steps": n, "example": ex}))
			.collect::<Vec<_>>(),
		// Judged on whole games only: a trail cut short on either side is reported instead.
		"judges": {
			"vanilla": {"won": vj.won, "final_ante": vj.ante()},
			"client": {"won": cj.won, "final_ante": cj.ante()},
			"agree": whole.then_some(vj.won == cj.won),
		},
		"won_flag": {"vanilla": won_flag(&vanilla), "client": won_flag(&client)},
	});
	if let Ok(text) = fs::read_to_string(dir.join(games::CLIENT_FIXTURE)) {
		rec["client_fixture"] =
			serde_json::from_str(&text).map_err(|e| format!("{id}: {}: {e}", games::CLIENT_FIXTURE))?;
	}
	if let Some(f) = fixture {
		let want = f.expected.won;
		rec["expected_judge_won"] = json!(want);
		rec["fixture_passed"] =
			json!(whole && cj.won == want && vj.won == want && rec["client_fixture"]["edits_match"] == true);
	}
	Ok(rec)
}

/// Compares every game the run in `run` was meant to hold and writes `client-report.json` and `client-report.txt`
/// there. Returns whether the run holds all of them and nothing else, its vanilla side is sound, and every game was
/// replayed to its end with the same states, legal sets and judge results on both sides (and, for a fixtures run,
/// the expected ones).
pub fn report(run: &Path) -> Result<bool, Box<dyn Error>> {
	let mut exp = expected(run)?;
	let mut games_out = Vec::new();
	let mut missing = Vec::new();
	for id in &exp.ids {
		let dir = run.join("games").join(id);
		if dir.join(games::HISTORY).is_file() {
			let g = compare(&dir, id, exp.fixtures.get(id).copied())?;
			if g["vanilla_finished"] == false {
				exp.vanilla_problems
					.push(format!("{id}: the vanilla trail ends before its game does"));
			}
			games_out.push(g);
		} else {
			missing.push(id.clone());
		}
	}
	let planned: BTreeSet<&String> = exp.ids.iter().collect();
	let unplanned: Vec<String> = games::game_dirs(run)?
		.iter()
		.filter_map(|d| d.file_name().map(|n| n.to_string_lossy().into_owned()))
		.filter(|n| !planned.contains(n))
		.collect();
	let count = |key: &str| games_out.iter().filter(|g| g[key] == true).count();
	let replayed = count("replayed");
	let identical = count("identical");
	let disagreements = games_out.iter().filter(|g| g["judges"]["agree"] == false).count();
	let fixtures_failed = games_out.iter().filter(|g| g["fixture_passed"] == false).count();
	let client_meta = fs::read_to_string(run.join("client-meta.json"))
		.ok()
		.and_then(|s| serde_json::from_str::<Value>(&s).ok())
		.unwrap_or(Value::Null);
	let passed = exp.vanilla_problems.is_empty()
		&& missing.is_empty()
		&& unplanned.is_empty()
		&& replayed == exp.ids.len()
		&& identical == exp.ids.len()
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
		"kind": exp.kind, "games": exp.ids.len(), "missing": missing, "unplanned": unplanned,
		"vanilla_problems": exp.vanilla_problems, "replayed": replayed, "identical": identical,
		"with_differences": games_out.iter().filter(|g| g["identical"] == false && g["replayed"] == true).count(),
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
		"{} run, {} games: {} replayed, {} identical, {} with differences, {} incomplete; judge disagreements {}, \
		 fixtures failed {}; {}\n",
		rep["kind"].as_str().unwrap_or("?"),
		rep["games"],
		rep["replayed"],
		rep["identical"],
		rep["with_differences"],
		rep["incomplete"],
		rep["judge_disagreements"],
		rep["fixtures_failed"],
		if rep["passed"] == true { "passed" } else { "NOT PASSED" }
	);
	for (key, what) in [
		("missing", "missing"),
		("unplanned", "not planned"),
		("vanilla_problems", "vanilla side"),
	] {
		let items = rep[key].as_array().map_or(&[][..], Vec::as_slice);
		if !items.is_empty() {
			s.push_str(&format!("{what}: {}\n", Value::from(items.to_vec())));
		}
	}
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
			legal: None,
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

	fn temp_run(name: &str) -> std::path::PathBuf {
		let dir = std::env::temp_dir().join(format!("jm-client-{name}-{}", std::process::id()));
		let _ = fs::remove_dir_all(&dir);
		fs::create_dir_all(dir.join("games")).unwrap();
		dir
	}

	#[test]
	fn a_run_without_its_planned_games_does_not_pass() {
		let run = temp_run("plan");
		assert!(report(&run).is_err(), "neither a smoke nor a fixtures run");
		fs::write(
			run.join("meta.json"),
			json!({"plan": smoke::SMOKE_PLAN, "per_deck": 2}).to_string(),
		)
		.unwrap();
		assert!(!report(&run).unwrap());
		let rep: Value = serde_json::from_str(&fs::read_to_string(run.join("client-report.json")).unwrap()).unwrap();
		assert_eq!(rep["missing"].as_array().unwrap().len(), 30);
		fs::write(
			run.join("fixtures-report.json"),
			json!({"fixtures": [], "passed": true}).to_string(),
		)
		.unwrap();
		assert!(report(&run).is_err(), "a fixtures report without the four fixtures");
		fs::remove_dir_all(&run).unwrap();
	}

	/// Writes a trail of `(code, state name, ante, legal codes)` steps, ended by `end` if given.
	fn write_trail(path: &Path, steps: &[(&str, &str, i32, Option<&[&str]>)], end: Option<&str>) {
		use std::io::Write as _;
		let mut t = games::Trail::create(path).unwrap();
		for (code, state, ante, legal) in steps {
			let legal: Option<BTreeSet<String>> = legal.map(|l| l.iter().map(|c| (*c).to_string()).collect());
			t.push(code, &json!({"ante": ante, "state": state}), legal.as_ref())
				.unwrap();
		}
		t.finish().unwrap();
		if let Some(end) = end {
			let mut member = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
			member.write_all(json!({"end": end}).to_string().as_bytes()).unwrap();
			member.write_all(b"\n").unwrap();
			let mut bytes = fs::read(path).unwrap();
			bytes.extend(member.finish().unwrap());
			fs::write(path, bytes).unwrap();
		}
	}

	fn game_dir(name: &str) -> (std::path::PathBuf, std::path::PathBuf) {
		let run = temp_run(name);
		let dir = run.join("games").join("g");
		fs::create_dir_all(&dir).unwrap();
		(run, dir)
	}

	const START: (&str, &str, i32, Option<&[&str]>) = ("start S b_red 8", "BLIND_SELECT", 1, None);

	#[test]
	fn a_cut_client_trail_is_incomplete_not_a_disagreement_and_its_legal_sets_compare() {
		let (run, dir) = game_dir("cut");
		let select = ("select", "SELECTING_HAND", 1, Some(&["select", "skip"][..]));
		let over = ("play 1", "GAME_OVER", 1, Some(&["play 1"][..]));
		write_trail(&dir.join(games::VANILLA), &[START, select, over], None);
		let select_client = ("select", "SELECTING_HAND", 1, Some(&["select"][..]));
		write_trail(&dir.join(games::CLIENT), &[START, select_client], None);
		let g = compare(&dir, "g", None).unwrap();
		assert_eq!(g["complete"], false);
		assert!(g["judges"]["agree"].is_null());
		assert_eq!(g["legal"]["differing"][0]["vanilla_only"], json!(["skip"]));
		assert_eq!(g["identical"], false);
		fs::remove_dir_all(&run).unwrap();
	}

	#[test]
	fn a_vanilla_trail_short_of_its_end_is_not_judged() {
		let (run, dir) = game_dir("short");
		let select = ("select", "SELECTING_HAND", 1, Some(&["select"][..]));
		write_trail(&dir.join(games::VANILLA), &[START, select], None);
		// The replay played the whole history to its end: a stopped vanilla game (a step limit) looks complete.
		write_trail(&dir.join(games::CLIENT), &[START, select], Some("complete"));
		let g = compare(&dir, "g", None).unwrap();
		assert_eq!(g["complete"], true);
		assert_eq!(g["vanilla_finished"], false);
		assert!(g["judges"]["agree"].is_null());
		fs::remove_dir_all(&run).unwrap();
	}

	#[test]
	fn a_client_replay_of_a_shorter_history_is_not_judged() {
		let (run, dir) = game_dir("history");
		let select = ("select", "SELECTING_HAND", 1, Some(&["select"][..]));
		let over = ("play 1", "GAME_OVER", 1, Some(&["play 1"][..]));
		write_trail(&dir.join(games::VANILLA), &[START, select, over], None);
		write_trail(&dir.join(games::CLIENT), &[START, select], Some("complete"));
		let g = compare(&dir, "g", None).unwrap();
		assert_eq!(g["vanilla_finished"], true);
		assert!(g["judges"]["agree"].is_null());
		fs::remove_dir_all(&run).unwrap();
	}

	#[test]
	fn an_action_without_its_vanilla_legal_set_is_not_identical() {
		let (run, dir) = game_dir("legal");
		let over = ("play 1", "GAME_OVER", 1, Some(&["play 1"][..]));
		write_trail(
			&dir.join(games::VANILLA),
			&[START, ("play 1", "GAME_OVER", 1, None)],
			None,
		);
		write_trail(&dir.join(games::CLIENT), &[START, over], Some("complete"));
		let g = compare(&dir, "g", None).unwrap();
		assert_eq!(g["differing_steps"], 0);
		assert_eq!(g["legal"]["unrecorded"]["vanilla"], 1);
		assert_eq!(g["identical"], false);
		fs::remove_dir_all(&run).unwrap();
	}

	#[test]
	fn a_fixture_that_plays_on_must_reach_its_game_over() {
		let (run, dir) = game_dir("endless");
		let f = fixtures::FIXTURES.iter().find(|f| f.play_on).unwrap();
		// Cut at the win: the judge sees a win, but the fixture plays on to the game over in Endless Mode.
		let won = ("play 1", "ROUND_EVAL", 9, Some(&["play 1"][..]));
		let boss = ("load x", "SELECTING_HAND", 8, None);
		write_trail(&dir.join(games::VANILLA), &[boss, won], None);
		write_trail(&dir.join(games::CLIENT), &[boss, won], Some("complete"));
		let g = compare(&dir, "g", Some(f)).unwrap();
		assert_eq!(g["vanilla_finished"], false);
		assert_eq!(g["fixture_passed"], false);
		fs::remove_dir_all(&run).unwrap();
	}

	#[test]
	fn a_fixtures_report_with_a_bad_or_repeated_row_fails() {
		let run = temp_run("rows");
		let row = |f: &fixtures::Fixture| json!({"result": {"name": f.name, "expected": f.expected_json()}});
		let four: Vec<Value> = fixtures::FIXTURES.iter().map(row).collect();
		let write = |rows: &[Value]| {
			let report = json!({"version": fixtures::FIXTURES_VERSION, "fixtures": rows, "passed": true});
			fs::write(run.join("fixtures-report.json"), report.to_string()).unwrap();
		};
		write(&four);
		assert_eq!(fixtures::run_passed(&run), Ok(true));
		let mut extra = four.clone();
		extra.push(json!({"result": {}}));
		write(&extra);
		assert!(fixtures::run_passed(&run).is_err(), "a row it cannot read");
		let mut repeated = four.clone();
		repeated.push(row(&fixtures::FIXTURES[0]));
		write(&repeated);
		assert!(fixtures::run_passed(&run).is_err(), "a fixture twice");
		write(&four[1..]);
		assert!(fixtures::run_passed(&run).is_err(), "three of the four");
		fs::remove_dir_all(&run).unwrap();
	}
}
