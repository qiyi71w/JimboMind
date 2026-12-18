//! The endgame fixtures: four saves of a Gold-stake run just before the boss of ante 8, made by editing the data of
//! a save the vanilla game writes itself, and their check on the three layers that judge a game:
//!
//! - the training layer: the wrapper under the AnteZero baseline's training settings (play on in Endless Mode until
//!   ante 16's boss falls), whose episode records the run as won or lost;
//! - the simulator's statistics: the wrapper under the evaluation settings (stop at the win), judged by the
//!   independent judge from its trajectory;
//! - the vanilla game: the same engine actions in the vanilla game run headless, judged by the independent judge
//!   from its states, compared with the engine after every action as in admission parity.
//!
//! A fixture is loaded the way the game continues a saved run, and read back into the simulator from the vanilla
//! game's state dump (`Game::from_dump`, the simulator's `load_state`). The vanilla game plays the actions the
//! training layer took, up to the win (evaluations stop there) or, for the fixture that goes on past the win, until
//! the game is over. The games are written for the real-game replay (`games`).

use std::collections::BTreeSet;
use std::error::Error;
use std::fs;
use std::io::{Read, Write};
use std::path::Path;
use std::sync::Arc;

use flate2::Compression;
use flate2::read::DeflateDecoder;
use flate2::write::DeflateEncoder;
use oracle::command::{Command, Start};
use serde_json::{Value, json};
use sim::Action;
use sim::Stake;
use sim::balatro::{BalConfig, BalEnv, StartPoint};
use sim::data::Back;
use sim::game::{Game, Phase, State};

use crate::duo::{Duo, Stop};
use crate::games::{self, Recording};
use crate::hidden::{Reading, eval_config};
use crate::judge::{Judge, WIN_ANTE};
use crate::plan::training_seed;
use crate::vanilla::Vanilla;
use crate::wrapper::{Choice, Options, options, play_score};
use crate::wrapper_half::script_action;
use crate::{hex_sha256, lua_long_string};

/// Version of the fixtures' definitions below (their seeds, edits and expected results).
pub const FIXTURES_VERSION: &str = "endgame-fixtures-v1";

const LUA: &str = include_str!("fixtures.lua");

/// The deck of every fixture.
const DECK: &str = "b_red";

/// Rounds played before the boss of ante 8: seven antes of three blinds, then its small and big blinds.
const ROUNDS_BEFORE_FINAL_BOSS: i32 = 23;

/// Wrapper steps after which a fixture's episode stops (the evaluation and training limit).
const ACTION_LIMIT: usize = 3000;

/// The AnteZero baseline trains on until the boss of this ante falls (`endless_ante`).
pub const TRAINING_ENDLESS_ANTE: i32 = 16;

/// What a fixture should give.
#[derive(Clone, Copy, Debug)]
pub struct Expected {
	/// The independent judge's result (all layers).
	pub won: bool,
	/// The vanilla game's state, and its ante, when the vanilla game stops.
	pub vanilla_state: &'static str,
	pub vanilla_ante: i32,
	/// The ante of the training layer's last step.
	pub training_ante: i32,
}

#[derive(Clone, Copy, Debug)]
pub struct Fixture {
	pub name: &'static str,
	pub about: &'static str,
	/// The boss blind of ante 8.
	pub boss: &'static str,
	/// The chips and mult of every poker hand.
	pub chips: f64,
	pub mult: f64,
	/// The run holds Mr. Bones.
	pub mr_bones: bool,
	/// The vanilla game plays on past the win (Endless Mode) until the game is over.
	pub play_on: bool,
	pub expected: Expected,
}

/// Every hand scores its chips times its mult: the played cards' own chips (2 to 11 each) add next to nothing, and
/// Verdant Leaf debuffs them all. The boss of ante 8 needs 400,000 chips at Gold stake (Violet Vessel 1,200,000),
/// the small blind of ante 9 460,000, the boss of ante 16 about 2e22 at the most. One hand and no discard a round.
pub const FIXTURES: [Fixture; 4] = [
	Fixture {
		name: "lose",
		about: "loses to the final boss: every hand scores far below its 400,000 chips",
		boss: "bl_final_bell",
		chips: 10.0,
		mult: 1.0,
		mr_bones: false,
		play_on: false,
		expected: Expected {
			won: false,
			vanilla_state: "GAME_OVER",
			vanilla_ante: 8,
			training_ante: 8,
		},
	},
	Fixture {
		name: "win",
		about: "beats the final boss with any hand (1e24 chips), and every boss up to ante 16 in training",
		boss: "bl_final_vessel",
		chips: 1e12,
		mult: 1e12,
		mr_bones: false,
		play_on: false,
		expected: Expected {
			won: true,
			vanilla_state: "ROUND_EVAL",
			vanilla_ante: 9,
			training_ante: TRAINING_ENDLESS_ANTE + 1,
		},
	},
	Fixture {
		name: "mr_bones",
		about: "fails the final boss with half its chips (200,000), and Mr. Bones saves the run",
		boss: "bl_final_leaf",
		chips: 4000.0,
		mult: 50.0,
		mr_bones: true,
		play_on: false,
		expected: Expected {
			won: true,
			vanilla_state: "ROUND_EVAL",
			vanilla_ante: 9,
			training_ante: 9,
		},
	},
	Fixture {
		name: "endless_loss",
		about: "beats the final boss (405,000 chips), then loses the first blind of Endless Mode (460,000 chips)",
		boss: "bl_final_leaf",
		chips: 4050.0,
		mult: 100.0,
		mr_bones: false,
		play_on: true,
		expected: Expected {
			won: true,
			vanilla_state: "GAME_OVER",
			vanilla_ante: 9,
			training_ante: 9,
		},
	},
];

impl Fixture {
	pub fn seed(&self) -> String {
		training_seed(&format!("jimbomind/{FIXTURES_VERSION}/{}", self.name))
	}

	fn deck() -> Back {
		Back::from_key(DECK).expect("a deck of the game")
	}

	/// The edits as `JM_EDIT` takes them (a Lua table); `fixtures.json` keeps it for the real-game replay.
	fn spec_lua(&self) -> String {
		format!(
			"{{ante = {WIN_ANTE}, round = {ROUNDS_BEFORE_FINAL_BOSS}, boss = '{}', hands = 1, discards = 0, \
			 chips = {}, mult = {}}}",
			self.boss, self.chips, self.mult
		)
	}

	pub fn expected_json(&self) -> Value {
		let e = &self.expected;
		json!({"judge_won": e.won, "vanilla_state": e.vanilla_state, "vanilla_ante": e.vanilla_ante,
			"training_won": e.won, "training_ante": e.training_ante, "simulator_judge_won": e.won})
	}
}

fn fixture(name: &str) -> Result<&'static Fixture, String> {
	FIXTURES
		.iter()
		.find(|f| f.name == name)
		.ok_or_else(|| format!("no fixture {name} in {FIXTURES_VERSION}"))
}

/// A save file's text: `save.jkr` is the text compressed with raw DEFLATE (`love.data.compress('string',
/// 'deflate', ...)`); the game also reads a text that is not compressed.
pub fn save_text(bytes: &[u8]) -> Result<String, String> {
	if bytes.starts_with(b"return") {
		return String::from_utf8(bytes.to_vec()).map_err(|e| e.to_string());
	}
	let mut s = String::new();
	DeflateDecoder::new(bytes)
		.read_to_string(&mut s)
		.map_err(|e| format!("not a save file: {e}"))?;
	Ok(s)
}

/// The text compressed as the game compresses its saves (raw DEFLATE, level 1).
pub fn save_bytes(text: &str) -> std::io::Result<Vec<u8>> {
	let mut e = DeflateEncoder::new(Vec::new(), Compression::new(1));
	e.write_all(text.as_bytes())?;
	e.finish()
}

fn vanilla_with_fixtures() -> Result<Vanilla, Box<dyn Error>> {
	let mut v = Vanilla::new().map_err(|e| format!("the vanilla game does not load: {e}"))?;
	v.exec(LUA)?;
	Ok(v)
}

/// Writes the fixtures (`<name>.jkr`), the saves they were edited from (`<name>.base.txt`), and `fixtures.json`:
/// each fixture's file and SHA-256, seed, edits and expected results. Needs the vanilla game.
pub fn build(out: &Path, identity: Value) -> Result<Value, Box<dyn Error>> {
	fs::create_dir_all(out)?;
	let mut v = vanilla_with_fixtures()?;
	let mut list = Vec::new();
	for f in &FIXTURES {
		let seed = f.seed();
		let start = Start {
			seed: &seed,
			back: Fixture::deck(),
			stake: Stake::Gold,
		};
		v.command(&start.to_lua())?;
		if f.mr_bones {
			v.command("H.inject({kind = 'joker', key = 'j_mr_bones'})")?;
		}
		let base = v.eval("return JM_SAVE_TEXT()")?;
		let edited: Value = serde_json::from_str(&v.eval(&format!(
			"return JSON.encode(JM_EDIT({}, {}))",
			lua_long_string(&base),
			f.spec_lua()
		))?)?;
		let text = edited["text"].as_str().ok_or("JM_EDIT gave no text")?;
		let bytes = save_bytes(text)?;
		let file = format!("{}.jkr", f.name);
		fs::write(out.join(&file), &bytes)?;
		fs::write(out.join(format!("{}.base.txt", f.name)), &base)?;
		list.push(json!({
			"name": f.name, "about": f.about, "file": file, "sha256": hex_sha256(&bytes),
			"seed": seed, "deck": DECK, "stake": "gold", "boss": f.boss, "chips": f.chips, "mult": f.mult,
			"mr_bones": f.mr_bones, "play_on": f.play_on, "edit_lua": f.spec_lua(), "edits": edited["edits"],
			"expected": f.expected_json(),
		}));
	}
	let manifest = json!({"version": FIXTURES_VERSION, "built_by": identity, "fixtures": list});
	fs::write(
		out.join("fixtures.json"),
		serde_json::to_string_pretty(&manifest)? + "\n",
	)?;
	Ok(manifest)
}

/// The training settings of the AnteZero baseline (`agent/configs/baseline_1024x64.yaml`) that decide when an
/// episode ends and whether it is won: Gold stake, at most 3,000 steps, the game's softlocks skipped, and after the
/// win play on in Endless Mode until the boss of ante 16 falls. The rewards change neither.
fn training_config(back: Back) -> BalConfig {
	BalConfig {
		back,
		stake: Stake::Gold,
		max_steps: i32::try_from(ACTION_LIMIT).expect("a step limit"),
		endless_ante: TRAINING_ENDLESS_ANTE,
		disable_softlocks: true,
		hide_face_down: true,
		record: true,
		..BalConfig::default()
	}
}

/// The fixtures' driver: in a round the highest-scoring play the wrapper offers (the first of equals); otherwise
/// select the blind, leave the shop, skip a pack, cash out, in that order of preference; otherwise the first option.
fn choice(opts: &Options, env: &BalEnv) -> Option<Choice> {
	let all = || opts.ids.iter().flat_map(|(_, r)| r.iter());
	let g = env.game();
	if g.flow.state == State::SelectingHand {
		let mut best: Option<(f64, &Choice)> = None;
		for (code, c) in all().filter(|(code, _)| code.starts_with("play ")) {
			let s = play_score(g, code).unwrap_or(f64::NEG_INFINITY);
			if best.is_none_or(|(b, _)| s > b) {
				best = Some((s, c));
			}
		}
		if let Some((_, c)) = best {
			return Some(c.clone());
		}
	}
	for want in ["select", "end_shop", "skip_pack", "cash_out"] {
		if let Some((_, c)) = all().find(|(code, _)| code == want) {
			return Some(c.clone());
		}
	}
	all().next().map(|(_, c)| c.clone())
}

/// A fixture's episode in the wrapper.
struct Episode {
	steps: usize,
	/// The wrapper's `won` on the episode's last step, and the ante after it.
	won: bool,
	ante: i32,
	max_ante: i32,
	end: &'static str,
	/// The independent judge on the episode's trajectory (each step's ante and blinds beaten).
	judge: Judge,
	/// The step the judge saw the win at, with the ante before and after it.
	judged_win: Option<(usize, i32, i32)>,
	/// The engine actions the wrapper took (its moves included), from its script.
	actions: Vec<Action>,
}

impl Episode {
	fn to_json(&self) -> Value {
		json!({
			"steps": self.steps, "won": self.won, "last_ante": self.ante, "max_ante": self.max_ante, "end": self.end,
			"judge_won": self.judge.won,
			"judged_win": self.judged_win.map(|(step, before, after)|
				json!({"step": step, "ante_before": before, "ante_after": after})),
		})
	}
}

fn episode(start: &Arc<StartPoint>, cfg: BalConfig, seed: &str) -> Result<Episode, String> {
	let mut env = BalEnv::try_new(cfg).map_err(|e| format!("the wrapper refuses its settings: {e:?}"))?;
	env.set_start(Some(Arc::clone(start)), false);
	env.reset(seed);
	let mut judge = Judge::new(env.game().run.ante);
	let (mut steps, mut won, mut ante, mut max_ante) = (0, false, judge.ante(), judge.ante());
	let mut judged_win = None;
	let end = loop {
		if steps >= ACTION_LIMIT {
			break "step_limit";
		}
		let reading = Reading::of(&mut env);
		let opts = options(&env, &reading.mask, &reading.specs);
		let Some(c) = choice(&opts, &env) else {
			break "no_option";
		};
		let before = judge.ante();
		let info = env.step_select(c.action, &c.picks);
		steps += 1;
		if info.illegal {
			return Err(format!("the wrapper refused its own option {c:?}"));
		}
		ante = info.ante;
		max_ante = max_ante.max(ante);
		if judge.observe(info.ante, info.blinds > 0) && judged_win.is_none() {
			judged_win = Some((steps, before, info.ante));
		}
		if info.terminated || info.truncated {
			won = info.won;
			break if info.truncated {
				"truncated"
			} else if info.dead_end {
				"dead_end"
			} else if env.game().flow.phase == Phase::GameOver {
				"game_over"
			} else {
				"ended"
			};
		}
	};
	let actions = env
		.script()
		.lines()
		.filter(|l| l.trim() != "endless")
		.map(|l| script_action(l).ok_or_else(|| format!("the wrapper took {l:?}, which is no engine action")))
		.collect::<Result<_, _>>()?;
	Ok(Episode {
		steps,
		won,
		ante,
		max_ante,
		end,
		judge,
		judged_win,
		actions,
	})
}

/// The vanilla game's `won` flag (the game's own, read only to record it) and `win_notified` in a state dump.
fn flags(dump: &Value) -> Value {
	json!({"won": dump["won"], "win_notified": dump["win_notified"]})
}

/// Runs one fixture (its save's text `text`, file `file`) on the three layers and writes its game for the replay.
fn run_one(f: &Fixture, text: &str, file: &str, out: &Path) -> Result<Value, Box<dyn Error>> {
	let mut v = vanilla_with_fixtures()?;
	let dump = v.command(&format!("JM_LOAD({})", lua_long_string(text)))?;
	let loaded = Game::from_dump(&dump).map_err(|e| format!("the simulator cannot read the loaded save: {e}"))?;
	let start = Arc::new(StartPoint {
		game: loaded.clone(),
		script: String::new(),
		id: None,
	});
	let seed = f.seed();
	let training = episode(&start, training_config(Fixture::deck()), &seed)?;
	let simulator = episode(
		&start,
		eval_config(
			Fixture::deck(),
			false,
			i32::try_from(ACTION_LIMIT).expect("a step limit"),
			false,
		),
		&seed,
	)?;

	let dir = games::game_dir(out, f.name);
	fs::create_dir_all(&dir)?;
	let mut shadow = loaded;
	shadow.setup.endless = true;
	let first = format!("load {file}");
	let mut rec = Recording::create(&dir, &first, &dump)?;
	let loaded_flags = flags(&dump);
	let mut stop = None;
	let mut won_flag_step = None;
	let duo = match Duo::loaded(&mut v, shadow, dump, first) {
		Ok(mut duo) => {
			for &a in &training.actions {
				if duo.over() || (duo.vanilla_judge.won && !f.play_on) {
					break;
				}
				if let Err(s) = rec.step(&mut duo, Command::Act(a))? {
					stop = Some(s);
					break;
				}
				if won_flag_step.is_none() && duo.dump["won"] == true {
					won_flag_step = Some(json!({"command": duo.commands, "state": duo.dump["state"]}));
				}
			}
			Some(duo)
		}
		Err(s) => {
			stop = Some(s);
			None
		}
	};
	rec.finish()?;

	let stop_json = stop.as_ref().map(Stop::to_json);
	let e = &f.expected;
	let (vanilla, vanilla_ok) = match &duo {
		Some(d) => {
			let state = d.dump["state"].as_str().unwrap_or("?").to_string();
			let ante = d.dump["ante"].as_f64().map_or(i32::MIN, |a| a as i32);
			let ok = stop.is_none()
				&& d.vanilla_judge.won == e.won
				&& d.sim_judge.won == e.won
				&& d.legal.mismatches == 0
				&& state == e.vanilla_state
				&& ante == e.vanilla_ante;
			(
				json!({
					"judge_won": d.vanilla_judge.won, "engine_judge_won": d.sim_judge.won,
					"state": state, "ante": ante, "commands": d.commands, "timeline": d.timeline_json(),
					"legal": d.legal.to_json(),
					"flags_loaded": loaded_flags, "flags_end": flags(&d.dump), "won_flag_first_true": won_flag_step,
				}),
				ok,
			)
		}
		None => (json!({"flags_loaded": loaded_flags}), false),
	};
	let training_ok = training.won == e.won
		&& training.judge.won == e.won
		&& training.ante == e.training_ante
		&& (!e.won
			|| training
				.judged_win
				.is_some_and(|(_, b, a)| b == WIN_ANTE && a == WIN_ANTE + 1));
	let simulator_ok = simulator.judge.won == e.won && simulator.won == e.won;
	Ok(json!({
		"name": f.name, "about": f.about, "seed": seed, "boss": f.boss,
		"expected": f.expected_json(),
		"training": training.to_json(),
		"simulator": simulator.to_json(),
		"vanilla": vanilla,
		"stop": stop_json,
		"checks": {"training": training_ok, "simulator": simulator_ok, "vanilla": vanilla_ok},
		"passed": training_ok && simulator_ok && vanilla_ok,
	}))
}

/// A path as the game's file functions take it: absolute, without the `\\?\` prefix Windows' `canonicalize` adds.
fn plain_path(p: &Path) -> String {
	let s = p.display().to_string();
	s.strip_prefix(r"\\?\").map_or_else(|| s.clone(), str::to_string)
}

/// Runs every fixture in `fixtures` (as `build` wrote them; each file's SHA-256 must be the one recorded) and writes
/// `fixtures-report.json` and `fixtures-report.txt` in `out`, with the games for the replay. Returns whether every
/// fixture passed. Needs the vanilla game.
pub fn run(fixtures: &Path, out: &Path, identity: Value) -> Result<bool, Box<dyn Error>> {
	let manifest: Value = serde_json::from_str(&fs::read_to_string(fixtures.join("fixtures.json"))?)?;
	if manifest["version"] != FIXTURES_VERSION {
		return Err(format!(
			"the fixtures are {}, this build's are {FIXTURES_VERSION}",
			manifest["version"]
		)
		.into());
	}
	fs::create_dir_all(out)?;
	let mut results = Vec::new();
	let entries = manifest["fixtures"]
		.as_array()
		.ok_or("fixtures.json lists no fixtures")?;
	let names: Vec<&str> = entries.iter().map(|e| e["name"].as_str().unwrap_or_default()).collect();
	let want: Vec<&str> = FIXTURES.iter().map(|f| f.name).collect();
	if names != want {
		return Err(format!("fixtures.json lists {names:?}; {FIXTURES_VERSION} is {want:?}").into());
	}
	for entry in entries {
		let f = fixture(entry["name"].as_str().unwrap_or_default())?;
		let path = fs::canonicalize(fixtures.join(entry["file"].as_str().ok_or("a fixture without a file")?))?;
		let bytes = fs::read(&path)?;
		if entry["sha256"] != hex_sha256(&bytes) {
			return Err(format!("{} is not the file the fixtures were built with", path.display()).into());
		}
		let file = plain_path(&path);
		let r = run_one(f, &save_text(&bytes)?, &file, out)?;
		println!(
			"{} {} (training won={} last ante {}, simulator judge won={}, vanilla judge won={})",
			f.name,
			if r["passed"] == true { "passed" } else { "FAILED" },
			r["training"]["won"],
			r["training"]["last_ante"],
			r["simulator"]["judge_won"],
			r["vanilla"]["judge_won"]
		);
		results.push(json!({"file": file, "sha256": entry["sha256"], "result": r}));
	}
	let passed = results.iter().all(|r| r["result"]["passed"] == true);
	let report = json!({
		"version": FIXTURES_VERSION, "fixtures_dir": fixtures.display().to_string(), "tool": identity,
		"fixtures": results, "passed": passed,
	});
	fs::write(
		out.join("fixtures-report.json"),
		serde_json::to_string_pretty(&report)? + "\n",
	)?;
	fs::write(out.join("fixtures-report.txt"), render(&report))?;
	Ok(passed)
}

/// Whether the fixtures run in `run` passed, from its `fixtures-report.json`. The report must be this build's
/// version and hold each of the four fixtures once, with the expected results this build gives it; a report missing
/// or unreadable, with a row it cannot read, or otherwise fails.
pub fn run_passed(run: &Path) -> Result<bool, String> {
	let path = run.join("fixtures-report.json");
	let bad = |why: &str| format!("{}: {why}", path.display());
	let text = fs::read_to_string(&path).map_err(|e| bad(&e.to_string()))?;
	let report: Value = serde_json::from_str(&text).map_err(|e| bad(&e.to_string()))?;
	if report["version"] != FIXTURES_VERSION {
		return Err(bad(&format!(
			"version {}, this build's is {FIXTURES_VERSION}",
			report["version"]
		)));
	}
	let rows = report["fixtures"].as_array().ok_or_else(|| bad("no fixtures"))?;
	let mut seen = BTreeSet::new();
	for row in rows {
		let r = &row["result"];
		let f = r["name"]
			.as_str()
			.and_then(|name| fixture(name).ok())
			.ok_or_else(|| bad(&format!("a fixture row it cannot read: {row}")))?;
		if r["expected"] != f.expected_json() {
			return Err(bad(&format!(
				"{} expects {}, this build {}",
				f.name,
				r["expected"],
				f.expected_json()
			)));
		}
		if !seen.insert(f.name) {
			return Err(bad(&format!("fixture {} twice", f.name)));
		}
	}
	if seen.len() != FIXTURES.len() {
		return Err(bad(&format!("{} of the {} fixtures", seen.len(), FIXTURES.len())));
	}
	Ok(report["passed"] == true)
}

fn render(report: &Value) -> String {
	let mut s = format!(
		"{} ({})\n",
		report["version"].as_str().unwrap_or("?"),
		if report["passed"] == true { "passed" } else { "FAILED" }
	);
	for r in report["fixtures"].as_array().into_iter().flatten() {
		let r = &r["result"];
		let t = &r["training"];
		let v = &r["vanilla"];
		s.push_str(&format!(
			"{}: {}\n  training: won={} last ante {} ({} steps, {}); judge won={}, win at {}\n  simulator: judge \
			 won={} (wrapper won={}, {} steps)\n  vanilla: judge won={} (engine {}), stops in {} at ante {}; won flag \
			 {} at the end, first true at {}\n",
			r["name"].as_str().unwrap_or("?"),
			if r["passed"] == true { "passed" } else { "FAILED" },
			t["won"],
			t["last_ante"],
			t["steps"],
			t["end"],
			t["judge_won"],
			t["judged_win"],
			r["simulator"]["judge_won"],
			r["simulator"]["won"],
			r["simulator"]["steps"],
			v["judge_won"],
			v["engine_judge_won"],
			v["state"],
			v["ante"],
			v["flags_end"]["won"],
			v["won_flag_first_true"],
		));
		if !r["stop"].is_null() {
			s.push_str(&format!("  stopped: {}\n", r["stop"]));
		}
	}
	s
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn a_save_survives_the_game_compression() {
		let text = "return {[\"GAME\"]={[\"round\"]=23,},}";
		let bytes = save_bytes(text).unwrap();
		assert!(!bytes.starts_with(b"return"));
		assert_eq!(save_text(&bytes).unwrap(), text);
		assert_eq!(
			save_text(text.as_bytes()).unwrap(),
			text,
			"the game also reads a save left uncompressed"
		);
	}
}
