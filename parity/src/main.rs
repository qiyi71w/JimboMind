//! `jimbomind-parity`: admission parity of the AnteZero simulator (the project fork's engine and its training
//! wrapper) against the vanilla game run headless, the wrapper's hidden-information check on the parity positions,
//! and the wrapper diagnostics, on admission parity (vanilla reference) or on an evaluation run (engine proxy); the
//! endgame fixtures on the training layer, the simulator's statistics and the vanilla game; and the real-client smoke,
//! which plays the vanilla game's games again in the real game (`parity/client/replay.py`) and compares them; and the
//! vanilla bridge, which plays a frozen agent's games on the vanilla game for the evaluation harness.
//!
//! ```text
//! jimbomind-parity admission --out DIR --wheel PATH [--per-deck 100] [--workers 8] [--max-steps 3000]
//!                            [--inject-rate 0.15] [--resamples 2] [--only ID ...]
//! jimbomind-parity report --out DIR
//! jimbomind-parity diagnose --run RUN_DIR [--json]
//! jimbomind-parity fixtures-build --out DIR
//! jimbomind-parity fixtures-run --fixtures DIR --out DIR --wheel PATH
//! jimbomind-parity smoke --out DIR [--per-deck 2] [--max-steps 3000]
//! jimbomind-parity client-report --run DIR
//! jimbomind-parity bridge
//! jimbomind-parity version
//! ```
//!
//! `bridge` serves the vanilla games of `jimbomind vanilla` (see `bridge`). `admission`, `bridge`, `fixtures-build`,
//! `fixtures-run`, `smoke` and `version` need Windows with the game's `lua51.dll`
//! (`BALATRO_LUA51`) and its extracted scripts (`BALATRO_SRC`); `diagnose`, `report` and `client-report` run anywhere.

mod bridge;
mod client;
mod diag;
mod duo;
mod engine_half;
mod fixtures;
mod games;
mod hidden;
mod judge;
mod plan;
mod proxy;
mod report;
mod smoke;
mod vanilla;
mod wrapper;
mod wrapper_half;

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::panic::{self, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::time::Instant;

use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use crate::duo::Stop;
use crate::plan::{Half, PLAN_VERSION, PlannedGame};
use crate::vanilla::Vanilla;

/// The simulator under test: the fork commit this tool is built against (see Cargo.toml).
pub const FORK_REPO: &str = "https://github.com/qiyi71w/antezero";
pub const FORK_COMMIT: &str = "424b8210e83dfd533b8e994e6530019596acc850";

/// A game that ends in an environment fault, or crashes its worker process, is replayed from the start at most
/// twice.
const MAX_ATTEMPTS: usize = 3;

/// The settings of an admission run.
#[derive(Clone, Debug)]
pub struct Opts {
	/// Commands (engine half) or wrapper steps (wrapper half) per game.
	pub max_steps: usize,
	/// The engine half's probability of a scenario injection before an action.
	pub inject_rate: f64,
	/// Hidden-information resamples per decision point and `reorder_mask` setting.
	pub resamples: usize,
}

impl Opts {
	fn to_json(&self) -> Value {
		json!({"max_steps": self.max_steps, "inject_rate": self.inject_rate, "resamples": self.resamples})
	}

	fn from_json(v: &Value) -> Result<Opts, String> {
		let us = |k: &str| {
			v[k].as_u64()
				.and_then(|x| usize::try_from(x).ok())
				.ok_or_else(|| format!("bad {k}"))
		};
		Ok(Opts {
			max_steps: us("max_steps")?,
			inject_rate: v["inject_rate"].as_f64().ok_or("bad inject_rate")?,
			resamples: us("resamples")?,
		})
	}
}

/// What a half's game left: its record fields, why it stopped early (if it did), and its history.
pub struct Played {
	pub record: Map<String, Value>,
	pub stop: Option<Stop>,
	pub history: Vec<String>,
}

impl Played {
	pub fn stopped_at_start(stop: Stop) -> Played {
		let mut record = Map::new();
		record.insert("end".into(), Value::from("stopped"));
		Played {
			record,
			stop: Some(stop),
			history: Vec::new(),
		}
	}
}

fn hex(bytes: &[u8]) -> String {
	bytes.iter().map(|b| format!("{b:02x}")).collect()
}

pub fn hex_sha256(bytes: &[u8]) -> String {
	hex(&Sha256::digest(bytes))
}

/// A Lua long string literal holding `s` exactly: its level is the first whose closing bracket `s` does not hold, and
/// a newline follows the opening bracket, which Lua drops, so that a newline starting `s` is kept.
pub fn lua_long_string(s: &str) -> String {
	let mut eq = String::new();
	loop {
		let close = format!("]{eq}]");
		if format!("{s}{close}").find(&close) == Some(s.len()) {
			return format!("[{eq}[\n{s}{close}");
		}
		eq.push('=');
	}
}

fn sha256_file(path: &Path) -> Result<String, String> {
	let mut f = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
	let mut h = Sha256::new();
	let mut buf = vec![0u8; 1 << 20];
	loop {
		let k = f.read(&mut buf).map_err(|e| format!("{}: {e}", path.display()))?;
		if k == 0 {
			break;
		}
		h.update(&buf[..k]);
	}
	Ok(hex(&h.finalize()))
}

/// SHA-256 over a directory tree: each file's relative path (with `/`) and bytes, in path order.
fn sha256_tree(root: &Path) -> Result<String, String> {
	fn walk(dir: &Path, root: &Path, out: &mut Vec<(String, PathBuf)>) -> Result<(), String> {
		for e in fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))? {
			let p = e.map_err(|e| e.to_string())?.path();
			if p.is_dir() {
				walk(&p, root, out)?;
			} else {
				let rel = p.strip_prefix(root).map_err(|e| e.to_string())?;
				out.push((rel.to_string_lossy().replace('\\', "/"), p));
			}
		}
		Ok(())
	}
	let mut files = Vec::new();
	walk(root, root, &mut files)?;
	files.sort();
	let mut h = Sha256::new();
	for (rel, p) in &files {
		h.update(rel.as_bytes());
		h.update([0]);
		h.update(fs::read(p).map_err(|e| format!("{}: {e}", p.display()))?);
	}
	Ok(format!("{} ({} files)", hex(&h.finalize()), files.len()))
}

/// The identity of this build and of the vanilla game it runs.
fn identity(wheel: Option<&Path>) -> Result<Value, String> {
	let exe = std::env::current_exe().map_err(|e| e.to_string())?;
	let mut v = json!({
		"tool": {
			"exe_sha256": sha256_file(&exe)?,
			"jimbomind_commit": env!("JM_BUILD_COMMIT"),
			"rustc": env!("JM_BUILD_RUSTC"),
			"target": std::env::consts::OS,
		},
		"simulator": {"source": FORK_REPO, "commit": FORK_COMMIT,
			"wheel_sha256": wheel.map(sha256_file).transpose()?},
	});
	if cfg!(windows) {
		v["vanilla"] = json!({
			"lua51_sha256": sha256_file(&oracle::default_dll())?,
			"scripts_sha256": sha256_tree(&oracle::default_src())?,
		});
	}
	Ok(v)
}

fn history_path(out: &Path, id: &str) -> PathBuf {
	out.join("histories").join(format!("{}.txt", id.replace('/', "_")))
}

/// Plays one planned game (replaying it from the start after an environment fault, at most twice) and returns
/// its record.
fn run_game(vanilla: &mut Option<Vanilla>, pg: &PlannedGame, opts: &Opts, out: &Path) -> Value {
	let mut faults = Vec::new();
	for attempt in 1..=MAX_ATTEMPTS {
		let t0 = Instant::now();
		if vanilla.is_none() {
			match Vanilla::new() {
				Ok(v) => *vanilla = Some(v),
				Err(f) => {
					faults.push(json!({"attempt": attempt, "kind": f.kind(), "detail": f.to_string()}));
					continue;
				}
			}
		}
		let v = vanilla.as_mut().expect("loaded above");
		let before = v.time;
		let played = panic::catch_unwind(AssertUnwindSafe(|| match pg.half {
			Half::Engine => engine_half::play(v, pg, opts),
			Half::Wrapper => wrapper_half::play(v, pg, opts),
		}));
		let played = match played {
			Ok(p) => p,
			Err(e) => {
				let detail = e
					.downcast_ref::<String>()
					.cloned()
					.or_else(|| e.downcast_ref::<&str>().map(|s| (*s).to_string()))
					.unwrap_or_else(|| "a panic".into());
				faults.push(json!({"attempt": attempt, "kind": "sim_panic", "detail": detail}));
				*vanilla = None;
				continue;
			}
		};
		let after = vanilla.as_ref().map_or(before, |v| v.time);
		let mut rec = played.record;
		rec.insert(
			"time".into(),
			json!({
				"wall_s": t0.elapsed().as_secs_f64(),
				"vanilla_game_s": (after.game - before.game).as_secs_f64(),
				"vanilla_legal_s": (after.legal - before.legal).as_secs_f64(),
			}),
		);
		let (outcome, divergence) = match &played.stop {
			None if rec.get("end").and_then(Value::as_str) == Some("step_limit") => ("truncated", Value::Null),
			None => ("completed", Value::Null),
			Some(Stop::Diverged { kind, detail }) => {
				let path = history_path(out, &pg.id);
				let written = fs::create_dir_all(path.parent().expect("a file in a directory"))
					.and_then(|()| fs::write(&path, played.history.join("\n") + "\n"));
				let history = written.map_or_else(|e| format!("not written: {e}"), |()| path.display().to_string());
				("diverged", json!({"kind": kind, "detail": detail, "history": history}))
			}
			Some(Stop::Fault { kind, detail }) => {
				faults.push(json!({"attempt": attempt, "kind": kind, "detail": detail}));
				*vanilla = None;
				if attempt < MAX_ATTEMPTS {
					continue;
				}
				("env_fault", Value::Null)
			}
		};
		rec.insert("outcome".into(), Value::from(outcome));
		rec.insert("divergence".into(), divergence);
		rec.insert("attempts".into(), json!(attempt));
		rec.insert("faults".into(), Value::Array(faults));
		return base_record(pg, rec);
	}
	let mut rec = Map::new();
	rec.insert("outcome".into(), Value::from("env_fault"));
	rec.insert("end".into(), Value::from("fault"));
	rec.insert("attempts".into(), json!(MAX_ATTEMPTS));
	rec.insert("faults".into(), Value::Array(faults));
	base_record(pg, rec)
}

fn base_record(pg: &PlannedGame, mut rec: Map<String, Value>) -> Value {
	rec.insert("id".into(), Value::from(pg.id.as_str()));
	rec.insert("deck".into(), Value::from(pg.deck.key()));
	rec.insert("half".into(), Value::from(pg.half.key()));
	rec.insert("seed".into(), Value::from(pg.seed.as_str()));
	rec.insert("policy_seed".into(), json!(pg.policy_seed));
	if pg.half == Half::Wrapper {
		rec.insert("reorder_mask".into(), json!(pg.reorder_mask));
	}
	Value::Object(rec)
}

/// Every game record in `out` (`games-*.jsonl`), the first of each id.
fn read_records(out: &Path) -> Result<Vec<Value>, String> {
	let mut seen = BTreeSet::new();
	let mut recs = Vec::new();
	let mut files: Vec<PathBuf> = fs::read_dir(out)
		.map_err(|e| format!("{}: {e}", out.display()))?
		.filter_map(Result::ok)
		.map(|e| e.path())
		.filter(|p| {
			p.file_name()
				.and_then(|n| n.to_str())
				.is_some_and(|n| n.starts_with("games-") && n.ends_with(".jsonl"))
		})
		.collect();
	files.sort();
	for p in files {
		let f = File::open(&p).map_err(|e| format!("{}: {e}", p.display()))?;
		for line in BufReader::new(f).lines() {
			let line = line.map_err(|e| e.to_string())?;
			let Ok(r) = serde_json::from_str::<Value>(&line) else {
				continue;
			};
			if let Some(id) = r["id"].as_str()
				&& seen.insert(id.to_string())
			{
				recs.push(r);
			}
		}
	}
	Ok(recs)
}

fn read_meta(out: &Path) -> Result<Value, String> {
	let text = fs::read_to_string(out.join("meta.json")).map_err(|e| format!("meta.json: {e}"))?;
	serde_json::from_str(&text).map_err(|e| format!("meta.json: {e}"))
}

fn planned(meta: &Value) -> Result<Vec<PlannedGame>, String> {
	if meta["plan"] != PLAN_VERSION {
		return Err(format!(
			"the run's plan is {}, this build's is {PLAN_VERSION}",
			meta["plan"]
		));
	}
	let per_deck = meta["per_deck"]
		.as_u64()
		.and_then(|x| usize::try_from(x).ok())
		.ok_or("bad per_deck")?;
	Ok(plan::plan(per_deck))
}

struct Args(Vec<String>);

impl Args {
	fn value(&self, name: &str) -> Option<&str> {
		self.0
			.iter()
			.position(|a| a == name)
			.and_then(|i| self.0.get(i + 1))
			.map(String::as_str)
	}

	fn values(&self, name: &str) -> Vec<&str> {
		self.0
			.windows(2)
			.filter(|w| w[0] == name)
			.map(|w| w[1].as_str())
			.collect()
	}

	fn flag(&self, name: &str) -> bool {
		self.0.iter().any(|a| a == name)
	}

	fn parsed<T: std::str::FromStr>(&self, name: &str, default: T) -> Result<T, String> {
		self.value(name)
			.map_or(Ok(default), |s| s.parse().map_err(|_| format!("bad {name} {s:?}")))
	}

	fn out(&self) -> Result<PathBuf, String> {
		self.value("--out")
			.map(PathBuf::from)
			.ok_or_else(|| "--out DIR is required".into())
	}
}

fn cmd_admission(a: &Args) -> Result<ExitCode, Box<dyn Error>> {
	let out = a.out()?;
	fs::create_dir_all(&out)?;
	let opts = Opts {
		max_steps: a.parsed("--max-steps", 3000)?,
		inject_rate: a.parsed("--inject-rate", 0.15)?,
		resamples: a.parsed("--resamples", 2)?,
	};
	let per_deck: usize = a.parsed("--per-deck", plan::ADMISSION_PER_DECK)?;
	if per_deck == 0 || !per_deck.is_multiple_of(2) {
		return Err(format!("--per-deck must be a positive even number, got {per_deck}").into());
	}
	let workers: usize = a.parsed("--workers", 8)?;
	if workers == 0 {
		return Err("--workers must be at least 1".into());
	}
	let wheel = a
		.value("--wheel")
		.map(PathBuf::from)
		.ok_or("--wheel PATH (the simulator wheel under test) is required")?;
	let current = identity(Some(&wheel))?;
	let meta_path = out.join("meta.json");
	let meta = if meta_path.exists() {
		let meta = read_meta(&out)?;
		if meta["per_deck"] != json!(per_deck) || meta["settings"] != opts.to_json() {
			return Err(format!("{} was started with other settings: {meta}", out.display()).into());
		}
		for (part, then, now) in [
			("simulator", &meta["simulator"], &current["simulator"]),
			("vanilla game", &meta["vanilla"], &current["vanilla"]),
			(
				"tool commit",
				&meta["tool"]["jimbomind_commit"],
				&current["tool"]["jimbomind_commit"],
			),
		] {
			if then != now {
				return Err(format!("{} was started on another {part}: {then} (now {now})", out.display()).into());
			}
		}
		meta
	} else {
		let mut meta = current;
		meta["plan"] = Value::from(PLAN_VERSION);
		meta["per_deck"] = json!(per_deck);
		meta["settings"] = opts.to_json();
		fs::write(&meta_path, serde_json::to_string_pretty(&meta)? + "\n")?;
		meta
	};
	let games = planned(&meta)?;
	let only = a.values("--only");
	let exe = std::env::current_exe()?;
	loop {
		give_up_crashed(&out, &games)?;
		let done: BTreeSet<String> = read_records(&out)?
			.iter()
			.filter_map(|r| r["id"].as_str().map(String::from))
			.collect();
		let pending: Vec<&PlannedGame> = games
			.iter()
			.filter(|g| !done.contains(&g.id) && (only.is_empty() || only.contains(&g.id.as_str())))
			.collect();
		println!(
			"{} planned, {} recorded, {} to play with {workers} workers",
			games.len(),
			done.len(),
			pending.len()
		);
		if pending.is_empty() {
			break;
		}
		let mut children = Vec::new();
		for k in 0..workers.min(pending.len()) {
			let ids: Vec<&str> = pending.iter().skip(k).step_by(workers).map(|g| g.id.as_str()).collect();
			fs::write(out.join(format!("assign-{k}.txt")), ids.join("\n") + "\n")?;
			fs::write(out.join(format!("started-{k}.txt")), "")?;
			let child = Command::new(&exe)
				.args(["worker", "--out"])
				.arg(&out)
				.args(["--shard", &k.to_string()])
				.spawn()?;
			children.push((k, child));
		}
		let mut crashed = false;
		for (k, mut c) in children {
			let status = c.wait()?;
			if !status.success() {
				eprintln!("worker {k} exited with {status}");
				record_crash(&out, k, &status.to_string())?;
				crashed = true;
			}
		}
		if !crashed {
			break;
		}
	}
	let ok = write_report(&out, &games)?;
	Ok(if ok { ExitCode::SUCCESS } else { ExitCode::FAILURE })
}

/// The worker crashes so far: each crashed game's id with the exit statuses (`crashes.jsonl`).
fn read_crashes(out: &Path) -> Result<BTreeMap<String, Vec<String>>, String> {
	let mut crashes: BTreeMap<String, Vec<String>> = BTreeMap::new();
	let Ok(text) = fs::read_to_string(out.join("crashes.jsonl")) else {
		return Ok(crashes);
	};
	for line in text.lines().filter(|l| !l.is_empty()) {
		let c: Value = serde_json::from_str(line).map_err(|e| format!("crashes.jsonl: {e}"))?;
		let id = c["id"].as_str().ok_or("crashes.jsonl: a crash without an id")?;
		crashes
			.entry(id.to_string())
			.or_default()
			.push(c["status"].as_str().unwrap_or("?").to_string());
	}
	Ok(crashes)
}

/// Records that worker `shard` crashed (exit `status`) in the game it started last without recording it.
fn record_crash(out: &Path, shard: usize, status: &str) -> Result<(), Box<dyn Error>> {
	let done: BTreeSet<String> = read_records(out)?
		.iter()
		.filter_map(|r| r["id"].as_str().map(String::from))
		.collect();
	let started = fs::read_to_string(out.join(format!("started-{shard}.txt")))?;
	let id = started
		.lines()
		.rfind(|id| !id.is_empty() && !done.contains(*id))
		.ok_or_else(|| format!("worker {shard} exited with {status} outside a game"))?;
	let mut f = OpenOptions::new()
		.create(true)
		.append(true)
		.open(out.join("crashes.jsonl"))?;
	writeln!(f, "{}", json!({"id": id, "status": status}))?;
	f.sync_data()?;
	Ok(())
}

/// Records each game that crashed its worker [`MAX_ATTEMPTS`] times as an environment fault.
fn give_up_crashed(out: &Path, games: &[PlannedGame]) -> Result<(), Box<dyn Error>> {
	let done: BTreeSet<String> = read_records(out)?
		.iter()
		.filter_map(|r| r["id"].as_str().map(String::from))
		.collect();
	for (id, statuses) in read_crashes(out)? {
		if statuses.len() < MAX_ATTEMPTS || done.contains(&id) {
			continue;
		}
		let pg = games
			.iter()
			.find(|g| g.id == id)
			.ok_or_else(|| format!("{id} is not planned"))?;
		let faults: Vec<Value> = statuses
			.iter()
			.enumerate()
			.map(|(i, s)| json!({"attempt": i + 1, "kind": "worker_crash", "detail": s}))
			.collect();
		let mut rec = Map::new();
		rec.insert("outcome".into(), Value::from("env_fault"));
		rec.insert("end".into(), Value::from("fault"));
		rec.insert("attempts".into(), json!(statuses.len()));
		rec.insert("faults".into(), Value::Array(faults));
		let mut f = open_records(&out.join("games-crashed.jsonl"))?;
		writeln!(f, "{}", serde_json::to_string(&base_record(pg, rec))?)?;
		f.sync_data()?;
	}
	Ok(())
}

/// Opens a records file for appending, first ending a line an interrupted append left unfinished.
fn open_records(path: &Path) -> io::Result<File> {
	let mut f = OpenOptions::new().create(true).read(true).append(true).open(path)?;
	if f.metadata()?.len() > 0 {
		f.seek(SeekFrom::End(-1))?;
		let mut last = [0u8];
		f.read_exact(&mut last)?;
		if last[0] != b'\n' {
			f.write_all(b"\n")?;
		}
	}
	Ok(f)
}

fn cmd_worker(a: &Args) -> Result<ExitCode, Box<dyn Error>> {
	let out = a.out()?;
	let shard: usize = a.parsed("--shard", 0)?;
	let meta = read_meta(&out)?;
	let commit = &meta["simulator"]["commit"];
	if *commit != FORK_COMMIT {
		return Err(format!("the run is of simulator {commit}, this build of {FORK_COMMIT}").into());
	}
	let opts = Opts::from_json(&meta["settings"])?;
	let games = planned(&meta)?;
	let ids = fs::read_to_string(out.join(format!("assign-{shard}.txt")))?;
	let mut file = open_records(&out.join(format!("games-{shard}.jsonl")))?;
	let mut started = OpenOptions::new()
		.append(true)
		.open(out.join(format!("started-{shard}.txt")))?;
	let mut vanilla = None;
	for id in ids.lines().filter(|l| !l.is_empty()) {
		let pg = games
			.iter()
			.find(|g| g.id == id)
			.ok_or_else(|| format!("{id} is not planned"))?;
		writeln!(started, "{id}")?;
		started.sync_data()?;
		let rec = run_game(&mut vanilla, pg, &opts, &out);
		writeln!(file, "{}", serde_json::to_string(&rec)?)?;
		file.sync_data()?;
		println!(
			"[{shard}] {id} {} {} commands={} ante={} {:.1}s",
			rec["outcome"].as_str().unwrap_or("?"),
			rec["end"].as_str().unwrap_or("?"),
			rec["commands"],
			rec["max_ante"],
			rec["time"]["wall_s"].as_f64().unwrap_or(0.0)
		);
	}
	Ok(ExitCode::SUCCESS)
}

/// Writes report.json and report.txt; returns whether every check passed.
fn write_report(out: &Path, games: &[PlannedGame]) -> Result<bool, Box<dyn Error>> {
	let meta = read_meta(out)?;
	let records = read_records(out)?;
	let mut faults: Vec<Value> = records
		.iter()
		.flat_map(|r| r["faults"].as_array().cloned().unwrap_or_default())
		.collect();
	// A game given up after crashing its worker carries its crashes as faults; the others were replayed.
	let given_up: BTreeSet<&str> = records
		.iter()
		.filter(|r| {
			r["faults"]
				.as_array()
				.into_iter()
				.flatten()
				.any(|f| f["kind"] == "worker_crash")
		})
		.filter_map(|r| r["id"].as_str())
		.collect();
	for (id, statuses) in read_crashes(out)? {
		if !given_up.contains(id.as_str()) {
			faults.extend(
				statuses
					.into_iter()
					.map(|s| json!({"kind": "worker_crash", "detail": s, "game": id})),
			);
		}
	}
	let rep = report::admission(&records, games, &meta, &faults);
	fs::write(out.join("report.json"), serde_json::to_string_pretty(&rep)? + "\n")?;
	let text = report::render_admission(&rep);
	fs::write(out.join("report.txt"), &text)?;
	print!("{text}");
	Ok(rep["passed"] == true)
}

fn cmd_report(a: &Args) -> Result<ExitCode, Box<dyn Error>> {
	let out = a.out()?;
	let games = planned(&read_meta(&out)?)?;
	Ok(if write_report(&out, &games)? {
		ExitCode::SUCCESS
	} else {
		ExitCode::FAILURE
	})
}

fn cmd_diagnose(a: &Args) -> Result<ExitCode, Box<dyn Error>> {
	let run = a.value("--run").ok_or("--run RUN_DIR is required")?;
	let rep = proxy::diagnose(Path::new(run))?;
	if a.flag("--json") {
		println!("{}", serde_json::to_string_pretty(&rep)?);
	} else {
		let mut text = String::new();
		text.push_str(&format!(
			"{}\n{} games replayed (records by ending {}), {} replay failures\n",
			proxy::PROXY_NOTE,
			rep["games"],
			rep["records_by_ending"],
			rep["replay_failures"].as_array().map_or(0, Vec::len)
		));
		report::render_diag(&rep["diagnostics"], &mut text);
		print!("{text}");
	}
	Ok(ExitCode::SUCCESS)
}

fn cmd_version(a: &Args) -> Result<ExitCode, Box<dyn Error>> {
	let wheel = a.value("--wheel").map(PathBuf::from);
	let id = identity(wheel.as_deref())?;
	println!("{}", serde_json::to_string_pretty(&id)?);
	if cfg!(windows) {
		Vanilla::new().map_err(|e| format!("the vanilla game does not load: {e}"))?;
		println!("the vanilla game loads");
	}
	Ok(ExitCode::SUCCESS)
}

fn cmd_fixtures_build(a: &Args) -> Result<ExitCode, Box<dyn Error>> {
	let out = a.out()?;
	let manifest = fixtures::build(&out, identity(None)?)?;
	for f in manifest["fixtures"].as_array().into_iter().flatten() {
		println!(
			"{} {} {}",
			f["file"].as_str().unwrap_or("?"),
			f["sha256"].as_str().unwrap_or("?"),
			f["about"]
		);
	}
	Ok(ExitCode::SUCCESS)
}

fn cmd_fixtures_run(a: &Args) -> Result<ExitCode, Box<dyn Error>> {
	let out = a.out()?;
	let dir = a
		.value("--fixtures")
		.ok_or("--fixtures DIR (as fixtures-build wrote it) is required")?;
	let wheel = a
		.value("--wheel")
		.map(PathBuf::from)
		.ok_or("--wheel PATH (the simulator wheel under test) is required")?;
	let passed = fixtures::run(Path::new(dir), &out, identity(Some(&wheel))?)?;
	print!("{}", fs::read_to_string(out.join("fixtures-report.txt"))?);
	Ok(if passed { ExitCode::SUCCESS } else { ExitCode::FAILURE })
}

fn cmd_smoke(a: &Args) -> Result<ExitCode, Box<dyn Error>> {
	let out = a.out()?;
	fs::create_dir_all(&out)?;
	let per_deck: usize = a.parsed("--per-deck", smoke::SMOKE_PER_DECK)?;
	let max_steps: usize = a.parsed("--max-steps", 3000)?;
	let current = identity(None)?;
	let meta_path = out.join("meta.json");
	if meta_path.exists() {
		let meta = read_meta(&out)?;
		if meta["plan"] != smoke::SMOKE_PLAN
			|| meta["per_deck"] != json!(per_deck)
			|| meta["max_steps"] != json!(max_steps)
		{
			return Err(format!("{} was started with other settings: {meta}", out.display()).into());
		}
		for (part, then, now) in [
			("vanilla game", &meta["vanilla"], &current["vanilla"]),
			("tool build", &meta["tool"], &current["tool"]),
		] {
			if then != now {
				return Err(format!("{} was started on another {part}: {then} (now {now})", out.display()).into());
			}
		}
	} else {
		let mut meta = current;
		meta["plan"] = Value::from(smoke::SMOKE_PLAN);
		meta["per_deck"] = json!(per_deck);
		meta["max_steps"] = json!(max_steps);
		fs::write(&meta_path, serde_json::to_string_pretty(&meta)? + "\n")?;
	}
	let mut vanilla = None;
	let mut ends: BTreeMap<String, usize> = BTreeMap::new();
	for g in smoke::plan(per_deck) {
		if !smoke::recorded(&out, &g.id) {
			let rec = smoke::play(&mut vanilla, &g, max_steps, &out)?;
			println!(
				"{} {} {} commands={} ante={}",
				g.id,
				g.seed,
				rec["end"].as_str().unwrap_or("?"),
				rec["commands"],
				rec["max_ante"]
			);
		}
		let rec = read_json(&games::game_dir(&out, &g.id).join("record.json"))?;
		*ends.entry(rec["end"].as_str().unwrap_or("?").to_string()).or_default() += 1;
	}
	println!("recorded: {ends:?}");
	Ok(ExitCode::SUCCESS)
}

fn read_json(path: &Path) -> Result<Value, String> {
	let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
	serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))
}

fn cmd_client_report(a: &Args) -> Result<ExitCode, Box<dyn Error>> {
	let run = a.value("--run").ok_or("--run DIR is required")?;
	Ok(if client::report(Path::new(run))? {
		ExitCode::SUCCESS
	} else {
		ExitCode::FAILURE
	})
}

const USAGE: &str = "usage: jimbomind-parity admission --out DIR --wheel PATH [--per-deck 100] [--workers 8] \
	[--max-steps 3000] [--inject-rate 0.15] [--resamples 2] [--only ID ...]
       jimbomind-parity report --out DIR
       jimbomind-parity diagnose --run RUN_DIR [--json]
       jimbomind-parity fixtures-build --out DIR
       jimbomind-parity fixtures-run --fixtures DIR --out DIR --wheel PATH
       jimbomind-parity smoke --out DIR [--per-deck 2] [--max-steps 3000]
       jimbomind-parity client-report --run DIR
       jimbomind-parity bridge
       jimbomind-parity version [--wheel PATH]";

fn main() -> ExitCode {
	let argv: Vec<String> = std::env::args().skip(1).collect();
	let Some((cmd, rest)) = argv.split_first() else {
		eprintln!("{USAGE}");
		return ExitCode::from(2);
	};
	let a = Args(rest.to_vec());
	let r = match cmd.as_str() {
		"admission" => cmd_admission(&a),
		"worker" => cmd_worker(&a),
		"report" => cmd_report(&a),
		"diagnose" => cmd_diagnose(&a),
		"fixtures-build" => cmd_fixtures_build(&a),
		"fixtures-run" => cmd_fixtures_run(&a),
		"smoke" => cmd_smoke(&a),
		"client-report" => cmd_client_report(&a),
		"bridge" => bridge::serve(),
		"version" => cmd_version(&a),
		_ => {
			eprintln!("{USAGE}");
			return ExitCode::from(2);
		}
	};
	match r {
		Ok(code) => code,
		Err(e) => {
			eprintln!("jimbomind-parity {cmd}: {e}");
			ExitCode::from(2)
		}
	}
}

#[cfg(test)]
mod tests {
	use super::lua_long_string;

	#[test]
	fn a_long_string_closes_where_the_text_ends() {
		for s in ["plain", "a]]b", "ends with ]", "]=]", "x]=", "\nstarts with a newline"] {
			let lit = lua_long_string(s);
			let level = lit[1..].find('[').expect("an opening bracket");
			let close = format!("]{}]", "=".repeat(level));
			let body = &lit[level + 3..];
			assert_eq!(body.find(&close), Some(s.len()), "{s:?} in {lit:?}");
			assert_eq!(&body[..s.len()], s);
		}
	}
}
