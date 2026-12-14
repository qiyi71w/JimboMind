//! The games a run hands to the real-game replay (`parity/client/replay.py`) and gets back. Each game has a directory
//! under `<run>/games/` with:
//!
//! - `history.txt`: how the game starts (`start <seed> <deck> <stake>`, or `load <save file>`), then one action code
//!   per line, the fork's history format;
//! - `vanilla.jsonl.gz`: the vanilla game's state after the start and after every action, one JSON object per line
//!   (`step`, `code`, `state`: the harness's state dump; `legal`: the legal action codes the action was chosen from);
//! - `client.jsonl.gz`: the same from the real game, written by the replay, which ends it with a line holding `end`
//!   (`complete`, or why it stopped early);
//! - `client-fixture.json`, for a game that starts from a fixture: the save the real game made from the fixture's
//!   recipe (its text's SHA-256) and whether its edits are the vanilla fixture's (`edits_match`).

use std::collections::BTreeSet;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

use flate2::Compression;
use flate2::read::MultiGzDecoder;
use flate2::write::GzEncoder;
use oracle::command::Command;
use serde_json::{Value, json};

use crate::duo::{Duo, Stop};

pub const HISTORY: &str = "history.txt";
pub const VANILLA: &str = "vanilla.jsonl.gz";
pub const CLIENT: &str = "client.jsonl.gz";
pub const CLIENT_FIXTURE: &str = "client-fixture.json";

/// The directory of game `id` (`/` in ids becomes `_`).
pub fn game_dir(run: &Path, id: &str) -> PathBuf {
	run.join("games").join(id.replace('/', "_"))
}

/// The game directories of a run, in name order.
pub fn game_dirs(run: &Path) -> Result<Vec<PathBuf>, String> {
	let root = run.join("games");
	let mut dirs: Vec<PathBuf> = fs::read_dir(&root)
		.map_err(|e| format!("{}: {e}", root.display()))?
		.filter_map(Result::ok)
		.map(|e| e.path())
		.filter(|p| p.join(HISTORY).is_file())
		.collect();
	dirs.sort();
	Ok(dirs)
}

/// Writes a game's states as they come.
pub struct Trail {
	w: GzEncoder<BufWriter<File>>,
	steps: usize,
}

impl Trail {
	pub fn create(path: &Path) -> io::Result<Trail> {
		Ok(Trail {
			w: GzEncoder::new(BufWriter::new(File::create(path)?), Compression::default()),
			steps: 0,
		})
	}

	/// The state after the start (`code` is the history's first line) or after the action `code`, with the legal
	/// codes the action was chosen from.
	pub fn push(&mut self, code: &str, state: &Value, legal: Option<&BTreeSet<String>>) -> io::Result<()> {
		let mut line = json!({"step": self.steps, "code": code, "state": state});
		if let Some(legal) = legal {
			line["legal"] = json!(legal);
		}
		serde_json::to_writer(&mut self.w, &line)?;
		self.w.write_all(b"\n")?;
		self.steps += 1;
		Ok(())
	}

	pub fn finish(self) -> io::Result<()> {
		self.w.finish()?.flush()
	}
}

/// A state of a game: after the start (step 0) or after the action `code`, with the legal codes that action was
/// chosen from, where the trail records them.
pub struct Step {
	pub code: String,
	pub state: Value,
	pub legal: Option<BTreeSet<String>>,
}

/// A trail as written: its states, and its end line if it has one. A trail cut short (a line or the compressed
/// stream unfinished) yields the states before the cut and no end. The replay appends its end line as a gzip member
/// of its own when it gives a game up, so every member is read.
pub fn read_trail(path: &Path) -> Result<(Vec<Step>, Option<Value>), String> {
	let f = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
	let mut steps = Vec::new();
	let mut end = None;
	for line in BufReader::new(MultiGzDecoder::new(f)).lines() {
		let Ok(line) = line else { break };
		let Ok(v) = serde_json::from_str::<Value>(&line) else {
			break;
		};
		if v.get("end").is_some() {
			end = Some(v);
			break;
		}
		let code = v["code"].as_str().unwrap_or_default().to_string();
		let legal = v["legal"]
			.as_array()
			.map(|a| a.iter().filter_map(|c| c.as_str().map(str::to_string)).collect());
		steps.push(Step {
			code,
			state: v["state"].clone(),
			legal,
		});
	}
	Ok((steps, end))
}

/// Writes `history.txt`: the start line, then the action codes.
pub fn write_history(dir: &Path, lines: &[String]) -> io::Result<()> {
	fs::write(dir.join(HISTORY), lines.join("\n") + "\n")
}

/// A vanilla game being written for the replay: its trail and its history.
pub struct Recording {
	dir: PathBuf,
	trail: Trail,
	history: Vec<String>,
}

impl Recording {
	/// Starts the game in `dir` with its first history line and the vanilla state after it.
	pub fn create(dir: &Path, first: &str, state: &Value) -> io::Result<Recording> {
		let mut trail = Trail::create(&dir.join(VANILLA))?;
		trail.push(first, state, None)?;
		Ok(Recording {
			dir: dir.to_path_buf(),
			trail,
			history: vec![first.to_string()],
		})
	}

	/// Performs `cmd` in lockstep and records it with the vanilla legal codes before it. A command the vanilla game
	/// performed is recorded even when the comparison after it diverges, so the replay plays it too; one the
	/// simulator refused, or the vanilla game failed on, is not.
	pub fn step(&mut self, duo: &mut Duo<'_>, cmd: Command) -> io::Result<Result<(), Stop>> {
		let legal = match duo.vanilla_legal() {
			Ok(legal) => legal,
			Err(s) => return Ok(Err(s)),
		};
		let applied = duo.apply(cmd);
		if duo.last_reached_vanilla() {
			let code = duo.codes.last().expect("the command just applied");
			self.trail.push(code, &duo.dump, Some(&legal))?;
			self.history.push(code.clone());
		}
		Ok(applied)
	}

	/// Closes the trail and writes the history.
	pub fn finish(self) -> io::Result<()> {
		self.trail.finish()?;
		write_history(&self.dir, &self.history)
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn a_trail_reads_back_up_to_where_it_was_cut() {
		let dir = std::env::temp_dir().join(format!("jm-trail-{}", std::process::id()));
		fs::create_dir_all(&dir).unwrap();
		let path = dir.join("t.jsonl.gz");
		let mut t = Trail::create(&path).unwrap();
		t.push("start S b_red 8", &json!({"ante": 1}), None).unwrap();
		let legal = BTreeSet::from(["select".to_string(), "skip".to_string()]);
		t.push("select", &json!({"ante": 1, "state": "SELECTING_HAND"}), Some(&legal))
			.unwrap();
		t.finish().unwrap();
		let (steps, end) = read_trail(&path).unwrap();
		assert_eq!(steps.len(), 2);
		assert_eq!(steps[1].code, "select");
		assert_eq!(steps[1].state["state"], "SELECTING_HAND");
		assert_eq!(steps[1].legal.as_ref(), Some(&legal));
		assert!(steps[0].legal.is_none());
		assert!(end.is_none());

		// The replay gives a game up by appending its end line as a gzip member of its own.
		let mut member = GzEncoder::new(Vec::new(), Compression::default());
		member.write_all(b"{\"end\": \"env_fault\"}\n").unwrap();
		let mut bytes = fs::read(&path).unwrap();
		bytes.extend(member.finish().unwrap());
		fs::write(&path, &bytes).unwrap();
		let (steps, end) = read_trail(&path).unwrap();
		assert_eq!(steps.len(), 2);
		assert_eq!(end.unwrap()["end"], "env_fault");

		// A writer killed mid-game leaves a stream without its gzip trailer.
		let mut t = Trail::create(&path).unwrap();
		t.push("start S b_red 8", &json!({"ante": 1}), None).unwrap();
		t.push("select", &json!({"ante": 1, "state": "SELECTING_HAND"}), None)
			.unwrap();
		t.finish().unwrap();
		let full = fs::read(&path).unwrap();
		fs::write(&path, &full[..full.len() - 8]).unwrap();
		let (steps, _) = read_trail(&path).unwrap();
		assert_eq!(steps.len(), 2, "the states before the cut survive");
		fs::remove_dir_all(&dir).unwrap();
	}
}
