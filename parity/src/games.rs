//! The games a run hands to the real-game replay (`parity/client/replay.py`) and gets back. Each game has a directory
//! under `<run>/games/` with:
//!
//! - `history.txt`: how the game starts (`start <seed> <deck> <stake>`, or `load <save file>`), then one action code
//!   per line, the fork's history format;
//! - `vanilla.jsonl.gz`: the vanilla game's state after the start and after every action, one JSON object per line
//!   (`step`, `code`, `state`: the harness's state dump);
//! - `client.jsonl.gz`: the same from the real game, written by the replay, which ends it with a line holding `end`
//!   (`complete`, or why it stopped early);
//! - `client-fixture.json`, for a game that starts from a fixture: the save the real game made from the fixture's
//!   recipe (its text's SHA-256) and whether its edits are the vanilla fixture's (`edits_match`).

use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

use flate2::Compression;
use flate2::read::MultiGzDecoder;
use flate2::write::GzEncoder;
use serde_json::{Value, json};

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

	/// The state after the start (`code` is the history's first line) or after the action `code`.
	pub fn push(&mut self, code: &str, state: &Value) -> io::Result<()> {
		serde_json::to_writer(&mut self.w, &json!({"step": self.steps, "code": code, "state": state}))?;
		self.w.write_all(b"\n")?;
		self.steps += 1;
		Ok(())
	}

	pub fn finish(self) -> io::Result<()> {
		self.w.finish()?.flush()
	}
}

/// A state of a game: after the start (step 0) or after the action `code`.
pub struct Step {
	pub code: String,
	pub state: Value,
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
		steps.push(Step {
			code,
			state: v["state"].clone(),
		});
	}
	Ok((steps, end))
}

/// Writes `history.txt`: the start line, then the action codes.
pub fn write_history(dir: &Path, lines: &[String]) -> io::Result<()> {
	fs::write(dir.join(HISTORY), lines.join("\n") + "\n")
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
		t.push("start S b_red 8", &json!({"ante": 1})).unwrap();
		t.push("select", &json!({"ante": 1, "state": "SELECTING_HAND"}))
			.unwrap();
		t.finish().unwrap();
		let (steps, end) = read_trail(&path).unwrap();
		assert_eq!(steps.len(), 2);
		assert_eq!(steps[1].code, "select");
		assert_eq!(steps[1].state["state"], "SELECTING_HAND");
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
		t.push("start S b_red 8", &json!({"ante": 1})).unwrap();
		t.push("select", &json!({"ante": 1, "state": "SELECTING_HAND"}))
			.unwrap();
		t.finish().unwrap();
		let full = fs::read(&path).unwrap();
		fs::write(&path, &full[..full.len() - 8]).unwrap();
		let (steps, _) = read_trail(&path).unwrap();
		assert_eq!(steps.len(), 2, "the states before the cut survive");
		fs::remove_dir_all(&dir).unwrap();
	}
}
