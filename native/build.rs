//! Embeds which engine this is: the commit it was built from, with `-dirty` for changes to it that are not committed, and the
//! digest of its sources and of the versions of all it is built with, which is the same wherever the same sources lie.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use sha2::{Digest, Sha256};

fn sources(dir: &Path, all: &mut Vec<PathBuf>) {
	for entry in fs::read_dir(dir).expect("a directory of sources") {
		let path = entry.expect("a source").path();
		if path.is_dir() {
			sources(&path, all);
		} else if path.extension().is_some_and(|e| e == "rs") {
			all.push(path);
		}
	}
}

fn digest() -> String {
	let mut all = vec![PathBuf::from("Cargo.toml"), PathBuf::from("Cargo.lock")];
	sources(Path::new("src"), &mut all);
	all.sort();
	let mut digest = Sha256::new();
	for path in &all {
		// Windows writes paths, and Git there may write line ends, in its own way.
		let name = path.to_str().expect("a plain name").replace('\\', "/");
		let mut text = fs::read(path).expect("a source");
		text.retain(|&b| b != b'\r');
		digest.update(format!("{name}\0{}\0", text.len()));
		digest.update(&text);
	}
	digest.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

fn git(args: &[&str]) -> Option<String> {
	let out = Command::new("git").args(args).output().ok()?;
	out.status
		.success()
		.then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
}

fn commit() -> Option<String> {
	// Sources copied into another repository are not of its commits.
	git(&["ls-files", "--error-unmatch", "Cargo.toml"])?;
	let commit = git(&["rev-parse", "HEAD"])?;
	let engine = ["Cargo.toml", "Cargo.lock", "build.rs", ":(glob)src/**/*.rs"];
	let changes = git(&[&["status", "--porcelain", "--"], &engine[..]].concat())?;
	Some(if changes.is_empty() { commit } else { commit + "-dirty" })
}

fn main() {
	println!("cargo:rustc-env=JIMBOMIND_DIGEST={}", digest());
	println!(
		"cargo:rustc-env=JIMBOMIND_COMMIT={}",
		commit().unwrap_or_else(|| "unknown".into())
	);
	for path in ["src", "Cargo.toml", "Cargo.lock"] {
		println!("cargo:rerun-if-changed={path}");
	}
	// What is committed only after it was built is to be told by its commit from then on.
	if let Some(log) = git(&["rev-parse", "--git-path", "logs/HEAD"]).filter(|p| Path::new(p).exists()) {
		println!("cargo:rerun-if-changed={log}");
	}
}
