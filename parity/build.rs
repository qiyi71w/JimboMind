//! Embeds the build's identity: the JimboMind commit it was built from (with `-dirty` for uncommitted changes) and
//! the compiler's version.

use std::env;
use std::process::Command;

fn output(cmd: &str, args: &[&str]) -> Option<String> {
	let out = Command::new(cmd).args(args).output().ok()?;
	out.status
		.success()
		.then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
}

fn main() {
	let commit = output("git", &["rev-parse", "HEAD"]).unwrap_or_else(|| "unknown".into());
	let dirty = output("git", &["status", "--porcelain", "--", "."]).is_some_and(|s| !s.is_empty());
	let rustc = env::var("RUSTC").unwrap_or_else(|_| "rustc".into());
	let version = output(&rustc, &["--version"]).unwrap_or_else(|| "unknown".into());
	println!(
		"cargo:rustc-env=JM_BUILD_COMMIT={commit}{}",
		if dirty { "-dirty" } else { "" }
	);
	println!("cargo:rustc-env=JM_BUILD_RUSTC={version}");
}
