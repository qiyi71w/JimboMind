//! The vanilla game, run headless by the fork's oracle (the game's own `lua51.dll` executing its unmodified
//! scripts), with the legal-action reader of `vanilla_legal.lua` loaded.

use std::collections::BTreeSet;
use std::fmt;
use std::time::{Duration, Instant};

use oracle::Oracle;
use serde_json::Value;

const LEGAL_LUA: &str = include_str!("vanilla_legal.lua");

/// A failure of the vanilla side to run a command: an environment fault.
#[derive(Clone, Debug)]
pub enum VanillaFault {
	/// The harness could not load.
	Init(String),
	/// A command raised a Lua error (the game crashed or did not settle).
	Lua(String),
	/// The reply is not what the harness writes.
	Reply(String),
}

impl VanillaFault {
	pub fn kind(&self) -> &'static str {
		match self {
			VanillaFault::Init(_) => "vanilla_init",
			VanillaFault::Lua(_) => "vanilla_error",
			VanillaFault::Reply(_) => "vanilla_reply",
		}
	}
}

impl fmt::Display for VanillaFault {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		match self {
			VanillaFault::Init(e) | VanillaFault::Lua(e) | VanillaFault::Reply(e) => f.write_str(e),
		}
	}
}

impl std::error::Error for VanillaFault {}

/// Time spent in the vanilla game.
#[derive(Clone, Copy, Debug, Default)]
pub struct VanillaTime {
	/// Starting runs and taking actions and injections (`H.start`, `H.act`, `H.inject`): the game itself.
	pub game: Duration,
	/// Reading the legal actions (`JM_LEGAL`).
	pub legal: Duration,
}

pub struct Vanilla {
	o: Oracle,
	pub time: VanillaTime,
}

impl Vanilla {
	/// Loads the harness (`BALATRO_LUA51`, `BALATRO_SRC`) and the legal-action reader.
	pub fn new() -> Result<Vanilla, VanillaFault> {
		let mut o = Oracle::new().map_err(|e| VanillaFault::Init(e.to_string()))?;
		o.exec(LEGAL_LUA).map_err(|e| VanillaFault::Init(e.to_string()))?;
		Ok(Vanilla {
			o,
			time: VanillaTime::default(),
		})
	}

	/// Runs a harness command (`H.start(...)`, `H.act{...}`, `H.inject{...}`) and returns the state dump.
	pub fn command(&mut self, lua: &str) -> Result<Value, VanillaFault> {
		let t = Instant::now();
		let reply = self.o.command(lua);
		self.time.game += t.elapsed();
		let reply = reply.map_err(|e| VanillaFault::Lua(e.to_string()))?;
		serde_json::from_str(&reply).map_err(|e| VanillaFault::Reply(format!("state dump: {e}")))
	}

	/// Runs Lua code in the game's state.
	pub fn exec(&mut self, lua: &str) -> Result<(), VanillaFault> {
		let t = Instant::now();
		let r = self.o.exec(lua);
		self.time.game += t.elapsed();
		r.map_err(|e| VanillaFault::Lua(e.to_string()))
	}

	/// The string a Lua chunk returns (`return ...`).
	pub fn eval(&mut self, lua: &str) -> Result<String, VanillaFault> {
		let t = Instant::now();
		let r = self.o.eval(lua);
		self.time.game += t.elapsed();
		r.map_err(|e| VanillaFault::Lua(e.to_string()))
	}

	/// The legal action codes of the game as it is.
	pub fn legal(&mut self) -> Result<BTreeSet<String>, VanillaFault> {
		let t = Instant::now();
		let reply = self.o.eval("return JM_LEGAL()");
		self.time.legal += t.elapsed();
		let reply = reply.map_err(|e| VanillaFault::Lua(e.to_string()))?;
		let codes: Value =
			serde_json::from_str(&reply).map_err(|e| VanillaFault::Reply(format!("legal codes: {e}")))?;
		let Value::Array(codes) = codes else {
			return Err(VanillaFault::Reply(format!("legal codes are not an array: {reply}")));
		};
		codes
			.into_iter()
			.map(|c| match c {
				Value::String(s) => Ok(s),
				other => Err(VanillaFault::Reply(format!("a legal code is not a string: {other}"))),
			})
			.collect()
	}
}
