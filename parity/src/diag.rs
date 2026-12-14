//! The wrapper diagnostics, counted without a threshold: actions the reference allows that the wrapper's action
//! layer cannot express (by category and game state; masked joker reorders apart), wrapper offers the reference
//! does not allow, and games the wrapper ends as a dead end while the reference still has legal actions.
//!
//! The reference is the vanilla game's legal set in admission parity, and the engine's (`Game::legal_actions`) as a
//! stand-in for it on runs that have no vanilla side (a development-panel evaluation): the engine's legal set equals
//! vanilla's only where admission parity compared them, so results on that reference are a proxy.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Value, json};
use sim::balatro::BalEnv;
use sim::game::{Game, State};

use crate::wrapper::Options;

const EXAMPLES: usize = 5;
const CODES_SHOWN: usize = 6;

/// An action code's category: its first word (`play`, `discard`, `use`, `pick`, `buy`, `buy_use`, ...).
pub fn category(code: &str) -> &str {
	code.split_once(' ').map_or(code, |(c, _)| c)
}

/// A game's situation for the diagnostics: its state, with the blind being played during a round (`SelectingHand
/// TheHook`), since a boss's rule can change what the action layer offers.
pub fn state_name(g: &Game) -> String {
	match (g.flow.state, g.blind.kind) {
		(State::SelectingHand, Some(kind)) => format!("SelectingHand {kind:?}"),
		(s, _) => format!("{s:?}"),
	}
}

fn reorder_state(s: State) -> bool {
	matches!(s, State::SelectingHand | State::Shop | State::BlindSelect) || s.is_pack()
}

#[derive(Default)]
pub struct Diag {
	pub decisions: usize,
	/// Decision points with a reference action of the category that the wrapper cannot express.
	pub inexpressible: BTreeMap<String, usize>,
	/// The same, by game state.
	pub inexpressible_by_state: BTreeMap<String, BTreeMap<String, usize>>,
	pub inexpressible_examples: Vec<Value>,
	/// Decision points where the wrapper offers an action the reference does not allow, and how many such offers.
	pub offered_outside: usize,
	pub offered_outside_actions: usize,
	pub offered_outside_examples: Vec<Value>,
	/// Legal wrapper ids that take no engine action this tool knows of.
	pub unmapped: usize,
	/// Joker reorders at decision points where the game allows one (two or more jokers, a state that allows it):
	/// offered, masked by `reorder_mask`, and the points.
	pub reorder_points: usize,
	pub reorder_offered: usize,
	pub reorder_masked: usize,
	/// The state and the reference's legal action count when the wrapper ended the game as a dead end.
	pub dead_end: Option<Value>,
}

impl Diag {
	/// One decision point: the reference's legal codes and the wrapper's options.
	pub fn observe(
		&mut self,
		reference: &BTreeSet<String>,
		opts: &Options,
		env: &BalEnv,
		reorder_mask: bool,
		at: usize,
	) {
		let g = env.game();
		let state = state_name(g);
		self.decisions += 1;
		self.unmapped += opts.unmapped.len();
		let mut missing: BTreeMap<&str, Vec<&String>> = BTreeMap::new();
		for code in reference.difference(&opts.codes) {
			missing.entry(category(code)).or_default().push(code);
		}
		for (cat, codes) in &missing {
			*self.inexpressible.entry((*cat).to_string()).or_default() += 1;
			*self
				.inexpressible_by_state
				.entry(state.clone())
				.or_default()
				.entry((*cat).to_string())
				.or_default() += 1;
			if self.inexpressible_examples.len() < EXAMPLES {
				let shown: Vec<&String> = codes.iter().copied().take(CODES_SHOWN).collect();
				self.inexpressible_examples
					.push(json!({"at": at, "state": state, "category": cat, "codes": shown}));
			}
		}
		let outside: Vec<&String> = opts.codes.difference(reference).collect();
		if !outside.is_empty() {
			self.offered_outside += 1;
			self.offered_outside_actions += outside.len();
			if self.offered_outside_examples.len() < EXAMPLES {
				let shown: Vec<&String> = outside.iter().copied().take(CODES_SHOWN).collect();
				self.offered_outside_examples
					.push(json!({"at": at, "state": state, "codes": shown}));
			}
		}
		if g.areas.jokers.len() >= 2 && reorder_state(g.flow.state) {
			self.reorder_points += 1;
			if opts.reorder {
				self.reorder_offered += 1;
			} else if reorder_mask && !env.reorder_may_matter() {
				self.reorder_masked += 1;
			}
		}
	}

	/// The wrapper ended the game `g` as a dead end; `engine` and `vanilla` are the legal action counts there
	/// (`vanilla` is `None` without a vanilla side). A dead end counts when the engine still has legal actions.
	pub fn end_dead(&mut self, g: &Game, engine: usize, vanilla: Option<usize>) {
		self.dead_end = Some(json!({
			"state": state_name(g),
			"engine_legal": engine,
			"vanilla_legal": vanilla,
			"engine_has_actions": engine > 0,
		}));
	}

	pub fn to_json(&self) -> Value {
		json!({
			"decisions": self.decisions,
			"inexpressible": self.inexpressible,
			"inexpressible_by_state": self.inexpressible_by_state,
			"inexpressible_examples": self.inexpressible_examples,
			"offered_outside": self.offered_outside,
			"offered_outside_actions": self.offered_outside_actions,
			"offered_outside_examples": self.offered_outside_examples,
			"unmapped": self.unmapped,
			"reorder": {"points": self.reorder_points, "offered": self.reorder_offered, "masked": self.reorder_masked},
			"dead_end": self.dead_end,
		})
	}
}
