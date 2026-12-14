//! The admission plan: which games each deck plays in each half, with their seeds and policy seeds.
//!
//! Every deck plays `per_deck` games at Gold stake: the first half driven by the wrapper's random legal actions
//! (alternately with `reorder_mask` off and on), the second by the engine's actions with random injections. A seed
//! is drawn from the game's own seed characters by hashing the game's label, and only training-bucket seeds are
//! kept, so the plan never touches the reserved bucket that development panels and held-out batches come from.

use std::fmt;

use sha2::{Digest, Sha256};
use sim::SEED_CHARS;
use sim::balatro::is_training_seed;
use sim::data::Back;

/// Version of the plan's derivation: the labels, seeds and policy seeds below.
pub const PLAN_VERSION: &str = "admission-v1";

/// Games per deck of an admission run (half in each half); smaller runs are smoke runs and never admit a version.
pub const ADMISSION_PER_DECK: usize = 100;

/// The 15 decks, in the development panel's order.
pub const DECKS: [&str; 15] = [
	"b_red",
	"b_blue",
	"b_yellow",
	"b_green",
	"b_black",
	"b_magic",
	"b_nebula",
	"b_ghost",
	"b_abandoned",
	"b_checkered",
	"b_zodiac",
	"b_painted",
	"b_anaglyph",
	"b_plasma",
	"b_erratic",
];

const SEED_LEN: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Half {
	/// The wrapper (`BalEnv`) plays random legal actions; its underlying engine actions are compared.
	Wrapper,
	/// The engine (`Game`) plays the oracle's random policy with scenario injections.
	Engine,
}

impl Half {
	pub fn key(self) -> &'static str {
		match self {
			Half::Wrapper => "wrapper",
			Half::Engine => "engine",
		}
	}
}

impl fmt::Display for Half {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		f.write_str(self.key())
	}
}

#[derive(Clone, Debug)]
pub struct PlannedGame {
	/// `<deck>/<half>/<n>`.
	pub id: String,
	pub deck: Back,
	pub half: Half,
	pub seed: String,
	/// Seeds the driving policy (and the wrapper half's hidden-state resamples).
	pub policy_seed: u64,
	/// The wrapper's `reorder_mask` (wrapper half only).
	pub reorder_mask: bool,
}

fn digest(label: &str) -> [u8; 32] {
	let mut out = [0u8; 32];
	out.copy_from_slice(&Sha256::digest(label.as_bytes()));
	out
}

/// An 8-character seed of the game's characters, the first of `label`'s stream in the training bucket.
pub fn training_seed(label: &str) -> String {
	(0u32..)
		.map(|i| {
			let d = digest(&format!("{label}#{i}"));
			d[..SEED_LEN]
				.iter()
				.map(|&b| char::from(SEED_CHARS[usize::from(b) % SEED_CHARS.len()]))
				.collect::<String>()
		})
		.find(|s| is_training_seed(s))
		.expect("about 15 in 16 seeds are in the training bucket")
}

pub fn policy_seed(label: &str) -> u64 {
	let d = digest(&format!("{label}#policy"));
	u64::from_le_bytes(d[..8].try_into().expect("8 bytes"))
}

/// The plan of `per_deck` games for every deck (an even number: half of them in each half), ordered so that
/// consecutive games cycle through the decks and halves.
pub fn plan(per_deck: usize) -> Vec<PlannedGame> {
	assert!(per_deck.is_multiple_of(2), "per_deck must be even");
	let mut out = Vec::with_capacity(per_deck * DECKS.len());
	for n in 0..per_deck / 2 {
		for half in [Half::Wrapper, Half::Engine] {
			for key in DECKS {
				let id = format!("{key}/{half}/{n:03}");
				let label = format!("jimbomind/{PLAN_VERSION}/{id}");
				out.push(PlannedGame {
					deck: Back::from_key(key).expect("a deck of the panel"),
					half,
					seed: training_seed(&label),
					policy_seed: policy_seed(&label),
					reorder_mask: half == Half::Wrapper && n % 2 == 1,
					id,
				});
			}
		}
	}
	out
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn plan_seeds_are_distinct_training_seeds_of_the_game_alphabet() {
		let p = plan(100);
		assert_eq!(p.len(), 1500);
		let mut seeds: Vec<&str> = p.iter().map(|g| g.seed.as_str()).collect();
		assert!(
			seeds
				.iter()
				.all(|s| s.len() == 8 && s.bytes().all(|b| SEED_CHARS.contains(&b)))
		);
		assert!(seeds.iter().all(|s| is_training_seed(s)));
		seeds.sort_unstable();
		seeds.dedup();
		assert_eq!(seeds.len(), 1500);
		for key in DECKS {
			let of = |h| p.iter().filter(|g| g.deck.key() == key && g.half == h).count();
			assert_eq!((of(Half::Wrapper), of(Half::Engine)), (50, 50));
			let masked = p.iter().filter(|g| g.deck.key() == key && g.reorder_mask).count();
			assert_eq!(masked, 25);
		}
	}
}
