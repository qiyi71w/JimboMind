//! Blinds to learn the in-round play from: made-up builds against blinds scaled to their strength, or the blinds of
//! games played elsewhere. Every play of a blind deals its hidden cards anew.

use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, ToPyArray};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use sim::data::{
	ALL_BLINDS, ALL_JOKERS, Back, BlindKind, Boss, Edition, Enhancement, HandType, Rank, Rarity, Seal, Suit,
};
use sim::game::{BlindSlot, BlindStatus, Phase};
use sim::inject::Inject;
use sim::rng::{PseudoRandom, Xorshift, splitmix64};
use sim::{Action, CardMask, Game, Stake};

use crate::odds::{Estimate, FEATURES, Player, Row, Work};
use crate::round;
use crate::search::Effort;

fn uniform(r: &mut Xorshift) -> f64 {
	(r.next_u64() >> 11) as f64 / (1u64 << 53) as f64
}

fn normal(r: &mut Xorshift) -> f64 {
	(-2.0 * (1.0 - uniform(r)).ln()).sqrt() * (std::f64::consts::TAU * uniform(r)).cos()
}

/// A made-up build at the start of a blind, whose chips are drawn around what its first hand could score.
pub fn synthetic(seed: u64) -> Option<Game> {
	let mut r = Xorshift::new(splitmix64(seed));
	let decks: Vec<Back> = Back::simulated().collect();
	let back = decks[r.below(decks.len())];
	let mut g = Game::new_run(&format!("MADE{seed:x}"), back, Stake::Gold);
	let ante = 1 + r.below(8);
	let slot = [BlindSlot::Small, BlindSlot::Big, BlindSlot::Boss, BlindSlot::Boss][r.below(4)];
	g.run.ante = ante as i32;
	g.run.round = (3 * (ante - 1) + slot.index()) as i32;
	let bosses: Vec<BlindKind> = ALL_BLINDS
		.into_iter()
		.filter(|b| match b.boss() {
			Some(Boss::Showdown) => ante == 8,
			Some(Boss::Regular { min_ante }) => ante < 8 && min_ante <= ante as i32,
			None => false,
		})
		.collect();
	g.blind_select.boss = bosses[r.below(bosses.len())];
	for s in BlindSlot::ALL {
		g.blind_select.states[s] = match s.index().cmp(&slot.index()) {
			std::cmp::Ordering::Less => BlindStatus::Defeated,
			std::cmp::Ordering::Equal => BlindStatus::Select,
			std::cmp::Ordering::Greater => BlindStatus::Upcoming,
		};
	}
	g.blind_select.on_deck = Some(slot);

	let room = g.areas.limits.jokers.limit as usize;
	let jokers = match ante {
		1 => r.below(2),
		2 => r.below(3),
		3 => 1 + r.below(3),
		_ => 2 + r.below(room.max(3) - 1),
	};
	for _ in 0..jokers.min(room) {
		let joker = loop {
			let j = ALL_JOKERS[r.below(ALL_JOKERS.len())];
			if j.rarity() != Rarity::Legendary || r.chance(0.2) {
				break j;
			}
		};
		let edition = r
			.chance(0.12)
			.then(|| [Edition::Foil, Edition::Holo, Edition::Polychrome][r.below(3)]);
		g.inject(Inject::Joker {
			joker,
			edition,
			eternal: false,
		});
	}

	// Levels go mostly into the hand the build is about.
	use HandType as H;
	let focus = [
		H::Flush,
		H::Flush,
		H::Pair,
		H::TwoPair,
		H::Straight,
		H::FullHouse,
		H::ThreeOfAKind,
		H::FourOfAKind,
	][r.below(8)];
	for _ in 0..r.below(2 * ante + 1) {
		let hand = if r.chance(0.7) {
			focus
		} else {
			HandType::ALL[r.below(HandType::ALL.len())]
		};
		g.hands.level_up(hand, 1.0);
	}
	let suit = Suit::ALL[r.below(4)];
	let ranks = [Rank::ALL[r.below(13)], Rank::ALL[r.below(13)]];
	let deck = &mut g.areas.deck;
	let favoured = [0.0, 0.0, 0.3, 0.6][r.below(4)];
	let changes = r.below(3 * ante + 1);
	for _ in 0..changes {
		let i = r.below(deck.len());
		if r.chance(favoured) {
			if matches!(focus, H::Flush) {
				deck[i].suit = suit;
			} else {
				deck[i].rank = ranks[r.below(2)];
			}
		} else if r.chance(0.5) {
			deck[i].enhancement = Enhancement::ALL[r.below(Enhancement::ALL.len())];
		} else if r.chance(0.3) {
			deck[i].seal = Some(Seal::ALL[r.below(Seal::ALL.len())]);
		} else if deck.len() > 30 {
			deck.swap_remove(i);
		}
	}
	g.run.dollars = r.below(40) as f64;

	g.step(Action::SelectBlind).ok()?;
	if g.flow.phase != Phase::Round || g.areas.hand.cards.is_empty() {
		return None;
	}
	let luck = PseudoRandom::new_untraced("made");
	let n = g.areas.hand.cards.len().min(10);
	let mut copy = g.clone();
	let mut best = 0.0f64;
	for m in (0u32..1 << n).filter(|m| m.count_ones() == 5) {
		copy.clone_from(&g);
		copy.rng.clone_from(&luck);
		best = best.max(copy.preview_play(CardMask::from_bits(m)).unwrap_or(0.0));
	}
	g.blind.chips = (best * g.round.hands_left * (0.3 + 1.1 * normal(&mut r)).exp2())
		.ceil()
		.max(20.0);
	Some(g)
}

/// The end of one play of a blind.
struct End {
	rows: Vec<Row>,
	cleared: bool,
	hands: f64,
	dollars: f64,
}

pub fn estimate(weights: &PyReadonlyArray1<'_, f32>) -> PyResult<Estimate> {
	Estimate::new(weights.as_slice()?)
		.ok_or_else(|| PyValueError::new_err(format!("expected {} weights", Estimate::PARAMETERS)))
}

#[pyclass]
#[derive(Default)]
pub struct Blinds {
	pub games: Vec<Game>,
}

#[pymethods]
impl Blinds {
	#[new]
	fn new() -> Blinds {
		Blinds::default()
	}

	fn __len__(&self) -> usize {
		self.games.len()
	}

	fn clear(&mut self) {
		self.games.clear();
	}

	/// Adds up to `n` made-up builds.
	fn synthesize(&mut self, py: Python<'_>, n: usize, seed: u64) {
		let made: Vec<Game> = py.detach(|| {
			(0..n as u64)
				.into_par_iter()
				.filter_map(|k| synthetic(splitmix64(seed.wrapping_add(k))))
				.collect()
		});
		self.games.extend(made);
	}

	/// Plays `n` blinds, the stored ones in turn from `first` on, with the estimate `weights`. A share `explore` of
	/// the moves is sampled; with an `effort` (see [`Effort`]) none is. Returns per blind whether it was cleared, the
	/// hands left and the dollars gained, and with `rows` the inputs of every estimated move and the blind each
	/// belongs to.
	#[pyo3(signature = (weights, n, seed, first=0, explore=0.0, hand_worth=0.004, rows=false, effort=None))]
	#[allow(clippy::too_many_arguments)]
	fn play<'py>(
		&self,
		py: Python<'py>,
		weights: PyReadonlyArray1<'py, f32>,
		n: usize,
		seed: u64,
		first: usize,
		explore: f64,
		hand_worth: f32,
		rows: bool,
		effort: Option<(usize, usize)>,
	) -> PyResult<Bound<'py, PyDict>> {
		let player = Player {
			estimate: estimate(&weights)?,
			hand_worth,
			effort: effort.map(Effort::from),
		};
		if self.games.is_empty() {
			return Err(PyValueError::new_err("no blinds"));
		}
		let ends: Vec<End> = py.detach(|| {
			(0..n)
				.into_par_iter()
				.map_init(
					|| (Work::default(), None::<Game>),
					|(w, copy), k| {
						let start = &self.games[(first + k) % self.games.len()];
						let g = copy.get_or_insert_with(|| start.clone());
						g.clone_from(start);
						let deal = splitmix64(seed ^ splitmix64(k as u64));
						g.resample_hidden(&format!("d{deal:x}"));
						let before = g.run.dollars;
						let mut log = Vec::new();
						let cleared = player.play(g, deal, explore, w, |row| {
							if rows {
								log.push(*row);
							}
						});
						End {
							rows: log,
							cleared,
							hands: if cleared { g.round.hands_left } else { 0.0 },
							dollars: g.run.dollars + g.round.cash_out - before,
						}
					},
				)
				.collect()
		});
		let d = PyDict::new(py);
		d.set_item(
			"cleared",
			ends.iter().map(|e| e.cleared).collect::<Vec<_>>().to_pyarray(py),
		)?;
		d.set_item(
			"hands",
			ends.iter().map(|e| e.hands as f32).collect::<Vec<_>>().to_pyarray(py),
		)?;
		d.set_item(
			"dollars",
			ends.iter().map(|e| e.dollars as f32).collect::<Vec<_>>().to_pyarray(py),
		)?;
		if rows {
			let total: usize = ends.iter().map(|e| e.rows.len()).sum();
			let x = PyArray2::<f32>::zeros(py, [total, FEATURES], false);
			let blind = PyArray1::<i32>::zeros(py, total, false);
			{
				let mut x = x.readwrite();
				let mut blind = blind.readwrite();
				let x = x.as_slice_mut()?;
				let blind = blind.as_slice_mut()?;
				let mut at = 0;
				for (k, e) in ends.iter().enumerate() {
					for row in &e.rows {
						x[at * FEATURES..(at + 1) * FEATURES].copy_from_slice(row);
						blind[at] = k as i32;
						at += 1;
					}
				}
			}
			d.set_item("x", x)?;
			d.set_item("blind", blind)?;
		}
		Ok(d)
	}

	/// Whether the search clears each of `n` blinds, dealt as [`Blinds::play`] deals them for the same `seed`; the
	/// rules of thumb alone with `effort` 0.
	fn search<'py>(&self, py: Python<'py>, n: usize, seed: u64, effort: f64, edge: f64) -> Bound<'py, PyArray1<bool>> {
		let budget = round::Budget::scaled(effort, 0.0, edge);
		let cleared: Vec<bool> = py.detach(|| {
			(0..n)
				.into_par_iter()
				.map(|k| {
					let mut g = self.games[k % self.games.len()].clone();
					let deal = splitmix64(seed ^ splitmix64(k as u64));
					g.resample_hidden(&format!("d{deal:x}"));
					if effort <= 0.0 {
						round::thumb(&mut g, deal);
					}
					let mut turn = 0;
					while g.flow.phase == Phase::Round && turn < 40 {
						let c = round::decide(&g, deal.wrapping_add(turn), &budget);
						let act = if c.play {
							Action::Play(c.mask)
						} else {
							Action::Discard(c.mask)
						};
						if g.step(act).is_err() {
							break;
						}
						turn += 1;
					}
					!matches!(g.flow.phase, Phase::Round | Phase::GameOver)
				})
				.collect()
		});
		cleared.to_pyarray(py)
	}

	/// Per blind: ante, chips needed, whether it is a boss, hands and discards at its start, jokers, deck, blind kind.
	fn table<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
		let rows: Vec<Vec<f64>> = self
			.games
			.iter()
			.map(|g| {
				vec![
					f64::from(g.run.ante),
					g.blind.chips,
					f64::from(u8::from(g.blind.is_boss())),
					g.round.hands_left,
					g.round.discards_left,
					g.areas.jokers.len() as f64,
					g.setup.back.index() as f64,
					g.blind.kind.map_or(-1.0, |k| k.index() as f64),
				]
			})
			.collect();
		PyArray2::from_vec2(py, &rows).expect("rows of one length")
	}
}
