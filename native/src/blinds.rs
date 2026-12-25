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
use sim::{Action, CardMask, Game, PlayingCard, Stake};

use crate::odds::{Estimate, FEATURES, Player, Row, Work};
use crate::search::Effort;

fn uniform(r: &mut Xorshift) -> f64 {
	(r.next_u64() >> 11) as f64 / (1u64 << 53) as f64
}

fn normal(r: &mut Xorshift) -> f64 {
	(-2.0 * (1.0 - uniform(r)).ln()).sqrt() * (std::f64::consts::TAU * uniform(r)).cos()
}

/// What a made-up build is about: a poker hand, a suit or two ranks, and how many of its changed cards are for them.
#[derive(Clone, Copy)]
pub struct Theme {
	pub hand: HandType,
	suit: Suit,
	ranks: [Rank; 2],
	favoured: f64,
}

impl Theme {
	fn new(r: &mut Xorshift) -> Theme {
		use HandType as H;
		let hands = [H::Flush, H::Flush, H::Pair, H::TwoPair, H::Straight, H::FullHouse, H::ThreeOfAKind, H::FourOfAKind];
		Theme {
			hand: hands[r.below(hands.len())],
			suit: Suit::ALL[r.below(4)],
			ranks: [Rank::ALL[r.below(13)], Rank::ALL[r.below(13)]],
			favoured: [0.0, 0.0, 0.3, 0.6][r.below(4)],
		}
	}

	/// Changes one card of the deck, or takes it out.
	pub fn change_card(&self, deck: &mut Vec<PlayingCard>, r: &mut Xorshift) {
		let i = r.below(deck.len());
		if r.chance(self.favoured) {
			if self.hand == HandType::Flush {
				deck[i].suit = self.suit;
			} else {
				deck[i].rank = self.ranks[r.below(2)];
			}
		} else if r.chance(0.5) {
			deck[i].enhancement = Enhancement::ALL[r.below(Enhancement::ALL.len())];
		} else if r.chance(0.3) {
			deck[i].seal = Some(Seal::ALL[r.below(Seal::ALL.len())]);
		} else if deck.len() > 30 {
			deck.swap_remove(i);
		}
	}
}

/// Moves a new run on to the blind `slot` of `ante` with a made-up build: some jokers, levels that go mostly into the hand
/// the build is about, a changed deck and some money.
pub fn make_up(g: &mut Game, r: &mut Xorshift, ante: usize, slot: BlindSlot) -> Theme {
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

	let theme = Theme::new(r);
	for _ in 0..r.below(2 * ante + 1) {
		let hand = if r.chance(0.7) {
			theme.hand
		} else {
			HandType::ALL[r.below(HandType::ALL.len())]
		};
		g.hands.level_up(hand, 1.0);
	}
	for _ in 0..r.below(3 * ante + 1) {
		theme.change_card(&mut g.areas.deck, r);
	}
	g.run.dollars = r.below(40) as f64;
	theme
}

/// A made-up build at the start of a blind, whose chips are drawn around what its first hand could score.
pub fn synthetic(seed: u64) -> Option<Game> {
	let mut r = Xorshift::new(splitmix64(seed));
	let decks: Vec<Back> = Back::simulated().collect();
	let back = decks[r.below(decks.len())];
	let mut g = Game::new_run(&format!("MADE{seed:x}"), back, Stake::Gold);
	let ante = 1 + r.below(8);
	let slot = [BlindSlot::Small, BlindSlot::Big, BlindSlot::Boss, BlindSlot::Boss][r.below(4)];
	make_up(&mut g, &mut r, ante, slot);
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

	/// Adds the made-up builds number `first` to `first + n` of an endless list, less a few that come to nothing.
	/// Ranges that do not meet share no build.
	fn synthesize(&mut self, py: Python<'_>, n: u64, first: u64) {
		let made: Vec<Game> = py.detach(|| {
			(first..first + n)
				.into_par_iter()
				.filter_map(|k| synthetic(splitmix64(k)))
				.collect()
		});
		self.games.extend(made);
	}

	/// Plays `n` blinds, the stored ones in turn from `first` on, with the estimate `weights`. A share `explore` of
	/// the moves is sampled; with an `effort` (see [`Effort`]) none is. Returns per blind whether it was cleared, the
	/// hands left and the dollars gained, and with `rows` the inputs of every estimated move and the blind each
	/// belongs to.
	#[pyo3(signature = (weights, n, seed, first=0, explore=0.0, dollar=0.004, rows=false, effort=None))]
	#[allow(clippy::too_many_arguments)]
	fn play<'py>(
		&self,
		py: Python<'py>,
		weights: PyReadonlyArray1<'py, f32>,
		n: usize,
		seed: u64,
		first: usize,
		explore: f64,
		dollar: f32,
		rows: bool,
		effort: Option<(usize, usize)>,
	) -> PyResult<Bound<'py, PyDict>> {
		let player = Player {
			estimate: estimate(&weights)?,
			dollar,
			effort: effort.map(Effort::new).transpose()?,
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

	/// Raises a poker hand's level in every blind.
	fn level_up(&mut self, hand: usize, by: f64) {
		for g in &mut self.games {
			g.hands.level_up(HandType::ALL[hand], by);
		}
	}

	/// Per blind: ante, chips needed, whether it is a boss, hands and discards at its start, jokers, deck, blind kind,
	/// dollars, and the levels of the poker hands.
	fn table<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
		let rows: Vec<Vec<f64>> = self
			.games
			.iter()
			.map(|g| {
				let mut row = vec![
					f64::from(g.run.ante),
					g.blind.chips,
					f64::from(u8::from(g.blind.is_boss())),
					g.round.hands_left,
					g.round.discards_left,
					g.areas.jokers.len() as f64,
					g.setup.back.index() as f64,
					g.blind.kind.map_or(-1.0, |k| k.index() as f64),
					g.run.dollars,
				];
				row.extend(HandType::ALL.map(|h| g.hands[h].level));
				row
			})
			.collect();
		PyArray2::from_vec2(py, &rows).expect("rows of one length")
	}

	/// Per blind: how many of each joker the build has, then its cards by enhancement and by seal.
	fn builds<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f32>> {
		let rows: Vec<Vec<f32>> = self
			.games
			.iter()
			.map(|g| {
				let mut row = vec![0.0; ALL_JOKERS.len() + Enhancement::ALL.len() + Seal::ALL.len()];
				for c in g.areas.jokers.iter() {
					if let Some(k) = ALL_JOKERS.iter().position(|&j| c.is_active_joker(j)) {
						row[k] += 1.0;
					}
				}
				for c in g.areas.deck.iter().chain(&g.areas.hand.cards) {
					row[ALL_JOKERS.len() + c.enhancement.index()] += 1.0;
					if let Some(k) = Seal::ALL.iter().position(|&s| c.seal == Some(s)) {
						row[ALL_JOKERS.len() + Enhancement::ALL.len() + k] += 1.0;
					}
				}
				row
			})
			.collect();
		PyArray2::from_vec2(py, &rows).expect("rows of one length")
	}
}
