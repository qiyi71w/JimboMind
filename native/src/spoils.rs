//! What moves of a round bring besides clearing the blind, in dollars: cards that pay for being held, discarded or
//! scored, and what hands and discards left over are paid.

use sim::data::{Enhancement, Joker, Seal};
use sim::{CardMask, Game, PlayingCard};

const POSITIONS: usize = CardMask::CAPACITY;
/// What a consumable a card makes is worth.
const CONSUMABLE: f32 = 2.0;

pub struct Spoils {
	/// By hand position: what the card pays at the end of the round while it is held; and all of them together.
	keep: [f32; POSITIONS],
	all: f32,
	/// By hand position: what discarding it pays.
	toss: [f32; POSITIONS],
	/// By hand position: what it pays by chance when it scores, on average.
	chance: [f32; POSITIONS],
	faces: u32,
	/// What discarding three faces at once pays.
	faceless: f32,
	/// What discarding a single card pays.
	single: f32,
	/// What any discard costs.
	discard: f32,
	/// What a card yet to be drawn pays on average for being held.
	pub draw: f32,
	/// What a hand left over pays.
	pub hand: f32,
}

fn bits(mask: u32) -> impl Iterator<Item = usize> {
	let mut left = mask;
	std::iter::from_fn(move || {
		(left != 0).then(|| {
			let i = left.trailing_zeros() as usize;
			left &= left - 1;
			i
		})
	})
}

impl Spoils {
	/// Face-down cards count as cards of the deck.
	pub fn new(g: &Game) -> Spoils {
		let jokers = |j: Joker| g.areas.jokers.iter().filter(|c| c.is_active_joker(j)).count() as f32;
		let made = if g.areas.consumable_room() { CONSUMABLE } else { 0.0 };
		let odds = g.run.probabilities as f32;
		let (mimes, mail, business) = (jokers(Joker::Mime), jokers(Joker::Mail), jokers(Joker::Business));
		let pareidolia = jokers(Joker::Pareidolia) > 0.0;
		let red = |c: &PlayingCard| f32::from(u8::from(c.seal == Some(Seal::Red)));
		let keep = |c: &PlayingCard| {
			if c.core.debuff {
				return 0.0;
			}
			let gold = if c.enhancement == Enhancement::Gold { 3.0 } else { 0.0 };
			let planet = if c.seal == Some(Seal::Blue) { made } else { 0.0 };
			gold * (1.0 + red(c) + mimes) + planet
		};
		let unused = g.round.discards_left as f32;
		let first = g.round.discards_used <= 0.0;
		let mut s = Spoils {
			keep: [0.0; POSITIONS],
			all: 0.0,
			toss: [0.0; POSITIONS],
			chance: [0.0; POSITIONS],
			faces: 0,
			faceless: 5.0 * jokers(Joker::Faceless),
			single: if first { 3.0 * jokers(Joker::Trading) } else { 0.0 },
			discard: g.setup.modifiers.money_per_discard.unwrap_or(0.0) as f32
				+ if first {
					2.0 * unused * jokers(Joker::DelayedGrat)
				} else {
					0.0
				},
			draw: 0.0,
			hand: g.setup.modifiers.money_per_hand.unwrap_or(1.0) as f32,
		};
		let mut unseen = (0.0, 0.0);
		for (i, c) in g.areas.hand.cards.iter().enumerate() {
			if c.core.face_down {
				unseen = (unseen.0 + keep(c), unseen.1 + 1.0);
			} else if i < POSITIONS && !c.core.debuff {
				let purple = if c.seal == Some(Seal::Purple) { made } else { 0.0 };
				let mailed = c.effective_rank() == Some(g.round.mail_rank.rank);
				let face = c.is_face(pareidolia);
				s.keep[i] = keep(c);
				s.toss[i] = purple + if mailed { 5.0 * mail } else { 0.0 };
				s.faces |= u32::from(face) << i;
				let lucky = if c.enhancement == Enhancement::Lucky {
					20.0 / 15.0
				} else {
					0.0
				};
				let paid = lucky + if face { business } else { 0.0 };
				s.chance[i] = paid * odds * (1.0 + red(c));
			}
		}
		let (sum, n) = g.areas.deck.iter().fold(unseen, |(sum, n), c| (sum + keep(c), n + 1.0));
		s.draw = sum / f32::max(n, 1.0);
		s.all = s.keep.iter().sum();
		s
	}

	/// What the cards held pay if they stay to the end of the round, without those at the positions `thrown`.
	pub fn held(&self, thrown: u32) -> f32 {
		self.all - bits(thrown).map(|i| self.keep[i]).sum::<f32>()
	}

	/// What discarding the positions `mask` pays at once.
	pub fn discard(&self, mask: u32) -> f32 {
		let cards: f32 = bits(mask).map(|i| self.toss[i]).sum();
		let faceless = if (mask & self.faces).count_ones() >= 3 {
			self.faceless
		} else {
			0.0
		};
		let single = if mask.count_ones() == 1 { self.single } else { 0.0 };
		cards + faceless + single - self.discard
	}

	/// What the positions `scoring` pay by chance, on average, when they score.
	pub fn play(&self, scoring: u32) -> f32 {
		bits(scoring).map(|i| self.chance[i]).sum()
	}
}
