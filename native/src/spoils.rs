//! What moves of a round bring besides clearing the blind, in dollars: cards that pay for being held, discarded or
//! scored, and what hands and discards left over are paid.

use sim::card::Card;
use sim::data::{Enhancement, Joker, Seal};
use sim::{CardMask, Game, PlayingCard};

use crate::odds::undrawn;

const POSITIONS: usize = CardMask::CAPACITY;
/// What a consumable a card makes is worth.
const CONSUMABLE: f32 = 2.0;

pub struct Spoils {
	/// By hand position: what the card pays at the end of the round while it is held; and all of them together.
	keep: [f32; POSITIONS],
	all: f32,
	/// By hand position: what discarding it pays.
	toss: [f32; POSITIONS],
	/// By hand position: what it pays by chance when it scores once, on average, and how often it scores.
	chance: [(f32, f32); POSITIONS],
	/// How often more the first card that scores does.
	first: f32,
	faces: u32,
	/// The hand positions of the rank that Mail-In Rebate pays for this round, and how many of these jokers there are.
	mailed: u32,
	mail: f32,
	/// How many jokers pay for three faces discarded at once.
	faceless: f32,
	/// How many copy others: all of them are put where they copy one that pays, Mail-In Rebate if it does.
	copiers: f32,
	/// What discarding a single card pays.
	single: f32,
	/// What any discard costs.
	discard: f32,
	/// What a card yet to be drawn pays on average for being held.
	pub draw: f32,
	/// What a hand left over pays.
	pub hand: f32,
	/// How often more cards held for the end of the round do what they do.
	pub mimes: f32,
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

/// The joker `jokers[at]` works as: Blueprint and Brainstorm as the one they copy.
fn works_as(jokers: &[Card], mut at: usize) -> Option<Joker> {
	for _ in 0..=jokers.len() {
		let card = jokers.get(at).filter(|c| !c.core.debuff)?;
		let next = match card.joker()? {
			Joker::Blueprint => at + 1,
			Joker::Brainstorm => 0,
			joker => return Some(joker),
		};
		if next == at {
			return None;
		}
		at = next;
	}
	None
}

impl Spoils {
	/// Face-down cards count as cards of the deck.
	pub fn new(g: &Game) -> Spoils {
		let held = &g.areas.jokers;
		let jokers = |j: Joker| (0..held.len()).filter(|&i| works_as(held, i) == Some(j)).count() as f32;
		// Those that cannot be copied.
		let own = |j: Joker| held.iter().filter(|c| c.is_active_joker(j)).count() as f32;
		let made = if g.areas.consumable_room() { CONSUMABLE } else { 0.0 };
		let odds = g.run.probabilities as f32;
		let copiers = if held.iter().any(|c| c.core.face_down) { 0.0 } else { own(Joker::Blueprint) + own(Joker::Brainstorm) };
		let (mimes, business) = (jokers(Joker::Mime), jokers(Joker::Business));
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
		let last = g.round.hands_left <= 1.0;
		let every = jokers(Joker::Selzer) + if last { jokers(Joker::Dusk) } else { 0.0 };
		let (hacks, socks) = (jokers(Joker::Hack), jokers(Joker::SockAndBuskin));
		let mut s = Spoils {
			keep: [0.0; POSITIONS],
			all: 0.0,
			toss: [0.0; POSITIONS],
			chance: [(0.0, 1.0); POSITIONS],
			first: 2.0 * jokers(Joker::HangingChad),
			faces: 0,
			mailed: 0,
			mail: own(Joker::Mail),
			faceless: own(Joker::Faceless),
			copiers,
			single: if first { 3.0 * own(Joker::Trading) } else { 0.0 },
			discard: g.setup.modifiers.money_per_discard.unwrap_or(0.0) as f32
				+ if first {
					2.0 * unused * own(Joker::DelayedGrat)
				} else {
					0.0
				},
			draw: 0.0,
			hand: g.setup.modifiers.money_per_hand.unwrap_or(1.0) as f32,
			mimes,
		};
		let (mut unseen, mut beyond) = ((0.0, 0.0), 0.0);
		for (i, c) in g.areas.hand.cards.iter().enumerate() {
			if c.core.face_down {
				unseen = (unseen.0 + keep(c), unseen.1 + 1.0);
			} else if i < POSITIONS && !c.core.debuff {
				let mailed = c.effective_rank() == Some(g.round.mail_rank.rank);
				let face = c.is_face(pareidolia);
				s.keep[i] = keep(c);
				s.toss[i] = if c.seal == Some(Seal::Purple) { made } else { 0.0 };
				s.mailed |= u32::from(mailed) << i;
				s.faces |= u32::from(face) << i;
				let lucky = if c.enhancement == Enhancement::Lucky {
					20.0 / 15.0
				} else {
					0.0
				};
				let low = c.effective_rank().is_some_and(|r| r.id() <= 5);
				let again = red(c) + every + if face { socks } else { 0.0 } + if low { hacks } else { 0.0 };
				s.chance[i] = (odds * (lucky + if face { business } else { 0.0 }), 1.0 + again);
			} else if i >= POSITIONS {
				// No move takes it.
				beyond += keep(c);
			}
		}
		let (sum, n) = undrawn(g).fold(unseen, |(sum, n), c| (sum + keep(c), n + 1.0));
		s.draw = sum / f32::max(n, 1.0);
		s.all = s.keep.iter().sum::<f32>() + beyond;
		s
	}

	/// What the cards held pay if they stay to the end of the round, without those at the positions `thrown`.
	pub fn held(&self, thrown: u32) -> f32 {
		self.all - bits(thrown).map(|i| self.keep[i]).sum::<f32>()
	}

	/// What discarding the positions `mask` pays at once.
	pub fn discard(&self, mask: u32) -> f32 {
		let cards: f32 = bits(mask).map(|i| self.toss[i]).sum();
		let mail = if self.mail > 0.0 { 5.0 * (mask & self.mailed).count_ones() as f32 } else { 0.0 };
		let faceless = if self.faceless > 0.0 && (mask & self.faces).count_ones() >= 3 { 5.0 } else { 0.0 };
		let copied = if mail > 0.0 { mail } else { faceless };
		let single = if mask.count_ones() == 1 { self.single } else { 0.0 };
		cards + mail * self.mail + faceless * self.faceless + copied * self.copiers + single - self.discard
	}

	/// What the positions `scoring` pay by chance, on average, when they score.
	pub fn play(&self, scoring: u32) -> f32 {
		let first = bits(scoring).next().map_or(0.0, |i| self.first * self.chance[i].0);
		first + bits(scoring).map(|i| self.chance[i].0 * self.chance[i].1).sum::<f32>()
	}
}
