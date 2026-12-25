//! Plays a blind by arithmetic: exact scores from the engine and sampled futures of what the player cannot see.
//!
//! Every estimate runs on copies of the game whose hidden state (draw order, face-down cards, luck) was resampled
//! first, so a decision depends on what the player sees and on the search seed only.

use rayon::prelude::*;
use sim::actions::forced_mask;
use sim::card::SuitTest;
use sim::data::{Enhancement, HandType, Rank, Suit};
use sim::game::{Phase, Scratch};
use sim::hand_eval::{self, EvalFlags};
use sim::rng::PseudoRandom;
use sim::{Action, CardMask, Game, PlayingCard};

/// Hand positions the search considers; a longer hand's last cards are only ever held.
const WIDTH: usize = 12;
const HANDS: usize = HandType::ALL.len();
const LONGEST: usize = 5;

/// How hard to search, and what a dollar left over is worth beside clearing the blind.
#[derive(Clone, Copy, Debug)]
pub struct Budget {
	/// Worlds the rule of thumb must clear, all of them, for its move to stand unsearched.
	pub sure: usize,
	/// Worlds added and candidates kept, stage by stage.
	pub stages: [(usize, usize); 4],
	pub plays: usize,
	pub discards: usize,
	pub dollar: f64,
	/// Standard errors by which a move must beat the rule of thumb's, over the same worlds, to replace it.
	pub edge: f64,
}

impl Budget {
	/// About `n` times 2,000 rollouts for a decision that needs them.
	pub fn scaled(n: f64, dollar: f64, edge: f64) -> Budget {
		let k = |x: f64| ((x * n).round() as usize).max(4);
		Budget {
			sure: 24,
			stages: [(k(16.0), 12), (k(32.0), 5), (k(80.0), 3), (k(128.0), 1)],
			plays: 20,
			discards: 24,
			dollar,
			edge,
		}
	}
}

/// The chosen selection, whether to play or discard it, and the estimates behind it.
#[derive(Clone, Copy, Debug)]
pub struct Choice {
	pub play: bool,
	pub mask: CardMask,
	/// The estimated chance to clear the blind from here.
	pub clear: f64,
	/// Rollouts spent.
	pub rollouts: usize,
}

#[derive(Default)]
struct Work {
	scratch: Scratch,
	picks: Vec<u32>,
	cores: Vec<Core>,
	order: Vec<usize>,
}

#[derive(Clone, Copy)]
struct Core {
	mask: u32,
	estimate: f64,
}

/// Chance of at least `need` hits in `draws` cards from `n`, of which `hits` are wanted.
fn at_least(n: usize, hits: usize, draws: usize, need: usize) -> f64 {
	if need == 0 {
		return 1.0;
	}
	let draws = draws.min(n);
	if hits < need || draws < need {
		return 0.0;
	}
	if n - hits < draws {
		// Fewer blanks than draws: some hits are certain; count the misses' side exactly.
		let sure = draws - (n - hits);
		if sure >= need {
			return 1.0;
		}
	}
	let blanks = n - hits;
	let choose = |a: usize, b: usize| -> f64 {
		if b > a {
			return 0.0;
		}
		(0..b).fold(1.0, |c, i| c * (a - i) as f64 / (i + 1) as f64)
	};
	let all = choose(n, draws);
	let below: f64 = (0..need).map(|k| choose(hits, k) * choose(blanks, draws - k)).sum();
	(1.0 - below / all).clamp(0.0, 1.0)
}

/// What the unseen cards and the jokers make of each hand: typical scores, taken from the engine.
struct Outlook {
	flags: EvalFlags,
	/// `of_kind[c - 1][r]`: `c` cards of rank `r` (2 to 14).
	of_kind: [[f64; 15]; 4],
	flush: [f64; 4],
	straight: f64,
	two_pair: f64,
	full_house: f64,
}

fn suit_of(c: &PlayingCard, smeared: bool, s: Suit) -> bool {
	c.is_suit(s, SuitTest::Flush, smeared)
}

impl Outlook {
	fn new(g: &Game, luck: &PseudoRandom, scratch: &mut Scratch) -> Outlook {
		let flags = g.areas.eval_flags();
		let hand = &g.areas.hand.cards;
		let next = g.areas.last_id + 1;
		let mut score = |cards: &[(Suit, Rank)]| -> f64 {
			let mut best = 0.0f64;
			for fill in [false, true] {
				let c = scratch.copy(g, luck);
				let mut held: Vec<PlayingCard> = cards
					.iter()
					.enumerate()
					.map(|(i, &(s, r))| PlayingCard::new(next + i as u32, s, r))
					.collect();
				held.extend(hand.iter().take(hand.len().saturating_sub(cards.len())).copied());
				for h in &mut held[cards.len()..] {
					h.forced = sim::Forced::No;
				}
				let n = if fill { LONGEST.min(held.len()) } else { cards.len() };
				c.areas.hand.cards = held;
				best = best.max(c.preview_play(CardMask::first(n)).unwrap_or(0.0));
				if n == LONGEST {
					break;
				}
			}
			best
		};
		use Suit::{Clubs, Diamonds, Hearts, Spades};
		let four = [Spades, Hearts, Clubs, Diamonds];
		let mut of_kind = [[0.0; 15]; 4];
		for r in Rank::ALL {
			let cards = four.map(|s| (s, r));
			for c in 1..=4 {
				of_kind[c - 1][usize::from(r.id())] = score(&cards[..c]);
			}
		}
		let spread = [Rank::King, Rank::Ten, Rank::Eight, Rank::Six, Rank::Three];
		let flush = four.map(|s| score(&spread.map(|r| (s, r))));
		let run = [Rank::Ten, Rank::Nine, Rank::Eight, Rank::Seven, Rank::Six];
		let mixed = [Spades, Hearts, Clubs, Diamonds, Spades];
		let straight = score(&std::array::from_fn::<_, 5, _>(|i| (mixed[i], run[i])));
		let two_pair = score(&[
			(Spades, Rank::Ten),
			(Hearts, Rank::Ten),
			(Clubs, Rank::Seven),
			(Diamonds, Rank::Seven),
		]);
		let full_house = score(&[
			(Spades, Rank::Ten),
			(Hearts, Rank::Ten),
			(Clubs, Rank::Ten),
			(Diamonds, Rank::Seven),
			(Spades, Rank::Seven),
		]);
		Outlook {
			flags,
			of_kind,
			flush,
			straight,
			two_pair,
			full_house,
		}
	}
}

/// Rank and suit counts of a set of cards.
#[derive(Clone, Copy, Default)]
struct Counts {
	n: usize,
	rank: [u8; 15],
	suit: [u8; 4],
}

impl Counts {
	fn add(&mut self, c: &PlayingCard, smeared: bool) {
		self.n += 1;
		if let Some(r) = c.effective_rank() {
			self.rank[usize::from(r.id())] += 1;
		}
		for (k, s) in Suit::ALL.into_iter().enumerate() {
			self.suit[k] += u8::from(suit_of(c, smeared, s));
		}
	}

	fn of<'a>(cards: impl Iterator<Item = &'a PlayingCard>, smeared: bool) -> Counts {
		let mut t = Counts::default();
		cards.for_each(|c| t.add(c, smeared));
		t
	}
}

/// The score to expect of the best play after holding `held` and drawing `draws` cards from the `deck`: the hands
/// still in reach, best first, each reached with its own chance, none worth more than `cap`.
fn prospect(o: &Outlook, held: &Counts, deck: &Counts, draws: usize, cap: f64) -> f64 {
	let n = deck.n;
	let mut goals = [(0.0f64, 0.0f64); 48];
	let mut k = 0;
	let mut goal = |value: f64, chance: f64| {
		if chance > 0.0 && k < goals.len() {
			goals[k] = (value.min(cap), chance);
			k += 1;
		}
	};
	let need = if o.flags.four_fingers { 4 } else { 5 };
	for s in 0..4 {
		let have = usize::from(held.suit[s]).min(need);
		if have + draws >= need {
			goal(o.flush[s], at_least(n, usize::from(deck.suit[s]), draws, need - have));
		}
	}
	// Straights: windows of five ranks, the Ace low or high.
	for low in 1..=10usize {
		let ranks: [usize; 5] = std::array::from_fn(|i| if low + i == 1 { 14 } else { low + i });
		let (mut out, mut missing) = ([0usize; 5], 0);
		for r in ranks {
			if held.rank[r] == 0 {
				out[missing] = usize::from(deck.rank[r]);
				missing += 1;
			}
		}
		let missing = missing.saturating_sub(5 - need);
		let chance = match missing {
			0 => 1.0,
			1 => at_least(n, out[0], draws, 1),
			2 => {
				let none = |hits: usize| 1.0 - at_least(n, hits, draws, 1);
				(1.0 - none(out[0]) - none(out[1]) + none(out[0] + out[1])).max(0.0)
			}
			_ => 0.0,
		};
		goal(o.straight, chance);
	}
	let (mut pairs, mut singles, mut top) = ([0usize; 6], 0usize, 0usize);
	let mut np = 0;
	for r in 2..15usize {
		let c = usize::from(held.rank[r]);
		let left = usize::from(deck.rank[r]);
		if c == 0 {
			continue;
		}
		top = r;
		for want in (c.max(2))..=4 {
			goal(o.of_kind[want - 1][r], at_least(n, left, draws, want - c));
		}
		if c >= 2 && np < pairs.len() {
			pairs[np] = r;
			np += 1;
		} else {
			singles += left;
		}
	}
	if np >= 2 {
		goal(o.two_pair, 1.0);
		let outs: usize = pairs[..np].iter().map(|&r| usize::from(deck.rank[r])).sum();
		let made = pairs[..np].iter().any(|&r| held.rank[r] >= 3);
		goal(o.full_house, if made { 1.0 } else { at_least(n, outs, draws, 1) });
	} else if np == 1 {
		goal(o.two_pair, at_least(n, singles, draws, 1));
		if held.rank[pairs[0]] >= 3 {
			goal(o.full_house, at_least(n, singles, draws, 1));
		}
	}
	goal(o.of_kind[0][top.max(9)], 1.0);
	let goals = &mut goals[..k];
	goals.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
	let (mut value, mut left) = (0.0, 1.0);
	for &(v, p) in goals.iter() {
		value += left * p * v;
		left *= 1.0 - p;
		if left < 1e-3 {
			break;
		}
	}
	value
}

/// Every selection of one to five of the first [`WIDTH`] cards that holds the forced ones.
fn selections(g: &Game, out: &mut Vec<u32>) {
	out.clear();
	let n = g.areas.hand.cards.len().min(WIDTH);
	let forced = forced_mask(&g.areas.hand.cards).map_or(0, CardMask::bits);
	for m in 1u32..1 << n {
		if m.count_ones() as usize <= LONGEST && m & forced == forced {
			out.push(m);
		}
	}
	if out.is_empty() && forced != 0 {
		out.push(forced);
	}
}

/// The best two selections of each poker hand by level and card chips, without cards that do not score.
fn cores(g: &Game, picks: &[u32], out: &mut Vec<Core>) {
	let hand = &g.areas.hand.cards;
	let flags = g.areas.eval_flags();
	let forced = forced_mask(hand).map_or(0, CardMask::bits);
	let mut best = [[(-1.0f64, 0u32); 2]; HANDS];
	for &m in picks {
		let mut cards = [&hand[0]; LONGEST];
		let mut k = 0;
		let mut bits = m;
		let mut place = [0u32; LONGEST];
		while bits != 0 && k < LONGEST {
			let i = bits.trailing_zeros();
			cards[k] = &hand[i as usize];
			place[k] = i;
			k += 1;
			bits &= bits - 1;
		}
		let Some(top) = hand_eval::evaluate(&cards[..k], flags).top else {
			continue;
		};
		let idle = (0..k).any(|j| top.mask >> j & 1 == 0 && forced >> place[j] & 1 == 0);
		if idle {
			continue;
		}
		let level = &g.hands[top.hand];
		let chips: f64 = level.chips + cards[..k].iter().map(|c| c.chip_bonus()).sum::<f64>();
		let slot = &mut best[top.hand.index()];
		let e = (chips * level.mult, m);
		if e.0 > slot[0].0 {
			slot[1] = slot[0];
			slot[0] = e;
		} else if e.0 > slot[1].0 {
			slot[1] = e;
		}
	}
	out.clear();
	for slot in best {
		for (estimate, mask) in slot {
			if mask != 0 {
				out.push(Core { mask, estimate });
			}
		}
	}
	out.sort_unstable_by(|a, b| b.estimate.total_cmp(&a.estimate));
}

/// Hand positions from the least to the most worth holding.
fn junk(g: &Game, order: &mut Vec<usize>) {
	let hand = &g.areas.hand.cards;
	let smeared = g.areas.eval_flags().smeared;
	let all = Counts::of(hand.iter(), smeared);
	let worth = |c: &PlayingCard| -> f64 {
		let same = c.effective_rank().map_or(0, |r| all.rank[usize::from(r.id())]);
		let suit = Suit::ALL
			.into_iter()
			.enumerate()
			.filter(|&(_, s)| suit_of(c, smeared, s))
			.map(|(k, _)| all.suit[k])
			.max()
			.unwrap_or(0);
		let held = matches!(c.enhancement, Enhancement::Steel | Enhancement::Gold);
		3.0 * f64::from(same.saturating_sub(1))
			+ match suit {
				0..=2 => 0.0,
				3 => 0.6,
				_ => 2.0,
			} + c.chip_bonus() / 20.0
			+ if held { 2.0 } else { 0.0 }
	};
	order.clear();
	order.extend(0..hand.len().min(WIDTH));
	order.sort_by(|&a, &b| worth(&hand[a]).total_cmp(&worth(&hand[b])));
}

/// `mask` with the least useful other cards added, up to five.
fn filled(mask: u32, order: &[usize]) -> u32 {
	let mut m = mask;
	for &i in order {
		if m.count_ones() as usize >= LONGEST {
			break;
		}
		m |= 1 << i;
	}
	m
}

fn score(g: &Game, luck: &PseudoRandom, scratch: &mut Scratch, mask: u32) -> f64 {
	scratch
		.copy(g, luck)
		.preview_play(CardMask::from_bits(mask))
		.unwrap_or(-1.0)
}

/// The highest-scoring play among the best cores, alone and with idle cards thrown along.
fn best_play(g: &Game, luck: &PseudoRandom, w: &mut Work) -> (u32, f64) {
	let Work {
		scratch,
		picks,
		cores: found,
		order,
	} = w;
	selections(g, picks);
	cores(g, picks, found);
	junk(g, order);
	let mut best = (picks.first().copied().unwrap_or(0), -1.0f64);
	for c in found.iter().take(6) {
		let alone = score(g, luck, scratch, c.mask);
		let full = filled(c.mask, order);
		let with = if full == c.mask {
			alone
		} else {
			score(g, luck, scratch, full)
		};
		let (m, s) = if with >= alone * 0.999 {
			(full, with)
		} else {
			(c.mask, alone)
		};
		if s > best.1 {
			best = (m, s);
		}
	}
	best
}

/// The rollout's discard: what to hold for the hand most worth chasing.
fn chase(g: &Game, o: &Outlook, play: u32, need: f64, order: &[usize]) -> (u32, f64) {
	let hand = &g.areas.hand.cards;
	let n = hand.len().min(WIDTH);
	let smeared = o.flags.smeared;
	let deck = Counts::of(g.areas.deck.iter(), smeared);
	let forced = forced_mask(hand).map_or(0, CardMask::bits);
	let mut best = (0u32, -1.0f64);
	let mut consider = |hold: u32| {
		let mut out = forced;
		for &i in order {
			if out.count_ones() as usize >= LONGEST {
				break;
			}
			if hold >> i & 1 == 0 {
				out |= 1 << i;
			}
		}
		if out == 0 {
			return;
		}
		let kept = Counts::of((0..n).filter(|&i| out >> i & 1 == 0).map(|i| &hand[i]), smeared);
		let v = prospect(o, &kept, &deck, out.count_ones() as usize, need);
		if v > best.1 {
			best = (out, v);
		}
	};
	consider(play);
	let mask_of =
		|f: &dyn Fn(&PlayingCard) -> bool| -> u32 { (0..n).filter(|&i| f(&hand[i])).fold(0, |m, i| m | 1 << i) };
	for s in Suit::ALL {
		let m = mask_of(&|c| suit_of(c, smeared, s));
		if m.count_ones() >= 3 {
			consider(m);
		}
	}
	let all = Counts::of(hand[..n].iter(), smeared);
	let count = |c: &PlayingCard| c.effective_rank().map_or(0, |r| all.rank[usize::from(r.id())]);
	consider(mask_of(&|c| count(c) >= 2));
	let most = hand[..n].iter().map(count).max().unwrap_or(0);
	if most >= 2 {
		consider(mask_of(&|c| count(c) == most));
	}
	for low in 1..=10u8 {
		let mut seen = 0u16;
		let mut m = 0u32;
		for (i, c) in hand[..n].iter().enumerate() {
			let Some(r) = c.effective_rank() else { continue };
			let id = if low == 1 && r == Rank::Ace { 1 } else { r.id() };
			if (low..low + 5).contains(&id) && seen >> id & 1 == 0 {
				seen |= 1 << id;
				m |= 1 << i;
			}
		}
		if seen.count_ones() >= 3 {
			consider(m);
		}
	}
	best
}

/// Plays the blind out by the rules of thumb above. `luck` stands in for the chance effects when plays are compared.
fn finish(g: &mut Game, luck: &PseudoRandom, o: &Outlook, w: &mut Work) {
	for _ in 0..32 {
		if g.flow.phase != Phase::Round {
			return;
		}
		let (play, mask) = rule(g, luck, o, w);
		if g.step(action(play, mask)).is_err() {
			return;
		}
	}
}

fn action(play: bool, mask: u32) -> Action {
	let mask = CardMask::from_bits(mask);
	if play {
		Action::Play(mask)
	} else {
		Action::Discard(mask)
	}
}

/// The rule of thumb: the best play when it clears the blind or nothing better is in reach, else the discard with
/// the best prospects.
fn rule(g: &Game, luck: &PseudoRandom, o: &Outlook, w: &mut Work) -> (bool, u32) {
	let need = g.blind.chips - g.round.chips;
	let (play, s) = best_play(g, luck, w);
	if s < need && g.round.discards_left > 0.0 {
		let (out, v) = chase(g, o, play, need, &w.order);
		if out != 0 && v > 1.05 * s {
			return (false, out);
		}
	}
	(true, play)
}

/// What the blind's end is worth: cleared counts 1, a dollar in hand or in the payout `dollar`; a loss keeps a trace
/// of the chips scored so that hopeless positions still play on.
fn worth(g: &Game, dollar: f64) -> (bool, f64) {
	match g.flow.phase {
		Phase::Round | Phase::GameOver => {
			let share = (g.round.chips / g.blind.chips.max(1.0)).clamp(0.0, 1.0);
			(false, 0.01 * share)
		}
		_ => (true, 1.0 + dollar * (g.run.dollars + g.round.cash_out)),
	}
}

struct Candidate {
	play: bool,
	mask: u32,
	/// The worth of the blind's end in each world, and the worlds that cleared it.
	ends: Vec<f32>,
	clears: usize,
}

impl Candidate {
	fn new(play: bool, mask: u32) -> Candidate {
		Candidate {
			play,
			mask,
			ends: Vec::new(),
			clears: 0,
		}
	}

	fn mean(&self) -> f64 {
		self.ends.iter().map(|&v| f64::from(v)).sum::<f64>() / self.ends.len() as f64
	}

	/// How far this move beats `other` over the worlds both were tried in, less `edge` standard errors.
	fn lead(&self, other: &Candidate, edge: f64) -> f64 {
		let n = self.ends.len().min(other.ends.len());
		let diff = |k: usize| f64::from(self.ends[k]) - f64::from(other.ends[k]);
		let mean = (0..n).map(diff).sum::<f64>() / n as f64;
		let var = (0..n).map(|k| (diff(k) - mean).powi(2)).sum::<f64>() / (n as f64 - 1.0).max(1.0);
		mean - edge * (var / n as f64).sqrt()
	}
}

/// The selections worth trying: strong plays (with the idle cards that leave the best hand behind) and the discards
/// with the best prospects.
fn candidates(g: &Game, luck: &PseudoRandom, o: &Outlook, b: &Budget, w: &mut Work) -> Vec<Candidate> {
	let need = g.blind.chips - g.round.chips;
	let hand = &g.areas.hand.cards;
	let n = hand.len().min(WIDTH);
	let smeared = o.flags.smeared;
	let deck = Counts::of(g.areas.deck.iter(), smeared);
	let Work {
		scratch,
		picks,
		cores: found,
		order,
	} = w;
	selections(g, picks);
	cores(g, picks, found);
	junk(g, order);
	let left = |out: u32| {
		let kept = Counts::of((0..n).filter(|&i| out >> i & 1 == 0).map(|i| &hand[i]), smeared);
		prospect(o, &kept, &deck, out.count_ones() as usize, need)
	};
	let mut plays: Vec<(f64, u32)> = Vec::new();
	for c in found.iter().take(8) {
		let s = score(g, luck, scratch, c.mask);
		plays.push((s, c.mask));
		let mut with: Vec<(f64, u32)> = picks
			.iter()
			.filter(|&&m| m & c.mask == c.mask && m != c.mask)
			.map(|&m| (left(m), m))
			.collect();
		with.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
		plays.extend(with.iter().take(2).map(|&(_, m)| (score(g, luck, scratch, m), m)));
	}
	plays.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
	plays.dedup_by_key(|p| p.1);
	plays.truncate(b.plays);
	let mut out: Vec<(bool, u32)> = plays.iter().map(|&(_, m)| (true, m)).collect();
	if g.round.discards_left > 0.0 {
		let mut hold: Vec<(f64, u32)> = picks.iter().map(|&m| (left(m), m)).collect();
		hold.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
		out.extend(hold.iter().take(b.discards).map(|&(_, m)| (false, m)));
	} else if g.round.hands_left > 1.0 {
		// Without discards a weak play can still swap cards.
		let mut hold: Vec<(f64, u32)> = picks.iter().map(|&m| (left(m), m)).collect();
		hold.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
		out.extend(hold.iter().take(6).map(|&(_, m)| (true, m)));
	}
	out.sort_unstable();
	out.dedup();
	out.into_iter().map(|(play, mask)| Candidate::new(play, mask)).collect()
}

/// The move that clears the blind most often over sampled futures: the rule of thumb's, unless another one beats it
/// by more than chance over the same futures.
pub fn decide(g: &Game, seed: u64, b: &Budget) -> Choice {
	let world = |k: usize| {
		let mut c = g.clone();
		c.resample_hidden(&format!("w{seed:x}.{k}"));
		(c, PseudoRandom::new_untraced(&format!("l{seed:x}.{k}")))
	};
	let first = world(0);
	let mut w = Work::default();
	let outlook = Outlook::new(&first.0, &first.1, &mut w.scratch);
	let (play, mask) = rule(&first.0, &first.1, &outlook, &mut w);
	let mut pool = vec![Candidate::new(play, mask)];
	let mut worlds: Vec<(Game, PseudoRandom)> = (0..b.sure).into_par_iter().map(world).collect();
	let mut spent = 0;
	let mut extend = |pool: &mut [Candidate], worlds: &[(Game, PseudoRandom)]| {
		spent += pool.iter().map(|c| worlds.len() - c.ends.len()).sum::<usize>();
		pool.par_iter_mut().for_each_init(
			|| (Work::default(), None::<Game>),
			|(w, copy), c| {
				for (start, chance) in &worlds[c.ends.len()..] {
					let game = copy.get_or_insert_with(|| start.clone());
					game.clone_from(start);
					let end = if game.step(action(c.play, c.mask)).is_ok() {
						finish(game, chance, &outlook, w);
						worth(game, b.dollar)
					} else {
						(false, -1.0)
					};
					c.clears += usize::from(end.0);
					c.ends.push(end.1 as f32);
				}
			},
		);
	};
	extend(&mut pool, &worlds);
	if pool[0].clears < b.sure {
		let mine = (play, mask);
		let rivals = candidates(&first.0, &first.1, &outlook, b, &mut w);
		pool.extend(rivals.into_iter().filter(|c| (c.play, c.mask) != mine));
		let mut seen = 0;
		for (add, keep) in b.stages {
			seen += add;
			if worlds.len() < seen {
				let more: Vec<_> = (worlds.len()..seen).into_par_iter().map(world).collect();
				worlds.extend(more);
			}
			extend(&mut pool[1..], &worlds[..seen]);
			pool[1..].sort_by(|x, y| y.mean().total_cmp(&x.mean()));
			pool.truncate(1 + keep);
		}
		extend(&mut pool[..1], &worlds);
	}
	let best = pool[1..]
		.iter()
		.map(|c| (c.lead(&pool[0], b.edge), c))
		.filter(|(lead, _)| *lead > 0.0)
		.max_by(|x, y| x.0.total_cmp(&y.0))
		.map_or(&pool[0], |(_, c)| c);
	Choice {
		play: best.play,
		mask: CardMask::from_bits(best.mask),
		clear: best.clears as f64 / best.ends.len() as f64,
		rollouts: spent,
	}
}

/// One playout by the rules of thumb alone, from `g` itself (for measuring them).
pub fn thumb(g: &mut Game, seed: u64) {
	let luck = PseudoRandom::new_untraced(&format!("t{seed:x}"));
	let mut w = Work::default();
	let mut view = g.clone();
	view.resample_hidden(&format!("t{seed:x}"));
	let o = Outlook::new(&view, &luck, &mut w.scratch);
	finish(g, &luck, &o, &mut w);
}

#[cfg(test)]
mod tests {
	use super::*;
	use sim::Stake;
	use sim::data::Back;

	#[test]
	fn hypergeometric_tail() {
		assert!((at_least(44, 9, 5, 1) - 0.7010).abs() < 1e-3);
		assert_eq!(at_least(10, 3, 5, 0), 1.0);
		assert_eq!(at_least(10, 0, 5, 1), 0.0);
		assert_eq!(at_least(5, 3, 5, 3), 1.0);
	}

	#[test]
	fn a_decision_ignores_the_hidden_order() {
		let mut g = Game::new_run("SOLVER1", Back::Black, Stake::try_from(8).unwrap());
		g.step(Action::SelectBlind).unwrap();
		let b = Budget::scaled(0.25, 0.002, 1.0);
		let base = decide(&g, 7, &b);
		for k in 0..4 {
			let mut other = g.clone();
			other.resample_hidden(&format!("other{k}"));
			let c = decide(&other, 7, &b);
			assert_eq!((c.play, c.mask), (base.play, base.mask));
		}
	}
}
