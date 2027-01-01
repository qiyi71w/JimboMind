//! The fast in-round player. A small network estimates the chance to clear the blind from what a move leaves behind:
//! the cards held, the hands and discards left, the chips still needed, all measured against what each poker hand
//! typically scores with the run's own cards and jokers. The player makes the move with the best estimate; the
//! estimate is learned from the player's own blinds.

use std::sync::LazyLock;

use sim::actions::forced_mask;
use sim::card::{AnyCard, Card, CardLike, Forced, SuitTest};
use sim::data::{Back, BlindKind, Edition, Enhancement, HandSet, HandType, HandType as H, Joker, Rank, Seal, Suit};
use sim::game::{Phase, Scratch};
use sim::hand_eval::{self, EvalFlags, PokerHands};
use sim::rng::{PseudoRandom, Xorshift, splitmix64};
use sim::{Action, ActionError, CardMask, Game, PlayingCard};

use crate::search::Effort;
use crate::scoring::{Effect, Numbers, Shell, Slate, Table, black};
use crate::spoils::Spoils;
use crate::strategy::{PLACES, place, turn};

/// Hand positions the player considers; a longer hand's last cards are only ever held.
const WIDTH: usize = 13;
/// The most hand positions a move can name.
const POSITIONS: usize = CardMask::CAPACITY;
const LONGEST: usize = 5;
const KINDS: usize = HandType::ALL.len();

/// Shares of the chips still needed that the next play may reach.
const SHARES: Lane = [1.0, 0.7, 0.5, 0.35, 0.25, 0.17, 0.1, 0.05];
type Lane = [f32; 8];
/// One [`Lane`] for the next draw, one for every draw the discards left allow.
type Reach = [Lane; 2];

const BOSSES: usize = 14;
/// Inputs of the estimate, see [`Position::row`].
pub const FEATURES: usize = 88;
/// The inputs that differ between hands of a decision with the same hands, discards and chips left.
const OWN: [usize; 32] = [
	11, 12, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65,
	66, 83, 84,
];
pub const HIDDEN: [usize; 2] = [96, 48];
pub type Row = [f32; FEATURES];

/// Hypergeometric tails: the chance of at least `need` (0 to 5) hits when `draws` cards come from `n`, `hits` of them
/// wanted.
struct Tails(Vec<[[f32; LONGEST + 1]; Tails::HITS + 1]>);

impl Tails {
	const CARDS: usize = 96;
	const DRAWS: usize = 28;
	const HITS: usize = 26;

	fn new() -> Tails {
		let ln: Vec<f64> = (0..=Tails::CARDS)
			.scan(0.0, |sum, k| {
				*sum += (k.max(1) as f64).ln();
				Some(*sum)
			})
			.collect();
		let choose = |a: usize, b: usize| ln[a] - ln[b] - ln[a - b];
		let mut table = vec![[[0.0; LONGEST + 1]; Tails::HITS + 1]; (Tails::CARDS + 1) * (Tails::DRAWS + 1)];
		for n in 0..=Tails::CARDS {
			for draws in 0..=Tails::DRAWS {
				for hits in 0..=Tails::HITS {
					let (h, d) = (hits.min(n), draws.min(n));
					let row = &mut table[n * (Tails::DRAWS + 1) + draws][hits];
					let mut below = 0.0;
					row[0] = 1.0;
					for k in 0..LONGEST {
						if k <= h && k <= d && d - k <= n - h {
							below += (choose(h, k) + choose(n - h, d - k) - choose(n, d)).exp();
						}
						row[k + 1] = (1.0 - below).clamp(0.0, 1.0) as f32;
					}
				}
			}
		}
		Tails(table)
	}

	fn of(n: usize, draws: usize) -> &'static [[f32; LONGEST + 1]; Tails::HITS + 1] {
		static TAILS: LazyLock<Tails> = LazyLock::new(Tails::new);
		&TAILS.0[n.min(Tails::CARDS) * (Tails::DRAWS + 1) + draws.min(Tails::DRAWS)]
	}
}

/// What each poker hand typically scores now: the engine's own score for average cards of the deck and hand.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Typical {
	flags: EvalFlags,
	/// `of_kind[c - 1][r]`: `c` cards of rank `r` (2 to 14).
	of_kind: [[f32; 15]; 4],
	flush: [f32; 4],
	straight: f32,
	two_pair: f32,
	full_house: f32,
	/// Binary logarithms of what a pair scores on the last hand, and with no discards left, against now.
	last: f32,
	dry: f32,
}

/// Whether money counts for the score of a play.
fn rich(g: &Game) -> bool {
	g.areas.jokers.iter().any(|c| c.is_active_joker(Joker::Bull) || c.is_active_joker(Joker::Bootstraps))
}

/// Jokers that look at the suit of a scoring card.
const COUNT_SUITS: [Joker; 11] = {
	use Joker as J;
	[
		J::GreedyJoker,
		J::LustyJoker,
		J::WrathfulJoker,
		J::GluttenousJoker,
		J::OnyxAgate,
		J::Arrowhead,
		J::Bloodstone,
		J::Ancient,
		J::Idol,
		J::FlowerPot,
		J::SeeingDouble,
	]
};

/// Turns that give every card of a straight its due where its ranks have up to six cards each, and nearly so where they have more.
const TURNS: usize = 60;

/// The least number that both `a` and `b` divide.
fn multiple(a: usize, b: usize) -> usize {
	let (mut x, mut y) = (a, b);
	while y > 0 {
		(x, y) = (y, x % y);
	}
	a / x * b
}

/// What a card is to the plays it can be part of.
struct Part {
	/// Whether it multiplies, so that it is played late, and what else tells it from others of its rank where it scores.
	late: (bool, u64),
	/// The suits it can be of for a flush, a bit each.
	suits: u8,
	face: bool,
	/// What it does as it scores, and the money it pays: as the first card, as the first face card, a bit each.
	does: [(Effect, f64); 4],
}

/// The cards that a build is made of, by all that the player can tell them by.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Cards {
	deck: Vec<u64>,
	held: Vec<u64>,
}

impl Cards {
	/// Has it be those of `g`, as they lie.
	pub fn set(&mut self, g: &Game) {
		// The last bits are the number the game knows a card by.
		let look = |c: &PlayingCard| looks(c) >> 24;
		self.deck.clear();
		self.deck.extend(g.areas.deck.iter().map(look));
		self.held.clear();
		self.held.extend(g.areas.hand.cards.iter().map(look));
	}
}

/// What is known of a game like another.
#[derive(Clone, Copy)]
pub enum Near<'k> {
	/// The scores, if all is the same that they count.
	Same(&'k Typical),
	/// Those before the level of this hand changed, and nothing else.
	Level(&'k Typical, HandType),
}

impl Typical {
	/// `g` with its hidden state as the player may assume it: a face-down card counts as the card it stands for there.
	pub fn new(g: &Game, luck: &PseudoRandom, scratch: &mut Scratch) -> Typical {
		Typical::work_out(g, luck, scratch, None)
	}

	/// The same from what is `known` of a game like it.
	///
	/// Cards of a rank or a suit that differ in more than that all count alike: what is told of a card must not hang on where it
	/// lies among them. Chance effects bring what they do on average, and so do the cards held where no round is at play yet.
	pub fn work_out<'g>(
		g: &'g Game,
		luck: &PseudoRandom,
		scratch: &mut Scratch,
		known: Option<Near<'_>>,
	) -> Typical {
		if let Some(Near::Same(t)) = known {
			return *t;
		}
		let flags = g.areas.eval_flags();
		let between = !g.round.facing_blind;
		// By rank and looks, so that the draw order plays no part; stones come first.
		let drawn = &g.areas.hand.cards;
		let mut keyed: Vec<_> = undrawn(g).chain(drawn).map(|c| (c.effective_rank(), looks(c), c)).collect();
		keyed.sort_unstable_by_key(|k| (k.0, k.1));
		let pool: Vec<&'g PlayingCard> = keyed.into_iter().map(|k| k.2).collect();
		let held_any = |jokers: &[Joker]| g.areas.jokers.iter().any(|c| jokers.iter().any(|&j| c.is_active_joker(j)));
		let fill = g.blind.active(BlindKind::Psychic) || held_any(&[Joker::Splash]);
		let table = Table::new(g, &[], luck, true).on_average(!between).for_later();
		let mut slate = Slate::default();
		let size = if between { g.areas.hand.limit.limit.max(0.0) as usize } else { drawn.len() };
		// The Hook takes two of the cards held before a hand scores.
		let hook = g.blind.active(BlindKind::Hook);
		// The chips and the mult a play of `cards` comes to.
		let mut play = |cards: &[&PlayingCard], hands: f64, discards: f64| -> (f64, f64) {
			if between && cards.len() > size {
				return (0.0, 0.0);
			}
			let left = drawn.len().saturating_sub(cards.len());
			let n = if fill { LONGEST.min(cards.len().max(size)) } else { cards.len() };
			let hand = |apart: bool| {
				// Each of them takes one card that looks like it from the hand, the first there is, whichever of the two it is.
				let mut taken = 0u32;
				let other = move |c: &&PlayingCard| {
					let like = |i: &usize| taken >> i & 1 == 0 && looks(cards[*i]) >> 24 == looks(c) >> 24;
					let one = if apart { (0..cards.len()).find(like) } else { None };
					taken |= one.map_or(0, |i| 1 << i);
					one.is_none()
				};
				cards.iter().copied().chain(drawn.iter().filter(other).take(left))
			};
			// What stays in hand is the same whichever cards score, so that ranks compare. Only what fills up a play is none of them.
			let (played, held) = (hand(fill).take(n), hand(fill).skip(n));
			let told = if hook {
				table.hooked(played, &held.collect::<Vec<_>>(), hands, discards, &mut slate)
			} else {
				table.play(played, held, hands, discards, &mut slate).map(|made| (made.chips, made.mult))
			};
			told.unwrap_or_else(|| {
				let copy = scratch.copy(g, luck);
				copy.round.hands_left = hands;
				copy.round.discards_left = discards;
				let mut shown: Vec<PlayingCard> = hand(true).copied().collect();
				// The jokers count all cards there are, and each is in one place.
				let areas = &mut copy.areas;
				areas.deck.append(&mut areas.hand.cards);
				for c in &shown {
					let like = |other: &PlayingCard| looks(other) >> 24 == looks(c) >> 24;
					if let Some(i) = areas.deck.iter().position(like) {
						areas.deck.swap_remove(i);
					} else if let Some(i) = areas.discard.iter().position(like) {
						areas.discard.swap_remove(i);
					}
				}
				for (k, c) in shown.iter_mut().enumerate() {
					(c.forced, c.core.id) = (Forced::No, 1 << 20 | k as u32);
				}
				areas.hand.cards.extend(shown);
				by_place(copy);
				match copy.preview_play(CardMask::first(n)) {
					Ok(_) => (copy.run.last_hand_chips, copy.run.last_hand_mult),
					Err(_) => (0.0, 0.0),
				}
			})
		};
		let value = |(chips, mult): (f64, f64)| (chips * mult).floor() as f32;
		let (hands, discards) = (g.round.hands_left, g.round.discards_left);
		// What the level of another hand leaves as it was: all sets that make none of `hands`. With four cards to a flush or
		// cards that fill up the play, a set can turn out another hand than it stands for.
		let stays = |hands: &[HandType]| match known {
			Some(Near::Level(t, hand)) if !fill && !flags.four_fingers && !hands.contains(&hand) => Some(t),
			_ => None,
		};
		let mut start = [0usize; 16];
		for r in pool.iter().filter_map(|c| c.effective_rank()) {
			start[usize::from(r.id()) + 1] += 1;
		}
		start[0] = pool.len() - start.iter().sum::<usize>();
		for r in 1..start.len() {
			start[r] += start[r - 1];
		}
		let by_rank = |r: usize| start[r]..start[r + 1];
		let suits_count = held_any(&COUNT_SUITS) || rich(g) && held_any(&[Joker::RoughGem]);
		// Every card scores for itself where no joker looks at several together; else the plays are worked out as a whole.
		let mut shells: Vec<((usize, PokerHands, (u8, u64)), Option<Shell>)> = Vec::with_capacity(12);
		let mut desk = Slate::default();
		let in_parts = table.in_parts();
		let (asks_first, tells_apart) = (table.asks_first(), table.tells_apart());
		let ways = if asks_first { 4 } else { 1 };
		// Then what lies in a place can be told by what the cards that can lie there do on average.
		let simple = in_parts && !asks_first && !tells_apart && g.setup.back != Back::Plasma;
		let mut parts: Vec<Part> = Vec::with_capacity(pool.len());
		for (i, c) in pool.iter().enumerate() {
			// Cards that fill up a play can make a flush of it.
			let suit = if suits_count || fill { c.suit as u64 } else { 0 };
			let kind = (c.enhancement as u64) << 8 | c.seal.map_or(0, |s| 1 + s as u64) << 5 | c.core.edition.map_or(0, |e| e as u64) << 2;
			let sort = (c.perma_bonus.clamp(0.0, 32767.0) as u64) << 16 | (kind | suit) << 1 | u64::from(c.core.debuff);
			// What multiplies is played last.
			let late = (c.enhancement == Enhancement::Glass || c.core.edition == Some(Edition::Polychrome), sort);
			let like = (0..i).rev().take_while(|&j| pool[j].effective_rank() == c.effective_rank()).find(|&j| parts[j].late.1 == sort);
			let mut does = [(Effect::default(), 0.0); 4];
			match like {
				_ if !in_parts => {}
				Some(j) => does = parts[j].does,
				None => {
					for (way, does) in does.iter_mut().enumerate().take(ways) {
						*does = table.effect(c, way & 1 == 1, way & 2 == 2, hands, &mut desk).unwrap_or_default();
					}
				}
			}
			let suits = match c.enhancement {
				_ if flags.smeared => Face::of(c, true).suits,
				Enhancement::Stone => 0,
				Enhancement::Wild if !c.core.debuff => 15,
				_ => 1 << c.suit as u8,
			};
			parts.push(Part { late, suits, face: table.face(c), does });
		}
		let mixed = |all: &mut dyn Iterator<Item = usize>| {
			let mut sorts = all.map(|i| parts[i].late.1);
			sorts.next().is_some_and(|first| sorts.any(|s| s != first))
		};
		// As many cards of one suit are a flush, whatever else there is to them.
		let need = if flags.four_fingers { 4 } else { 5 };
		let is_flush = |cards: &[usize]| {
			if cards.len() == need {
				return cards.iter().fold(15, |all, &i| all & parts[i].suits) != 0;
			}
			(0..4).any(|s| cards.iter().filter(|&&i| parts[i].suits >> s & 1 == 1).count() >= need)
		};
		// What `k` cards score on average over so many turns: `of` gives the card in every place of a turn, all cards as often as any
		// other. Where they have to lie `apart` no turn counts that is a flush. All those that are none, or all that are, make the
		// same hands if they are `alike`. The cards of a single turn can stand for others that do `each` on average.
		let mut mean = |turns: usize, k: usize, apart: bool, alike: bool, each: Option<[Effect; LONGEST]>, of: &dyn Fn(usize, usize) -> usize| -> f32 {
			if between && k > size {
				return 0.0;
			}
			let (mut sum, mut count) = (0.0, 0.0);
			let mut shapes: [Option<PokerHands>; 2] = [None; 2];
			// Where they make the same hands and nothing sets them apart, they have one shell.
			let mut shared: [Option<Option<Shell>>; 2] = [None; 2];
			// The same cards but for what makes no difference are played once.
			let mut sets: Vec<([u64; LONGEST], [usize; LONGEST], f64)> = Vec::new();
			for t in 0..turns {
				let mut at: [usize; LONGEST] = std::array::from_fn(|i| of(t, i.min(k - 1)));
				// The order makes a difference only where one multiplies, or is asked for as the first.
				if turns > 1 && (!in_parts || asks_first || at[..k].iter().any(|&i| parts[i].does[0].0.multiplies())) {
					at[..k].sort_by_key(|&i| parts[i].late);
				}
				let at = &at[..k];
				let flush = k >= need && is_flush(at);
				if apart && flush && (t + 1 < turns || count > 0.0) {
					continue;
				}
				count += 1.0;
				if !in_parts {
					let card = |i: usize| at.get(i).map_or(0, |&i| parts[i].late.1 << 4 | u64::from(pool[i].rank.id()));
					let mut kinds: [u64; LONGEST] = std::array::from_fn(card);
					// It can be another hand then.
					kinds[0] |= u64::from(flush) << 63;
					match sets.iter_mut().find(|x| x.0 == kinds) {
						Some(known) => known.2 += 1.0,
						None => sets.push((kinds, std::array::from_fn(|i| at[i.min(k - 1)]), 1.0)),
					}
					continue;
				}
				if let Some(shell) = shared[usize::from(flush)] {
					let each: [Effect; LONGEST] = std::array::from_fn(|i| parts[at[i.min(k - 1)]].does[0].0);
					let (chips, mult) = shell.map_or((0.0, 0.0), |s| table.within(&s, &each[..k]));
					sum += (chips * mult).floor();
					continue;
				}
				let cards: [&PlayingCard; LONGEST] = std::array::from_fn(|i| pool[at[i.min(k - 1)]]);
				let evaluate = || hand_eval::evaluate(&cards[..k], flags);
				let made = if alike { *shapes[usize::from(flush)].get_or_insert_with(evaluate) } else { evaluate() };
				let scoring = made.top.map_or(0, |top| u32::from(top.mask));
				let (mut n, mut faces, mut paid) = (k, false, 0.0);
				// A score is rounded down, an average is not.
				let whole = each.is_none();
				let each = each.unwrap_or_else(|| {
					let mut each = [Effect::default(); LONGEST];
					n = 0;
					for &i in at.iter().enumerate().filter(|(place, _)| scoring >> place & 1 == 1).map(|x| x.1) {
						let part = &parts[i];
						let way = if ways == 1 { 0 } else { usize::from(n == 0) | usize::from(part.face && !faces) << 1 };
						(each[n], n, faces, paid) = (part.does[way].0, n + 1, faces || part.face, paid + part.does[way].1);
					}
					each
				});
				let key = (k, made, if tells_apart { table.apart(&cards[..k], scoring, faces, paid) } else { (0, 0) });
				let known = shells.iter().find(|s| s.0 == key).map(|s| s.1);
				let shell = known.unwrap_or_else(|| {
					let held = &drawn[..drawn.len().saturating_sub(k)];
					let cards = at.iter().map(|&i| pool[i]);
					let shell = table.shell(cards, made, scoring, paid, held.iter(), hands, discards, &mut desk);
					shells.push((key, shell));
					shell
				});
				if alike && whole && !asks_first && !tells_apart && scoring == (1 << k) - 1 {
					shared[usize::from(flush)] = Some(shell);
				}
				let (chips, mult) = shell.map_or((0.0, 0.0), |s| table.within(&s, &each[..n]));
				sum += if whole { (chips * mult).floor() } else { chips * mult };
			}
			for (_, at, times) in sets {
				let cards: [&PlayingCard; LONGEST] = at.map(|i| pool[i]);
				sum += times * f64::from(value(play(&cards[..k], hands, discards)));
			}
			(sum / count) as f32
		};
		let mut of_kind = [[0.0f32; 15]; 4];
		for (n, scores) in (1..).zip(&mut of_kind) {
			if let Some(t) = stays(&[[H::HighCard, H::Pair, H::ThreeOfAKind, H::FourOfAKind][n - 1]]) {
				*scores = t.of_kind[n - 1];
				continue;
			}
			for r in (2..15).filter(|&r| by_rank(r).len() >= n) {
				let all = by_rank(r);
				let turns = if n >= need || mixed(&mut by_rank(r)) { all.len() } else { 1 };
				scores[r] = mean(turns, n, false, true, None, &|t, i| all.start + (t + i) % all.len());
			}
		}
		let mut suited: Vec<usize> = Vec::with_capacity(pool.len());
		let mut flush_of = |s: usize| {
			suited.clear();
			suited.extend((2..15).rev().flat_map(by_rank).filter(|&i| parts[i].suits >> s & 1 == 1));
			let (m, k) = (suited.len(), suited.len().min(LONGEST));
			if m < need {
				return 0.0;
			}
			// Seven or more cards of other ranks each, and never five in a row: they are a flush and nothing else.
			let bare = need == 5 && !flags.shortcut && m >= 7 && suited.windows(2).all(|w| pool[w[0]].rank != pool[w[1]].rank);
			if simple && bare
				&& let Some(one) = Effect::even(suited.iter().map(|&i| parts[i].does[0].0))
			{
				return mean(1, k, false, true, Some([one; LONGEST]), &|_, i| suited[i * m / k]);
			}
			mean(m, k, false, bare, None, &|t, i| suited[(t + i * m / k) % m])
		};
		// Four cards of a rank and a suit score as those of a kind.
		let flush = match stays(&[H::Flush, H::StraightFlush, H::FlushHouse, H::FlushFive, H::FourOfAKind]) {
			Some(t) => t.flush,
			None => std::array::from_fn(&mut flush_of),
		};
		// Of all straights the one that can be made in the most ways.
		let window = |low: usize| (0..LONGEST).map(move |i| if low + i == 1 { 14 } else { low + i });
		let straight = (1..=10)
			.max_by_key(|&low| window(low).map(|r| by_rank(r).len()).product::<usize>())
			.filter(|&low| window(low).all(|r| !by_rank(r).is_empty()))
			.map_or(0.0, |low| {
				if let Some(t) = stays(&[H::Straight, H::StraightFlush]) {
					return t.straight;
				}
				let turns = window(low).fold(1, |n, r| multiple(n, by_rank(r).len())).min(TURNS);
				// Cards of different suits, or it would score as a straight flush.
				let card = |t: usize, i: usize| {
					let all = by_rank(if low + i == 1 { 14 } else { low + i });
					all.start + (t + i) % all.len()
				};
				if window(low).any(|r| mixed(&mut by_rank(r))) {
					return mean(turns, LONGEST, true, true, None, &card);
				}
				let first = (0..turns).find(|&t| !is_flush(&std::array::from_fn::<_, LONGEST, _>(|i| card(t, i)))).unwrap_or(0);
				mean(1, LONGEST, true, true, None, &|_, i| card(first, i))
			});
		// The two ranks with the most cards of those that have a pair, the higher ones first.
		let mut most = [None; 2];
		for r in (2..15).rev().filter(|&r| by_rank(r).len() >= 2) {
			let more = |than: Option<usize>| than.is_none_or(|t| by_rank(r).len() > by_rank(t).len());
			if more(most[0]) {
				most = [Some(r), most[0]];
			} else if more(most[1]) {
				most[1] = Some(r);
			}
		}
		let (mut two_pair, mut full_house) = (0.0, 0.0);
		if let [Some(a), Some(b)] = most {
			let (a, b) = (by_rank(a), by_rank(b));
			let special = mixed(&mut a.clone()) || mixed(&mut b.clone());
			let mut with = |n: usize| {
				// Some sets of the same ranks can be flushes and others not.
				let turns = if special || n + 2 >= need { multiple(a.len(), b.len()) } else { 1 };
				let card = |t: usize, i: usize| if i < n { a.start + (t + i) % a.len() } else { b.start + (t + i - n) % b.len() };
				mean(turns, n + 2, false, true, None, &card)
			};
			two_pair = stays(&[H::TwoPair]).map_or_else(|| with(2), |t| t.two_pair);
			if a.len() >= 3 {
				full_house = stays(&[H::FullHouse, H::FlushHouse]).map_or_else(|| with(3), |t| t.full_house);
			}
		}
		let (mut last, mut dry) = (0.0, 0.0);
		if let Some(t) = stays(&[H::Pair]) {
			(last, dry) = (t.last, t.dry);
		} else if let Some(r) = most[0] {
			let mut pair = |hands: f64, discards: f64| value(play(&pool[by_rank(r)][..2], hands, discards)).max(1.0).log2();
			if held_any(&[Joker::Dusk, Joker::Acrobat]) {
				last = pair(1.0, discards) - pair(hands, discards);
			}
			if held_any(&[Joker::MysticSummit, Joker::Banner]) {
				dry = pair(hands, 0.0) - pair(hands, discards);
			}
		}
		Typical {
			flags,
			of_kind,
			flush,
			straight,
			two_pair,
			full_house,
			last,
			dry,
		}
	}

	/// The scores, all of them so many `times` as high.
	fn multiplied(&self, times: f32) -> Typical {
		let mut t = *self;
		t.of_kind.iter_mut().flatten().chain(&mut t.flush).for_each(|s| *s *= times);
		for s in [&mut t.straight, &mut t.two_pair, &mut t.full_house] {
			*s *= times;
		}
		t
	}

	/// Cards a straight or a flush takes.
	fn run_size(&self) -> usize {
		if self.flags.four_fingers { 4 } else { 5 }
	}

	/// What a pair of rank `rank` scores.
	pub fn pair(&self, rank: usize) -> f32 {
		self.of_kind[1][rank]
	}

	pub fn last(&self) -> f32 {
		self.last
	}

	pub fn dry(&self) -> f32 {
		self.dry
	}

	/// The scores with one poker hand ruled out, or all but that one.
	fn barred(&self, hand: usize, only_that: bool) -> Typical {
		let mut t = self.clone();
		let keep = |h: HandType| (h.index() == hand) != only_that;
		for (kind, h) in t
			.of_kind
			.iter_mut()
			.zip([H::HighCard, H::Pair, H::ThreeOfAKind, H::FourOfAKind])
		{
			if !keep(h) {
				*kind = [0.0; 15];
			}
		}
		if !keep(H::Flush) {
			t.flush = [0.0; 4];
		}
		for (score, h) in [
			(&mut t.straight, H::Straight),
			(&mut t.two_pair, H::TwoPair),
			(&mut t.full_house, H::FullHouse),
		] {
			if !keep(h) {
				*score = 0.0;
			}
		}
		t
	}

	/// Has the poker hand `hand` score `times` as much.
	fn scale(&mut self, hand: usize, times: f32) {
		let kinds = [H::HighCard, H::Pair, H::ThreeOfAKind, H::FourOfAKind];
		let of_kind = self.of_kind.iter_mut().map(|s| &mut s[..]).zip(kinds);
		let one = std::slice::from_mut;
		let others = [
			(&mut self.flush[..], H::Flush),
			(one(&mut self.straight), H::Straight),
			(one(&mut self.two_pair), H::TwoPair),
			(one(&mut self.full_house), H::FullHouse),
		];
		for (scores, _) in of_kind.chain(others).filter(|(_, h)| h.index() == hand) {
			scores.iter_mut().for_each(|s| *s *= times);
		}
	}

	/// All typical scores in one number, for comparing orders of the same jokers.
	pub fn total(&self) -> f32 {
		let log = |v: f32| v.max(1.0).log2();
		self.of_kind[1..]
			.iter()
			.flatten()
			.chain(&self.flush)
			.copied()
			.map(log)
			.sum::<f32>()
			+ 4.0 * (log(self.straight) + log(self.two_pair) + log(self.full_house))
	}

	/// Binary logarithms of the typical scores, by the hand's size of kind averaged over the ranks as `deck` holds
	/// them: high card, pair, two pair, three of a kind, straight, flush, full house, four of a kind.
	fn levels(&self, deck: &Counts) -> [f32; LEVELS] {
		let mean = |scores: &[f32; 15]| -> f32 {
			let (sum, n) = (2..15).fold((0.0, 0.0), |(s, n), r| {
				let w = f32::from(deck.rank[r]);
				(s + w * scores[r], n + w)
			});
			sum / n.max(1.0)
		};
		let best = |scores: &[f32]| scores.iter().copied().fold(0.0, f32::max);
		[
			best(&self.of_kind[0]),
			mean(&self.of_kind[1]),
			self.two_pair,
			mean(&self.of_kind[2]),
			self.straight,
			best(&self.flush),
			self.full_house,
			mean(&self.of_kind[3]),
		]
		.map(|v| v.max(1.0).log2())
	}
}

/// Poker hands whose typical score [`Typical::levels`] gives.
pub const LEVELS: usize = 8;

/// A card's rank id (0 for none) and suits (one bit each).
#[derive(Clone, Copy, Default)]
struct Face {
	rank: u8,
	suits: u8,
}

impl Face {
	fn of(c: &PlayingCard, smeared: bool) -> Face {
		let suits = Suit::ALL
			.into_iter()
			.enumerate()
			.filter(|&(_, s)| c.is_suit(s, SuitTest::Flush, smeared))
			.fold(0, |m, (k, _)| m | 1 << k);
		Face {
			rank: c.effective_rank().map_or(0, |r| r.id()),
			suits,
		}
	}
}

/// How many cards of each rank and suit a set holds.
#[derive(Clone, Copy, Default)]
struct Counts {
	n: usize,
	rank: [u8; 16],
	suit: [u8; 4],
}

impl Counts {
	fn add(&mut self, f: Face) {
		self.n += 1;
		self.rank[usize::from(f.rank)] += 1;
		for (k, s) in self.suit.iter_mut().enumerate() {
			*s += f.suits >> k & 1;
		}
	}

	fn remove(&mut self, f: Face) {
		self.n -= 1;
		self.rank[usize::from(f.rank)] -= 1;
		for (k, s) in self.suit.iter_mut().enumerate() {
			*s -= f.suits >> k & 1;
		}
	}
}

/// The bosses that change how a blind is best played.
fn traits(is: impl Fn(BlindKind) -> bool) -> [f32; BOSSES] {
	[
		BlindKind::Hook,
		BlindKind::Arm,
		BlindKind::Eye,
		BlindKind::Mouth,
		BlindKind::Psychic,
		BlindKind::Fish,
		BlindKind::House,
		BlindKind::Mark,
		BlindKind::Wheel,
		BlindKind::Serpent,
		BlindKind::Pillar,
		BlindKind::FinalHeart,
		BlindKind::FinalBell,
		BlindKind::FinalAcorn,
	]
	.map(|b| f32::from(u8::from(is(b))))
}

/// A blind as far as its estimate goes: what it asks for and what the round starts with.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ahead {
	pub chips: f32,
	/// The boss, if it is known.
	pub boss: Option<BlindKind>,
	pub hands: usize,
	pub discards: usize,
	pub size: usize,
}

/// Cards of one rank told apart when held; more count as this many.
const HELD: usize = 5;

/// Cards that can come up of those `n` still in the deck, as far as [`Tails`] goes.
fn outs(n: u8) -> usize {
	usize::from(n).min(Tails::HITS)
}

/// A rank's part in [`Position::reach`]: the chances that its cards miss each share of the chips, and to come to two
/// and to three of them.
#[derive(Clone, Copy, Default)]
struct Kind {
	miss: Reach,
	twos: [f32; 2],
	threes: [f32; 2],
}

/// What hands share that draw as many cards next and with all discards: worked out as it comes up.
struct Draw {
	tails: [&'static [[f32; LONGEST + 1]; Tails::HITS + 1]; 2],
	/// By rank and the cards of it held, for the chips to score and the typical scores since [`Draws::aim`].
	kinds: [[Kind; HELD + 1]; 15],
	kinds_known: [u8; 15],
	/// By lowest rank and the ranks missing: the chances not to complete that straight.
	runs: [[[f32; 2]; 32]; 11],
	runs_known: [u32; 11],
}

impl Draw {
	fn kind(&mut self, p: &Position<'_>, r: usize, c: usize, bar: &Lane) -> &Kind {
		let kind = &mut self.kinds[r][c];
		if self.kinds_known[r] >> c & 1 == 1 {
			return kind;
		}
		self.kinds_known[r] |= 1 << c;
		let left = outs(p.deck.rank[r]);
		*kind = Kind {
			miss: [[1.0; 8]; 2],
			..Kind::default()
		};
		if c + left == 0 {
			return kind;
		}
		for want in (c.max(1)..=4).rev() {
			let value = p.typical.of_kind[want - 1][r];
			for (lane, tails) in kind.miss.iter_mut().zip(self.tails) {
				let p = tails[left][want.saturating_sub(c)];
				for (f, b) in lane.iter_mut().zip(bar) {
					*f = if value >= *b { 1.0 - p } else { *f };
				}
			}
		}
		if c < 2 {
			kind.twos = self.tails.map(|t| t[left][2 - c]);
		}
		if c < 3 {
			kind.threes = self.tails.map(|t| t[left][3 - c]);
		}
		kind
	}

	/// The chances not to complete the straight from rank `first` (1 for the ace) with the ranks `missing`, one bit
	/// each.
	fn run(&mut self, p: &Position<'_>, first: usize, missing: u32) -> [f32; 2] {
		let run = &mut self.runs[first][missing as usize];
		if self.runs_known[first] >> missing & 1 == 1 {
			return *run;
		}
		self.runs_known[first] |= 1 << missing;
		let (mut hits, mut k) = ([0usize; LONGEST], 0);
		for i in (0..LONGEST).filter(|i| missing >> i & 1 == 1) {
			hits[k] = outs(p.deck.rank[if first + i == 1 { 14 } else { first + i }]);
			k += 1;
		}
		let hits = &mut hits[..k];
		hits.sort_unstable_by(|a, b| b.cmp(a));
		let k = k.saturating_sub(LONGEST - p.typical.run_size());
		*run = self.tails.map(|t| {
			let any = |n: usize| t[n.min(Tails::HITS)][1];
			let all = match hits[..k] {
				[] => 1.0,
				[a] => any(a),
				[a, b] => any(a) + any(b) - any(a + b),
				[a, b, c] => any(a) + any(b) + any(c) - any(a + b) - any(a + c) - any(b + c) + any(a + b + c),
				_ => hits[..k].iter().map(|&a| any(a)).product(),
			};
			1.0 - all
		});
		*run
	}
}

/// The [`Draw`]s of a decision, by the number of cards drawn next.
#[derive(Default)]
struct Draws(Vec<(usize, Draw)>);

impl Draws {
	/// Hands that draw `near` cards next and may then make `discards` more discards, the same for all of these.
	fn of(&mut self, p: &Position<'_>, near: usize, discards: usize) -> &mut Draw {
		let k = self.0.iter().position(|d| d.0 == near).unwrap_or_else(|| {
			let each = if p.serpent { 3 } else { LONGEST };
			let draw = Draw {
				tails: [near, near + each * discards].map(|d| Tails::of(p.deck.n, d)),
				kinds: [[Kind::default(); HELD + 1]; 15],
				kinds_known: [0; 15],
				runs: [[[0.0; 2]; 32]; 11],
				runs_known: [0; 11],
			};
			self.0.push((near, draw));
			self.0.len() - 1
		});
		&mut self.0[k].1
	}

	/// Other chips to score or other typical scores from here on.
	fn aim(&mut self) {
		for (_, d) in &mut self.0 {
			d.kinds_known = [0; 15];
		}
	}
}

/// What hands share that leave the same hands, discards and chips to score: the estimate's inputs but for [`OWN`].
struct Frame {
	x: Row,
	discards: usize,
	need: f32,
}

/// The sums of the estimate's first layer.
type Sums = [f32; HIDDEN[0]];

/// A decision: what every move's estimate shares.
#[derive(Clone, Copy)]
struct Position<'a> {
	typical: &'a Typical,
	/// Hand cards by position; a face-down card has neither rank nor suit.
	faces: [Face; POSITIONS],
	hand: Counts,
	/// The cards the player has not seen this round, as far as they can come up usefully.
	deck: Counts,
	/// Cards left to draw.
	left: usize,
	/// Cards the hand refills to.
	size: usize,
	serpent: bool,
	/// Cards drawn after a play come face down.
	fish: bool,
	/// No hand counts twice.
	eye: bool,
	/// The next hand played will be the only one that counts.
	mouth: bool,
	/// What Card Sharp makes of a hand played before in the round, against one that was not; and the hands that were.
	sharp: f32,
	played: u32,
	hands: usize,
	discards: usize,
	need: f32,
	boss: [f32; BOSSES],
	levels: [f32; LEVELS],
}

impl Position<'_> {
	fn new<'a>(g: &Game, typical: &'a Typical) -> Position<'a> {
		let smeared = typical.flags.smeared;
		let mark = g.blind.active(BlindKind::Mark);
		let pareidolia = g.areas.jokers.iter().any(|c| c.is_active_joker(Joker::Pareidolia));
		// Under The Mark a face card comes up face down.
		let unseen = |c: &PlayingCard| {
			if mark && c.is_face_from_boss(pareidolia) {
				Face::default()
			} else {
				Face::of(c, smeared)
			}
		};
		let mut faces = [Face::default(); POSITIONS];
		let (mut hand, mut deck) = (Counts::default(), Counts::default());
		for (i, c) in g.areas.hand.cards.iter().enumerate() {
			let f = if c.core.face_down {
				Face::default()
			} else {
				Face::of(c, smeared)
			};
			hand.add(f);
			if i < POSITIONS {
				faces[i] = f;
			}
			if c.core.face_down {
				deck.add(unseen(c));
			}
		}
		for c in undrawn(g) {
			deck.add(unseen(c));
		}
		Position {
			typical,
			faces,
			hand,
			deck,
			left: g.areas.deck.len(),
			size: g.areas.hand.limit.limit.max(0.0) as usize,
			serpent: g.blind.active(BlindKind::Serpent),
			fish: g.blind.active(BlindKind::Fish),
			eye: g.blind.active(BlindKind::Eye),
			mouth: g.blind.active(BlindKind::Mouth) && g.blind.only_hand.is_none(),
			sharp: {
				// On the Plasma Deck chips and mult are evened out: three times the mult is less than three times the score.
				let each: f32 = if g.setup.back == Back::Plasma { 2.3 } else { 3.0 };
				let held = g.areas.jokers.iter().any(|c| c.is_active_joker(Joker::CardSharp));
				// Those that copy it count as well.
				let sharps = if held { Table::new(g, &[], &g.rng, false).at_work(Joker::CardSharp) } else { 0 };
				each.powi(sharps as i32)
			},
			played: {
				let played = HandType::ALL.iter().filter(|&&h| g.hands[h].played_this_round > 0.0);
				played.fold(0, |m, h| m | 1 << h.index())
			},
			hands: g.round.hands_left.max(0.0) as usize,
			discards: g.round.discards_left.max(0.0) as usize,
			need: (g.blind.chips - g.round.chips) as f32,
			boss: traits(|k| g.blind.active(k)),
			levels: typical.levels(&deck),
		}
	}

	/// What throwing `thrown` leaves in hand, and how many cards are then drawn face up.
	fn after(&self, thrown: u32, play: bool) -> (Counts, usize) {
		let mut held = self.hand;
		let mut bits = thrown;
		while bits != 0 {
			held.remove(self.faces[bits.trailing_zeros() as usize]);
			bits &= bits - 1;
		}
		let draws = match () {
			() if play && self.fish => 0,
			() if self.serpent => 3,
			() => self.size.saturating_sub(held.n),
		};
		(held, draws.min(self.left))
	}

	/// Whether `hand` scores more once it has been played.
	fn arms(&self, hand: usize) -> bool {
		self.sharp > 1.0 && hand < KINDS && self.played >> hand & 1 == 0
	}

	/// What Card Sharp makes, on the whole, of a hand that is played again and again in a blind with so many `hands`: the
	/// first time it adds nothing. Once one has been played, the typical scores say for each hand what it counts for.
	fn repeated(&self, hands: usize) -> f32 {
		let again = if self.played > 0 { 0 } else { hands.saturating_sub(1) };
		1.0 + (self.sharp - 1.0) * again as f32 / hands.max(1) as f32
	}

	/// The position once `hand` has been played: The Eye then bars that hand, The Mouth all others, and Card Sharp makes
	/// more of it. `changed` keeps the scores if there are new ones.
	fn barred<'b>(&'b self, hand: usize, changed: &'b mut Option<Typical>) -> Position<'b> {
		let (bars, arms) = (self.eye || self.mouth, self.arms(hand));
		if !bars && !arms {
			return *self;
		}
		let t = changed.insert(if bars { self.typical.barred(hand, self.eye) } else { *self.typical });
		if arms {
			t.scale(hand, self.sharp);
		}
		Position {
			typical: t,
			levels: t.levels(&self.deck),
			..*self
		}
	}

	/// The chance that the best hand among `held` and the cards of `draw` scores each share of `need`, poker hands
	/// taken as independent of each other. `made` is the best score `held` already holds.
	fn reach(&self, held: &Counts, draw: &mut Draw, need: f32, made: f32) -> Reach {
		let bar = SHARES.map(|s| s * need);
		let low = bar[7];
		let t = self.typical;
		let mut miss: Reach = [[1.0; 8]; 2];
		let goal = |miss: &mut Reach, value: f32, p: [f32; 2]| {
			for (lane, p) in miss.iter_mut().zip(p) {
				for (m, b) in lane.iter_mut().zip(bar) {
					*m *= if value >= b { 1.0 - p } else { 1.0 };
				}
			}
		};
		if made >= low {
			goal(&mut miss, made, [1.0; 2]);
		}
		// Cards of a kind; along the way, the expected number of ranks that come to two and to three cards.
		let (mut twos, mut threes) = ([0.0f32; 2], [0.0f32; 2]);
		let (mut pairs, mut trips, mut present) = (0usize, 0usize, 0u32);
		for r in 2..15 {
			let c = usize::from(held.rank[r]).min(HELD);
			pairs += usize::from(c >= 2);
			trips += usize::from(c >= 3);
			present |= u32::from(c > 0) << r;
			let kind = draw.kind(self, r, c, &bar);
			for h in 0..2 {
				for (m, f) in miss[h].iter_mut().zip(&kind.miss[h]) {
					*m *= f;
				}
				twos[h] += kind.twos[h];
				threes[h] += kind.threes[h];
			}
		}
		let none = |mean: f32| (-mean).exp();
		if t.two_pair >= low {
			let p = std::array::from_fn(|h| match pairs {
				0 => 1.0 - none(twos[h]) * (1.0 + twos[h]),
				1 => 1.0 - none(twos[h]),
				_ => 1.0,
			});
			goal(&mut miss, t.two_pair, p);
		}
		if t.full_house >= low {
			let p = std::array::from_fn(|h| {
				let three = if trips > 0 { 1.0 } else { 1.0 - none(threes[h]) };
				let two = if pairs >= 2 { 1.0 } else { 1.0 - none(twos[h]) };
				three * two * if pairs == 0 { 0.5 } else { 1.0 }
			});
			goal(&mut miss, t.full_house, p);
		}
		let size = t.run_size();
		for s in 0..4 {
			if t.flush[s] >= low {
				let want = size - size.min(usize::from(held.suit[s]));
				goal(
					&mut miss,
					t.flush[s],
					draw.tails.map(|t| t[outs(self.deck.suit[s])][want]),
				);
			}
		}
		if t.straight >= low {
			let present = present | present >> 14 << 1;
			let mut fail = [1.0f32; 2];
			for first in 1..=10 {
				let run = draw.run(self, first, !present >> first & 31);
				fail = [fail[0] * run[0], fail[1] * run[1]];
			}
			goal(&mut miss, t.straight, fail.map(|f| 1.0 - f));
		}
		miss.map(|lane| lane.map(|m| 1.0 - m))
	}

	/// What hands share that leave `hands`, `discards` and `need` chips to score.
	fn frame(&self, hands: usize, discards: usize, need: f32, draws: &mut Draws) -> Frame {
		// What an empty hand would reach.
		let fresh = self.reach(&Counts::default(), draws.of(self, self.size, discards), need, 0.0);
		let mut x = [0.0; FEATURES];
		x[hands.clamp(1, 5) - 1] = 1.0;
		x[5 + discards.min(5)] = 1.0;
		x[13] = self.deck.n as f32 / 52.0;
		x[14] = self.size as f32 / 8.0;
		x[31..39].copy_from_slice(&fresh[0]);
		x[39..47].copy_from_slice(&fresh[1]);
		let level = need.max(1.0).log2();
		for (x, l) in x[47..55].iter_mut().zip(self.levels) {
			*x = ((l - level) / 4.0).clamp(-2.0, 1.0);
		}
		x[67..67 + BOSSES].copy_from_slice(&self.boss);
		x[67 + BOSSES] = (self.typical.last / 2.0).clamp(-1.0, 1.0);
		x[68 + BOSSES] = (self.typical.dry / 2.0).clamp(-1.0, 1.0);
		Frame { x, discards, need }
	}

	/// All inputs of the estimate for a hand that holds `held` and draws `near` more cards.
	fn row(&self, frame: &Frame, (held, near): (Counts, usize), made: f32, draws: &mut Draws) -> Row {
		let reach = self.reach(&held, draws.of(self, near, frame.discards), frame.need, made);
		let mut x = frame.x;
		x[11] = near as f32 / 8.0;
		x[12] = held.n as f32 / 8.0;
		x[15..23].copy_from_slice(&reach[0]);
		x[23..31].copy_from_slice(&reach[1]);
		x[55] = ((made.max(1.0) / frame.need.max(1.0)).log2() / 4.0).clamp(-2.0, 1.0);
		let (mut of, mut present) = ([0.0f32; 5], 0u32);
		for r in 2..15 {
			of[usize::from(held.rank[r]).min(4)] += 1.0;
			present |= u32::from(held.rank[r] > 0) << r;
		}
		x[56..59].copy_from_slice(&[of[2] / 3.0, of[3], of[4]]);
		let suited = held.suit.into_iter().max().unwrap_or(0);
		x[59 + usize::from(suited.clamp(2, 5)) - 2] = 1.0;
		let present = present | present >> 14 << 1;
		let run = (1..=10)
			.map(|low| (present >> low & 31).count_ones())
			.max()
			.unwrap_or(0);
		x[63 + (run.clamp(2, 5) - 2) as usize] = 1.0;
		x[69 + BOSSES] = f32::from(u8::from(held.n == 0));
		x[70 + BOSSES] = f32::from(held.rank[0]) / 4.0;
		x
	}

	/// The inputs of the estimate for the blind before its first hand is dealt.
	fn start(&self) -> (Frame, Row) {
		let mut draws = Draws::default();
		let near = self.size.min(self.deck.n);
		let frame = self.frame(self.hands, self.discards, self.need, &mut draws);
		let row = self.row(&frame, (Counts::default(), near), 0.0, &mut draws);
		(frame, row)
	}

	/// Makes the move `m` in `g`, the round this is the position of, by the action `a`. Returns the inputs of the estimate
	/// for what it leaves behind, with what it really scored, if the round goes on; an error if the game refuses the move.
	fn make(&self, g: &mut Game, m: &Move, a: Action) -> Result<Option<Row>, ActionError> {
		let before = g.round.chips;
		g.step(a)?;
		if g.flow.phase != Phase::Round {
			return Ok(None);
		}
		let need = (self.need - (g.round.chips - before) as f32).max(1.0);
		let mut changed = None;
		let q = if m.play { self.barred(m.hand, &mut changed) } else { *self };
		let (hands, discards) = if m.play {
			(self.hands.saturating_sub(1), self.discards)
		} else {
			(self.hands, self.discards.saturating_sub(1))
		};
		let mut draws = Draws::default();
		let frame = q.frame(hands, discards, need, &mut draws);
		Ok(Some(q.row(&frame, q.after(m.mask, m.play), m.made, &mut draws)))
	}
}

/// The estimate: two hidden layers, out come the log-odds to clear the blind and the hands expected to be left over.
#[derive(Clone)]
pub struct Estimate {
	first: Vec<[f32; HIDDEN[0]]>,
	first_bias: [f32; HIDDEN[0]],
	second: Vec<[f32; HIDDEN[1]]>,
	second_bias: [f32; HIDDEN[1]],
	out: [[f32; HIDDEN[1]]; 2],
	out_bias: [f32; 2],
}

impl Estimate {
	/// Weights and biases of the three layers in turn, each layer's weights input by input.
	pub const PARAMETERS: usize = (FEATURES + 1) * HIDDEN[0] + (HIDDEN[0] + 1) * HIDDEN[1] + (HIDDEN[1] + 1) * 2;

	pub fn new(w: &[f32]) -> Option<Estimate> {
		if w.len() != Estimate::PARAMETERS {
			return None;
		}
		let (w1, w) = w.split_at(FEATURES * HIDDEN[0]);
		let (b1, w) = w.split_at(HIDDEN[0]);
		let (w2, w) = w.split_at(HIDDEN[0] * HIDDEN[1]);
		let (b2, w) = w.split_at(HIDDEN[1]);
		let (w3, b3) = w.split_at(HIDDEN[1] * 2);
		Some(Estimate {
			first: w1.as_chunks().0.to_vec(),
			first_bias: b1.try_into().ok()?,
			second: w2.as_chunks().0.to_vec(),
			second_bias: b2.try_into().ok()?,
			out: std::array::from_fn(|k| std::array::from_fn(|i| w3[i * 2 + k])),
			out_bias: b3.try_into().ok()?,
		})
	}

	/// The first layer's sums for the inputs hands share.
	fn shared(&self, frame: &Frame) -> Sums {
		let mut a = self.first_bias;
		for (x, w) in frame.x.iter().zip(&self.first) {
			if *x != 0.0 {
				for (a, w) in a.iter_mut().zip(w) {
					*a += x * w;
				}
			}
		}
		a
	}

	/// The estimate for the inputs `x`, those of [`OWN`] added to the sums `shared` of the rest.
	fn of(&self, shared: &Sums, x: &Row) -> [f32; 2] {
		let mut a = *shared;
		for i in OWN {
			if x[i] != 0.0 {
				for (a, w) in a.iter_mut().zip(&self.first[i]) {
					*a += x[i] * w;
				}
			}
		}
		let mut b = self.second_bias;
		for (a, w) in a.iter().zip(&self.second) {
			if *a > 0.0 {
				for (b, w) in b.iter_mut().zip(w) {
					*b += a * w;
				}
			}
		}
		let mut out = self.out_bias;
		for (o, w) in out.iter_mut().zip(&self.out) {
			*o += b.iter().zip(w).map(|(b, w)| b.max(0.0) * w).sum::<f32>();
		}
		out
	}
}

/// A set of cards that scores as a poker hand, without idle cards.
#[derive(Clone, Copy, Default)]
struct Core {
	mask: u32,
	/// The selection that plays it: with idle cards where the boss asks for five.
	play: u32,
	hand: usize,
	estimate: f32,
	/// The engine's score, for the best few, and the money it makes.
	score: f32,
	paid: f32,
	/// What it scores in a later hand, with other cards beside it.
	made: f32,
	/// What the jokers are put in for it (see [`copying`]), counted from 1; 0 if they stay as they are.
	order: u8,
}

/// What the cards that go along with a play, and those that stay in hand, change of its score: as long as all of that is the
/// same, so is the score.
struct Along<'g> {
	hand: &'g [PlayingCard],
	/// Cards that count one by one while they are held.
	each: u32,
	/// Those that Blackboard minds.
	minds: u32,
	/// Those that Raised Fist can find to be the lowest, in the order it does.
	lowest: Vec<u32>,
	/// Whether it counts how many cards are played.
	many: bool,
	/// Where four cards make a flush or a straight, a fifth can make another hand with them: how hands are told then.
	fingers: Option<EvalFlags>,
}

/// All that counts of a play beside the cards that score: those held no more that count one by one, whether Blackboard is content,
/// the lowest card held, how many are played and the poker hands among them.
type Way = (u32, bool, u32, u32, HandSet);

impl<'g> Along<'g> {
	/// Nothing if none of that is there, or not all cards held can be seen.
	fn new(g: &'g Game) -> Option<Along<'g>> {
		let hand = &g.areas.hand.cards;
		if hand.iter().any(|c| c.core.face_down) {
			return None;
		}
		let any = |j: Joker| g.areas.jokers.iter().any(|c| c.is_active_joker(j));
		let cards = || hand.iter().take(POSITIONS).enumerate();
		let which = |is: &dyn Fn(&PlayingCard) -> bool| cards().filter(|(_, c)| is(c)).fold(0u32, |m, (i, _)| m | 1 << i);
		let (kings, queens, smeared) = (any(Joker::Baron), any(Joker::ShootTheMoon), g.areas.eval_flags().smeared);
		let counts = |c: &PlayingCard| {
			c.enhancement == Enhancement::Steel || kings && c.has_rank(Rank::King) || queens && c.has_rank(Rank::Queen)
		};
		let mut lowest: Vec<_> = cards().filter(|(_, c)| any(Joker::RaisedFist) && !c.is_stone()).map(|(i, c)| (c.rank, i)).collect();
		lowest.sort_unstable_by_key(|&(rank, i)| (rank, std::cmp::Reverse(i)));
		// The Tooth takes a dollar for every card, and DNA lays a copy of a lone one to those held.
		let copies = any(Joker::Dna) && g.round.hands_played <= 0.0;
		let many = any(Joker::Half) || any(Joker::Square) || copies || g.blind.active(BlindKind::Tooth);
		let along = Along {
			hand,
			each: which(&|c| !c.core.debuff && counts(c)),
			minds: if any(Joker::Blackboard) { which(&|c| !black(c, smeared)) } else { 0 },
			lowest: lowest.into_iter().map(|(_, i)| 1 << i).collect(),
			// The Hook leaves the fewer of those that count, the fewer are held.
			many: many || g.blind.active(BlindKind::Hook),
			fingers: Some(g.areas.eval_flags()).filter(|flags| flags.four_fingers),
		};
		(along.each | along.minds > 0 || many || !along.lowest.is_empty() || along.fingers.is_some()).then_some(along)
	}

	/// Whether nothing that Blackboard minds is left with the play `mask`.
	fn clears_board(&self, mask: u32) -> bool {
		self.minds & !mask == 0
	}

	fn of(&self, mask: u32) -> Way {
		let lowest = self.lowest.iter().find(|&&c| mask & c == 0).copied().unwrap_or(0);
		let many = if self.many { mask.count_ones() } else { 0 };
		let made = self.fingers.map_or_else(HandSet::default, |flags| {
			let played = self.hand.iter().take(POSITIONS).enumerate().filter(|(i, _)| mask >> i & 1 == 1);
			hand_eval::evaluate(&played.map(|(_, c)| c).collect::<Vec<_>>(), flags).present
		});
		(mask & self.each, self.clears_board(mask), lowest, many, made)
	}

	/// The `plays` of the cards of a core by what they come to, which `told` finds out of one of them.
	fn ways(&self, plays: impl Iterator<Item = u32>, mut told: impl FnMut(u32) -> Core) -> Vec<(Core, Vec<u32>)> {
		let mut known: Vec<(Way, usize)> = Vec::new();
		let mut ways: Vec<(Core, Vec<u32>)> = Vec::new();
		for mask in plays {
			let counts = self.of(mask);
			let at = known.iter().find(|k| k.0 == counts).map(|k| k.1).unwrap_or_else(|| {
				let core = told(mask);
				let all = |c: &Core| (c.score, c.paid, c.order);
				let at = ways.iter().position(|w| all(&w.0) == all(&core)).unwrap_or(ways.len());
				if at == ways.len() {
					ways.push((core, Vec::new()));
				}
				known.push((counts, at));
				at
			});
			ways[at].1.push(mask);
		}
		ways
	}
}

#[derive(Default)]
pub struct Work {
	pub scratch: Scratch,
	picks: Vec<(u32, u32)>,
	cores: Vec<Core>,
	/// The moves [`Player::rate`] rated.
	pub(crate) moves: Vec<Move>,
}

/// A move: play or discard the hand positions `mask`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Move {
	pub play: bool,
	pub mask: u32,
	/// The part of a play that scores.
	pub(crate) core: u32,
	/// The estimated chance to clear the blind.
	pub(crate) clear: f32,
	/// That and what the money made on the way is worth.
	pub worth: f32,
	/// What a play scores without luck.
	pub(crate) score: f32,
	/// The money it makes at once.
	pub(crate) paid: f32,
	/// The poker hand a play makes, as an index.
	pub(crate) hand: usize,
	/// The best score among the cards it leaves in hand.
	pub(crate) made: f32,
	/// The order of the jokers a play wants, as [`Core::order`].
	pub(crate) order: u8,
	/// The hands expected to be left over in the end.
	pub(crate) left: f32,
	/// The chances that the next hand scores the first few of [`SHARES`] of what is then needed: with the next draw, and with
	/// every draw the discards left allow.
	pub(crate) reach: [f32; REACHED],
}

/// How many of these chances a move keeps.
pub(crate) const REACHED: usize = 8;

/// These chances among the inputs of its estimate.
fn reached(row: &Row) -> [f32; REACHED] {
	std::array::from_fn(|k| row[15 + 8 * (k / 4) + k % 4])
}

impl Move {
	pub fn action(&self) -> Action {
		let mask = CardMask::from_bits(self.mask);
		if self.play {
			Action::Play(mask)
		} else {
			Action::Discard(mask)
		}
	}
}

/// The player's own random streams for a blind: they stand in for chance effects when plays are scored.
pub struct Luck([PseudoRandom; 6]);

impl Luck {
	pub fn new(seed: u64) -> Luck {
		Luck(std::array::from_fn(|k| {
			PseudoRandom::new_untraced(&format!("l{seed:x}.{k}"))
		}))
	}

	pub(crate) fn first(&self) -> &PseudoRandom {
		&self.0[0]
	}
}

/// The player: the estimate, what a dollar is worth beside clearing the blind, and how closely it looks at each
/// decision, if it does.
#[derive(Clone)]
pub struct Player {
	pub estimate: Estimate,
	pub dollar: f32,
	pub effort: Option<Effort>,
}

/// Cores scored by the engine at each decision, plays scored again with the cards thrown along, and cores for which other
/// orders of the jokers are tried.
const SCORED: usize = 24;
const CHECKED: usize = 4;
const REORDERED: usize = 6;
/// Dollars that make a discard worth its while before a play that clears the blind anyway.
const LEAST_GAIN: f32 = 0.25;

/// Every selection of one to five of the first [`WIDTH`] cards with the forced ones, and the part of it that scores
/// (forced cards included, face-down cards never).
fn selections(g: &Game, picks: &mut Vec<(u32, u32)>, cores: &mut Vec<Core>) {
	picks.clear();
	cores.clear();
	let hand = &g.areas.hand.cards;
	let flags = g.areas.eval_flags();
	let splash = g.areas.jokers.iter().any(|c| c.is_active_joker(Joker::Splash));
	let n = hand.len().min(WIDTH);
	let forced = forced_mask(hand).map_or(0, CardMask::bits);
	let near = forced & ((1 << n) - 1);
	let which = |is: &dyn Fn(&PlayingCard) -> bool| (0..n).filter(|&i| is(&hand[i])).fold(0u32, |m, i| m | 1 << i);
	let hidden = which(&|c| c.core.face_down);
	let stones = which(&PlayingCard::is_stone) & !hidden;
	let mut best = [[0.0f32; 3]; KINDS];
	// Of the small hands all are kept: with a good hand held back, the cards it does not need are what to play first.
	let small = |kind: usize| kind == H::HighCard.index() || kind == H::Pair.index();
	for chosen in 0u32..1 << n {
		let m = chosen | forced;
		if m == 0 || m.count_ones() as usize > LONGEST || chosen & near != near {
			continue;
		}
		let mut cards = [&hand[0]; LONGEST];
		let mut place = [0u32; LONGEST];
		let (mut k, mut bits) = (0, m & !hidden);
		while bits != 0 {
			let i = bits.trailing_zeros();
			cards[k] = &hand[i as usize];
			place[k] = i;
			k += 1;
			bits &= bits - 1;
		}
		let Some(top) = hand_eval::evaluate(&cards[..k], flags).top else {
			picks.push((m, 0));
			continue;
		};
		let scoring = (0..k)
			.filter(|&j| top.mask >> j & 1 == 1)
			.fold(0, |s, j| s | 1 << place[j]);
		let core = forced | if splash { m & !hidden } else { scoring | m & stones };
		picks.push((m, core));
		if core != m {
			continue;
		}
		let level = &g.hands[top.hand];
		let (mut chips, mut mult, mut times) = (level.chips, level.mult, 1.0);
		for c in &cards[..k] {
			let twice = if c.seal == Some(Seal::Red) { 2.0 } else { 1.0 };
			chips += twice * c.chip_bonus();
			match c.enhancement {
				Enhancement::Mult | Enhancement::Lucky => mult += 4.0 * twice,
				Enhancement::Glass => times *= 2.0 * twice,
				_ => {}
			}
			match c.core.edition {
				Some(Edition::Holo) => mult += 10.0 * twice,
				Some(Edition::Polychrome) => times *= 1.5 * twice,
				_ => {}
			}
		}
		let estimate = (chips * mult * times) as f32;
		let kind = top.hand.index();
		let least = &mut best[kind];
		let strong = estimate > least[2];
		if strong {
			least[2] = estimate;
			least.sort_unstable_by(|a, b| b.total_cmp(a));
		}
		if strong || small(kind) {
			cores.push(Core {
				mask: core,
				play: core,
				hand: kind,
				estimate,
				..Core::default()
			});
		}
	}
	cores.retain(|c| small(c.hand) || c.estimate >= best[c.hand][2]);
	cores.sort_unstable_by(|a, b| b.estimate.total_cmp(&a.estimate));
	if g.blind.active(BlindKind::Psychic) && hand.len() >= LONGEST {
		// Only five cards count: a core is scored with the first cards that fill it up.
		picks.retain(|p| p.0.count_ones() as usize == LONGEST || g.round.discards_left > 0.0);
		for c in cores {
			let full = picks
				.iter()
				.find(|p| p.1 == c.mask && p.0.count_ones() as usize == LONGEST);
			c.play = full.map_or(c.mask, |p| p.0);
		}
	}
}

/// The cards that may still be drawn as far as the player knows: the deck and what was discarded face down.
pub fn undrawn(g: &Game) -> impl Iterator<Item = &PlayingCard> {
	g.areas.deck.iter().chain(g.areas.discard.iter().filter(|c| c.wheel_flipped))
}

/// Deals all anew that the player cannot see in `g`.
pub fn redeal(g: &mut Game, seed: &str) {
	// What lies under a stone must have no part in where it comes to lie.
	conceal(g);
	g.resample_hidden(seed);
	let mut r = Xorshift::new(seed.bytes().fold(0, |h, b| splitmix64(h ^ u64::from(b))));
	mark(g, &mut r);
	retarget(g, &mut r);
	for c in stones(g) {
		lay(c, Rank::ALL[r.below(Rank::ALL.len())], Suit::ALL[r.below(Suit::ALL.len())]);
	}
}

/// What The Mark has lie face down is known to be a face card.
fn mark(g: &mut Game, r: &mut Xorshift) {
	// With Pareidolia every card is one.
	let all = g.areas.jokers.iter().any(|c| c.is_active_joker(Joker::Pareidolia));
	if all || !g.blind.active(BlindKind::Mark) {
		return;
	}
	let face = |c: &PlayingCard| c.is_face_from_boss(false);
	let a = &mut g.areas;
	let hand = a.hand.cards.iter_mut().filter(|c| c.core.face_down);
	for slot in hand.chain(a.discard.iter_mut().filter(|c| c.wheel_flipped)).filter(|c| !face(c)) {
		// Any of those in the deck, and there the card takes its place: what is left lies in any order as before.
		let faces = a.deck.iter().filter(|c| face(c)).count();
		let Some(card) = a.deck.iter_mut().filter(|c| face(c)).nth(r.below(faces.max(1))) else { return };
		std::mem::swap(slot, card);
		std::mem::swap(&mut slot.core.face_down, &mut card.core.face_down);
		std::mem::swap(&mut slot.wheel_flipped, &mut card.wheel_flipped);
	}
}

/// What The Idol, Mail-In Rebate, Castle and Ancient Joker ask for this round is told by these jokers alone: none is in sight,
/// none has told it.
fn retarget(g: &mut Game, r: &mut Xorshift) {
	let a = &g.areas;
	let told = |j: Joker| {
		let row = a.shop_jokers.iter().chain(&a.pack_cards).filter_map(CardLike::as_card);
		a.jokers.iter().chain(row).any(|c| c.is_joker(j))
	};
	let [idol, mail, castle, ancient] = [Joker::Idol, Joker::Mail, Joker::Castle, Joker::Ancient].map(told);
	let cards = || a.deck.iter().chain(&a.hand.cards).chain(&a.discard).filter(|c| !c.is_stone());
	let n = cards().count().max(1);
	let mut any = || cards().nth(r.below(n)).map_or((Rank::Ace, Suit::Spades), |c| (c.rank, c.suit));
	let (wanted, posted, stacked) = (any(), any(), any());
	let round = &mut g.round;
	if !idol {
		let card = &mut round.idol_card;
		(card.rank, card.suit, card.id) = (wanted.0, wanted.1, Some(wanted.0));
	}
	if !mail {
		(round.mail_rank.rank, round.mail_rank.id) = (posted.0, Some(posted.0));
	}
	if !castle {
		round.castle_suit = stacked.1;
	}
	if !ancient {
		round.ancient_suit = Suit::ALL[r.below(Suit::ALL.len())];
	}
}

/// `g` as the player may assume it: itself while everything on the table is face up, else a copy with a random deal
/// of what is hidden.
pub fn assumed<'a>(g: &'a Game, copy: &'a mut Option<Game>, seed: &str) -> &'a Game {
	let a = &g.areas;
	let hidden = a.hand.cards.iter().any(|c| c.core.face_down) || a.jokers.iter().any(|c| c.core.face_down);
	let stone = |c: &AnyCard| matches!(c, AnyCard::Playing(c) if c.is_stone());
	let stones = a.deck.iter().chain(&a.hand.cards).chain(&a.discard).any(PlayingCard::is_stone)
		|| a.shop_jokers.iter().chain(&a.pack_cards).any(stone);
	if !hidden && !stones {
		return g;
	}
	let copy = copy.get_or_insert_with(|| g.clone());
	copy.clone_from(g);
	if hidden {
		redeal(copy, seed);
	}
	conceal(copy);
	copy
}

/// The stones of `g`, those on offer too: nobody has seen their ranks and suits, but some effects bare them.
fn stones(g: &mut Game) -> impl Iterator<Item = &mut PlayingCard> {
	let a = &mut g.areas;
	let offered = a.shop_jokers.iter_mut().chain(&mut a.pack_cards).filter_map(|c| match c {
		AnyCard::Playing(c) => Some(c),
		AnyCard::Card(_) => None,
	});
	a.deck.iter_mut().chain(&mut a.hand.cards).chain(&mut a.discard).chain(offered).filter(|c| c.is_stone())
}

/// Puts another card under the stone `c`. The hand is sorted by the suit a card came with, too.
fn lay(c: &mut PlayingCard, rank: Rank, suit: Suit) {
	(c.rank, c.suit, c.orig_suit) = (rank, suit, suit);
}

/// Puts the same card under the stone `c` as under every other.
pub(crate) fn hide(c: &mut PlayingCard) {
	lay(c, Rank::Eight, Suit::Spades);
}

/// Puts the same card under every stone.
pub fn conceal(g: &mut Game) {
	stones(g).for_each(hide);
}

/// All that the player can tell cards by, in the order of a fresh deck. Only between cards that look the same, which it is
/// makes no difference, does the number decide that the game knows a card by.
pub(crate) fn looks(c: &PlayingCard) -> u64 {
	let (rank, suit) = if c.is_stone() { (0, 0) } else { (c.rank.id() - 1, 1 + c.suit as u8) };
	let fields = [
		(u64::from(b" SHCD"[usize::from(suit)]), 7),
		(u64::from(b" 23456789TJQKA"[usize::from(rank)]), 7),
		(c.enhancement as u64, 4),
		(c.seal.map_or(0, |s| 1 + s as u64), 3),
		(c.core.edition.map_or(0, |e| e as u64), 3),
		(u64::from(c.played_this_ante), 1),
		(c.perma_bonus.clamp(0.0, 32767.0) as u64, 15),
		(u64::from(c.core.id) & 0xff_ffff, 24),
	];
	fields.into_iter().fold(0, |key, (field, bits)| key << bits | field)
}

/// Whether the card `c` held in `g` multiplies when it scores.
fn multiplies(g: &Game, c: &PlayingCard) -> bool {
	if c.core.face_down || c.core.debuff {
		return false;
	}
	let (jokers, flags) = (&g.areas.jokers, g.areas.eval_flags());
	let held = |j: Joker| jokers.iter().any(|c| c.is_active_joker(j));
	let rank = |ids: &[u8]| c.effective_rank().is_some_and(|r| ids.contains(&r.id()));
	let suit = |s: Suit| c.is_suit(s, SuitTest::Scoring, flags.smeared);
	let idol = &g.round.idol_card;
	c.enhancement == Enhancement::Glass
		|| c.core.edition == Some(Edition::Polychrome)
		|| held(Joker::Triboulet) && rank(&[12, 13])
		|| held(Joker::Photograph) && c.is_face(held(Joker::Pareidolia))
		|| held(Joker::Ancient) && suit(g.round.ancient_suit)
		|| held(Joker::Idol) && rank(&[idol.rank.id()]) && suit(idol.suit)
}

/// Lays the cards of the hand that multiply behind those that add: played, they score from the left. Hanging Chad has the
/// first one score again, which should be one that multiplies.
pub(crate) fn lay_out(g: &mut Game) {
	let hand = &g.areas.hand.cards;
	if hand.len() > WIDTH {
		// The last cards of a hand this long are never played, but for those that Cerulean Bell holds: nothing goes without them. As
		// many of the others before them make room, the last ones.
		let (near, far) = hand.split_at(WIDTH);
		let far: Vec<&PlayingCard> = far.iter().filter(|c| c.forced.is_locked()).collect();
		let mut others = near.iter().filter(|c| !c.forced.is_locked()).count();
		let stay = others.saturating_sub(far.len());
		if !far.is_empty() {
			let near = near.iter().rev().filter(|c| {
				let goes = !c.forced.is_locked() && others > stay;
				others -= usize::from(goes);
				!goes
			});
			let mut order: Vec<u32> = near.map(|c| c.core.id).collect();
			order.reverse();
			order.extend(far.iter().map(|c| c.core.id));
			put_cards_in_order(g, &order);
		}
		return;
	}
	let chad = g.areas.jokers.iter().any(|c| c.is_active_joker(Joker::HangingChad));
	let (early, late): (Vec<&PlayingCard>, Vec<_>) = hand.iter().partition(|c| multiplies(g, c) == chad);
	if early.is_empty() || late.is_empty() {
		return;
	}
	let order: Vec<u32> = early.into_iter().chain(late).map(|c| c.core.id).collect();
	put_cards_in_order(g, &order);
}

/// Has `g` move the cards `order`, by their ids, to the front of the hand.
pub(crate) fn put_cards_in_order(g: &mut Game, order: &[u32]) {
	for (to, id) in order.iter().enumerate() {
		let from = g.areas.hand.cards.iter().position(|c| c.core.id == *id).expect("the card is held");
		if from != to {
			let (from, to) = (from as u8, to as u8);
			let _ = g.step(Action::MoveHand { from, to });
		}
	}
}

/// Puts the cards with these `ids` first in `hand`, in their order.
fn put_first(hand: &mut Vec<PlayingCard>, ids: impl Iterator<Item = u32>) {
	for (to, id) in ids.enumerate() {
		let from = hand.iter().position(|c| c.core.id == id).expect("the card is held");
		let c = hand.remove(from);
		hand.insert(to, c);
	}
}

/// The positions in hand that lie face down.
fn face_down(g: &Game) -> u32 {
	let hand = g.areas.hand.cards.iter().take(POSITIONS).enumerate();
	hand.filter(|(_, c)| c.core.face_down).fold(0, |m, (i, _)| m | 1 << i)
}

/// `g` where what is held face down is as little use to a play as it can be, if it could be of any: what clears the blind there
/// clears it whatever lies there. What all cards are made of stays, as that counts wherever they are.
fn at_worst(g: &Game) -> Option<Game> {
	let down = |c: &&PlayingCard| c.core.face_down;
	let mut held = g.areas.hand.cards.iter().filter(down).peekable();
	held.peek()?;
	let looks = [Joker::Baron, Joker::ShootTheMoon, Joker::RaisedFist, Joker::Blackboard];
	let looked_at = g.areas.jokers.iter().any(|c| looks.iter().any(|&j| c.is_active_joker(j)));
	if !looked_at && !held.any(|c| c.enhancement == Enhancement::Steel) {
		return None;
	}
	let mut g = g.clone();
	let a = &mut g.areas;
	for c in a.hand.cards.iter_mut().filter(|c| c.core.face_down) {
		// Raised Fist gets nothing from a debuffed two, and Blackboard wants no heart. With a stone another card would be the
		// lowest: it goes to the deck.
		(c.rank, c.suit, c.core.debuff) = (Rank::Two, Suit::Hearts, true);
		if c.is_stone() {
			let other = a.deck.iter_mut().find(|c| !c.is_stone());
			c.enhancement = other.map_or(Enhancement::Base, |o| std::mem::replace(&mut o.enhancement, Enhancement::Stone));
		}
	}
	Some(g)
}

/// Hands the numbers of the cards in the copy `g` out again, in the order of their looks: what chance picks there by the
/// numbers the game knows them by hangs no more on which is which. Cards that look the same are told apart by the suit they came
/// with, by which the game sorts a hand, too, then by how often they were played and how many hands had been when they were made,
/// then by whether they are known; those held that are the same in all of it go by their places.
pub(crate) fn renumber(g: &mut Game) {
	let a = &mut g.areas;
	let mut cards: Vec<_> = a.hand.cards.iter_mut().map(|c| (c.core.face_down, c))
		.chain(a.deck.iter_mut().map(|c| (true, c)))
		.chain(a.discard.iter_mut().map(|c| (c.wheel_flipped, c)))
		.chain(a.play.iter_mut().map(|c| (false, c)))
		.collect();
	let mut numbers: Vec<u32> = cards.iter().map(|(_, c)| c.core.id).collect();
	numbers.sort_unstable();
	// Among otherwise equal copies, the known ones keep the first numbers wherever
	// their unseen twins sit in the pool the simulator is about to deal anew.
	cards.sort_by_key(|(hidden, c)| {
		(looks(c) >> 24, if c.is_stone() { 0 } else { 1 + c.orig_suit as u8 }, c.times_played, c.core.hands_played_at_create.to_bits(), *hidden)
	});
	cards.into_iter().zip(numbers).for_each(|((_, c), id)| c.core.id = id);
	// retarget samples deck, hand and discards as one sequence. Group the unseen
	// discard slots and put the known ones in canonical order before redealing.
	a.discard.sort_unstable_by_key(|c| (c.wheel_flipped, c.core.face_down, c.core.id));
}

/// The same for the cards held in `g`, by their places, where The Hook takes two of them: others may look them up by number.
pub(crate) fn by_place(g: &mut Game) {
	if g.blind.active(BlindKind::Hook) {
		let hand = &mut g.areas.hand.cards;
		let mut numbers: Vec<u32> = hand.iter().map(|c| c.core.id).collect();
		numbers.sort_unstable();
		hand.iter_mut().zip(numbers).for_each(|(c, id)| c.core.id = id);
	}
}

impl Player {
	/// What a dollar made in the round of `g` is worth where clearing the blind is worth 1: less near the end of the
	/// run, when little is left to buy.
	pub(crate) fn worth_of_a_dollar(&self, g: &Game) -> f32 {
		let later = PLACES.saturating_sub(place(g) + 1);
		self.dollar * (later as f32 / 8.0).min(1.0)
	}

	/// Rates every move worth a look in `g`, whose hidden state is taken as the player may assume it (see
	/// [`assumed`]), into `w.moves`. Returns the move to make at once if there is one: a play that clears the blind
	/// for certain, or the only thing left to do. With `stay`, what does not clear it yet is rated beside such a play.
	/// Whoever makes the moves can put the jokers in one of the `orders` for each play (see [`copying`]).
	pub(crate) fn rate(
		&self,
		g: &Game,
		typical: &Typical,
		luck: &Luck,
		w: &mut Work,
		stay: bool,
		orders: &[Vec<u32>],
	) -> Option<Move> {
		let p = Position::new(g, typical);
		let Work {
			scratch,
			picks,
			cores,
			moves,
		} = w;
		selections(g, picks, cores);
		let any = |j: Joker| g.areas.jokers.iter().any(|c| c.is_active_joker(j));
		let misprint = any(Joker::Misprint);
		let lucky = |c: &PlayingCard| c.enhancement == Enhancement::Lucky && !c.core.debuff;
		// What no play escapes: Misprint's draw, the held cards The Hook takes before the hand scores, and the order of jokers
		// that lie face down.
		let hook = g.blind.active(BlindKind::Hook);
		let guess = g.areas.jokers.iter().any(|c| c.core.face_down);
		let unsure = misprint || hook || guess;
		// Cards held face down can help a play along, but only what clears the blind without their help does so for certain.
		let worst = at_worst(g);
		let low = worst.as_ref().unwrap_or(g);
		let chancy =
			unsure || worst.is_some() || any(Joker::Bloodstone) || any(Joker::Space) || g.areas.hand.cards.iter().any(lucky);
		let hidden = g.areas.hand.cards.iter().any(|c| c.core.face_down);
		let five = g.blind.active(BlindKind::Psychic) && g.areas.hand.cards.len() >= LONGEST;
		let spoils = Spoils::new(g);
		let dollar = self.worth_of_a_dollar(g);
		// Every hand type's best first, then the strongest of the rest.
		let mut seen = [false; KINDS];
		cores.sort_by_cached_key(|c| std::mem::replace(&mut seen[c.hand], true));
		cores.truncate(SCORED);
		// Where the cards held count for the score, or how many are played, cards thrown along with a play matter to it.
		let along = Along::new(g);
		let weighs = along.is_some();
		// Jokers that copy others can be put before every play where they bring the most for it. Where they lie face down the
		// streams differ in their order.
		let set_out = |copy: &mut Game, order: u8, stream: usize| {
			let jokers = &mut copy.areas.jokers;
			if let Some(k) = usize::from(order).checked_sub(1) {
				jokers.sort_by_key(|c| orders[k].iter().position(|&id| id == c.core.id));
			}
			if guess {
				// One order for every two streams, the second has it reversed: each joker comes before each other in half of them.
				let mut r = Xorshift::new(splitmix64(stream as u64 / 2));
				for i in (1..jokers.len()).rev() {
					jokers.swap(i, r.below(i + 1));
				}
				if stream % 2 == 1 {
					jokers.reverse();
				}
			}
		};
		// Lays the `cards` of a play, by their ids, first where their order matters. Returns where the play then stands.
		let seat = |copy: &mut Game, mask: u32, cards: &[u32]| -> CardMask {
			if cards.is_empty() {
				return CardMask::from_bits(mask);
			}
			put_first(&mut copy.areas.hand.cards, cards.iter().copied());
			CardMask::first(cards.len())
		};
		// Which card is best played first is only plain without Hanging Chad (see [`lay_out`]).
		let chad = any(Joker::HangingChad);
		let stand = |order: u8| standing(orders, order);
		// What a play scores when every chance effect fails, and the money it makes then.
		let streams = if unsure { 2 } else { 1 };
		let table = |k: usize| Table::new(low, stand((k / streams) as u8), &luck.0[k % streams], false);
		let tables: Vec<Table> = (0..(orders.len() + 1) * streams).map(table).collect();
		let sure = |scratch: &mut Scratch, mask: u32, cards: &[u32], order: u8| -> (f32, f32) {
			let score = |(k, l): (usize, &PseudoRandom)| {
				let told = &tables[usize::from(order) * streams + k];
				if !guess && let Some(made) = told.positions(mask, cards, &mut Slate::default()) {
					return (made.score() as f32, made.money as f32);
				}
				let copy = scratch.copy(low, l);
				set_out(copy, order, k);
				let mask = seat(copy, mask, cards);
				by_place(copy);
				copy.run.probabilities = 0.0;
				let score = copy.preview_hand(mask).unwrap_or(-1.0) as f32;
				(score, (copy.run.dollars - g.run.dollars) as f32)
			};
			let least = luck.0[..streams].iter().enumerate().map(score).min_by(|a, b| a.0.total_cmp(&b.0));
			least.expect("a stream")
		};
		// How often it clears the blind with them.
		let clears = |scratch: &mut Scratch, mask: u32, cards: &[u32], order: u8| -> f32 {
			let hit = |&(k, l): &(usize, &PseudoRandom)| {
				if !guess && let Some(made) = Table::new(g, stand(order), l, true).positions(mask, cards, &mut Slate::default()) {
					return made.score() as f32 >= p.need;
				}
				let copy = scratch.copy(g, l);
				set_out(copy, order, k);
				let mask = seat(copy, mask, cards);
				by_place(copy);
				copy.preview_play(mask).unwrap_or(-1.0) as f32 >= p.need
			};
			luck.0.iter().enumerate().filter(hit).count() as f32 / luck.0.len() as f32
		};
		// Whether it does even if every chance effect fails, Misprint draws nothing, face-down jokers stand in the worst order
		// and, against The Hook, nothing held counts for it. A card played face down could make any hand of it.
		let certain = |scratch: &mut Scratch, mask: u32, cards: &[u32], order: u8| -> bool {
			if mask & face_down(g) > 0 {
				return false;
			}
			let copy = scratch.copy(low, luck.first());
			set_out(copy, order, 0);
			copy.run.probabilities = 0.0;
			if guess {
				// Those that multiply first, and among them those that add before they do last.
				let late = |c: &Card| (!matches!(turn(c), 1 | 2), c.core.edition == Some(Edition::Holo));
				copy.areas.jokers.sort_by_key(late);
			}
			let idle = |c: &Card| {
				c.is_joker(Joker::Misprint)
					|| hook && c.is_joker(Joker::Blackboard)
					|| guess && (c.is_joker(Joker::Blueprint) || c.is_joker(Joker::Brainstorm))
			};
			// Their editions count all the same.
			for c in copy.areas.jokers.iter_mut().filter(|c| idle(c)) {
				c.kind = sim::card::Kind::Joker(Joker::CreditCard);
			}
			let mut mask = seat(copy, mask, cards);
			if hook {
				let hand = &mut copy.areas.hand.cards;
				let mut places = 0..;
				hand.retain(|_| places.next().is_some_and(|i| mask.contains(i)));
				mask = CardMask::first(hand.len());
			}
			copy.preview_play(mask).is_ok_and(|score| score as f32 >= p.need)
		};
		for c in cores.iter_mut() {
			let (score, money) = sure(scratch, c.play, &[], 0);
			c.score = score;
			c.paid = money + spoils.play(c.mask);
		}
		// Cores that score as much are tried in every order of the jokers.
		let mut tried = f32::INFINITY;
		if !orders.is_empty() {
			let mut strongest: Vec<&mut Core> = cores.iter_mut().collect();
			strongest.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));
			tried = strongest.iter().take(REORDERED).map(|c| c.score).fold(tried, f32::min);
			for c in strongest.into_iter().take(REORDERED) {
				for order in 1..=orders.len() as u8 {
					let (score, money) = sure(scratch, c.play, &[], order);
					if score > c.score {
						(c.score, c.paid, c.order) = (score, money + spoils.play(c.mask), order);
					}
				}
			}
		}
		// Blackboard may find other cards then than it does now.
		let later = any(Joker::Blackboard).then(|| Table::new(low, &[], luck.first(), false).on_average(true).for_later());
		for c in cores.iter_mut() {
			let made = later.as_ref().and_then(|t| t.positions(c.play, &[], &mut Slate::default()));
			c.made = made.map_or(c.score, |made| (made.chips * made.mult) as f32);
		}
		let best = cores.iter().max_by(|a, b| a.score.total_cmp(&b.score)).copied();
		let won = 1.0 + dollar * spoils.hand * (p.hands as f32 - 1.0);
		let done = |c: &Core, clear: f32, worth: f32| Move {
			play: true,
			mask: c.play,
			core: c.mask,
			clear,
			worth,
			score: 0.0,
			paid: c.paid,
			hand: c.hand,
			made: 0.0,
			order: c.order,
			left: clear * (p.hands as f32 - 1.0),
			reach: [0.0; REACHED],
		};
		let mut at_once = None;
		if !unsure && best.is_some_and(|b| b.score >= p.need) {
			let brings = |c: &Core| c.paid + spoils.held(c.play);
			let core = cores
				.iter()
				.filter(|c| c.score >= p.need)
				.max_by(|a, b| brings(a).total_cmp(&brings(b)).then(a.score.total_cmp(&b.score)))?;
			let worth = won + dollar * brings(core);
			let first = self.milk(low, &p, &spoils, picks, core, luck, scratch);
			at_once = Some(first.map_or(done(core, 1.0, worth), |first| Move {
				worth: worth + dollar * first.worth,
				..first
			}));
			if !stay {
				return at_once;
			}
		}
		let made = |thrown: u32, counts: &dyn Fn(usize) -> f32| {
			let left = cores.iter().filter(|c| c.mask & thrown == 0);
			left.map(|c| c.made * counts(c.hand)).fold(0.0, f32::max)
		};
		// An estimate is never certain, and against The Hook nothing is.
		let most = if hook { 0.995 } else { 0.9999f32 };
		let value = |out: [f32; 2], bonus: f32| {
			let clear = most.min(1.0 / (1.0 + (-out[0]).exp()));
			(clear, clear * (1.0 + dollar * bonus) + dollar * spoils.hand * out[1])
		};
		moves.clear();
		if p.discards > 0 {
			let mut draws = Draws::default();
			let frame = p.frame(p.hands, p.discards - 1, p.need, &mut draws);
			let shared = self.estimate.shared(&frame);
			moves.extend(picks.iter().map(|&(mask, _)| {
				let made = made(mask, &|_| 1.0);
				let after = p.after(mask, false);
				let paid = spoils.discard(mask);
				let bonus = paid + spoils.held(mask) + spoils.draw * after.1 as f32;
				let row = p.row(&frame, after, made, &mut draws);
				let out = self.estimate.of(&shared, &row);
				let (clear, worth) = value(out, bonus);
				Move {
					play: false,
					mask,
					core: 0,
					clear,
					worth,
					score: 0.0,
					paid,
					hand: KINDS,
					made,
					order: 0,
					left: out[1],
					reach: reached(&row),
				}
			}));
		}
		// What playing `c` with the positions `mask` leaves: the boss may bar hands from then on, Card Sharp make more of them.
		let after_play = |mask: u32, c: &Core, q: &Position<'_>, frame: &Frame, shared: &Sums, draws: &mut Draws| {
			let again = if p.arms(c.hand) { p.sharp } else { 1.0 };
			let made = made(mask, &|h| match h == c.hand {
				same if p.eye && same || p.mouth && !same => 0.0,
				true => again,
				false => 1.0,
			});
			let after = q.after(mask, true);
			let bonus = c.paid + spoils.held(mask) + spoils.draw * after.1 as f32;
			let row = q.row(frame, after, made, draws);
			let out = self.estimate.of(shared, &row);
			let (clear, worth) = value(out, bonus);
			Move {
				play: true,
				mask,
				core: c.mask,
				clear,
				worth,
				score: c.score,
				paid: c.paid,
				hand: c.hand,
				made,
				order: c.order,
				left: out[1],
				reach: reached(&row),
			}
		};
		// All plays of the cards of `c`, by what they score with what goes along.
		let with = |c: &Core| {
			let mask = c.mask;
			picks.iter().filter(move |p| p.1 == mask && (!five || p.0.count_ones() as usize == LONGEST)).map(|p| p.0)
		};
		let ways = |c: &Core, along: &Along, scratch: &mut Scratch| {
			along.ways(with(c), |mask| {
				// With the board clear another joker may be the one to copy.
				let anew = c.score >= tried && along.clears_board(mask) && !along.clears_board(c.play);
				let orders = if anew { 0..=orders.len() as u8 } else { c.order..=c.order };
				let told = orders.map(|order| (sure(scratch, mask, &[], order), order));
				let ((score, money), order) = told.min_by(|a, b| b.0.0.total_cmp(&a.0.0)).expect("an order");
				Core { score, paid: money + spoils.play(c.mask), order, ..*c }
			})
		};
		let mut draws = Draws::default();
		if p.hands > 1 {
			let clears = |c: &Core| at_once.is_some() && c.score >= p.need;
			let mut follow = |c: &Core, plays: &mut dyn Iterator<Item = u32>| {
				if c.score >= p.need && !unsure {
					// What goes along is enough for it.
					let sure = |mask: u32| Move {
						mask,
						score: c.score,
						..done(c, 1.0, won + dollar * (c.paid + spoils.held(mask)))
					};
					moves.extend(plays.map(sure));
					return;
				}
				let mut changed = None;
				let q = p.barred(c.hand, &mut changed);
				draws.aim();
				let frame = q.frame(
					p.hands - 1,
					p.discards,
					(p.need - c.score.max(0.0)).max(1.0),
					&mut draws,
				);
				let shared = self.estimate.shared(&frame);
				moves.extend(plays.map(|mask| after_play(mask, c, &q, &frame, &shared, &mut draws)));
			};
			for c in cores.iter().filter(|c| (c.score > 0.0 || p.discards == 0) && !clears(c)) {
				match &along {
					Some(along) => ways(c, along, scratch).iter().for_each(|(c, plays)| follow(c, &mut plays.iter().copied())),
					None => follow(c, &mut with(c)),
				}
			}
		} else if at_once.is_none() && (chancy || weighs || chad) {
			let last = |c: &Core, mask: u32| Move {
				mask,
				score: c.score,
				..done(c, 0.0, 0.0)
			};
			for c in cores.iter() {
				match &along {
					Some(along) => moves.extend(ways(c, along, scratch).iter().flat_map(|(c, plays)| plays.iter().map(|&mask| last(c, mask)))),
					None => moves.push(last(c, c.play)),
				}
			}
		}
		if moves.is_empty() && at_once.is_some() {
			return at_once;
		}
		if moves.is_empty() {
			// The last hand does not clear the blind, or every card is face down.
			let any = picks.iter().map(|p| p.0).max_by_key(|m| m.count_ones()).unwrap_or(1);
			let blind = Core {
				play: any,
				hand: KINDS,
				..Core::default()
			};
			return Some(done(&best.unwrap_or(blind), 0.0, 0.0));
		}
		// Cards thrown along can matter to the score (steel, held-card jokers), and chance can clear the blind: look
		// at the best plays again as they are.
		moves.sort_unstable_by(|a, b| b.worth.total_cmp(&a.worth).then(b.score.total_cmp(&a.score)));
		// Where they do matter that takes more looks: until nothing is left that could be a better way to play the same scoring
		// cards.
		let mut looks = if weighs { 4 * CHECKED } else { CHECKED };
		if guess || chad || weighs && p.hands == 1 {
			// Which jokers or cards come first tells more than any estimate; and on the last hand one play has to clear the blind.
			looks *= 2;
		}
		let mut found: Vec<(u32, f32)> = Vec::new();
		let mut lined: Vec<((u32, u8), Option<Vec<u32>>)> = Vec::new();
		for v in moves.iter_mut().filter(|v| v.play) {
			if looks == 0 {
				break;
			}
			if weighs && found.iter().any(|&(core, worth)| core == v.core && worth > 0.0 && worth >= v.worth) {
				continue;
			}
			looks -= 1;
			let mut cards = Vec::new();
			if chad {
				// Cards thrown along do not score: the order of those that do is the same with and without them.
				let of = (if five { v.mask } else { v.core }, v.order);
				let k = lined.iter().position(|l| l.0 == of).unwrap_or_else(|| {
					lined.push((of, line_up(g, of.0, stand(of.1), luck, scratch).map(|best| best.1)));
					lined.len() - 1
				});
				if let Some(order) = &lined[k].1 {
					cards.extend(order);
					let along = v.mask & !of.0;
					let hand = g.areas.hand.cards.iter().enumerate();
					cards.extend(hand.filter(|(i, _)| *i < POSITIONS && along >> i & 1 == 1).map(|(_, c)| c.core.id));
				}
			}
			let (mut score, mut money) = if hidden {
				(v.score, v.paid)
			} else {
				sure(scratch, v.mask, &cards, v.order)
			};
			if chad && weighs && !hidden && score < p.need && 2.0 * score >= p.need {
				// What is left in hand can make another order the better one: that is looked into where it may be enough.
				cards = line_up(g, v.mask, stand(v.order), luck, scratch).map_or_else(Vec::new, |best| best.1);
				(score, money) = sure(scratch, v.mask, &cards, v.order);
			}
			let paid = if hidden { money } else { money + spoils.play(v.core) };
			let cleared = won + dollar * (paid + spoils.held(v.mask));
			if score >= p.need && !unsure {
				(v.score, v.clear, v.worth, v.paid) = (score, 1.0, cleared, paid);
				(v.left, v.reach) = (p.hands as f32 - 1.0, [0.0; REACHED]);
				at_once = at_once.or(Some(*v));
				if !stay {
					return at_once;
				}
				found.push((v.core, v.worth));
				continue;
			}
			if p.hands > 1 && ((score - v.score).abs() > 0.01 * v.score.abs() || (paid - v.paid).abs() > 0.1) {
				let core = Core {
					mask: v.core,
					hand: v.hand,
					score,
					paid,
					order: v.order,
					..Core::default()
				};
				let mut changed = None;
				let q = p.barred(v.hand, &mut changed);
				draws.aim();
				let frame = q.frame(p.hands - 1, p.discards, (p.need - score.max(0.0)).max(1.0), &mut draws);
				let shared = self.estimate.shared(&frame);
				*v = after_play(v.mask, &core, &q, &frame, &shared, &mut draws);
			}
			if chancy {
				let mut hit = clears(scratch, v.mask, &cards, v.order);
				let always = hit == 1.0 && certain(scratch, v.mask, &cards, v.order);
				if hit == 1.0 && !always {
					// The few draws looked at do not tell how often it fails.
					hit -= 0.5 / luck.0.len() as f32;
				}
				v.clear = if always && !hook { 1.0 } else { most.min(hit + (1.0 - hit) * v.clear) };
				v.left = hit * (p.hands as f32 - 1.0) + (1.0 - hit) * v.left;
				if v.clear >= 1.0 {
					v.reach = [0.0; REACHED];
				}
				v.worth = hit * cleared + (1.0 - hit) * v.worth;
			}
			found.push((v.core, v.worth));
		}
		at_once
	}

	/// With the play `core` at hand that clears the blind for certain: a discard to make first because it pays, if it
	/// leaves that play as good.
	#[allow(clippy::too_many_arguments)]
	fn milk(
		&self,
		g: &Game,
		p: &Position<'_>,
		spoils: &Spoils,
		picks: &[(u32, u32)],
		core: &Core,
		luck: &Luck,
		scratch: &mut Scratch,
	) -> Option<Move> {
		// What is drawn could spoil the play here.
		let risky = g.blind.active(BlindKind::FinalBell)
			|| g.areas.jokers.iter().any(|c| {
				c.core.face_down || c.is_active_joker(Joker::Blackboard) || c.is_active_joker(Joker::RaisedFist)
			});
		if p.discards == 0 || risky || core.order > 0 || self.worth_of_a_dollar(g) <= 0.0 {
			return None;
		}
		let gain = |mask: u32| {
			spoils.discard(mask) + spoils.held(mask) - spoils.held(0) + spoils.draw * p.after(mask, false).1 as f32
		};
		// What lies face down could do anything in the discard.
		let idle = picks.iter().filter(|m| m.0 & (core.play | face_down(g)) == 0);
		let mut worthwhile: Vec<(f32, u32)> = idle.map(|m| (gain(m.0), m.0)).filter(|m| m.0 >= LEAST_GAIN).collect();
		worthwhile.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
		let old: Vec<_> = g.areas.hand.cards.iter().map(|c| c.core.id).collect();
		let played: Vec<_> = old.iter().take(POSITIONS).enumerate().filter(|(k, _)| core.play >> k & 1 == 1).map(|x| *x.1).collect();
		let at = |c: &PlayingCard| old.iter().position(|&id| id == c.core.id).unwrap_or(old.len());
		let mut still_clears = |mask: u32| {
			let copy = scratch.copy(g, luck.first());
			copy.run.probabilities = 0.0;
			if copy.step(Action::Discard(CardMask::from_bits(mask))).is_err() {
				return false;
			}
			// Which cards are drawn must not tell, nor how the hand is laid out with them: what was held stays in order, and they are
			// in nobody's hand, but count among all cards still.
			let a = &mut copy.areas;
			a.hand.cards.sort_by_key(at);
			let kept = a.hand.cards.partition_point(|c| at(c) < old.len());
			a.discard.extend(a.hand.cards.drain(kept..));
			let mut again = CardMask::EMPTY;
			for (i, c) in copy.areas.hand.cards.iter().enumerate() {
				if played.contains(&c.core.id) {
					again.insert(i);
				}
			}
			let told = Table::new(copy, &[], &copy.rng, false).positions(again.bits(), &[], &mut Slate::default());
			let score = told.map_or_else(|| copy.preview_play(again).unwrap_or(-1.0), |made| made.score());
			score as f32 >= p.need
		};
		let &(gain, mask) = worthwhile.iter().take(CHECKED).find(|m| still_clears(m.1))?;
		Some(Move {
			play: false,
			mask,
			core: 0,
			clear: 1.0,
			worth: gain,
			score: 0.0,
			paid: spoils.discard(mask),
			hand: KINDS,
			made: core.score,
			order: 0,
			left: p.hands as f32 - 1.0,
			reach: [1.0; REACHED],
		})
	}

	/// The best-rated move. With `noise`, one sampled around it.
	fn choose(&self, g: &Game, typical: &Typical, luck: &Luck, w: &mut Work, noise: Option<&mut Xorshift>) -> Move {
		if let Some(m) = self.rate(g, typical, luck, w, false, &[]) {
			return m;
		}
		let mut noise = noise;
		let key = |m: &Move| match &mut noise {
			None => m.worth,
			Some(rng) => {
				// Gumbel noise on the log-odds to clear: a softmax sample.
				let u = ((rng.next_u64() >> 11) as f32 / (1u64 << 53) as f32).clamp(1e-9, 1.0 - 1e-6);
				let clear = m.clear.clamp(1e-4, 1.0 - 1e-4);
				(clear / (1.0 - clear)).ln() - 0.25 * (-u.ln()).ln()
			}
		};
		let keys: Vec<f32> = w.moves.iter().map(key).collect();
		let best = (0..keys.len())
			.max_by(|&a, &b| keys[a].total_cmp(&keys[b]))
			.expect("rate leaves moves");
		w.moves[best]
	}

	/// The estimated chance to clear each of `blinds` with the build of `g`, from before the first hand is dealt, and
	/// the build's typical scores (see [`Typical::levels`]). `g` holds the whole deck and no hand.
	pub fn ahead(&self, g: &Game, typical: &Typical, blinds: &[Ahead], out: &mut [f32]) -> [f32; LEVELS] {
		let mut p = Position::new(g, typical);
		let (levels, usual) = (p.levels, p.repeated(p.hands));
		let raised = |by: f32| levels.map(|l| l + by.log2());
		for (b, out) in blinds.iter().zip(out) {
			if b.chips <= 0.0 {
				continue;
			}
			p.need = b.chips;
			(p.hands, p.discards, p.size) = (b.hands, b.discards, b.size);
			p.boss = traits(|k| b.boss == Some(k));
			// The Eye has no hand count twice.
			let by = if b.boss == Some(BlindKind::Eye) { 1.0 } else { p.repeated(b.hands) };
			let t = typical.multiplied(by);
			let (shared, x) = Position { typical: &t, levels: raised(by), ..p }.start();
			*out = 1.0 / (1.0 + (-self.estimate.of(&self.estimate.shared(&shared), &x)[0]).exp());
		}
		raised(usual)
	}

	/// The move the player makes in `g`, a round. `turn` tells the decisions of a blind apart.
	pub fn decide(&self, g: &Game, seed: u64, turn: u64, w: &mut Work) -> Move {
		let luck = Luck::new(seed);
		let mut copy = None;
		let view = assumed(g, &mut copy, &format!("g{seed:x}.{turn}"));
		let t = Typical::new(view, luck.first(), &mut w.scratch);
		match self.effort {
			Some(effort) => self.look(g, view, &t, &luck, seed ^ turn, effort, w),
			None => self.choose(view, &t, &luck, w, None),
		}
	}

	/// Plays the blind `g` is in to its end, handing the inputs of the estimates of its start and of what every move
	/// left behind to `log`. Returns whether it was cleared. With `explore`, that share of the moves is sampled
	/// instead of the best.
	pub fn play(&self, g: &mut Game, seed: u64, explore: f64, w: &mut Work, mut log: impl FnMut(&Row)) -> bool {
		let mut rng = Xorshift::new(splitmix64(seed));
		let luck = Luck::new(seed);
		let mut typical: Option<Typical> = None;
		let mut copy: Option<Game> = None;
		for turn in 0..40u64 {
			if g.flow.phase != Phase::Round {
				break;
			}
			let view = assumed(g, &mut copy, &format!("g{seed:x}.{turn}"));
			let t = typical.get_or_insert_with(|| Typical::new(view, &luck.0[0], &mut w.scratch));
			let p = Position::new(view, t);
			if turn == 0 {
				log(&opening(view, t));
			}
			let m = match self.effort {
				Some(effort) => self.look(g, view, t, &luck, seed ^ turn, effort, w),
				None => {
					let noise = rng.chance(explore).then_some(&mut rng);
					self.choose(view, t, &luck, w, noise)
				}
			};
			let order = if m.play { line_up(view, m.mask, &[], &luck, &mut w.scratch) } else { None };
			let action = laid(g, &m, order);
			match p.make(g, &m, action) {
				Ok(Some(row)) => log(&row),
				Ok(None) => {}
				Err(_) => break,
			}
			if m.play {
				typical = None;
			}
		}
		!matches!(g.flow.phase, Phase::Round | Phase::GameOver)
	}
}

/// The inputs of the estimate for the blind that `view` shows just begun, before its first hand was dealt.
fn opening(view: &Game, t: &Typical) -> Row {
	let mut whole = Position::new(view, t);
	for c in view.areas.hand.cards.iter().filter(|c| !c.core.face_down) {
		whole.deck.add(Face::of(c, t.flags.smeared));
	}
	whole.levels = t.levels(&whole.deck);
	whole.start().1
}

/// The orders of the jokers `order` in which `id` copies each of the others: Blueprint its right neighbour, Brainstorm the
/// leftmost.
pub(crate) fn copies(order: &[u32], id: u32, brainstorm: bool) -> impl Iterator<Item = Vec<u32>> + use<> {
	let rest: Vec<u32> = order.iter().copied().filter(|&o| o != id).collect();
	(0..rest.len()).map(move |at| {
		let mut order = rest.clone();
		if brainstorm {
			let first = order.remove(at);
			order.insert(0, first);
			order.push(id);
		} else {
			order.insert(at, id);
		}
		order
	})
}

/// Has every joker of `g` that copies others copy the first there is of `acts`, those that act as something is about to happen.
/// Returns how the jokers stood, if that moved any. Not while one lies face down: nobody knows which is which.
pub(crate) fn pose(g: &mut Game, acts: &[Joker]) -> Option<Vec<u32>> {
	let jokers = &g.areas.jokers;
	if jokers.iter().any(|c| c.core.face_down) {
		return None;
	}
	let target = acts.iter().find_map(|&j| jokers.iter().find(|c| c.is_active_joker(j)))?.core.id;
	let before: Vec<u32> = jokers.iter().map(|c| c.core.id).collect();
	let mut order = before.clone();
	// One that copies the leftmost, too, copies what that one does.
	for (copier, brainstorm) in [(Joker::Brainstorm, true), (Joker::Blueprint, false)] {
		for id in jokers.iter().filter(|c| c.is_active_joker(copier)).map(|c| c.core.id) {
			let at = order.iter().filter(|&&o| o != id).position(|&o| o == target)?;
			order = copies(&order, id, brainstorm).nth(at)?;
		}
	}
	spare(g, &mut order);
	(order != before).then(|| {
		put_in_order(g, &order);
		before
	})
}

/// Puts Ceremonial Dagger last in the `order` of the jokers of `g`, where it has no neighbour to destroy.
pub(crate) fn spare(g: &Game, order: &mut [u32]) {
	let dagger = |id: &u32| g.areas.jokers.iter().any(|c| c.core.id == *id && c.is_joker(Joker::Ceremonial));
	order.sort_by_key(dagger);
}

/// The jokers that act as the cards at the positions `mask` are discarded, as far as the player sees it; what brings the most first.
fn tossing(g: &Game, mask: u32) -> Vec<Joker> {
	let pareidolia = g.areas.jokers.iter().any(|c| c.is_active_joker(Joker::Pareidolia));
	let hand = g.areas.hand.cards.iter().take(POSITIONS).enumerate();
	let thrown = || hand.clone().filter(|(i, c)| mask >> i & 1 == 1 && !c.core.face_down && !c.core.debuff).map(|(_, c)| c);
	let mailed = thrown().any(|c| c.effective_rank() == Some(g.round.mail_rank.rank));
	let faces = thrown().filter(|c| c.is_face(pareidolia)).count() >= 3;
	let first = g.round.discards_used <= 0.0;
	let all = [(mailed, Joker::Mail), (faces, Joker::Faceless), (first, Joker::Burnt)];
	all.into_iter().filter(|x| x.0).map(|x| x.1).collect()
}

/// The orders in which one of the jokers of `g` that copy others copies another one than now. None while a joker lies face
/// down: nobody knows which is which.
pub(crate) fn copying(g: &Game) -> Vec<Vec<u32>> {
	let jokers = &g.areas.jokers;
	if jokers.iter().any(|c| c.core.face_down) {
		return Vec::new();
	}
	let now: Vec<u32> = jokers.iter().map(|c| c.core.id).collect();
	let copiers = jokers.iter().filter(|c| c.is_active_joker(Joker::Blueprint) || c.is_active_joker(Joker::Brainstorm));
	let all = copiers.flat_map(|c| copies(&now, c.core.id, c.is_active_joker(Joker::Brainstorm)));
	all.filter(|order| *order != now).collect()
}

/// The one of the `orders` of [`copying`] that a move's number `order` stands for, empty where the jokers stay as they are.
pub(crate) fn standing(orders: &[Vec<u32>], order: u8) -> &[u32] {
	usize::from(order).checked_sub(1).map_or(&[][..], |k| &orders[k])
}

/// Puts the jokers of `g` in the `order` of their ids, passing over those that are gone.
pub(crate) fn put_in_order(g: &mut Game, order: &[u32]) {
	let mut to = 0;
	for id in order {
		let Some(from) = g.areas.jokers.iter().position(|c| c.core.id == *id) else { continue };
		if from != to {
			let (from, to) = (from as u8, to as u8);
			let _ = g.step(Action::MoveJoker { from, to });
		}
		to += 1;
	}
}

/// The cards of the play `mask`, by their ids, in the order that scores most with the jokers in the order `jokers` (as they
/// stand if it is empty), if it is not the one they are in (see [`lay_out`]): some jokers look at the first. With what it
/// scores then without luck.
pub(crate) fn line_up(view: &Game, mask: u32, jokers: &[u32], luck: &Luck, scratch: &mut Scratch) -> Option<(f64, Vec<u32>)> {
	let hand = &view.areas.hand.cards;
	let at: Vec<usize> = (0..hand.len().min(POSITIONS)).filter(|i| mask >> i & 1 == 1).collect();
	let times = |i: usize| multiplies(view, &hand[i]);
	let first = |c: &Card| c.is_active_joker(Joker::HangingChad) || c.is_active_joker(Joker::Photograph);
	let matters = at.iter().any(|&i| times(i)) || view.areas.jokers.iter().any(first);
	if at.len() < 2 || !matters || hand.iter().any(|c| c.core.face_down) {
		return None;
	}
	let table = Table::new(view, jokers, luck.first(), false);
	let mut score = |order: &[usize]| -> f64 {
		let cards: Vec<u32> = order.iter().map(|&i| hand[i].core.id).collect();
		if let Some(made) = table.positions(mask, &cards, &mut Slate::default()) {
			return made.score();
		}
		let copy = scratch.copy(view, luck.first());
		copy.run.probabilities = 0.0;
		copy.areas.jokers.sort_by_key(|c| jokers.iter().position(|&id| id == c.core.id));
		put_first(&mut copy.areas.hand.cards, cards.into_iter());
		by_place(copy);
		copy.preview_hand(CardMask::first(order.len())).unwrap_or(-1.0)
	};
	let mut later = at.clone();
	later.sort_by_key(|&i| times(i));
	let mut best = (score(&at) * 1.0001, None);
	let mut consider = |order: Vec<usize>| {
		if order != at {
			let s = score(&order);
			if s > best.0 {
				best = (s, Some(order));
			}
		}
	};
	// Each of them first, or last.
	for k in 0..later.len() {
		let mut order = later.clone();
		let c = order.remove(k);
		let mut end = order.clone();
		order.insert(0, c);
		end.push(c);
		consider(order);
		consider(end);
	}
	consider(later);
	let (most, order) = best;
	order.map(|order| (most, order.into_iter().map(|i| hand[i].core.id).collect()))
}

/// The action of the move `m` in `g`, with the cards of a play laid in the order that scores most, if [`line_up`] has found
/// another one than they are in.
fn laid(g: &mut Game, m: &Move, best: Option<(f64, Vec<u32>)>) -> Action {
	let Some((_, order)) = best else { return m.action() };
	put_cards_in_order(g, &order);
	Action::Play(CardMask::first(order.len()))
}

/// What the `numbers` on the `jokers` add up to: mult, chips, and all times mult as a binary logarithm.
fn counters(jokers: &[Card], numbers: impl Iterator<Item = Numbers>) -> [f64; 3] {
	let mut sum = [0.0; 3];
	for (c, n) in jokers.iter().zip(numbers) {
		sum[0] += n.mult;
		sum[1] += n.chips;
		sum[2] += n.x_mult.max(1.0).log2() + c.ability.caino_xmult.max(1.0).log2();
	}
	sum
}

/// Whether what is played or discarded changes the numbers on a joker.
fn grows(j: Joker) -> bool {
	use Joker as J;
	matches!(
		j,
		J::GreenJoker
			| J::RideTheBus
			| J::Runner
			| J::IceCream
			| J::Square
			| J::Trousers
			| J::Wee
			| J::LuckyCat
			| J::Castle
			| J::HitTheRoad
			| J::Yorick
			| J::Ramen
			| J::Obelisk
			| J::Vampire
			| J::Glass
			| J::Caino
	)
}

/// Plays worth a look of the same cards that score, with other cards thrown along, at most.
const ALONG: usize = 5;

/// How many moves of a kind to show, of the first `of` as they are rated: the `best` ones, with no more than `alike` plays of the same
/// cards that score, and `more` drawn from the others.
#[derive(Clone, Copy)]
pub struct Shown {
	pub best: usize,
	pub alike: usize,
	pub more: usize,
	pub of: usize,
}

impl Shown {
	fn half(self) -> Shown {
		Shown { best: self.best / 2, more: self.more / 2, of: self.of / 2, ..self }
	}

	/// Adds those of `all`, the best-rated first, that are to be shown.
	fn pick(self, all: &[Move], r: &mut Xorshift, out: &mut Vec<Move>) {
		let (first, mut next) = (out.len(), Vec::with_capacity(all.len()));
		for m in all {
			let alike = || out[first..].iter().filter(|o| m.play && o.core == m.core).count();
			if out.len() - first < self.best && alike() < self.alike {
				out.push(*m);
			} else {
				next.push(*m);
			}
		}
		let (mut more, mut left) = (self.more, next.len());
		for m in next {
			if r.below(left) < more {
				out.push(m);
				more -= 1;
			}
			left -= 1;
		}
	}
}

impl From<usize> for Shown {
	fn from(n: usize) -> Shown {
		Shown { best: n, alike: 3, more: 0, of: usize::MAX }
	}
}

/// How far a move may be behind the best-rated one to be shown for the jokers it has grow, and what a step of theirs counts for
/// when one such move is picked.
const BEHIND: f32 = 0.05;
const STEP: f32 = 0.01;

/// How much a move brings of something that the chance to clear the blind says nothing of, in steps.
type Rule<'g> = Box<dyn Fn(&Move) -> f32 + 'g>;

/// What moves in `g` bring beside clearing the blind: a rule for every joker that grows, makes cards or changes them by what is
/// played or discarded, and two for the money, of plays and of discards, that is made beyond what the `best`-rated one makes.
fn growers<'g>(g: &'g Game, best: &Move, spoils: &'g Spoils) -> Vec<Rule<'g>> {
	use Joker as J;
	let (hand, r) = (&g.areas.hand.cards, &g.round);
	let any = |j: J| g.areas.jokers.iter().any(|c| c.is_active_joker(j));
	let which = |is: &dyn Fn(&PlayingCard) -> bool| {
		let all = hand.iter().take(WIDTH).enumerate().filter(|(_, c)| !c.core.face_down && !c.core.debuff && is(c));
		all.fold(0u32, |m, (i, _)| m | 1 << i)
	};
	let of = |r: Rank| which(&|c| c.effective_rank() == Some(r));
	let all_faces = any(J::Pareidolia);
	let faces = || which(&|c| c.is_face(all_faces));
	let count = |x: u32| x.count_ones() as f32;
	let one = |yes: bool| f32::from(u8::from(yes));
	let lone = |m: &Move| m.mask.count_ones() == 1;
	let straights = [H::Straight.index(), H::StraightFlush.index()];
	let room = g.areas.consumable_room();
	let mut out: Vec<Rule> = Vec::new();
	let mut add = |yes: bool, rule: Rule<'g>| {
		if yes {
			out.push(rule);
		}
	};
	// So many of the cards score, or are thrown away.
	let scores = |cards: u32| -> Rule<'g> { Box::new(move |m| if m.play { count(m.core & cards) } else { 0.0 }) };
	let goes = |cards: u32| -> Rule<'g> { Box::new(move |m| if m.play { 0.0 } else { count(m.mask & cards) }) };
	let hands = |some: &'static [H]| -> Rule<'g> { Box::new(move |m| one(m.play && some.iter().any(|h| h.index() == m.hand))) };

	add(any(J::Square), Box::new(move |m| one(m.play && m.mask.count_ones() == 4)));
	if any(J::Blackboard) {
		// Nothing of what it minds is to be left in the end, and it minds what a boss has debuffed as well.
		let smeared = g.areas.eval_flags().smeared;
		let minds = hand.iter().take(WIDTH).enumerate().filter(|(_, c)| !c.core.face_down && !black(c, smeared));
		add(true, goes(minds.fold(0, |m, (i, _)| m | 1 << i)));
	}
	if any(J::RideTheBus) {
		// Any face that scores takes away all it has.
		let faces = faces();
		add(true, Box::new(move |m| one(m.play && m.core & faces == 0)));
	}
	add(any(J::Runner), hands(&[H::Straight, H::StraightFlush]));
	add(any(J::Trousers), hands(&[H::TwoPair, H::FullHouse, H::FlushHouse]));
	add(any(J::Wee), scores(of(Rank::Two)));
	add(any(J::Hiker), scores(which(&|_| true)));
	add(any(J::LuckyCat), scores(which(&|c| c.enhancement == Enhancement::Lucky)));
	add(any(J::HitTheRoad), goes(of(Rank::Jack)));
	add(any(J::Yorick), goes(u32::MAX));
	if any(J::Castle) {
		let smeared = g.areas.eval_flags().smeared;
		add(true, goes(which(&|c| c.is_suit(r.castle_suit, SuitTest::Flush, smeared))));
	}
	// Midas Mask gilds what Vampire then takes.
	let gilds = any(J::MidasMask);
	if any(J::Vampire) {
		add(true, scores(which(&|c| c.enhancement != Enhancement::Base) | if gilds { faces() } else { 0 }));
	} else if gilds {
		add(true, scores(faces() & which(&|c| c.enhancement != Enhancement::Gold)));
	}
	let played: [f64; KINDS] = std::array::from_fn(|k| g.hands[HandType::ALL[k]].played);
	add(any(J::Obelisk), Box::new(move |m| one(m.play && m.hand < KINDS && (0..KINDS).any(|h| h != m.hand && played[h] > played[m.hand]))));
	let most = played.iter().copied().fold(1.0, f64::max);
	add(any(J::Supernova) || any(J::Space), Box::new(move |m| one(m.play && m.hand < KINDS && played[m.hand] >= most)));

	// What makes other cards, as long as there is room for them.
	add(room && any(J::J8Ball), scores(of(Rank::Eight)));
	let aces = of(Rank::Ace);
	add(room && any(J::Superposition), Box::new(move |m| one(m.play && m.core & aces != 0 && straights.contains(&m.hand))));
	add(room && any(J::Seance), hands(&[H::StraightFlush]));
	// How much more than a plain low card the lone one of a move is, which is copied or destroyed. One that the boss forces can
	// lie beyond the first [`WIDTH`].
	let good = move |m: &Move| {
		let c = &hand[m.mask.trailing_zeros() as usize];
		if c.core.face_down {
			return 0.0;
		}
		let more = 2.0 * one(c.enhancement != Enhancement::Base) + 2.0 * one(c.core.edition.is_some()) + one(c.seal.is_some());
		more + c.effective_rank().map_or(0.0, |r| f32::from(r.id()) / 14.0)
	};
	let first = r.hands_played <= 0.0;
	add(first && any(J::Dna), Box::new(move |m| if m.play && lone(m) { 1.0 + good(m) } else { 0.0 }));
	let sixes = of(Rank::Six);
	add(first && room && any(J::SixthSense), Box::new(move |m| one(m.play && lone(m) && m.mask & sixes != 0)));
	let first = r.discards_used <= 0.0;
	add(first && any(J::Trading), Box::new(move |m| if !m.play && lone(m) { f32::max(2.0 - good(m), 0.5) } else { 0.0 }));
	if first && any(J::Burnt) {
		// The hand it raises counts by how often it is played.
		let (total, flags) = (played.iter().sum::<f64>().max(1.0), g.areas.eval_flags());
		add(true, Box::new(move |m| {
			if m.play {
				return 0.0;
			}
			let cards: Vec<&PlayingCard> = hand.iter().take(POSITIONS).enumerate().filter(|(i, _)| m.mask >> i & 1 == 1).map(|x| x.1).collect();
			hand_eval::evaluate(&cards, flags).top.map_or(0.0, |top| 2.0 * (played[top.hand.index()] / total) as f32)
		}));
	}
	let least = best.paid + spoils.held(best.mask) + 1.0;
	for play in [true, false] {
		add(true, Box::new(move |m| {
			let pays = m.paid + spoils.held(m.mask);
			if m.play == play && pays >= least { (pays - least + 1.0) / 2.0 } else { 0.0 }
		}));
	}
	out
}

/// Adds to the options `out` of `view`, for everything that [`growers`] has a rule for, the best-rated move that brings it, unless
/// one is there that is no worse and brings as much; where a play clears the blind for certain, also one that does so and brings
/// it. Not for cards that cannot be seen.
fn grow(view: &Game, player: &Player, luck: &Luck, w: &Work, out: &mut Vec<Move>) {
	let (Some(best), false) = (out.first().copied(), face_down(view) != 0) else { return };
	let spoils = Spoils::new(view);
	let need = (view.blind.chips - view.round.chips) as f32;
	// What clears the blind for certain and has other cards thrown along may score less for that.
	let table = Table::new(view, &[], luck.first(), false);
	let dollar = player.worth_of_a_dollar(view);
	let won = 1.0 + dollar * spoils.hand * (view.round.hands_left as f32 - 1.0);
	for of in growers(view, &best, &spoils) {
		let rated = |m: &Move| m.worth + STEP * of(m);
		let mut found: Vec<Move> = Vec::with_capacity(2);
		let near = w.moves.iter().filter(|m| m.worth >= best.worth - BEHIND && of(m) > 0.0);
		found.extend(near.max_by(|a, b| rated(a).total_cmp(&rated(b))));
		if best.clear >= 1.0 {
			let sure = w.cores.iter().filter(|c| c.score >= need && c.order == 0);
			let all = sure.flat_map(|c| w.picks.iter().filter(|p| p.1 == c.mask).map(move |&(mask, _)| (c, mask)));
			let all = all.map(|(c, mask)| Move {
				play: true,
				mask,
				core: c.mask,
				clear: 1.0,
				worth: won + dollar * (c.paid + spoils.held(mask)),
				score: c.score,
				paid: c.paid,
				hand: c.hand,
				made: 0.0,
				order: 0,
				left: view.round.hands_left as f32 - 1.0,
				reach: [0.0; REACHED],
			});
			// As it scores and pays with all its cards, if it clears the blind so.
			let whole = |m: Move| {
				let made = table.positions(m.mask, &[], &mut Slate::default())?;
				let (score, paid) = (made.score() as f32, made.money as f32 + spoils.play(m.core));
				(score >= need).then(|| Move { score, paid, worth: won + dollar * (paid + spoils.held(m.mask)), ..m })
			};
			let mut some: Vec<Move> = all.filter(|m| of(m) > 0.0).collect();
			some.sort_unstable_by(|a, b| rated(b).total_cmp(&rated(a)));
			found.extend(some.into_iter().take(CHECKED).find_map(whole));
		}
		for m in found {
			let as_good = |o: &Move| o.play == m.play && (o.mask == m.mask || o.worth >= m.worth && o.clear >= m.clear && of(o) >= of(&m));
			if !out.iter().any(as_good) {
				out.push(m);
			}
		}
	}
}

/// A move worth a look, and what it adds to the numbers on the jokers (see [`counters`]), Supernova's among them.
pub struct Choice {
	pub m: Move,
	pub grown: [f32; 3],
}

/// A round whose moves someone else chooses among those worth a look.
#[derive(Clone)]
pub struct InRound {
	seed: u64,
	/// The typical scores until the next hand is played.
	typical: Option<Typical>,
	pub turn: u32,
	/// The inputs of the estimates along the way, if they are kept.
	pub rows: Option<Vec<Row>>,
}

impl InRound {
	pub fn new(seed: u64, record: bool) -> InRound {
		InRound {
			seed,
			typical: None,
			turn: 0,
			rows: record.then(Vec::new),
		}
	}

	/// The same round, without the inputs kept.
	pub fn without_rows(&self) -> InRound {
		InRound {
			typical: self.typical.clone(),
			rows: None,
			..*self
		}
	}

	/// Has the scores worked out anew: something other than a move changed the hand or the jokers.
	pub fn forget(&mut self) {
		self.typical = None;
	}

	/// Whether a play clears the blind for certain in `view`, the round after something other than a move has changed it. With
	/// `part` only plays with one of these hand positions are looked at, as the others clear it no more than before.
	pub fn clears(&self, view: &Game, part: Option<u32>, w: &mut Work) -> bool {
		let worst = at_worst(view);
		let view = worst.as_ref().unwrap_or(view);
		let (jokers, hand) = (&view.areas.jokers, &view.areas.hand.cards);
		let any = |j: Joker| jokers.iter().any(|c| c.is_active_joker(j));
		let (board, fist, chad) = (any(Joker::Blackboard), any(Joker::RaisedFist), any(Joker::HangingChad));
		if view.blind.active(BlindKind::Hook) || any(Joker::Misprint) || jokers.iter().any(|c| c.core.face_down) {
			return false;
		}
		let luck = Luck::new(self.seed);
		let Work { scratch, picks, cores, .. } = w;
		selections(view, picks, cores);
		// What helps when it is thrown along, the first of it most: for Blackboard what is not black, for Raised Fist the lowest
		// cards. With both of them that is the former and then the latter, or the latter alone. Where only five cards count, any
		// others fill up.
		let fill = fist || view.blind.active(BlindKind::Psychic);
		let smeared = view.areas.eval_flags().smeared;
		let rank = |c: &PlayingCard| c.effective_rank().map_or(u8::MAX, |r| r.id());
		let idle = |board: bool| {
			let known = hand.iter().take(WIDTH).enumerate().filter(|(_, c)| !c.core.face_down);
			let all = known.map(|(i, c)| (!board || black(c, smeared), rank(c), 1u32 << i));
			let mut cards: Vec<_> = all.filter(|x| fill || !x.0).collect();
			cards.sort_unstable();
			cards
		};
		let along: Vec<_> = [board.then(|| idle(true)), fist.then(|| idle(false))].into_iter().flatten().collect();
		let need = view.blind.chips - view.round.chips;
		let table = Table::new(view, &[], luck.first(), false);
		let mut enough = |mask: u32| {
			if chad && let Some((most, _)) = line_up(view, mask, &[], &luck, scratch) {
				return most >= need;
			}
			if let Some(made) = table.positions(mask, &[], &mut Slate::default()) {
				return made.score() >= need;
			}
			let copy = scratch.copy(view, luck.first());
			copy.run.probabilities = 0.0;
			copy.preview_hand(CardMask::from_bits(mask)).is_ok_and(|score| score as f64 >= need)
		};
		// If any play does, one of these: the best of every poker hand, and the strongest of the others.
		let mut seen = [false; KINDS];
		cores.sort_by_cached_key(|c| std::mem::replace(&mut seen[c.hand], true));
		cores.iter().filter(|c| part.is_none_or(|p| c.play & p != 0)).take(SCORED).any(|c| {
			let free = LONGEST - c.mask.count_ones() as usize;
			enough(c.play)
				|| along.iter().any(|cards| {
					let mut mask = c.mask;
					cards.iter().filter(|x| c.mask & x.2 == 0).take(free).any(|x| {
						mask |= x.2;
						enough(mask)
					})
				})
		})
	}

	/// The most any play scores for certain in `view`, the round after something other than a move has changed it, but for what
	/// cards thrown along would add; and the poker hand it is, by its number.
	pub fn strongest(&self, view: &Game, w: &mut Work) -> (f64, usize) {
		let luck = Luck::new(self.seed);
		let Work { scratch, picks, cores, .. } = w;
		selections(view, picks, cores);
		let table = Table::new(view, &[], luck.first(), false);
		let mut score = |mask: u32| {
			if let Some(made) = table.positions(mask, &[], &mut Slate::default()) {
				return made.score();
			}
			let copy = scratch.copy(view, luck.first());
			by_place(copy);
			copy.run.probabilities = 0.0;
			copy.preview_hand(CardMask::from_bits(mask)).unwrap_or(0.0)
		};
		let mut seen = [false; KINDS];
		cores.sort_by_cached_key(|c| std::mem::replace(&mut seen[c.hand], true));
		let all = cores.iter().take(SCORED).map(|c| (score(c.play), c.hand));
		all.fold((0.0, 0), |most, x| if x.0 > most.0 { x } else { most })
	}

	/// The chance to clear the blind by the best-rated move in `view`, the round after something other than a move has
	/// changed it.
	pub fn chance(&self, view: &Game, player: &Player, w: &mut Work) -> f32 {
		let luck = Luck::new(self.seed);
		let t = Typical::new(view, luck.first(), &mut w.scratch);
		let sure = player.rate(view, &t, &luck, w, false, &copying(view));
		let best = || w.moves.iter().max_by(|a, b| a.worth.total_cmp(&b.worth)).copied();
		sure.or_else(best).map_or(0.0, |m| m.clear)
	}

	/// The moves worth a look in `view`, a round as the player may assume it (see [`assumed`]), the best-rated first: so many
	/// `plays`, some that score the same cards among them, and `discards`. Where a play clears the blind for certain, so many `plays`
	/// that do, and half as many of the others: jokers may grow and money come in by what is played and
	/// discarded before. With `deals`, they are rated by what can follow on up to that many (see [`Player::foresee`]).
	/// Also the chance to clear the blind by the best of them as rated at once.
	pub fn options(
		&mut self,
		view: &Game,
		player: &Player,
		w: &mut Work,
		plays: impl Into<Shown>,
		discards: impl Into<Shown>,
		deals: usize,
	) -> (Vec<Choice>, f32) {
		let (mut plays, mut discards): (Shown, Shown) = (plays.into(), discards.into());
		// What is drawn is another draw every turn, and the same however often the turn is looked at.
		let mut r = Xorshift::new(splitmix64(self.seed ^ splitmix64(u64::from(self.turn))));
		let luck = Luck::new(self.seed);
		let t = self.typical.get_or_insert_with(|| Typical::new(view, luck.first(), &mut w.scratch));
		let mut out: Vec<Move> = Vec::with_capacity(2 * (plays.best + plays.more) + discards.best + discards.more);
		let sure = player.rate(view, t, &luck, w, true, &copying(view));
		if let Some(mut best) = sure {
			// Where one play clears the blind for certain, all others that do.
			let need = (view.blind.chips - view.round.chips) as f32;
			let mine = w.cores.iter().find(|c| best.play && c.play == best.mask);
			best.score = mine.map_or(best.score, |c| c.score.max(best.score));
			out.push(best);
			let (spoils, dollar) = (Spoils::new(view), player.worth_of_a_dollar(view));
			let won = 1.0 + dollar * spoils.hand * (view.round.hands_left as f32 - 1.0);
			let others = w.cores.iter().filter(|c| best.clear >= 1.0 && c.score >= need && !(best.play && c.play == best.mask));
			let others = others.take(plays.of).map(|c| Move {
				play: true,
				mask: c.play,
				core: c.mask,
				clear: 1.0,
				worth: won + dollar * (c.paid + spoils.held(c.play)),
				score: c.score,
				paid: c.paid,
				hand: c.hand,
				made: 0.0,
				order: c.order,
				left: view.round.hands_left as f32 - 1.0,
				reach: [0.0; REACHED],
			});
			plays.pick(&others.collect::<Vec<_>>(), &mut r, &mut out);
			(plays, discards) = (plays.half(), discards.half());
		}
		let by_worth = |a: &Move, b: &Move| b.worth.total_cmp(&a.worth).then(b.score.total_cmp(&a.score));
		w.moves.sort_unstable_by(by_worth);
		let (mut play, mut discard): (Vec<Move>, Vec<Move>) = (Vec::with_capacity(64), Vec::with_capacity(64));
		for m in &w.moves {
			if out.iter().any(|o| o.play == m.play && o.mask == m.mask) {
				// What clears the blind for certain is rated among the others, too, if that was found out late.
				continue;
			}
			let (list, most, alike) = if m.play { (&mut play, plays.of, ALONG) } else { (&mut discard, discards.of, 1) };
			let same = |o: &&Move| o.play == m.play && if m.play { o.core == m.core } else { o.mask == m.mask };
			if list.len() < most && out.iter().chain(&*list).filter(same).count() < alike {
				list.push(*m);
			}
			if play.len() == plays.of && discard.len() == discards.of {
				break;
			}
		}
		let first = out.len();
		plays.pick(&play, &mut r, &mut out);
		discards.pick(&discard, &mut r, &mut out);
		out[first..].sort_by(by_worth);
		grow(view, player, &luck, w, &mut out);
		// The play that scores most is among them, unless one clears the blind.
		let most = w.moves.iter().filter(|m| m.play).max_by(|a, b| a.score.total_cmp(&b.score).then(a.worth.total_cmp(&b.worth)));
		if let Some(m) = most.filter(|m| !out.iter().any(|o| o.play && (o.clear >= 1.0 || o.score >= m.score))) {
			out.push(*m);
		}
		if view.areas.jokers.iter().any(|c| c.is_active_joker(Joker::HangingChad)) {
			// What clears the blind for certain as it lies is played in the order that scores most all the same.
			let orders = copying(view);
			for m in out.iter_mut().filter(|m| m.play && m.clear >= 1.0) {
				if let Some((most, _)) = line_up(view, m.mask, standing(&orders, m.order), &luck, &mut w.scratch) {
					m.score = most as f32;
				}
			}
		}
		let rated = out.first().map_or(0.0, |m| m.clear);
		if deals > 0 {
			player.foresee(view, &mut out, t, &luck, self.seed ^ u64::from(self.turn), deals, w);
			out.sort_by(|a, b| b.worth.total_cmp(&a.worth));
		}
		let counts = view.areas.jokers.iter().any(|c| c.joker().is_some_and(grows));
		// Supernova grows with every hand of a kind: that helps where it is the one the build plays.
		let novas = view.areas.jokers.iter().filter(|c| c.is_active_joker(Joker::Supernova)).count() as f32;
		let main = out.iter().find(|m| m.play).map(|m| m.hand);
		let jokers = &view.areas.jokers;
		let before = counters(jokers, jokers.iter().map(Numbers::of));
		let table = counts.then(|| Table::new(view, &[], luck.first(), false));
		let grown = |m: &Move, scratch: &mut Scratch| {
			let nova = if m.play && Some(m.hand) == main { novas } else { 0.0 };
			let Some(table) = &table else { return [nova, 0.0, 0.0] };
			let added = |after: [f64; 3]| std::array::from_fn(|k| (after[k] - before[k]) as f32 + if k == 0 { nova } else { 0.0 });
			let mut slate = Slate::default();
			if m.play && table.positions(m.mask, &[], &mut slate).is_some_and(|made| !made.gone) {
				return added(counters(jokers, slate.numbers.into_iter()));
			}
			let copy = scratch.copy(view, luck.first());
			copy.run.probabilities = 0.0;
			// What is drawn next is not the player's to know.
			copy.areas.deck.clear();
			by_place(copy);
			let done = match m.action() {
				Action::Play(mask) => copy.preview_hand(mask).is_ok(),
				a => copy.step(a).is_ok(),
			};
			let jokers = &copy.areas.jokers;
			added(if done { counters(jokers, jokers.iter().map(Numbers::of)) } else { before })
		};
		(out.into_iter().map(|m| Choice { grown: grown(&m, &mut w.scratch), m }).collect(), rated)
	}

	/// Only the rearrangements of a move, on a copy, without counting a turn or recording it.
	pub(crate) fn preview(&self, g: &mut Game, m: &Move, w: &mut Work) -> Action {
		InRound::new(self.seed, false).prepare(g, m, w).0
	}

	fn prepare(&mut self, g: &mut Game, m: &Move, w: &mut Work) -> (Action, bool, Option<Position<'_>>) {
		let luck = Luck::new(self.seed);
		if let Some(k) = usize::from(m.order).checked_sub(1) {
			let orders = copying(g);
			put_in_order(g, &orders[k]);
		}
		let posed = !m.play && {
			let acts = tossing(g, m.mask);
			pose(g, &acts).is_some()
		};
		let mut copy = None;
		let view = assumed(g, &mut copy, "look");
		let mut position = None;
		if let Some(rows) = &mut self.rows {
			let t = self.typical.get_or_insert_with(|| Typical::new(view, luck.first(), &mut w.scratch));
			if self.turn == 0 {
				rows.push(opening(view, t));
			}
			position = Some(Position::new(view, t));
		}
		self.turn += 1;
		let order = if m.play { line_up(view, m.mask, &[], &luck, &mut w.scratch) } else { None };
		(laid(g, m, order), posed, position)
	}

	/// Makes the move `m`, one of the options, in `g`. Returns whether the game took it.
	pub fn make(&mut self, g: &mut Game, m: &Move, w: &mut Work) -> bool {
		// The jokers go where this play wants them, and back.
		let before: Vec<u32> = g.areas.jokers.iter().map(|c| c.core.id).collect();
		let (action, posed, position) = self.prepare(g, m, w);
		let done = match position {
			Some(p) => p.make(g, m, action),
			None => g.step(action).map(|()| None),
		};
		let Ok(row) = done else { return false };
		if m.order > 0 || posed {
			put_in_order(g, &before);
		}
		if let Some(rows) = &mut self.rows {
			rows.extend(row);
		}
		// Burnt Joker raises the hand thrown away first.
		let raised = || g.round.discards_used == 1.0 && g.areas.jokers.iter().any(|c| c.is_active_joker(Joker::Burnt));
		if m.play || raised() {
			self.typical = None;
		}
		true
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use sim::Stake;
	use sim::game::{BlindSlot, BlindStatus};
	use sim::inject::Inject;

	fn player() -> Player {
		let mut r = Xorshift::new(5);
		let w: Vec<f32> = (0..Estimate::PARAMETERS)
			.map(|_| (r.below(2001) as f32 / 1000.0 - 1.0) * 0.1)
			.collect();
		Player {
			estimate: Estimate::new(&w).unwrap(),
			dollar: 0.004,
			effort: None,
		}
	}

	/// The first decision of ante 8's `boss` with `jokers`.
	fn against(boss: BlindKind, jokers: &[Joker]) -> Game {
		let mut g = Game::new_run("ODDS1", Back::Red, Stake::Gold);
		for &joker in jokers {
			g.inject(Inject::joker(joker));
		}
		g.run.ante = 8;
		g.blind_select.boss = boss;
		g.blind_select.states[BlindSlot::Small] = BlindStatus::Defeated;
		g.blind_select.states[BlindSlot::Big] = BlindStatus::Defeated;
		g.blind_select.states[BlindSlot::Boss] = BlindStatus::Select;
		g.blind_select.on_deck = Some(BlindSlot::Boss);
		g.step(Action::SelectBlind).unwrap();
		g
	}

	/// What cards of a rank typically score is what the engine gives them, all of them as often as any other, and what a raised
	/// level leaves alone is what it would be anew.
	#[test]
	fn typical_scores_are_what_the_engine_gives() {
		let (luck, mut scratch, mut r) = (PseudoRandom::new_untraced("look"), Scratch::default(), Xorshift::new(11));
		let mut n_told = 0;
		for seed in 0..150 {
			let back = Back::simulated().nth(seed % 15).unwrap();
			let mut g = Game::new_run(&format!("TYPICAL{seed}"), back, Stake::Gold);
			for _ in 0..r.below(5) {
				g.inject(Inject::joker(sim::data::ALL_JOKERS[r.below(sim::data::ALL_JOKERS.len())]));
			}
			// What a card pays counts for the score with these.
			if seed % 10 == 0 {
				for joker in [Joker::RoughGem, [Joker::Bull, Joker::Bootstraps][seed / 10 % 2]] {
					g.inject(Inject::joker(joker));
				}
			}
			for c in &mut g.areas.deck {
				match r.below(12) {
					0 => c.enhancement = [Enhancement::Bonus, Enhancement::Glass, Enhancement::Stone][r.below(3)],
					1 => c.core.debuff = true,
					2 => c.seal = Some(Seal::Red),
					_ => {}
				}
			}
			g.step(Action::SelectBlind).unwrap();
			let t = Typical::new(&g, &luck, &mut scratch);
			let any = |jokers: &[Joker]| g.areas.jokers.iter().any(|c| jokers.iter().any(|&j| c.is_active_joker(j)));
			// What luck brings on average is no score of the engine's.
			let luckless = !any(&[Joker::Misprint, Joker::Bloodstone, Joker::Space, Joker::Business, Joker::ReservedParking]);
			let held = g.areas.hand.cards.clone();
			let mut pool: Vec<PlayingCard> = g.areas.deck.iter().chain(&held).copied().collect();
			pool.sort_by_key(looks);
			for n in 1..=4 {
				for rank in 2..15 {
					let same = |c: &&PlayingCard| c.effective_rank().is_some_and(|r| usize::from(r.id()) == rank);
					let all: Vec<PlayingCard> = pool.iter().filter(same).copied().collect();
					if all.len() < n {
						assert_eq!(t.of_kind[n - 1][rank], 0.0);
						continue;
					}
					if !luckless {
						continue;
					}
					let score = |k: usize| {
						let mut hand: Vec<PlayingCard> = (0..n).map(|i| all[(k + i) % all.len()]).collect();
						hand.sort_by_key(|c| {
							(c.enhancement == Enhancement::Glass, c.enhancement as u8, c.seal.is_some(), c.suit as u8, c.core.debuff)
						});
						// What fills up a play is none of the cards it is made of.
						let splash = any(&[Joker::Splash]);
						let made = hand.clone();
						let others = held.iter().filter(|c| !splash || made.iter().all(|m| m.core.id != c.core.id));
						hand.extend(others.take(held.len() - n).map(|c| {
							let mut c = *c;
							c.core.id += 1 << 20;
							c
						}));
						let copy = scratch.copy(&g, &luck);
						copy.areas.hand.cards = hand;
						let played = if splash { LONGEST } else { n };
						copy.preview_play(CardMask::first(played)).unwrap() as f32
					};
					let score = (0..all.len()).map(score).sum::<f32>() / all.len() as f32;
					let told = t.of_kind[n - 1][rank];
					let jokers = g.areas.jokers.iter().map(|c| c.kind).collect::<Vec<_>>();
					assert!((told - score).abs() <= 1e-4 * score, "{seed}: {n} of {rank} with {jokers:?}: {told}, not {score}");
					n_told += 1;
				}
			}
			for hand in HandType::ALL {
				let mut higher = g.clone();
				higher.hands.level_up(hand, 2.0);
				let raised = Typical::work_out(&higher, &luck, &mut scratch, Some(Near::Level(&t, hand)));
				assert_eq!(raised, Typical::new(&higher, &luck, &mut scratch), "{hand:?}");
			}
		}
		assert!(n_told > 4000, "{n_told}");
	}

	/// What the engine gives for `cards` played from `g`, whose other cards held stay as they are.
	fn engine(g: &Game, scratch: &mut Scratch, luck: &PseudoRandom, mut cards: Vec<PlayingCard>) -> f32 {
		let (n, held) = (cards.len(), &g.areas.hand.cards);
		cards.sort_by_key(|c| c.enhancement == Enhancement::Glass);
		cards.extend(held[..held.len() - n].iter().map(|c| {
			let mut c = *c;
			c.core.id += 1 << 20;
			c
		}));
		let copy = scratch.copy(g, luck);
		copy.areas.hand.cards = cards;
		copy.preview_play(CardMask::first(n)).unwrap() as f32
	}

	/// What stands for a two pair, a full house and a flush is the mean of what the engine gives, set by set: another suit can
	/// make another hand of the same ranks, and a boss or a joker can look at the rank of a card.
	#[test]
	fn typical_hands_are_means_of_the_engines_scores() {
		let (luck, mut scratch, mut r) = (PseudoRandom::new_untraced("look"), Scratch::default(), Xorshift::new(23));
		let (mut pairs, mut flushes) = (0, 0);
		for seed in 0..60 {
			let looks_at = [&[][..], &[Joker::Idol], &[Joker::EvenSteven], &[Joker::Triboulet], &[Joker::FourFingers]][seed % 5];
			let mut g = against([BlindKind::Plant, BlindKind::Wall][seed % 2], looks_at);
			let a = &mut g.areas;
			for c in a.deck.iter_mut().chain(&mut a.hand.cards) {
				match r.below(9) {
					0 => c.enhancement = Enhancement::Glass,
					1 => c.enhancement = Enhancement::Bonus,
					2 => c.seal = Some(Seal::Red),
					3 => c.core.edition = Some(Edition::Foil),
					// Kings and queens nearly all of a suit: some of the full houses are flushes, too.
					4..7 if matches!(c.rank, Rank::King | Rank::Queen) => c.suit = Suit::Clubs,
					_ => {}
				}
			}
			// The two ranks with the most cards.
			a.deck.retain(|c| !matches!(c.rank, Rank::Ace));
			let t = Typical::new(&g, &luck, &mut scratch);
			let mut pool: Vec<PlayingCard> = g.areas.deck.iter().chain(&g.areas.hand.cards).copied().collect();
			pool.sort_by_key(|c| (c.effective_rank(), looks(c)));
			let of = |rank: Rank| pool.iter().filter(|c| c.effective_rank() == Some(rank)).copied().collect::<Vec<_>>();
			let (a, b) = (of(Rank::King), of(Rank::Queen));
			let turns = multiple(a.len(), b.len());
			for (n, told) in [(2, t.two_pair), (3, t.full_house)] {
				let set = |t: usize| (0..n).map(|i| a[(t + i) % a.len()]).chain((0..2).map(|i| b[(t + i) % b.len()])).collect::<Vec<_>>();
				let mean = (0..turns).map(|t| engine(&g, &mut scratch, &luck, set(t))).sum::<f32>() / turns as f32;
				assert!((told - mean).abs() <= 2e-3 * mean, "{seed} {n}: {told}, not {mean}");
				pairs += 1;
			}
			if matches!(looks_at, [] | [Joker::FourFingers]) && seed % 2 == 1 {
				continue;
			}
			for (k, suit) in Suit::ALL.into_iter().enumerate() {
				let mut suited: Vec<PlayingCard> = pool.iter().filter(|c| c.is_suit(suit, SuitTest::Flush, false)).copied().collect();
				suited.sort_by_key(|c| std::cmp::Reverse(c.effective_rank()));
				let m = suited.len();
				let mean = (0..m).map(|t| engine(&g, &mut scratch, &luck, (0..5).map(|i| suited[(t + i * m / 5) % m]).collect())).sum::<f32>() / m as f32;
				assert!((t.flush[k] - mean).abs() <= 2e-3 * mean, "{seed} {suit:?}: {}, not {mean}", t.flush[k]);
				flushes += 1;
			}
		}
		assert!(pairs > 100 && flushes > 150, "{pairs} {flushes}");

		// The Hook leaves one of three cards held, and four of six; what it takes is in the deck all the same.
		let held = |jokers: &[Joker], change: &dyn Fn(usize, &mut PlayingCard)| {
			[BlindKind::Hook, BlindKind::Wall].map(|boss| {
				let mut g = against(boss, jokers);
				g.areas.hand.cards.iter_mut().enumerate().for_each(|(k, c)| change(k, c));
				Typical::new(&g, &luck, &mut Scratch::default())
			})
		};
		let [hook, wall] = held(&[], &|_, c| c.enhancement = Enhancement::Steel);
		for (a, b) in [(hook.straight, wall.straight), (hook.of_kind[1][9], wall.of_kind[1][9])] {
			assert!((b / a - 1.5 * 1.5).abs() < 2e-2, "{a} {b}");
		}
		let [hook, wall] = held(&[Joker::Erosion], &|_, _| {});
		assert_eq!(hook, wall);
		// What Blackboard minds goes along with the plays to come: which cards are held now tells nothing of what they score.
		let dealt = |jokers: &[Joker], first: Suit| {
			let mut g = against(BlindKind::Wall, jokers);
			let a = &mut g.areas;
			a.deck.append(&mut a.hand.cards);
			a.deck.sort_by_key(|c| (c.suit != first, c.rank));
			a.hand.cards.extend(a.deck.drain(..8));
			Typical::new(&g, &luck, &mut Scratch::default())
		};
		let (red, none) = (dealt(&[Joker::Blackboard], Suit::Hearts), dealt(&[], Suit::Hearts));
		assert_eq!(red, dealt(&[Joker::Blackboard], Suit::Spades));
		assert!(red.two_pair > 1.1 * none.two_pair && red.of_kind[1][9] > 2.0 * none.of_kind[1][9] && red.of_kind[1][9] < 3.0 * none.of_kind[1][9]);
		// A straight is none of a flush while its cards can be of two suits, however few are.
		let mut g = against(BlindKind::Wall, &[]);
		g.areas.deck.iter_mut().chain(&mut g.areas.hand.cards).for_each(|c| {
			if c.rank != Rank::Queen {
				c.suit = Suit::Spades;
			}
		});
		assert_eq!(Typical::new(&g, &luck, &mut scratch).straight, (4.0 * (30.0 + 51.0)) as f32);
		// A straight is the mean of its turns that are no flush, each with the cards that multiply last, and a joker that does
		// nothing for it changes nothing.
		for seed in 0..24 {
			let straight = |jokers: &[Joker], scratch: &mut Scratch| {
				let mut g = against(BlindKind::Wall, jokers);
				g.run.dollars = 0.0;
				let a = &mut g.areas;
				let mut one = |rank: Rank, suit: usize, enhancement: Enhancement| {
					let card = a.deck.iter_mut().chain(&mut a.hand.cards).find(|c| c.rank == rank && c.suit == Suit::ALL[suit % 4]);
					card.unwrap().enhancement = enhancement;
				};
				one(Rank::Ten, seed, Enhancement::Glass);
				one(Rank::Ten, seed + 1, Enhancement::Mult);
				one(Rank::Queen, seed / 4, Enhancement::Glass);
				one(Rank::Queen, seed / 4 + 1 + seed % 3, Enhancement::Mult);
				if seed % 2 == 0 {
					// Most of the cards of one suit, so that many turns are flushes.
					a.deck.iter_mut().chain(&mut a.hand.cards).filter(|c| c.suit == Suit::Hearts).for_each(|c| c.suit = Suit::Clubs);
				}
				(Typical::new(&g, &luck, scratch).straight, g)
			};
			let (told, g) = straight(&[], &mut scratch);
			let mut pool: Vec<PlayingCard> = g.areas.deck.iter().chain(&g.areas.hand.cards).copied().collect();
			pool.sort_by_key(looks);
			let of = |rank: Rank| pool.iter().filter(|c| c.rank == rank).copied().collect::<Vec<_>>();
			let cards = [Rank::Ten, Rank::Jack, Rank::Queen, Rank::King, Rank::Ace].map(of);
			let sets = (0..4).map(|t| (0..5).map(|i| cards[i][(t + i) % 4]).collect::<Vec<PlayingCard>>());
			let bare: Vec<f32> = sets
				.filter(|set| set.iter().any(|c| c.suit != set[0].suit))
				.map(|set| engine(&g, &mut scratch, &luck, set))
				.collect();
			let mean = bare.iter().sum::<f32>() / bare.len() as f32;
			assert!((told - mean).abs() < 1e-3 * mean, "{seed}: {told}, not {mean}");
			for joker in [Joker::Bull, Joker::Splash] {
				assert_eq!(straight(&[joker], &mut scratch).0, told, "{seed} {joker:?}");
			}
		}
		// The only six that makes no flush is a plain one.
		let mut g = against(BlindKind::Wall, &[]);
		let a = &mut g.areas;
		a.deck.append(&mut a.hand.cards);
		let low = [Rank::Two, Rank::Three, Rank::Four, Rank::Five];
		a.deck.retain(|c| low.contains(&c.rank) && c.suit == Suit::Spades || c.rank == Rank::Six && matches!(c.suit, Suit::Spades | Suit::Hearts));
		a.deck.iter_mut().filter(|c| c.rank == Rank::Six && c.suit == Suit::Spades).for_each(|c| c.enhancement = Enhancement::Glass);
		assert_eq!(a.deck.len(), 6);
		assert_eq!(Typical::new(&g, &luck, &mut scratch).straight, (4 * (30 + 20)) as f32);
		// A flush can hold four of a kind.
		let mut g = against(BlindKind::Wall, &[Joker::Triboulet]);
		let a = &mut g.areas;
		a.deck.append(&mut a.hand.cards);
		for (k, c) in a.deck.iter_mut().enumerate() {
			if k < 6 {
				(c.suit, c.rank) = (Suit::Clubs, [Rank::Ace, Rank::King, Rank::King, Rank::King, Rank::King, Rank::Queen][k]);
				c.core.edition = (k == 1).then_some(Edition::Foil);
			} else if c.suit == Suit::Clubs {
				c.suit = Suit::Hearts;
			}
		}
		let rest = a.deck.split_off(a.deck.len() - 8);
		a.hand.cards.extend(rest);
		let t = Typical::new(&g, &luck, &mut scratch);
		let mut higher = g.clone();
		higher.hands.level_up(HandType::FourOfAKind, 3.0);
		let raised = Typical::new(&higher, &luck, &mut scratch);
		assert!(raised.flush[Suit::Clubs as usize] > t.flush[Suit::Clubs as usize]);
		assert_eq!(Typical::work_out(&higher, &luck, &mut scratch, Some(Near::Level(&t, HandType::FourOfAKind))), raised);
		// Where the engine has to tell, no card is in two places: Driver's License wants sixteen enhanced ones. One is the ace of
		// hearts, which is held; the others are of other suits and in the deck.
		let licence = |enhanced: usize| {
			let mut g = against(BlindKind::Flint, &[Joker::Matador, Joker::Bull, Joker::DriversLicense]);
			let a = &mut g.areas;
			a.deck.append(&mut a.hand.cards);
			a.deck.sort_by_key(|c| (c.suit != Suit::Hearts, c.rank != Rank::Ace));
			a.deck[0].enhancement = Enhancement::Bonus;
			a.deck.iter_mut().rev().take(enhanced - 1).for_each(|c| c.enhancement = Enhancement::Gold);
			a.hand.cards.extend(a.deck.drain(..8));
			Typical::new(&g, &luck, &mut Scratch::default())
		};
		let (few, enough) = (licence(15), licence(16));
		let hearts = Suit::Hearts as usize;
		for (a, b) in [(few.flush[hearts], enough.flush[hearts]), (few.of_kind[0][14], enough.of_kind[0][14])] {
			assert!((b / a - 3.0).abs() < 2e-2, "{a} {b}");
		}
		// What fills up The Psychic's five is one card less for each that is played, not less for all that look like it, whatever
		// numbers they have.
		let queens = |turn: usize| {
			let mut g = against(BlindKind::Psychic, &[]);
			let a = &mut g.areas;
			for c in a.hand.cards.iter_mut().take(5).chain(a.deck.iter_mut().take(2)) {
				(c.rank, c.suit, c.orig_suit) = (Rank::Queen, Suit::Clubs, Suit::Clubs);
			}
			let mut ids: Vec<u32> = a.hand.cards.iter().chain(&a.deck).map(|c| c.core.id).collect();
			ids.rotate_left(turn);
			a.hand.cards.iter_mut().chain(&mut a.deck).zip(ids).for_each(|(c, id)| c.core.id = id);
			Typical::new(&g, &luck, &mut Scratch::default())
		};
		assert!(queens(0).of_kind[0][12] > 0.0);
		assert!((1..12).all(|turn| queens(turn) == queens(0)));
		// Bull counts what Matador has just been paid.
		let g = against(BlindKind::Flint, &[Joker::Matador, Joker::Bull]);
		let nines = g.areas.deck.iter().chain(&g.areas.hand.cards).filter(|c| c.rank == Rank::Nine).take(2).copied().collect();
		assert_eq!(Typical::new(&g, &luck, &mut scratch).of_kind[1][9], engine(&g, &mut scratch, &luck, nines));
	}

	/// Every card has its part in what its rank and its suit score, wherever it lies among them, and luck has none.
	#[test]
	fn typical_scores_weigh_all_cards_alike() {
		let (luck, mut scratch) = (PseudoRandom::new_untraced("look"), Scratch::default());
		let mut g = Game::new_run("WEIGH", Back::Red, Stake::Gold);
		let nine = *g.areas.deck.iter().find(|c| c.rank == Rank::Nine).unwrap();
		for k in 0..5 {
			let mut c = nine;
			(c.core.id, c.suit) = (900 + k, Suit::ALL[k as usize % 4]);
			g.areas.deck.push(c);
		}
		let nines: Vec<usize> = (0..g.areas.deck.len()).filter(|&i| g.areas.deck[i].rank == Rank::Nine).collect();
		assert_eq!(nines.len(), 9);
		let mut told = |at: Option<usize>| {
			let mut g = g.clone();
			if let Some(at) = at {
				g.areas.deck[at].core.edition = Some(Edition::Foil);
			}
			g.step(Action::SelectBlind).unwrap();
			Typical::new(&g, &luck, &mut scratch)
		};
		let bare = told(None);
		let mut with = |at: usize| told(Some(at));
		// One of nine adds its fifty chips to a high card once in nine times, twice as often to a pair.
		for &at in &nines {
			let t = with(at);
			assert!((t.of_kind[0][9] - bare.of_kind[0][9] - 50.0 / 9.0).abs() < 1e-2, "{at}");
			assert!((t.of_kind[1][9] - bare.of_kind[1][9] - 2.0 * 100.0 / 9.0).abs() < 1e-2, "{at}");
		}
		// One of the hearts to a flush, five times in as many as there are.
		let hearts: Vec<usize> = (0..g.areas.deck.len()).filter(|&i| g.areas.deck[i].suit == Suit::Hearts).collect();
		let told: Vec<f32> = hearts.iter().map(|&at| with(at).flush[Suit::Hearts as usize]).collect();
		let due = 5.0 / hearts.len() as f32 * 50.0 * 4.0;
		assert!(told.iter().all(|t| (t - bare.flush[Suit::Hearts as usize] - due).abs() < 1e-1), "{told:?} {due}");

		// Not even where the engine would have to draw.
		for jokers in [&[Joker::Misprint][..], &[Joker::Bloodstone, Joker::Bull, Joker::Business, Joker::ReservedParking]] {
			for boss in [BlindKind::Hook, BlindKind::Wall] {
				let g = against(boss, jokers);
				let mut told = |seed: &str| Typical::new(&g, &PseudoRandom::new_untraced(seed), &mut scratch);
				let first = told("a");
				assert!((0..8).all(|k| told(&format!("b{k}")) == first), "{boss:?} {jokers:?}");
			}
		}
	}

	#[test]
	fn tails_match_the_hypergeometric() {
		assert!((Tails::of(44, 5)[9][1] - 0.7010).abs() < 1e-3);
		assert_eq!(Tails::of(10, 5)[3][0], 1.0);
		assert_eq!(Tails::of(10, 5)[0][1], 0.0);
		assert!((Tails::of(5, 5)[3][3] - 1.0).abs() < 1e-6);
		assert_eq!(Tails::of(5, 5)[3][4], 0.0);
	}

	/// Draw order, face-down cards and the order of face-down jokers play no part in a move, looked at closely or not.
	#[test]
	fn a_move_ignores_the_hidden_state() {
		let mut w = Work::default();
		let jokers = [
			Joker::Blueprint,
			Joker::Joker,
			Joker::Cavendish,
			Joker::Brainstorm,
			Joker::Jolly,
		];
		for effort in [None, Some(Effort { moves: 6, deals: 8 })] {
			let player = Player { effort, ..player() };
			for boss in [
				BlindKind::FinalAcorn,
				BlindKind::House,
				BlindKind::Mark,
				BlindKind::Hook,
			] {
				let g = against(boss, &jokers);
				let hidden = g.areas.jokers.iter().any(|c| c.core.face_down);
				assert_eq!(hidden, boss == BlindKind::FinalAcorn);
				for turn in 0..3 {
					let own = player.decide(&g, 7, turn, &mut w);
					for k in 0..6 {
						let mut other = g.clone();
						other.resample_hidden(&format!("other{k}"));
						assert_eq!(player.decide(&other, 7, turn, &mut w), own, "{boss:?} {effort:?}");
					}
				}
			}
		}
	}

	/// Neither do the cards discarded face down, once the whole hand is face up.
	#[test]
	fn a_card_discarded_unseen_stays_unseen() {
		let mut w = Work::default();
		// Blackboard asks for the color of all that may still be drawn.
		for joker in [Joker::Joker, Joker::Blackboard] {
			let mut g = against(BlindKind::House, &[joker]);
			while let Some(down) = (0..g.areas.hand.cards.len()).rposition(|i| g.areas.hand.cards[i].core.face_down) {
				let first = down.saturating_sub(LONGEST - 1);
				let mask = (first..=down).fold(0u32, |m, i| m | 1 << i);
				g.step(Action::Discard(CardMask::from_bits(mask))).unwrap();
			}
			assert!(g.areas.discard.iter().filter(|c| c.wheel_flipped).count() >= 8);
			for effort in [None, Some(Effort { moves: 6, deals: 8 })] {
				let player = Player { effort, ..player() };
				let own = player.decide(&g, 7, 0, &mut w);
				for k in 0..6 {
					let mut other = g.clone();
					other.resample_hidden(&format!("other{k}"));
					assert_eq!(player.decide(&other, 7, 0, &mut w), own, "{joker:?} {effort:?}");
				}
			}
		}
	}

	/// Nor what a discard draws that is made before a sure play because it pays: a card drawn counts among all cards as before.
	#[test]
	fn a_discard_that_pays_tells_nothing_of_what_it_draws() {
		use Rank::{Ace, Eight, Five, Jack, King, Queen, Seven, Two};
		let (player, mut w) = (player(), Work::default());
		let mut g = against(BlindKind::Wall, &[Joker::SteelJoker, Joker::Faceless]);
		// Before the last blind money is still of use.
		g.run.ante = 7;
		hold(&mut g, [Eight, Eight, Two, Five, Seven, Jack, Queen, King], &[]);
		g.areas.deck.iter_mut().step_by(4).for_each(|c| c.enhancement = Enhancement::Steel);
		let steel = g.areas.deck.iter().filter(|c| c.enhancement == Enhancement::Steel).count();
		// (10 + 16) x 2, and a fifth more for every steel card there is.
		g.blind.chips = (52.0 * (1.0 + 0.2 * steel as f64)).floor();
		let own = player.decide(&g, 3, 0, &mut w);
		assert!(!own.play && own.clear == 1.0, "{own:?}");
		for k in 0..20 {
			let mut other = g.clone();
			other.resample_hidden(&format!("other{k}"));
			assert_eq!(player.decide(&other, 3, 0, &mut w), own);
		}
		// The game lays like cards out by the numbers it knows them by: which of them comes first is up to the player.
		let mut g = against(BlindKind::Wall, &[Joker::HangingChad, Joker::Faceless]);
		g.run.ante = 7;
		hold(&mut g, [Ace, Ace, Two, Five, Seven, Jack, Queen, King], &[2]);
		for (c, enhancement) in g.areas.hand.cards.iter_mut().zip([Enhancement::Glass, Enhancement::Bonus]) {
			*c = PlayingCard::new(c.core.id, Suit::Spades, Ace);
			c.enhancement = enhancement;
		}
		// (10 + 3 x 11 + 41) x 2 x 8 with the glass first, (10 + 3 x 41 + 11) x 2 x 2 the other way round.
		g.blind.chips = 1000.0;
		let own = player.decide(&g, 3, 0, &mut w);
		assert!(!own.play && own.clear == 1.0, "{own:?}");
		let hand = &mut g.areas.hand.cards;
		(hand[0].core.id, hand[1].core.id) = (hand[1].core.id, hand[0].core.id);
		assert_eq!(player.decide(&g, 3, 0, &mut w), own);
	}

	/// What a play needs a card held face down for is not certain, nor is it that what it needs lies there; what it does without is.
	#[test]
	fn a_card_face_down_is_not_counted_on() {
		use Rank::{Eight, Five, King, Six, Ten, Three, Two};
		let (player, mut w) = (player(), Work::default());
		// (25 + 16) x 3 for a pair of eights, and half as much again with a king held.
		let mut g = against(BlindKind::Mark, &[Joker::Baron]);
		hold(&mut g, [King, Ten, Eight, Eight, Six, Five, Three, Two], &[]);
		g.areas.hand.cards[0].core.face_down = true;
		g.hands.level_up(H::Pair, 1.0);
		for (hands, discards) in [(1.0, 0.0), (3.0, 2.0)] {
			(g.round.hands_left, g.round.discards_left) = (hands, discards);
			for (need, enough) in [(123.0, true), (124.0, false)] {
				g.blind.chips = need;
				let mut likely = 0;
				for seed in 0..60 {
					let m = player.decide(&g, seed, 0, &mut w);
					assert_eq!(m.clear == 1.0, enough, "{need} needed: {m:?}");
					likely += usize::from(m.clear > 0.9);
					let mut copy = None;
					let view = assumed(&g, &mut copy, &format!("look{seed}"));
					assert_eq!(InRound::new(seed, false).clears(view, None, &mut w), enough, "{need} needed");
				}
				// On the last hand, where a king is dealt it is as good as cleared.
				assert!(hands > 1.0 || likely > 0 && (enough || likely < 60), "{likely}");
			}
		}
	}

	/// Nor is what is thrown along face down: it could make any hand of a play.
	#[test]
	fn a_card_thrown_along_face_down_is_not_counted_on() {
		let (player, mut w) = (player(), Work::default());
		let mut g = against(BlindKind::House, &[Joker::Baron]);
		// So few cards that every play is looked at.
		let a = &mut g.areas;
		a.deck.extend(a.hand.cards.drain(2..));
		let [hidden, shown] = &mut a.hand.cards[..] else { unreachable!() };
		*shown = PlayingCard::new(shown.core.id, Suit::Clubs, Rank::Two);
		(hidden.core.face_down, shown.core.face_down) = (true, false);
		// (10 + 2) x 2 for a pair of twos of which one scores nothing, 5 + 2 for the one in sight.
		(g.round.hands_left, g.round.discards_left, g.blind.chips) = (2.0, 0.0, 24.0);
		let clear: Vec<f32> = (0..200).map(|seed| player.decide(&g, seed, 0, &mut w).clear).collect();
		assert!(clear.iter().any(|&c| c > 0.9), "no two was dealt");
		assert!(clear.iter().all(|&c| c < 1.0));
	}

	/// What it does in the discard is not either: which hand Burnt Joker raises hangs on it.
	#[test]
	fn a_card_discarded_face_down_is_not_counted_on() {
		use Rank::{Eight, Five, Nine, Queen, Six, Three, Two};
		let (player, mut w) = (player(), Work::default());
		let mut g = against(BlindKind::Wheel, &[Joker::Baron, Joker::Banner, Joker::Burnt, Joker::Mail]);
		g.run.ante = 7;
		hold(&mut g, [Eight, Eight, Two, Queen, Nine, Six, Five, Three], &[3]);
		let a = &mut g.areas;
		a.deck.extend(a.hand.cards.drain(4..));
		a.hand.cards[3].core.face_down = true;
		// Five dollars for the two in sight. (10 + 16 + 30) x 2 as it is, 52 without a discard left, and (25 + 16) x 3 if what is
		// discarded with the two is another one.
		(g.round.mail_rank.rank, g.round.mail_rank.id) = (Two, Some(Two));
		(g.round.hands_left, g.round.discards_left, g.blind.chips) = (1.0, 1.0, 100.0);
		for seed in 0..20 {
			let m = player.decide(&g, seed, 0, &mut w);
			assert!(m.play && m.clear == 1.0, "{m:?}");
		}
	}

	/// It takes nothing from a play that does without it either: what all cards are made of is known, wherever they are.
	#[test]
	fn a_play_that_does_without_a_card_face_down_is_certain() {
		use Rank::{Ace, Eight, Five, King, Nine, Six, Three, Two};
		let (player, mut w) = (player(), Work::default());
		let mut certain = |g: &Game| {
			let round = InRound::new(1, false);
			let told = [round.clears(g, None, &mut w), round.chance(g, &player, &mut w) == 1.0];
			assert_eq!(told[0], told[1]);
			told[0]
		};
		// (60 + 44) x 7 for four aces, with 25 chips more for the one stone there is.
		let mut g = against(BlindKind::Wheel, &[Joker::Baron, Joker::Stone]);
		hold(&mut g, [Ace, Ace, Ace, Ace, Nine, Six, Three, King], &[]);
		let last = &mut g.areas.hand.cards[7];
		(last.enhancement, last.core.face_down) = (Enhancement::Stone, true);
		for (need, enough) in [(903.0, true), (904.0, false)] {
			g.blind.chips = need;
			assert_eq!(certain(&g), enough, "{need}");
		}
		// (10 + 16) x 2 for two eights, that count three times only where no red card is held.
		let mut g = against(BlindKind::Wheel, &[Joker::Blackboard]);
		hold(&mut g, [Eight, Eight, King, Nine, Six, Five, Three, Two], &[]);
		g.areas.hand.cards[7].core.face_down = true;
		for (need, enough) in [(52.0, true), (53.0, false)] {
			g.blind.chips = need;
			assert_eq!(certain(&g), enough, "{need}");
		}
	}

	/// A card beyond the reach of a move is not thrown along: the last cards of a very large hand are only ever held.
	#[test]
	fn a_card_out_of_reach_is_not_thrown_along() {
		use Rank::{Ace, Eight, Four, King, Queen, Six, Ten, Two};
		let (player, mut w) = (player(), Work::default());
		let mut g = against(BlindKind::Serpent, &[Joker::Blackboard]);
		// (60 + 44) x 7 for four aces, and three times that with no red card held.
		(g.round.hands_left, g.round.discards_left, g.blind.chips) = (1.0, 0.0, 2000.0);
		let ranks = [Ace, Ace, Ace, Ace, King, King, Queen, Queen, Ten, Ten, Eight, Six, Four, Two];
		for (red, enough) in [(WIDTH, false), (WIDTH - 1, true)] {
			let a = &mut g.areas;
			a.deck.append(&mut a.hand.cards);
			a.hand.cards = a.deck.drain(..ranks.len()).collect();
			for (i, (c, rank)) in a.hand.cards.iter_mut().zip(ranks).enumerate() {
				let suit = if i == red { Suit::Hearts } else { [Suit::Spades, Suit::Clubs][i % 2] };
				*c = PlayingCard::new(c.core.id, suit, rank);
			}
			assert_eq!(player.decide(&g, 3, 0, &mut w).clear == 1.0, enough);
			assert_eq!(InRound::new(1, false).clears(&g, None, &mut w), enough);
		}
	}

	/// What The Mark has lie face down are face cards, and so they are however the hidden cards are dealt. All else is drawn from
	/// as it was.
	#[test]
	fn the_mark_hides_face_cards_only() {
		let mut g = against(BlindKind::Mark, &[]);
		let down = (0..8).find(|&i| g.areas.hand.cards[i].core.face_down).expect("a face card");
		g.step(Action::Discard(CardMask::from_bits(1 << down))).unwrap();
		let unseen = |g: &Game| {
			let hand = g.areas.hand.cards.iter().filter(|c| c.core.face_down).copied().collect::<Vec<_>>();
			let gone = g.areas.discard.iter().filter(|c| c.wheel_flipped).copied().collect::<Vec<_>>();
			(hand, gone)
		};
		let all = |g: &Game| {
			let mut ids: Vec<u32> = g.areas.deck.iter().map(|c| c.core.id).collect();
			let (hand, gone) = unseen(g);
			ids.extend(hand.iter().chain(&gone).map(|c| c.core.id));
			ids.sort_unstable();
			ids
		};
		let face = |c: &PlayingCard| c.is_face_from_boss(false);
		let marks = |c: &PlayingCard| (c.core.face_down, c.wheel_flipped);
		let (hand, gone) = unseen(&g);
		assert!(!hand.is_empty() && gone.len() == 1);
		let left = g.areas.deck.iter().filter(|c| face(c)).count() as f64 / g.areas.deck.len() as f64;
		let (mut first, mut last, n) = (0, 0, 4000);
		for k in 0..n {
			let mut other = g.clone();
			redeal(&mut other, &format!("other{k}"));
			let (now, then) = unseen(&other);
			assert_eq!((now.len(), then.len()), (hand.len(), gone.len()));
			assert!(now.iter().chain(&then).all(face), "{now:?} {then:?}");
			assert!(other.areas.deck.iter().all(|c| marks(c) == marks(&g.areas.deck[0])));
			assert_eq!(all(&other), all(&g));
			first += usize::from(face(&other.areas.deck[0]));
			last += usize::from(face(other.areas.deck.last().unwrap()));
		}
		for seen in [first, last] {
			assert!((seen as f64 / n as f64 - left).abs() < 0.03, "{seen} of {n}, {left}");
		}
	}

	/// Vampire turns a stone into the card under it, which the player has never seen.
	#[test]
	fn a_stone_hides_its_card() {
		let (player, mut w) = (player(), Work::default());
		let mut g = against(BlindKind::Tooth, &[Joker::Vampire, Joker::LustyJoker]);
		let under = |g: &mut Game, k: usize| {
			for (i, c) in g.areas.hand.cards.iter_mut().enumerate() {
				c.enhancement = Enhancement::Stone;
				(c.rank, c.suit) = (Rank::ALL[(i + 5 * k) % 13], Suit::ALL[(i + k) % 4]);
			}
		};
		g.round.discards_left = 0.0;
		g.blind.chips = 900.0;
		for effort in [None, Some(Effort { moves: 6, deals: 8 })] {
			let player = Player { effort, ..player.clone() };
			for turn in 0..4 {
				under(&mut g, 0);
				let own = player.decide(&g, 7, turn, &mut w);
				for k in 1..8 {
					under(&mut g, k);
					assert_eq!(player.decide(&g, 7, turn, &mut w), own, "{effort:?}");
				}
			}
		}
	}

	/// A play that clears only by luck is not taken for certain; one that needs no luck is.
	#[test]
	fn luck_is_not_certain() {
		let (player, mut w) = (player(), Work::default());
		let mut g = against(BlindKind::Wall, &[]);
		for (i, c) in g.areas.hand.cards.iter_mut().enumerate() {
			*c = PlayingCard::new(
				c.core.id,
				Suit::ALL[i % 4],
				[Rank::Two, Rank::Four, Rank::Six, Rank::Eight][i / 2],
			);
		}
		// Two pair of eights and sixes scores (20 + 28) x 2 = 96.
		g.round.discards_left = 0.0;
		g.blind.chips = 96.0;
		let m = player.decide(&g, 3, 0, &mut w);
		assert!(m.play && m.worth >= 1.0, "{m:?}");
		// 500 chips need the +20 Mult of a lucky eight, a one in five chance each.
		for c in g.areas.hand.cards.iter_mut().filter(|c| c.rank == Rank::Eight) {
			c.enhancement = Enhancement::Lucky;
		}
		g.blind.chips = 500.0;
		let m = player.decide(&g, 3, 0, &mut w);
		assert!(m.worth < 1.0, "{m:?}");
		// A pair of eights scores (10 + 16) x 2 = 52: 70 chips need a steel card held, which The Hook may take.
		use Rank::{Eight, Five, King, Six, Ten, Three, Two};
		for (c, rank) in g.areas.hand.cards.iter_mut().zip([Eight, Eight, Two, Three, Five, Six, Ten, King]) {
			c.rank = rank;
			c.enhancement = if rank == Two { Enhancement::Steel } else { Enhancement::Base };
		}
		g.blind.chips = 70.0;
		assert!(player.decide(&g, 3, 0, &mut w).worth >= 1.0);
		g.blind.kind = Some(BlindKind::Hook);
		g.round.hands_left = 1.0;
		let mut always = 0;
		for seed in 0..200 {
			let m = player.decide(&g, seed, 0, &mut w);
			assert!(m.clear < 1.0, "{m:?}");
			always += usize::from(m.clear > 0.9);
		}
		assert!(always > 0);
		// 52 chips need nothing held.
		g.blind.chips = 52.0;
		let m = player.decide(&g, 3, 0, &mut w);
		assert!(m.play && (0.99..1.0).contains(&m.clear), "{m:?}");
		// Not even to an estimate that is sure of the hands left.
		let mut sure = vec![0.0; Estimate::PARAMETERS];
		sure[Estimate::PARAMETERS - 2] = 40.0;
		let sure = Player {
			estimate: Estimate::new(&sure).unwrap(),
			..player.clone()
		};
		for discards in [0.0, 2.0] {
			(g.round.hands_left, g.round.discards_left) = (3.0, discards);
			let m = sure.decide(&g, 3, 0, &mut w);
			assert!(m.clear < 1.0, "{m:?}");
		}
		(g.round.hands_left, g.round.discards_left) = (1.0, 0.0);
		// 150 need Blackboard, which one red card held turns off unless The Hook takes it.
		g.inject(Inject::joker(Joker::Blackboard));
		for (i, c) in g.areas.hand.cards.iter_mut().enumerate() {
			c.enhancement = Enhancement::Base;
			c.suit = if i == 7 { Suit::Hearts } else { [Suit::Spades, Suit::Clubs][i % 2] };
		}
		g.blind.chips = 150.0;
		let seen: Vec<f32> = (0..200).map(|seed| player.decide(&g, seed, 0, &mut w).clear).collect();
		assert!(seen.iter().all(|c| *c < 0.95) && seen.iter().any(|c| *c > 0.0), "{seen:?}");
	}

	/// Which cards The Hook takes in a sample does not hang on the numbers the game knows them by.
	#[test]
	fn samples_of_the_hook_ignore_the_numbers_of_cards() {
		use Rank::{Eight, Five, King, Six, Ten, Three, Two};
		let (player, mut w) = (player(), Work::default());
		let mut g = against(BlindKind::Hook, &[]);
		hold(&mut g, [Eight, Eight, Two, Three, Five, Six, Ten, King], &[]);
		// A pair of eights scores enough only with the steel card held.
		g.areas.hand.cards[2].enhancement = Enhancement::Steel;
		(g.round.hands_left, g.blind.chips) = (1.0, 70.0);
		let mut other = g.clone();
		let ids: Vec<u32> = g.areas.hand.cards.iter().map(|c| c.core.id).collect();
		other.areas.hand.cards.iter_mut().zip(ids.iter().rev()).for_each(|(c, id)| c.core.id = *id);
		for effort in [None, Some(Effort { moves: 4, deals: 8 })] {
			let (player, mut seen) = (Player { effort, ..player.clone() }, Vec::new());
			for seed in 0..40 {
				let m = player.decide(&g, seed, 0, &mut w);
				assert_eq!(player.decide(&other, seed, 0, &mut w), m, "{effort:?}");
				seen.push(m.clear);
			}
			assert!(seen.iter().any(|c| *c != seen[0]), "{seen:?}");
		}
		// Nor on what follows a move on other deals, where another hand is left.
		(g.round.hands_left, other.round.hands_left, g.blind.chips, other.blind.chips) = (2.0, 2.0, 150.0, 150.0);
		let luck = Luck::new(1);
		let t = Typical::new(&g, luck.first(), &mut w.scratch);
		let m = Move { play: true, mask: 3, core: 3, clear: 0.5, worth: 0.5, ..player.decide(&g, 1, 0, &mut w) };
		let mut told = |g: &Game, seed: u64| {
			let mut moves = [m];
			player.foresee(g, &mut moves, &t, &luck, seed, 4, &mut w);
			moves[0]
		};
		assert!((0..40).all(|seed| told(&other, seed) == told(&g, seed)));
		// Nor on what the strongest play scores.
		let mut most = |g: &Game, seed: u64| InRound::new(seed, false).strongest(g, &mut w);
		assert!((0..40).all(|seed| most(&other, seed) == most(&g, seed)));
		assert!((0..40).any(|seed| most(&g, seed) != most(&g, 0)));
	}

	#[test]
	fn seen_discard_keeps_number_when_its_unseen_twin_moves() {
		let mut g = against(BlindKind::House, &[]);
		let dark = g.areas.hand.cards[0];
		let next = g.areas.deck.last_mut().unwrap();
		(next.rank, next.suit, next.orig_suit) = (dark.rank, dark.suit, dark.orig_suit);
		g.step(Action::Discard(CardMask::from_bits(1))).unwrap();
		let shown = g.areas.hand.cards.iter().position(|c| !c.core.face_down).unwrap();
		g.step(Action::Discard(CardMask::from_bits(1 << shown))).unwrap();
		let d = &g.areas.discard;
		assert_eq!(d.len(), 2);
		assert!(d[0].wheel_flipped && !d[1].wheel_flipped);
		assert_eq!(looks(&d[0]) >> 24, looks(&d[1]) >> 24);
		let mut swapped = g.clone();
		swapped.areas.discard.swap(0, 1);
		let after = |g: &mut Game| {
			renumber(g);
			redeal(g, "duplicate");
			(g.areas.discard[0].core.id, g.areas.deck.iter().map(|c| (c.rank, c.core.id)).collect::<Vec<_>>())
		};
		let (seen, deck) = after(&mut g);
		let (other, cards) = after(&mut swapped);
		assert_eq!(seen, other);
		assert_eq!(deck, cards);
	}

	/// Numbers handed out anew do not hang on those before, not even between cards that look the same, nor on how the deck lies.
	#[test]
	fn new_numbers_ignore_those_before() {
		use Rank::{Five, Four, Queen, Seven, Six, Three};
		let mut g = against(BlindKind::Hook, &[]);
		hold(&mut g, [Queen, Queen, Three, Queen, Four, Five, Six, Seven], &[]);
		let a = &mut g.areas;
		a.hand.cards.iter_mut().chain(&mut a.deck).for_each(|c| (c.suit, c.orig_suit) = (Suit::Spades, Suit::Spades));
		// Two queens held with a plain one between them are steel; one in the deck was a club before.
		(a.hand.cards[0].enhancement, a.hand.cards[3].enhancement) = (Enhancement::Steel, Enhancement::Steel);
		a.deck.iter_mut().filter(|c| c.rank == Queen).nth(1).unwrap().orig_suit = Suit::Clubs;
		let numbered = |stride: usize| {
			let mut g = g.clone();
			let a = &mut g.areas;
			let mut cards: Vec<&mut PlayingCard> = a.hand.cards.iter_mut().chain(&mut a.deck).collect();
			let ids: Vec<u32> = cards.iter().map(|c| c.core.id).collect();
			// Steps of a prime that does not divide them reach every one once.
			cards.iter_mut().enumerate().for_each(|(i, c)| c.core.id = ids[i * stride % ids.len()]);
			a.deck.rotate_left(stride);
			renumber(&mut g);
			let mut deck: Vec<_> = g.areas.deck.iter().map(|c| (c.core.id, c.rank, c.orig_suit)).collect();
			deck.sort_unstable_by_key(|c| c.0);
			(g.areas.hand.cards.iter().map(|c| c.core.id).collect::<Vec<_>>(), deck)
		};
		let first = numbered(1);
		assert!([3, 5, 7, 11].into_iter().all(|stride| numbered(stride) == first));
	}

	/// Beside a play that clears the blind for certain no other is offered as certain that takes luck to do so.
	#[test]
	fn no_play_is_offered_as_certain_by_luck() {
		use Rank::{Ace, Eight, Four, Six, Ten, Two};
		let (player, mut w) = (player(), Work::default());
		let mut g = against(BlindKind::Wall, &[Joker::Misprint]);
		hold(&mut g, [Ace, Ace, Ace, Two, Four, Six, Eight, Ten], &[]);
		// Three aces score (30 + 33) x 3 = 189 without the joker, two of them (10 + 22) x 2 = 64.
		(g.round.hands_left, g.round.discards_left, g.blind.chips) = (1.0, 0.0, 70.0);
		let mut certain = 0;
		for seed in 0..200 {
			let (offered, _) = InRound::new(seed, false).options(&g, &player, &mut w, 24, 16, 0);
			for c in offered.iter().filter(|c| c.m.play && c.m.clear >= 1.0) {
				let mut copy = g.clone();
				copy.areas.jokers.clear();
				assert!(copy.preview_play(CardMask::from_bits(c.m.mask)).unwrap() >= 70.0, "{:?}", c.m);
				certain += 1;
			}
		}
		assert!(certain >= 200, "{certain}");
	}

	/// Jokers face down may lie in any order, and a play that clears the blind in only one is not certain.
	#[test]
	fn jokers_face_down_lie_in_any_order() {
		use Rank::{Eight, Five, King, Six, Ten, Three, Two};
		let (player, mut w) = (player(), Work::default());
		let mut g = against(BlindKind::FinalAcorn, &[Joker::Joker, Joker::Cavendish]);
		assert!(g.areas.jokers.iter().all(|c| c.core.face_down));
		hold(&mut g, [King, King, Two, Three, Five, Six, Eight, Ten], &[]);
		(g.round.hands_left, g.round.discards_left) = (1.0, 0.0);
		// (10 + 20) x (2 + 4) x 3 one way, (10 + 20) x (2 x 3 + 4) the other.
		g.blind.chips = 400.0;
		let m = player.decide(&g, 3, 0, &mut w);
		assert!(m.play && m.clear == 0.5, "{m:?}");
		g.blind.chips = 300.0;
		let m = player.decide(&g, 3, 0, &mut w);
		assert!(m.play && m.clear == 1.0, "{m:?}");
		// What Blueprint copies is anyone's guess, but not that it is polychrome: (10 + 20) x 2 x 3 x 1.5.
		let mut g = against(BlindKind::FinalAcorn, &[Joker::Blueprint, Joker::Cavendish]);
		hold(&mut g, [King, King, Two, Three, Five, Six, Eight, Ten], &[]);
		(g.round.hands_left, g.round.discards_left) = (1.0, 0.0);
		g.areas.jokers.iter_mut().find(|c| c.is_joker(Joker::Blueprint)).unwrap().core.edition = Some(Edition::Polychrome);
		g.blind.chips = 270.0;
		assert_eq!(player.decide(&g, 3, 0, &mut w).clear, 1.0);
		g.blind.chips = 271.0;
		assert!(player.decide(&g, 3, 0, &mut w).clear < 1.0);

		// Of three jokers, what is called certain holds in any order, whichever they lie in: the flush does, the kings score 480
		// where Joker comes last.
		let mut g = against(BlindKind::FinalAcorn, &[Joker::Joker, Joker::Cavendish, Joker::Duo]);
		hold(&mut g, [King, King, Two, Three, Five, Six, Eight, Ten], &[]);
		for (i, c) in g.areas.hand.cards.iter_mut().enumerate() {
			c.suit = if i == 1 { Suit::Clubs } else { Suit::Spades };
		}
		(g.round.hands_left, g.round.discards_left, g.blind.chips) = (1.0, 0.0, 550.0);
		for order in [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]] {
			let mut g = g.clone();
			g.areas.jokers = order.map(|k: usize| g.areas.jokers[k].clone()).to_vec();
			let (offered, _) = InRound::new(1, false).options(&g, &player, &mut w, 24, 16, 0);
			let clear = |hand: H| offered.iter().map(|c| c.m).find(|m| m.hand == hand.index()).map(|m| m.clear);
			assert_eq!(clear(H::Flush), Some(1.0));
			assert!(clear(H::Pair).unwrap() < 1.0, "{order:?}");
		}
	}

	/// Jokers also grow by what becomes of the cards after they have scored: Sixth Sense takes a lone six of the first hand
	/// away, a face card with Pareidolia, and Caino counts it.
	#[test]
	fn a_card_that_goes_makes_caino_grow() {
		let (player, mut w) = (player(), Work::default());
		let mut grown = |jokers: &[Joker], hands_played: f64| {
			let mut g = against(BlindKind::Wall, jokers);
			hold(&mut g, [Rank::Six; 8], &[]);
			g.areas.hand.cards.truncate(1);
			(g.round.hands_played, g.blind.chips) = (hands_played, 1e9);
			let (offered, _) = InRound::new(1, false).options(&g, &player, &mut w, 24, 16, 0);
			offered.iter().find(|c| c.m.play).expect("the six is offered").grown
		};
		let all = [Joker::SixthSense, Joker::Pareidolia, Joker::Caino];
		assert_eq!(grown(&all, 0.0), [0.0, 0.0, 1.0]);
		assert_eq!((grown(&all, 1.0), grown(&[Joker::SixthSense, Joker::Caino], 0.0)), ([0.0; 3], [0.0; 3]));
	}

	/// Single cards for DNA and Trading Card, eights for 8 Ball, the hand most played for Burnt Joker: there is a move for each.
	#[test]
	fn what_else_a_move_brings_is_offered() {
		use Rank::{Eight, Five, Jack, King, Six, Three, Two};
		let (player, mut w) = (player(), Work::default());
		let mut offered = |jokers: &[Joker]| {
			let mut g = against(BlindKind::Wall, jokers);
			hold(&mut g, [King, King, Two, Three, Five, Six, Eight, Jack], &[2, 4]);
			// The jack is a card of glass: that is the one to copy.
			g.areas.hand.cards[7].enhancement = Enhancement::Glass;
			g.hands[H::Pair].played = 9.0;
			g.blind.chips = 1e9;
			let (all, _) = InRound::new(1, false).options(&g, &player, &mut w, 4, 4, 0);
			all.into_iter().map(|c| c.m).collect::<Vec<_>>()
		};
		assert!(offered(&[Joker::Dna]).iter().any(|m| m.play && m.mask == 1 << 7));
		assert!(offered(&[Joker::Trading]).iter().any(|m| !m.play && [1 << 2, 1 << 3].contains(&m.mask)));
		assert!(offered(&[Joker::J8Ball]).iter().any(|m| m.play && m.core >> 6 & 1 == 1));
		assert!(offered(&[Joker::Burnt]).iter().any(|m| !m.play && m.mask & 0b11 == 0b11));
		assert!(offered(&[Joker::Hiker]).iter().any(|m| m.play && m.core.count_ones() >= 2));
	}

	/// Beside the moves rated best there is one that has each joker grow, where a play clears the blind for certain one that does so,
	/// too; without such a joker there are no more moves than before.
	#[test]
	fn what_grows_is_fed() {
		use Rank::{Eight, Five, Jack, King, Six, Three, Two};
		let (player, mut w) = (player(), Work::default());
		let mut offered = |jokers: &[Joker], need: f64| {
			let mut g = against(BlindKind::Wall, jokers);
			hold(&mut g, [King, King, Two, Three, Five, Six, Eight, Jack], &[2, 4]);
			g.round.castle_suit = Suit::Hearts;
			g.blind.chips = need;
			let (all, _) = InRound::new(1, false).options(&g, &player, &mut w, 8, 16, 0);
			all.into_iter().map(|c| (c.m, c.grown)).collect::<Vec<_>>()
		};
		let (plain, sure) = (offered(&[], 1e9), offered(&[], 50.0));
		for (joker, step) in [(Joker::Square, 4.0), (Joker::Wee, 8.0), (Joker::Castle, 6.0)] {
			let open = offered(&[joker], 1e9);
			assert!(open.iter().any(|(_, grown)| grown[1] == step), "{joker:?}");
			assert!(open.len() <= plain.len() + 1 && offered(&[joker], 50.0).len() <= sure.len() + 2, "{joker:?}");
		}
		// The pair with two cards along, which score nothing.
		let square = offered(&[Joker::Square], 50.0);
		assert!(square.iter().any(|(m, _)| m.play && m.clear >= 1.0 && m.mask.count_ones() == 4 && m.core == 0b11));

		// With the only red card thrown along Blackboard counts, too: (10 + 20 + 4) x 2 x 3, which is said of that play.
		let mut g = against(BlindKind::Wall, &[Joker::Square, Joker::Blackboard]);
		hold(&mut g, [King, King, Jack, Five, Two, Three, Six, Eight], &[2]);
		g.areas.hand.cards.truncate(4);
		g.blind.chips = 50.0;
		let (all, _) = InRound::new(1, false).options(&g, &player, &mut w, 8, 16, 0);
		let four = all.iter().map(|c| c.m).find(|m| m.play && m.mask == 0b1111 && m.core == 0b11).expect("all four can be played");
		assert_eq!(f64::from(four.score), g.clone().preview_play(CardMask::from_bits(0b1111)).unwrap());
		assert_eq!((four.clear, four.score), (1.0, 204.0));
	}

	/// A play found late to clear the blind for certain is not among the others as well.
	#[test]
	fn no_move_is_offered_twice() {
		use Rank::{Eight, Five, Jack, King, Seven, Six, Three, Two};
		let (player, mut w) = (player(), Work::default());
		let mut g = against(BlindKind::Wall, &[Joker::Blackboard]);
		hold(&mut g, [King, King, Jack, Seven, Two, Three, Five, Six], &[2]);
		g.areas.hand.cards.truncate(4);
		(g.round.hands_left, g.round.discards_left, g.blind.chips) = (1.0, 0.0, 100.0);
		let mut twice = |g: &Game| {
			let (all, _) = InRound::new(1, false).options(g, &player, &mut w, 32, 32, 0);
			let moves: Vec<_> = all.iter().map(|c| (c.m.play, c.m.mask)).collect();
			let sure = all.iter().any(|c| c.m.play && c.m.clear >= 1.0);
			(sure, (1..moves.len()).any(|i| moves[..i].contains(&moves[i])))
		};
		// Only with the jack along does Blackboard count.
		assert_eq!(twice(&g), (true, false));
		let mut g = against(BlindKind::Wall, &[Joker::Square, Joker::Blackboard]);
		hold(&mut g, [King, King, Jack, Seven, Two, Three, Five, Eight], &[2, 4]);
		for chips in [50.0, 150.0, 1e9] {
			g.blind.chips = chips;
			assert!(!twice(&g).1, "{chips}");
		}
	}

	/// Cerulean Bell can force a card that lies further back than plays are made of: there are moves of it alone, and what they do
	/// for DNA and Trading Card is told.
	#[test]
	fn a_forced_card_can_lie_far_back() {
		use Rank::{Eight, Five, Jack, King, Six, Three, Two};
		let (player, mut w) = (player(), Work::default());
		let mut g = against(BlindKind::FinalBell, &[Joker::Dna, Joker::Trading, Joker::Burnt]);
		hold(&mut g, [King, King, Two, Three, Five, Six, Eight, Jack], &[]);
		let more: Vec<PlayingCard> = g.areas.deck.drain(..7).collect();
		g.areas.hand.cards.extend(more);
		for c in &mut g.areas.hand.cards {
			c.forced = Forced::No;
		}
		g.areas.hand.cards[14].forced = Forced::Locked { place: 0 };
		g.blind.chips = 1e9;
		let (all, _) = InRound::new(1, false).options(&g, &player, &mut w, 32, 32, 0);
		assert!(all.iter().all(|c| c.m.mask >> 14 & 1 == 1));
		assert!(w.moves.iter().any(|m| !m.play && m.mask == 1 << 14) && w.moves.iter().any(|m| m.play && m.mask == 1 << 14));
		let spoils = Spoils::new(&g);
		let rules = growers(&g, &all[0].m, &spoils);
		for m in w.moves.iter().filter(|m| m.mask == 1 << 14) {
			assert!(rules.iter().any(|of| of(m) >= 0.5), "{}", m.play);
		}
	}

	/// With more cards in hand than a selection has places for, a discard that pays is made before a play that clears the blind for
	/// certain, as with fewer.
	#[test]
	fn a_discard_can_pay_in_a_huge_hand() {
		use Rank::{Eight, Five, King, Nine, Queen, Six, Three, Two};
		let (player, mut w) = (player(), Work::default());
		let mut g = against(BlindKind::Wall, &[Joker::Mail]);
		// Before the last blind money is still of use.
		g.run.ante = 7;
		hold(&mut g, [King, Queen, Nine, Five, Three, Two, Six, Eight], &[5, 6, 7]);
		g.areas.hand.cards.iter_mut().take(5).for_each(|c| c.suit = Suit::Spades);
		let more: Vec<PlayingCard> = g.areas.deck.drain(..CardMask::CAPACITY).collect();
		g.areas.hand.cards.extend(more);
		g.round.mail_rank.rank = Two;
		// The flush: (35 + 37) x 4.
		g.blind.chips = 288.0;
		let (all, _) = InRound::new(1, false).options(&g, &player, &mut w, 4, 4, 0);
		let first = all[0].m;
		assert!(!first.play && first.clear == 1.0 && first.mask >> 5 & 1 == 1, "{first:?}");
	}

	/// A hand can have more cards than a selection has places for. Those that Cerulean Bell holds beyond them are brought to where they
	/// can be played, whatever else they are played with; against The Hook the cards beyond them take nothing from a play; and a gold
	/// one there pays as any other that is held.
	#[test]
	fn a_huge_hand_is_played_as_any_other() {
		use Rank::{Eight, Five, King, Nine, Queen, Six, Three, Two};
		let (player, mut w) = (player(), Work::default());
		let huge = |boss: BlindKind| {
			let mut g = against(boss, &[]);
			hold(&mut g, [King, Queen, Nine, Five, Three, Two, Six, Eight], &[5, 6, 7]);
			g.areas.hand.cards.iter_mut().take(5).for_each(|c| c.suit = Suit::Spades);
			let more: Vec<PlayingCard> = g.areas.deck.drain(..CardMask::CAPACITY).collect();
			g.areas.hand.cards.extend(more);
			g.areas.hand.cards.iter_mut().for_each(|c| (c.forced, c.core.face_down) = (Forced::No, false));
			g
		};
		// Death makes a second one of a card that is held. Those that lie near enough stay there.
		for held in [&[35][..], &[12, 35], &[33, 38]] {
			let mut g = huge(BlindKind::FinalBell);
			held.iter().for_each(|&i| g.areas.hand.cards[i].forced = Forced::Locked { place: 0 });
			g.blind.chips = 1e9;
			let before: Vec<u32> = g.areas.hand.cards.iter().map(|c| c.core.id).collect();
			lay_out(&mut g);
			let hand = &g.areas.hand.cards;
			assert_eq!(hand[..WIDTH].iter().filter(|c| c.forced.is_locked()).count(), held.len());
			// The others stay in the order they were in.
			let others: Vec<u32> = hand.iter().filter(|c| !c.forced.is_locked()).map(|c| c.core.id).collect();
			assert!(others.is_sorted_by_key(|id| before.iter().position(|b| b == id)), "{held:?}");
			let (all, _) = InRound::new(1, false).options(&g, &player, &mut w, 32, 32, 0);
			assert!(all.iter().any(|c| c.m.play && c.m.mask.count_ones() as usize > held.len()) && all.iter().any(|c| !c.m.play));
			assert!(all.iter().all(|c| g.check(c.m.action()).is_ok()));
		}

		// With the last hand, that asks for a flush.
		let mut g = huge(BlindKind::Hook);
		(g.round.hands_left, g.round.discards_left, g.blind.chips) = (1.0, 0.0, 200.0);
		let plays = |g: &Game, w: &mut Work| -> Vec<(u32, f32)> {
			let (all, _) = InRound::new(1, false).options(g, &player, w, 32, 32, 0);
			all.iter().map(|c| (c.m.mask, c.m.clear)).collect()
		};
		let all = plays(&g, &mut w);
		assert!(all.iter().any(|x| x.1 > 0.9));
		let pays = Spoils::new(&g).held(0b1_1111);
		g.areas.hand.cards[CardMask::CAPACITY + 2].enhancement = Enhancement::Gold;
		assert_eq!(Spoils::new(&g).held(0b1_1111), pays + 3.0);
		g.areas.hand.cards.truncate(WIDTH);
		assert_eq!(all, plays(&g, &mut w));
	}

	/// A joker that copies others copies for every play the one that helps it most, and goes back to where it was.
	#[test]
	fn a_copying_joker_follows_the_play() {
		use Rank::{Ace, Five, Jack, King, Nine, Seven, Two};
		let (player, mut w) = (player(), Work::default());
		for copier in [Joker::Blueprint, Joker::Brainstorm] {
			let mut g = against(BlindKind::Wall, &[copier, Joker::Duo, Joker::Tribe]);
			g.blind.chips = 1e9;
			let ranks = [Ace, Ace, Two, Five, Seven, Nine, Jack, King];
			for (i, (c, rank)) in g.areas.hand.cards.iter_mut().zip(ranks).enumerate() {
				let suit = if (2..7).contains(&i) { Suit::Hearts } else { [Suit::Spades, Suit::Clubs][i % 2] };
				*c = PlayingCard::new(c.core.id, suit, rank);
			}
			let ids = |g: &Game| g.areas.jokers.iter().map(|c| c.core.id).collect::<Vec<_>>();
			let mut round = InRound::new(1, true);
			let (offered, _) = round.options(&g, &player, &mut w, 24, 16, 0);
			// The Duo or The Tribe twice: (10 + 22) x 2 x 4, and (35 + 33) x 4 x 4.
			for (hand, score) in [(H::Pair, 256.0), (H::Flush, 1088.0)] {
				let m = offered.iter().map(|c| c.m).find(|m| m.play && m.hand == hand.index()).expect("the play is offered");
				assert_eq!(m.score, score, "{copier:?} {hand:?}");
				let mut after = g.clone();
				assert!(round.clone().make(&mut after, &m, &mut w));
				assert_eq!((after.round.chips, ids(&after)), (f64::from(score), ids(&g)), "{copier:?} {hand:?}");
			}
		}
	}

	/// Lays `ranks` out as the hand of `g`, in black but for the positions `red`.
	fn hold(g: &mut Game, ranks: [Rank; 8], red: &[usize]) {
		for (i, (c, rank)) in g.areas.hand.cards.iter_mut().zip(ranks).enumerate() {
			let suits = if red.contains(&i) { [Suit::Hearts, Suit::Diamonds] } else { [Suit::Spades, Suit::Clubs] };
			*c = PlayingCard::new(c.core.id, suits[i % 2], rank);
		}
	}

	/// On the last hand a play is found that clears the blind only with some idle cards thrown along.
	#[test]
	fn the_last_hand_counts_with_what_goes_along() {
		use Rank::{Ace, Eight, Five, Jack, King, Queen, Seven, Six, Ten, Three, Two};
		let (player, mut w) = (player(), Work::default());
		let mut g = against(BlindKind::Wall, &[Joker::Blackboard]);
		hold(&mut g, [King, King, Two, Three, Five, Six, Eight, Ten], &[2, 5]);
		(g.round.hands_left, g.round.discards_left) = (1.0, 0.0);
		// (10 + 20) x 2, and three times that with no red card held.
		g.blind.chips = 180.0;
		let m = player.decide(&g, 3, 0, &mut w);
		assert!(m.play && m.clear == 1.0 && m.mask & 0b10_0100 == 0b10_0100, "{m:?}");
		assert_eq!(m.score, 180.0);
		// Mercury makes that (25 + 20) x 3, times three.
		g.hands.level_up(H::Pair, 1.0);
		g.blind.chips = 405.0;
		let round = InRound::new(1, false);
		assert!(round.clears(&g, None, &mut w));
		g.blind.chips = 406.0;
		assert!(!round.clears(&g, None, &mut w));

		// With the three lowest cards gone Raised Fist doubles the six: (10 + 20) x (2 + 12).
		let mut g = against(BlindKind::Wall, &[Joker::RaisedFist]);
		hold(&mut g, [King, King, Two, Three, Five, Six, Eight, Ten], &[]);
		(g.round.hands_left, g.round.discards_left) = (1.0, 0.0);
		for (need, enough) in [(420.0, true), (421.0, false)] {
			g.blind.chips = need;
			assert_eq!((round.clears(&g, None, &mut w), player.decide(&g, 3, 0, &mut w).clear == 1.0), (enough, enough));
		}

		// With Blackboard beside it the red cards had better stay: three times (2 x 2 + 4), with a two held that counts for
		// nothing, is less than 2 x 2 + 20 + 4.
		let mut g = against(BlindKind::Goad, &[Joker::RaisedFist, Joker::Joker, Joker::Blackboard]);
		hold(&mut g, [King, King, Two, Three, Five, Jack, Queen, Ace], &[1, 5, 6, 7]);
		g.areas.hand.cards[0].enhancement = Enhancement::Glass;
		g.areas.hand.cards[2].core.debuff = true;
		(g.round.hands_left, g.round.discards_left) = (1.0, 0.0);
		for (need, enough) in [(840.0, true), (841.0, false)] {
			g.blind.chips = need;
			assert_eq!((round.clears(&g, None, &mut w), player.decide(&g, 3, 0, &mut w).clear == 1.0), (enough, enough));
		}

		// The Psychic wants five cards: the red ones among them, with black ones where those are too few.
		for red in [&[5, 6, 7][..], &[7]] {
			let mut g = against(BlindKind::Psychic, &[Joker::Blackboard]);
			hold(&mut g, [King, King, Two, Three, Five, Seven, Eight, Ten], red);
			(g.round.hands_left, g.round.discards_left) = (1.0, 0.0);
			for (need, enough) in [(180.0, true), (181.0, false)] {
				g.blind.chips = need;
				let sure = player.decide(&g, 3, 0, &mut w).clear == 1.0;
				assert_eq!((round.clears(&g, None, &mut w), sure), (enough, enough), "{red:?}");
			}
		}

		// Hanging Chad has the first king score three times. While the two is held that had better be the one with more mult; with
		// the eight the lowest card held, the one with more chips: (10 + 3 x 40 + 10) x (2 + 4 + 16).
		let mut g = against(BlindKind::Wall, &[Joker::HangingChad, Joker::RaisedFist]);
		hold(&mut g, [King, King, Two, Five, Seven, Eight, Ten, Jack], &[]);
		g.areas.hand.cards[0].enhancement = Enhancement::Mult;
		g.areas.hand.cards[1].enhancement = Enhancement::Bonus;
		(g.round.hands_left, g.round.discards_left) = (1.0, 0.0);
		for (need, enough) in [(3080.0, true), (3081.0, false)] {
			g.blind.chips = need;
			let m = player.decide(&g, 3, 0, &mut w);
			assert_eq!((round.clears(&g, None, &mut w), m.clear == 1.0), (enough, enough), "{m:?}");
			assert!(!enough || m.score == 3080.0, "{m:?}");
		}
	}

	/// Every play offered is rated by what it scores with all that goes along, and the one that scores most is among them unless
	/// one clears the blind. That is said of all that do, and of no other.
	#[test]
	fn what_goes_along_counts_for_every_play() {
		use BlindKind as B;
		use Joker as J;
		let (player, mut w, mut r) = (player(), Work::default(), Xorshift::new(61));
		let first = [J::Blackboard, J::RaisedFist, J::Baron, J::ShootTheMoon, J::Half, J::Square, J::Bull];
		let others = [
			J::Mime, J::Joker, J::EvenSteven, J::ScaryFace, J::Blueprint, J::Brainstorm, J::Blackboard, J::RaisedFist, J::FourFingers, J::Jolly, J::Dna,
			J::Splash, J::Bull, J::Square,
		];
		let bosses = [B::Wall, B::Tooth, B::Psychic, B::Head, B::Plant, B::Flint];
		let (mut along, mut sure) = (0, 0);
		for seed in 0..600 {
			let jokers = [first[seed % 7], others[r.below(14)], others[r.below(14)]];
			let boss = bosses[r.below(6)];
			let mut g = against(boss, &jokers);
			for c in &mut g.areas.hand.cards {
				match r.below(10) {
					0 => c.enhancement = Enhancement::Steel,
					1 => c.enhancement = Enhancement::Glass,
					2 => c.seal = Some(Seal::Red),
					// Pairs and flushes are likelier so.
					3 => c.rank = Rank::Queen,
					4 | 5 => c.suit = Suit::Diamonds,
					_ => {}
				}
			}
			(g.run.dollars, g.blind.chips) = (12.0, 1e9);
			g.round.hands_left = [1.0, 3.0][seed % 2];
			lay_out(&mut g);
			let (offered, _) = InRound::new(seed as u64, false).options(&g, &player, &mut w, 12, 10, 0);
			if seed % 2 == 0 && !offered.iter().any(|c| c.m.play) {
				// The last hand cannot clear it: all that is left is to discard.
				continue;
			}
			let (plain, orders) = (g.clone(), copying(&g));
			let score = |mask: u32, order: u8| {
				let mut posed = plain.clone();
				put_in_order(&mut posed, standing(&orders, order));
				posed.step(Action::Play(CardMask::from_bits(mask))).unwrap();
				(posed.run.last_hand_chips * posed.run.last_hand_mult).floor() as f32
			};
			let told = || format!("{seed}: {boss:?} {jokers:?}");
			let mut most = 0.0f32;
			for m in offered.iter().map(|c| c.m).filter(|m| m.play) {
				assert_eq!(m.score, score(m.mask, m.order), "{} {m:?}", told());
				most = most.max(m.score);
				along += usize::from(m.mask != m.core);
			}
			// Every high card and every pair is looked at, of the other hands only the three with the most chips; but with Splash
			// all cards score, and there are more sets of them.
			let hand = &plain.areas.hand.cards;
			let small = |mask: &u32| {
				let cards: Vec<&PlayingCard> = hand.iter().enumerate().filter(|(i, _)| mask >> i & 1 == 1).map(|x| x.1).collect();
				hand_eval::evaluate(&cards, plain.areas.eval_flags()).top.is_some_and(|top| matches!(top.hand, H::HighCard | H::Pair))
			};
			let plays = (1u32..1 << hand.len()).filter(|m| m.count_ones() as usize <= LONGEST).filter(small);
			let mut scores: Vec<f32> = plays.map(|m| score(m, 0)).collect();
			scores.sort_unstable_by(|a, b| b.total_cmp(a));
			let all = !jokers.contains(&J::Splash);
			assert!(!all || scores[0] <= most, "{} {} is there, the most offered is {most}", told(), scores[0]);
			for need in [1.001 * most + 1.0, most, scores[0], scores[scores.len() / 8], scores[scores.len() / 3]] {
				g.blind.chips = f64::from(need).max(1.0);
				let (offered, _) = InRound::new(seed as u64, false).options(&g, &player, &mut w, 12, 10, 0);
				let clears = || offered.iter().map(|c| c.m).filter(|m| m.play && m.clear >= 1.0);
				assert!(!all || (clears().count() > 0) == (need <= most), "{} {need} needed of {most}", told());
				for m in clears() {
					assert!(score(m.mask, m.order) >= need, "{} {need} needed, {m:?} scores {}", told(), score(m.mask, m.order));
					sure += 1;
				}
			}
		}
		assert!(along > 1500 && sure > 5000, "{along} {sure}");

		// A fifth card that makes a pair with one of a flush of four adds what Jolly Joker does: (35 + 25) x (4 + 8).
		use Rank::{Ace, Eight, Five, Jack, King, Queen, Six, Ten, Three, Two};
		let mut g = against(B::Wall, &[J::FourFingers, J::Jolly]);
		hold(&mut g, [Two, Five, Eight, Jack, Five, Queen, King, Ace], &[4, 5, 6, 7]);
		g.areas.hand.cards.iter_mut().take(4).for_each(|c| c.suit = Suit::Clubs);
		(g.round.hands_left, g.round.discards_left) = (1.0, 0.0);
		for (need, enough) in [(720.0, true), (721.0, false)] {
			g.blind.chips = need;
			let m = player.decide(&g, 3, 0, &mut w);
			assert_eq!(m.clear == 1.0, enough, "{m:?}");
		}
		// The Psychic wants five cards, and a pair that is held on to is still one of them.
		let mut g = against(B::Psychic, &[J::Blackboard]);
		hold(&mut g, [King, King, Two, Three, Five, Six, Eight, Ten], &[2, 5]);
		g.blind.chips = 1e6;
		let (offered, _) = InRound::new(1, false).options(&g, &player, &mut w, 12, 250, 0);
		// (10 + 20) x 2, and up to three times that by how often nothing red is left.
		let made: Vec<f32> = offered.iter().map(|c| c.m).filter(|m| !m.play && m.mask & 0b11 == 0).map(|m| m.made).collect();
		assert!(!made.is_empty() && made.iter().all(|&made| made > 60.0 && made < 180.0), "{made:?}");
	}

	/// Cards that multiply go behind those that add, unless Hanging Chad has the first one score again. Plays are rated in the
	/// order they are made in, and followed up in it.
	#[test]
	fn plays_are_rated_in_the_order_they_score_in() {
		use Rank::{Eight, Five, King, Six, Ten, Three, Two};
		let (player, mut w) = (player(), Work::default());
		// (10 + 20) x (2 + 4) x 2, and (10 + 40) x (2 + 12) x 2.
		for (jokers, score) in [(&[][..], 360.0), (&[Joker::HangingChad], 1400.0)] {
			let mut g = against(BlindKind::Wall, jokers);
			hold(&mut g, [King, King, Two, Three, Five, Six, Eight, Ten], &[]);
			g.areas.hand.cards[0].enhancement = Enhancement::Glass;
			g.areas.hand.cards[1].enhancement = Enhancement::Mult;
			lay_out(&mut g);
			let mut round = InRound::new(1, false);
			// It is all the same whether it clears the blind, or would as the cards lie.
			let mut offer = |need: f64| {
				g.blind.chips = need;
				let (offered, _) = round.options(&g, &player, &mut w, 24, 16, 0);
				let m = offered.iter().map(|c| c.m).find(|m| m.play && m.hand == H::Pair.index()).expect("the pair is offered");
				let mut after = g.clone();
				assert!(round.clone().make(&mut after, &m, &mut w));
				assert_eq!((m.score, after.round.chips), (score, f64::from(score)), "{need} needed");
				m
			};
			assert_eq!(offer(0.6 * f64::from(score)).clear, 1.0);
			let m = offer(1e9);

			// It clears the blind on each of three deals; that it is as likely as not counts as a fourth.
			(g.round.hands_left, g.round.discards_left, g.blind.chips) = (1.0, 0.0, f64::from(score) - 1.0);
			let luck = Luck::new(1);
			let t = Typical::new(&g, luck.first(), &mut w.scratch);
			let mut moves = [Move { clear: 0.5, ..m }];
			player.foresee(&g, &mut moves, &t, &luck, 1, 3, &mut w);
			assert_eq!(moves[0].clear, 0.875);
			// It is found on the last hand as well.
			assert_eq!(player.decide(&g, 3, 0, &mut w).clear, 1.0);
			assert!(player.play(&mut g.clone(), 3, 0.0, &mut w, |_| {}));
			for (need, enough) in [(score, true), (score + 1.0, false)] {
				g.blind.chips = f64::from(need);
				assert_eq!(round.clears(&g, None, &mut w), enough);
			}
		}
	}

	/// Following the moves up tells the idle cards from those of a play that clears the blind.
	#[test]
	fn what_follows_tells_moves_apart() {
		use Rank::{Eight, Five, King, Six, Two};
		let (player, mut w) = (player(), Work::default());
		let mut g = against(BlindKind::Tooth, &[]);
		hold(&mut g, [King, King, King, King, Two, Five, Six, Eight], &[1]);
		g.areas.deck.retain(|c| c.rank != King);
		(g.round.hands_left, g.round.discards_left) = (1.0, 1.0);
		// Only four kings score (60 + 40) x 7.
		g.blind.chips = 700.0;
		let mut round = InRound::new(1, false);
		let (offered, _) = round.options(&g, &player, &mut w, 8, 500, 8);
		let clear = |keeps: bool| {
			let discards = offered.iter().filter(|c| !c.m.play && (c.m.mask & 0b1111 == 0) == keeps);
			discards.map(|c| c.m.clear).collect::<Vec<_>>()
		};
		let (kept, broken) = (clear(true), clear(false));
		assert!(!kept.is_empty() && kept.iter().all(|c| *c > 0.88 && *c < 1.0), "{kept:?}");
		assert!(broken.iter().all(|c| *c < 0.5), "{broken:?}");
	}

	/// What chance pays counts as often as the card scores.
	#[test]
	fn money_comes_with_every_trigger() {
		let paid = |jokers: &[Joker]| {
			let mut g = against(BlindKind::Wall, jokers);
			for c in &mut g.areas.hand.cards {
				(c.enhancement, c.rank) = (Enhancement::Lucky, Rank::Four);
			}
			Spoils::new(&g).play(0b11) * 15.0 / 20.0
		};
		assert!((paid(&[]) - 2.0).abs() < 1e-5);
		assert!((paid(&[Joker::HangingChad]) - 4.0).abs() < 1e-5);
		assert!((paid(&[Joker::HangingChad, Joker::Hack]) - 6.0).abs() < 1e-5);
		assert!((paid(&[Joker::Blueprint, Joker::HangingChad]) - 6.0).abs() < 1e-5);
		assert!((paid(&[Joker::HangingChad, Joker::Joker, Joker::Brainstorm]) - 6.0).abs() < 1e-5);
		assert!((paid(&[Joker::HangingChad, Joker::Blueprint]) - 4.0).abs() < 1e-5);
	}
}
