//! The fast in-round player. A small network estimates the chance to clear the blind from what a move leaves behind:
//! the cards held, the hands and discards left, the chips still needed, all measured against what each poker hand
//! typically scores with the run's own cards and jokers. The player makes the move with the best estimate; the
//! estimate is learned from the player's own blinds.

use std::sync::LazyLock;

use sim::actions::forced_mask;
use sim::card::{AnyCard, Card, CardLike, Forced, SuitTest};
use sim::data::{Back, BlindKind, Edition, Enhancement, HandType, HandType as H, Joker, Rank, Seal, Suit};
use sim::game::{Phase, Scratch};
use sim::hand_eval::{self, EvalFlags};
use sim::rng::{PseudoRandom, Xorshift, splitmix64};
use sim::{Action, ActionError, CardMask, Game, PlayingCard};

use crate::search::Effort;
use crate::scoring::{Numbers, Slate, Table};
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

/// The chips a card of rank id `r` adds.
fn chips_of(r: usize) -> f32 {
	match r {
		14 => 11.0,
		11..=13 => 10.0,
		_ => r as f32,
	}
}

/// Whether money counts for the score of a play.
fn rich(g: &Game) -> bool {
	g.areas.jokers.iter().any(|c| c.is_active_joker(Joker::Bull) || c.is_active_joker(Joker::Bootstraps))
}

/// By rank id, which of the jokers held that look at a scoring card's rank count it: ranks marked alike score alike
/// but for their chips.
fn marks(g: &Game) -> [u32; 15] {
	use Joker as J;
	let any = |jokers: &[Joker]| g.areas.jokers.iter().any(|c| jokers.iter().any(|&j| c.is_active_joker(j)));
	let ranks = |ids: &[usize]| ids.iter().fold(0u32, |m, r| m | 1 << r);
	let faces = [J::SockAndBuskin, J::ScaryFace, J::Smiley, J::Photograph, J::RideTheBus, J::MidasMask];
	let sets = [
		(any(&faces) || rich(g) && any(&[J::Business]), ranks(&[11, 12, 13])),
		(any(&[J::Fibonacci]), ranks(&[14, 2, 3, 5, 8])),
		(any(&[J::EvenSteven]), ranks(&[2, 4, 6, 8, 10])),
		(any(&[J::OddTodd]), ranks(&[14, 3, 5, 7, 9])),
		(any(&[J::Scholar]), ranks(&[14])),
		(any(&[J::WalkieTalkie]), ranks(&[4, 10])),
		(any(&[J::Hack]), ranks(&[2, 3, 4, 5])),
		(any(&[J::Triboulet]), ranks(&[12, 13])),
		(any(&[J::Wee]), ranks(&[2])),
		(any(&[J::Idol]), ranks(&[usize::from(g.round.idol_card.rank.id())])),
	];
	std::array::from_fn(|r| {
		let seen = sets.iter().enumerate().filter(|(_, (held, set))| *held && set >> r & 1 == 1);
		seen.fold(0, |m, (k, _)| m | 1 << k)
	})
}

/// The value at `x` of the line or parabola through `points`.
fn through(points: &[(f32, f32)], x: f32) -> f32 {
	let part = |i: usize| {
		let others = points.iter().enumerate().filter(|&(j, _)| j != i);
		others.fold(points[i].1, |y, (_, p)| y * (x - p.0) / (points[i].0 - p.0))
	};
	(0..points.len()).map(part).sum()
}

impl Typical {
	/// `g` with its hidden state as the player may assume it: a face-down card counts as the card it stands for there.
	pub fn new(g: &Game, luck: &PseudoRandom, scratch: &mut Scratch) -> Typical {
		Typical::work_out(g, luck, scratch, None)
	}

	/// The same from what is `known`: the scores before the level of a hand changed, and nothing else that they count.
	pub fn work_out(
		g: &Game,
		luck: &PseudoRandom,
		scratch: &mut Scratch,
		known: Option<(&Typical, HandType)>,
	) -> Typical {
		let flags = g.areas.eval_flags();
		// By rank and looks, so that the draw order plays no part; stones come first.
		let mut pool: Vec<&PlayingCard> = undrawn(g).chain(&g.areas.hand.cards).collect();
		pool.sort_unstable_by_key(|c| (c.effective_rank(), looks(c)));
		let held_any = |jokers: &[Joker]| g.areas.jokers.iter().any(|c| jokers.iter().any(|&j| c.is_active_joker(j)));
		let fill = g.blind.active(BlindKind::Psychic) || held_any(&[Joker::Splash]);
		// What stays in hand is the same whichever cards score, so that ranks compare: none of them is a scored card.
		let mut rest = g.areas.hand.cards.clone();
		for c in &mut rest {
			c.core.id += 1 << 20;
		}
		let table = Table::new(g, &[], luck, true);
		let mut slate = Slate::default();
		// The chips and the mult a play of `cards` comes to.
		let mut play = |cards: &[&PlayingCard], hands: f64, discards: f64| -> (f64, f64) {
			let hand = cards.iter().copied().chain(&rest[..rest.len().saturating_sub(cards.len())]);
			let n = if fill { LONGEST.min(cards.len().max(rest.len())) } else { cards.len() };
			let told = table.play(hand.clone().take(n), hand.clone().skip(n), hands, discards, &mut slate);
			told.map(|made| (made.chips, made.mult)).unwrap_or_else(|| {
				let copy = scratch.copy(g, luck);
				copy.round.hands_left = hands;
				copy.round.discards_left = discards;
				copy.areas.hand.cards.clear();
				let free = |c: &PlayingCard| PlayingCard { forced: Forced::No, ..*c };
				copy.areas.hand.cards.extend(hand.map(free));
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
		let known = known.filter(|_| !fill && !flags.four_fingers);
		let stays = |hands: &[HandType]| known.filter(|(_, hand)| !hands.contains(hand)).map(|(t, _)| t);
		let mut start = [0usize; 16];
		for r in pool.iter().filter_map(|c| c.effective_rank()) {
			start[usize::from(r.id()) + 1] += 1;
		}
		start[0] = pool.len() - start.iter().sum::<usize>();
		for r in 1..start.len() {
			start[r] += start[r - 1];
		}
		let by_rank = |r: usize| &pool[start[r]..start[r + 1]];
		// Plain cards score along a line in their chips, on the Plasma Deck along a parabola: a few ranks tell what the
		// others marked alike score. One does where every card counts once: the chips of its rank go times the mult.
		let few = if g.setup.back == Back::Plasma { 3 } else { 2 };
		let again = [Joker::Hack, Joker::SockAndBuskin, Joker::HangingChad, Joker::Dusk, Joker::Selzer];
		let once = few == 2 && !held_any(&again);
		let marks = marks(g);
		let suits_count = held_any(&{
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
		}) || rich(g) && held_any(&[Joker::RoughGem]);
		// What a card adds beyond the chips of its rank: nothing if it is plain, all told by its suit and debuff.
		let plain = |c: &PlayingCard| {
			let bare = c.enhancement == Enhancement::Base && c.seal.is_none() && c.core.edition.is_none() && c.perma_bonus == 0.0;
			bare.then(|| u32::from(c.core.debuff) << 2 | if suits_count { c.suit as u32 } else { 0 })
		};
		let mut of_kind = [[0.0f32; 15]; 4];
		for (n, scores) in (1..).zip(&mut of_kind) {
			if let Some(t) = stays(&[[H::HighCard, H::Pair, H::ThreeOfAKind, H::FourOfAKind][n - 1]]) {
				*scores = t.of_kind[n - 1];
				continue;
			}
			let mut left: u32 = (2..15).filter(|&r| by_rank(r).len() >= n).fold(0, |m, r| m | 1 << r);
			while left != 0 {
				// The cards that fill up a hand can make it a better one with some ranks.
				let like = |r: usize| {
					let kinds = by_rank(r)[..n].iter().try_fold(0, |m, c| plain(c).map(|k| m << 3 | k));
					kinds.filter(|_| !fill).map(|k| (marks[r], k))
				};
				let first = left.trailing_zeros() as usize;
				let group = match like(first) {
					None => 1 << first,
					kind => (first..15).filter(|&r| left >> r & 1 == 1 && like(r) == kind).fold(0u32, |m, r| m | 1 << r),
				};
				left &= !group;
				let ranks = || (first..15).filter(|r| group >> r & 1 == 1);
				let (count, last) = (group.count_ones() as usize, 31 - group.leading_zeros() as usize);
				if once {
					let cards = &by_rank(first)[..n];
					let (chips, mult) = play(cards, hands, discards);
					let count = cards.iter().filter(|c| !c.core.debuff).count() as f32;
					for r in ranks() {
						scores[r] = value((chips + f64::from(count * (chips_of(r) - chips_of(first))), mult));
					}
					continue;
				}
				let mut score = |cards: &[&PlayingCard]| value(play(cards, hands, discards));
				if count <= few || chips_of(first) == chips_of(last) {
					let mut known: Option<f32> = None;
					for r in ranks() {
						scores[r] = match known {
							Some(score) if count > few => score,
							_ => *known.insert(score(&by_rank(r)[..n])),
						};
					}
					continue;
				}
				let middle = ranks().nth(count / 2).expect("more than two ranks");
				let mut points = [(0.0, 0.0); 3];
				for (point, r) in points.iter_mut().zip([first, last, middle]).take(few) {
					*point = (chips_of(r), score(&by_rank(r)[..n]));
				}
				// Face cards and tens add as many chips: a parabola needs three points apart.
				let apart = few == 3 && points[2].0 != points[0].0 && points[2].0 != points[1].0;
				let points = &points[..if apart { 3 } else { 2 }];
				for r in ranks() {
					scores[r] = through(points, chips_of(r));
				}
			}
		}
		let mut score = |cards: &[&PlayingCard]| value(play(cards, hands, discards));
		let need = if flags.four_fingers { 4 } else { 5 };
		let mut flush_of = |s: Suit| {
			let of_suit = |c: &&PlayingCard| c.is_suit(s, SuitTest::Flush, flags.smeared);
			let mut suited: Vec<&PlayingCard> = pool.iter().copied().filter(of_suit).collect();
			if suited.len() < need {
				return 0.0;
			}
			suited.sort_by_key(|c| std::cmp::Reverse(c.effective_rank()));
			let k = suited.len().min(LONGEST);
			let spread: [&PlayingCard; LONGEST] =
				std::array::from_fn(|i| suited[(2 * i.min(k - 1) + 1) * suited.len() / (2 * k)]);
			score(&spread[..k])
		};
		let flush = match stays(&[H::Flush, H::StraightFlush, H::FlushHouse, H::FlushFive]) {
			Some(t) => t.flush,
			None => Suit::ALL.map(&mut flush_of),
		};
		let window = |low: usize| (0..LONGEST).map(move |i| if low + i == 1 { 14 } else { low + i });
		let straight = (1..=10)
			.max_by_key(|&low| window(low).map(|r| by_rank(r).len()).product::<usize>())
			.map(|low| {
				// Cards of different suits, or it would score as a straight flush.
				let card = |(i, r): (usize, usize)| by_rank(r).get(i % by_rank(r).len().max(1)).copied();
				window(low).enumerate().filter_map(card).collect::<Vec<_>>()
			})
			.filter(|run| run.len() == LONGEST)
			.map_or(0.0, |run| stays(&[H::Straight, H::StraightFlush]).map_or_else(|| score(&run), |t| t.straight));
		let mut common: Vec<usize> = (2..15).filter(|&r| by_rank(r).len() >= 2).collect();
		common.sort_by_key(|&r| std::cmp::Reverse((by_rank(r).len(), r)));
		let (mut two_pair, mut full_house) = (0.0, 0.0);
		if let [a, b, ..] = common[..] {
			let (a, b) = (by_rank(a), by_rank(b));
			two_pair = stays(&[H::TwoPair]).map_or_else(|| score(&[a[0], a[1], b[0], b[1]]), |t| t.two_pair);
			if a.len() >= 3 {
				let same = stays(&[H::FullHouse, H::FlushHouse]);
				full_house = same.map_or_else(|| score(&[a[0], a[1], a[2], b[0], b[1]]), |t| t.full_house);
			}
		}
		let (mut last, mut dry) = (0.0, 0.0);
		if let Some(t) = stays(&[H::Pair]) {
			(last, dry) = (t.last, t.dry);
		} else if let Some(&r) = common.first() {
			let pair = &by_rank(r)[..2];
			let now = of_kind[1][r].max(1.0);
			if held_any(&[Joker::Dusk, Joker::Acrobat]) {
				last = (value(play(pair, 1.0, discards)).max(1.0) / now).log2();
			}
			if held_any(&[Joker::MysticSummit, Joker::Banner]) {
				dry = (value(play(pair, hands, 0.0)).max(1.0) / now).log2();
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
				let sharps = g.areas.jokers.iter().filter(|c| c.is_active_joker(Joker::CardSharp));
				each.powi(sharps.count() as i32)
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
	/// What the jokers are put in for it (see [`copying`]), counted from 1; 0 if they stay as they are.
	order: u8,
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
		// The last cards of a hand this long are never played.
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

/// Whether the cards held count for the score of a play of `g`, or how many are played.
fn weighs(g: &Game) -> bool {
	let hand = &g.areas.hand.cards;
	let steel = |c: &PlayingCard| c.enhancement == Enhancement::Steel && !c.core.debuff;
	let holding = |c: &Card| {
		use Joker as J;
		[J::Baron, J::ShootTheMoon, J::RaisedFist, J::Blackboard, J::Half].into_iter().any(|j| c.is_active_joker(j))
	};
	!hand.iter().any(|c| c.core.face_down) && (hand.iter().any(steel) || g.areas.jokers.iter().any(holding))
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
/// numbers the game knows them by hangs no more on which is which. Of cards that look the same, those held go by their places,
/// and the suit they came with tells them apart, by which the game sorts a hand, too.
pub(crate) fn renumber(g: &mut Game) {
	let a = &mut g.areas;
	let mut cards: Vec<&mut PlayingCard> = a.hand.cards.iter_mut().chain(&mut a.deck).chain(&mut a.discard).chain(&mut a.play).collect();
	let mut numbers: Vec<u32> = cards.iter().map(|c| c.core.id).collect();
	numbers.sort_unstable();
	// The last bits of the looks are the number itself.
	cards.sort_by_key(|c| (looks(c) >> 24, if c.is_stone() { 0 } else { 1 + c.orig_suit as u8 }));
	cards.into_iter().zip(numbers).for_each(|(c, id)| c.core.id = id);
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
		let weighs = weighs(g);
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
				let mut at = 0;
				hand.retain(|_| {
					at += 1;
					mask.bits() >> (at - 1) & 1 == 1
				});
				mask = CardMask::first(hand.len());
			}
			copy.preview_play(mask).is_ok_and(|score| score as f32 >= p.need)
		};
		for c in cores.iter_mut() {
			let (score, money) = sure(scratch, c.play, &[], 0);
			c.score = score;
			c.paid = money + spoils.play(c.mask);
		}
		if !orders.is_empty() {
			let mut strongest: Vec<&mut Core> = cores.iter_mut().collect();
			strongest.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));
			for c in strongest.into_iter().take(REORDERED) {
				for order in 1..=orders.len() as u8 {
					let (score, money) = sure(scratch, c.play, &[], order);
					if score > c.score {
						(c.score, c.paid, c.order) = (score, money + spoils.play(c.mask), order);
					}
				}
			}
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
			left.map(|c| c.score * counts(c.hand)).fold(0.0, f32::max)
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
				let (clear, worth) = value(self.estimate.of(&shared, &row), bonus);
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
			let (clear, worth) = value(self.estimate.of(shared, &q.row(frame, after, made, draws)), bonus);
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
			}
		};
		let mut draws = Draws::default();
		if p.hands > 1 {
			let clears = |c: &Core| at_once.is_some() && c.score >= p.need;
			for c in cores.iter().filter(|c| (c.score > 0.0 || p.discards == 0) && !clears(c)) {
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
				let with = picks
					.iter()
					.filter(|p| p.1 == c.mask && (!five || p.0.count_ones() as usize == LONGEST));
				moves.extend(with.map(|&(mask, _)| after_play(mask, c, &q, &frame, &shared, &mut draws)));
			}
		} else if at_once.is_none() && (chancy || weighs || chad) {
			for c in cores.iter() {
				let last = |mask: u32| Move {
					mask,
					score: c.score,
					..done(c, 0.0, 0.0)
				};
				if weighs {
					let with = picks.iter().filter(|p| p.1 == c.mask && (!five || p.0.count_ones() as usize == LONGEST));
					moves.extend(with.map(|p| last(p.0)));
				} else {
					moves.push(last(c.play));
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
		// cards. What is thrown along can make these two score more than their cards alone let on.
		let settles = weighs && !any(Joker::Blackboard) && !any(Joker::RaisedFist);
		let mut looks = match (weighs, chancy) {
			(false, _) => CHECKED,
			(true, true) => 4 * CHECKED,
			(true, false) => 12 * CHECKED,
		};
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
			if settles && found.iter().any(|&(core, worth)| core == v.core && worth > 0.0 && worth >= v.worth) {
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
				if (0..old.len()).any(|k| core.play >> k & 1 == 1 && old[k] == c.core.id) {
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
		for (b, out) in blinds.iter().zip(out) {
			if b.chips <= 0.0 {
				continue;
			}
			p.need = b.chips;
			(p.hands, p.discards, p.size) = (b.hands, b.discards, b.size);
			p.boss = traits(|k| b.boss == Some(k));
			let (shared, x) = p.start();
			*out = 1.0 / (1.0 + (-self.estimate.of(&self.estimate.shared(&shared), &x)[0]).exp());
		}
		p.levels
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
		let black = |c: &PlayingCard| [Suit::Spades, Suit::Clubs].iter().any(|&s| c.is_suit(s, SuitTest::Flush, smeared));
		let rank = |c: &PlayingCard| c.effective_rank().map_or(u8::MAX, |r| r.id());
		let idle = |board: bool| {
			let known = hand.iter().take(WIDTH).enumerate().filter(|(_, c)| !c.core.face_down);
			let all = known.map(|(i, c)| (!board || black(c), rank(c), 1u32 << i));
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

	/// The chance to clear the blind by the best-rated move in `view`, the round after something other than a move has
	/// changed it.
	pub fn chance(&self, view: &Game, player: &Player, w: &mut Work) -> f32 {
		let luck = Luck::new(self.seed);
		let t = Typical::new(view, luck.first(), &mut w.scratch);
		let sure = player.rate(view, &t, &luck, w, false, &copying(view));
		let best = || w.moves.iter().max_by(|a, b| a.worth.total_cmp(&b.worth)).copied();
		sure.or_else(best).map_or(0.0, |m| m.clear)
	}

	/// The moves worth a look in `view`, a round as the player may assume it (see [`assumed`]), the best-rated first: at
	/// most `plays` that score different cards and as many `discards`. Where a play clears the blind for certain, all that
	/// do, up to `plays` more, and half as many of the others: jokers may grow and money come in by what is played and
	/// discarded before. With `deals`, they are rated by what can follow on up to that many (see [`Player::foresee`]).
	/// Also the chance to clear the blind by the best of them as rated at once.
	pub fn options(
		&mut self,
		view: &Game,
		player: &Player,
		w: &mut Work,
		plays: usize,
		discards: usize,
		deals: usize,
	) -> (Vec<Choice>, f32) {
		let luck = Luck::new(self.seed);
		let t = self.typical.get_or_insert_with(|| Typical::new(view, luck.first(), &mut w.scratch));
		let mut out: Vec<Move> = Vec::with_capacity(2 * plays + discards);
		let (mut p, mut d) = (plays, discards);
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
			out.extend(others.take(plays).map(|c| Move {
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
			}));
			(p, d) = (plays / 2, discards / 2);
		}
		w.moves.sort_unstable_by(|a, b| b.worth.total_cmp(&a.worth).then(b.score.total_cmp(&a.score)));
		for m in &w.moves {
			let left = if m.play { &mut p } else { &mut d };
			let same = |o: &Move| o.play == m.play && if m.play { o.core == m.core } else { o.mask == m.mask };
			if *left > 0 && !out.iter().any(same) {
				*left -= 1;
				out.push(*m);
			}
			if p + d == 0 {
				break;
			}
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

	/// Makes the move `m`, one of the options, in `g`. Returns whether the game took it.
	pub fn make(&mut self, g: &mut Game, m: &Move, w: &mut Work) -> bool {
		let luck = Luck::new(self.seed);
		// The jokers go where this play wants them, and back.
		let before: Vec<u32> = g.areas.jokers.iter().map(|c| c.core.id).collect();
		if let Some(k) = usize::from(m.order).checked_sub(1) {
			let orders = copying(g);
			put_in_order(g, &orders[k]);
		}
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
		let action = laid(g, m, order);
		let done = match position {
			Some(p) => p.make(g, m, action),
			None => g.step(action).map(|()| None),
		};
		let Ok(row) = done else { return false };
		if m.order > 0 {
			put_in_order(g, &before);
		}
		if let Some(rows) = &mut self.rows {
			rows.extend(row);
		}
		if m.play {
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

	/// What is worked out for one rank from another is what the engine gives it, and so is all that a raised level leaves
	/// alone.
	#[test]
	fn typical_scores_are_what_the_engine_gives() {
		let (luck, mut scratch, mut r) = (PseudoRandom::new_untraced("look"), Scratch::default(), Xorshift::new(11));
		let (mut exact, mut near) = (0, 0);
		for seed in 0..150 {
			let back = Back::simulated().nth(seed % 15).unwrap();
			let mut g = Game::new_run(&format!("TYPICAL{seed}"), back, Stake::Gold);
			for _ in 0..r.below(5) {
				g.inject(Inject::joker(sim::data::ALL_JOKERS[r.below(sim::data::ALL_JOKERS.len())]));
			}
			// What a card pays counts for the score with these.
			if seed % 10 == 0 {
				for joker in [Joker::RoughGem, Joker::Business, [Joker::Bull, Joker::Bootstraps][seed / 10 % 2]] {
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
			let again = [Joker::Hack, Joker::SockAndBuskin, Joker::HangingChad, Joker::Dusk, Joker::Selzer];
			let once = back != Back::Plasma && !any(&again);
			let held = g.areas.hand.cards.clone();
			let mut pool: Vec<PlayingCard> = g.areas.deck.iter().chain(&held).copied().collect();
			pool.sort_by_key(looks);
			for n in 1..=4 {
				for rank in 2..15 {
					let same = |c: &&PlayingCard| c.effective_rank().is_some_and(|r| usize::from(r.id()) == rank);
					let mut hand: Vec<PlayingCard> = pool.iter().filter(same).copied().take(n).collect();
					if hand.len() < n {
						assert_eq!(t.of_kind[n - 1][rank], 0.0);
						continue;
					}
					hand.extend(held[..held.len() - n].iter().map(|c| {
						let mut c = *c;
						c.core.id += 1 << 20;
						c
					}));
					let copy = scratch.copy(&g, &luck);
					copy.areas.hand.cards = hand;
					let played = if any(&[Joker::Splash]) { LONGEST } else { n };
					let score = copy.preview_play(CardMask::first(played)).unwrap() as f32;
					let told = t.of_kind[n - 1][rank];
					if once {
						let jokers = g.areas.jokers.iter().map(|c| c.kind).collect::<Vec<_>>();
						assert_eq!(told, score, "{n} of {rank} with {jokers:?}");
						exact += 1;
					} else {
						near += usize::from((told - score).abs() <= 1.0 + 0.1 * score);
					}
				}
			}
			for hand in HandType::ALL {
				let mut higher = g.clone();
				higher.hands.level_up(hand, 2.0);
				let raised = Typical::work_out(&higher, &luck, &mut scratch, Some((&t, hand)));
				assert_eq!(raised, Typical::new(&higher, &luck, &mut scratch), "{hand:?}");
			}
		}
		assert!(exact > 3000 && near > 500, "{exact} {near}");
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
		let mut g = against(BlindKind::House, &[Joker::Joker]);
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
				assert_eq!(player.decide(&other, 7, 0, &mut w), own, "{effort:?}");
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
