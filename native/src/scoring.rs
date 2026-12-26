//! What a play comes to by the rules of the engine's scoring, worked out from the cards alone. It goes in the engine's order,
//! so that the numbers are the same to the last bit, but it takes neither a copy of the game nor the events of a play. Where
//! a rule that is not told here has a say there is no answer: the engine has to play it.

use std::cell::RefCell;

use sim::card::{Card, Kind, SuitTest};
use sim::data::{Back, BlindKind, Edition, Enhancement, HandType, Joker, Rank, Rarity, Seal, Suit, Voucher};
use sim::game::{HandLevel, Phase};
use sim::hand_eval::{self, EvalFlags, PokerHands};
use sim::rng::{Key, PseudoRandom, lua_mod};
use sim::{Action, CardMask, Game, PlayingCard};

const LONGEST: usize = 5;

/// The joker at work in a place of the row: the one that lies there, or the one that a Blueprint or Brainstorm there copies.
#[derive(Clone, Copy)]
struct Worker {
	joker: Joker,
	/// Where it lies itself.
	at: usize,
	copied: bool,
}

/// The numbers on a joker that a play can change.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Numbers {
	pub mult: f64,
	pub chips: f64,
	pub x_mult: f64,
}

impl Numbers {
	pub fn of(c: &Card) -> Numbers {
		Numbers {
			mult: c.ability.mult,
			chips: c.ability.chips,
			x_mult: c.ability.x_mult,
		}
	}
}

/// What a play comes to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Made {
	pub chips: f64,
	pub mult: f64,
	/// The money it makes where every chance effect fails.
	pub money: f64,
	/// Whether it uses up a joker, or a card that a joker may count.
	pub gone: bool,
}

impl Made {
	pub fn score(&self) -> f64 {
		(self.chips * self.mult).floor()
	}
}

/// Room to work in, and the numbers on the jokers after the last play worked out.
#[derive(Default)]
pub struct Slate {
	cards: Vec<PlayingCard>,
	pub numbers: Vec<Numbers>,
}

/// The draws of luck that can count for a score.
#[derive(Clone, Copy)]
enum Chance {
	LuckyMult,
	LuckyMoney,
	Space,
	Misprint,
	Bloodstone,
}

/// The streams they come from.
const STREAMS: [&str; 5] = ["lucky_mult", "lucky_money", "space", "misprint", "bloodstone"];

/// What luck brings: every play starts its streams over, so that the first draw from one is the same for all of them.
struct Luck<'a> {
	from: &'a PseudoRandom,
	/// The draws made so far.
	made: RefCell<(Option<PseudoRandom>, [Vec<f64>; STREAMS.len()])>,
}

impl Luck<'_> {
	/// The next draw of the play counted in `sum`.
	fn draw(&self, what: Chance, sum: &mut Sum) -> f64 {
		let (rng, made) = &mut *self.made.borrow_mut();
		let (made, n) = (&mut made[what as usize], &mut sum.drawn[what as usize]);
		*n += 1;
		while made.len() < *n {
			let rng = rng.get_or_insert_with(|| self.from.clone());
			made.push(rng.random(&Key::new_with(STREAMS[what as usize])));
		}
		made[*n - 1]
	}
}

/// What a play adds up to on the way.
struct Sum {
	chips: f64,
	mult: f64,
	/// The money it pays.
	paid: f64,
	/// The draws it has made from each stream.
	drawn: [usize; STREAMS.len()],
	/// Steamodded multiplies in another way, which can round otherwise.
	steamodded: bool,
}

impl Sum {
	fn times(&mut self, x: f64) {
		if !self.steamodded {
			self.mult *= x;
		} else if x != 1.0 {
			self.mult += self.mult * (x - 1.0);
		}
	}
}

/// What a joker adds after all cards.
enum Gain {
	Nothing,
	Mult(f64),
	Chips(f64),
	Times(f64),
}

/// The play as the jokers see it once its cards are counted.
struct Turn<'t, H> {
	cards: &'t [PlayingCard],
	scoring: u32,
	hand: HandType,
	made: PokerHands,
	level: HandLevel,
	held: H,
	hands: f64,
	discards: f64,
	money: f64,
}

/// A game to work out plays in.
pub struct Table<'a> {
	g: &'a Game,
	jokers: Vec<&'a Card>,
	workers: Vec<Option<Worker>>,
	numbers: Vec<Numbers>,
	flags: EvalFlags,
	pareidolia: bool,
	splash: bool,
	luck: Luck<'a>,
	/// What the odds of chance effects are multiplied by; 0 if they all fail.
	odds: f64,
	/// Whether money counts for the score.
	rich: bool,
	/// Whether a joker looks at the cards held.
	looks: bool,
	/// The boss, unless its effect is off.
	boss: Option<BlindKind>,
	/// Steel, stone and all enhanced cards that are not in hand, if a joker counts them.
	tallies: Option<[f64; 3]>,
	told: bool,
}

fn bits(mask: u32) -> impl Iterator<Item = usize> {
	(0..LONGEST).filter(move |i| mask >> i & 1 == 1)
}

fn tally<'c>(cards: impl Iterator<Item = &'c PlayingCard>) -> [f64; 3] {
	cards.fold([0.0; 3], |[steel, stone, all], c| {
		let is = |e: Enhancement| f64::from(u8::from(c.enhancement == e));
		[steel + is(Enhancement::Steel), stone + is(Enhancement::Stone), all + 1.0 - is(Enhancement::Base)]
	})
}

/// The poker hand a joker needs in the play and what it then adds; nothing where that is the number it bears.
fn needs(j: Joker) -> Option<(HandType, Gain)> {
	use HandType as H;
	use Joker as J;
	Some(match j {
		J::Jolly => (H::Pair, Gain::Mult(8.0)),
		J::Sly => (H::Pair, Gain::Chips(50.0)),
		J::Duo => (H::Pair, Gain::Nothing),
		J::Zany => (H::ThreeOfAKind, Gain::Mult(12.0)),
		J::Wily => (H::ThreeOfAKind, Gain::Chips(100.0)),
		J::Trio => (H::ThreeOfAKind, Gain::Nothing),
		J::Mad => (H::TwoPair, Gain::Mult(10.0)),
		J::Clever => (H::TwoPair, Gain::Chips(80.0)),
		J::Crazy => (H::Straight, Gain::Mult(12.0)),
		J::Devious => (H::Straight, Gain::Chips(100.0)),
		J::Order => (H::Straight, Gain::Nothing),
		J::Droll => (H::Flush, Gain::Mult(10.0)),
		J::Crafty => (H::Flush, Gain::Chips(80.0)),
		J::Tribe => (H::Flush, Gain::Nothing),
		J::Family => (H::FourOfAKind, Gain::Nothing),
		_ => return None,
	})
}

impl<'a> Table<'a> {
	/// The table of `g` with the jokers in the `order` of their ids, as they lie if it is empty, and its draws from `luck`.
	/// Without `chances` every chance effect fails; what Misprint adds is drawn all the same.
	pub fn new(g: &'a Game, order: &[u32], luck: &'a PseudoRandom, chances: bool) -> Table<'a> {
		use Joker as J;
		let mut jokers: Vec<&Card> = g.areas.jokers.iter().collect();
		if !order.is_empty() {
			jokers.sort_by_key(|c| order.iter().position(|&id| id == c.core.id));
		}
		let worker = |place: usize| {
			let mut at = place;
			// A copy of a copy ends at another joker, or goes round in circles.
			for _ in 0..=jokers.len() {
				let card = jokers.get(at)?;
				if card.core.debuff {
					return None;
				}
				let next = match card.joker()? {
					J::Blueprint => at + 1,
					J::Brainstorm => 0,
					joker => return Some(Worker { joker, at, copied: at != place }),
				};
				if next == at {
					return None;
				}
				at = next;
			}
			None
		};
		let workers: Vec<Option<Worker>> = (0..jokers.len()).map(worker).collect();
		let works = |any: &[Joker]| workers.iter().flatten().any(|w| any.contains(&w.joker));
		let has = |j: Joker| jokers.iter().any(|c| c.is_active_joker(j));
		let sold: f64 = jokers.iter().filter(|c| matches!(c.kind, Kind::Joker(_))).map(|c| c.core.sell_cost).sum();
		let stencils = jokers.iter().filter(|c| c.is_joker(J::Stencil)).count() as f64;
		let numbers = jokers.iter().map(|c| {
			let mut n = Numbers::of(c);
			match c.kind {
				Kind::Joker(J::Throwback) => n.x_mult = 1.0 + g.run.skips * 0.25,
				Kind::Joker(J::Stencil) => n.x_mult = (g.areas.limits.jokers.limit - jokers.len() as f64) + stencils,
				Kind::Joker(J::Swashbuckler) => n.mult = sold - c.core.sell_cost,
				_ => {}
			}
			n
		});
		let boss = g.blind.kind.filter(|_| !g.blind.disabled);
		let counted = works(&[J::SteelJoker, J::Stone, J::DriversLicense]);
		Table {
			numbers: numbers.collect(),
			flags: g.areas.eval_flags(),
			pareidolia: has(J::Pareidolia),
			splash: has(J::Splash),
			luck: Luck {
				from: luck,
				made: RefCell::default(),
			},
			odds: if chances { g.run.probabilities } else { 0.0 },
			rich: works(&[J::Bull, J::Bootstraps]),
			looks: works(&[J::ShootTheMoon, J::Baron, J::RaisedFist, J::ReservedParking]),
			boss,
			tallies: counted.then(|| tally(g.areas.deck.iter().chain(&g.areas.play).chain(&g.areas.discard))),
			told: g.flow.phase == Phase::Round && boss != Some(BlindKind::Hook) && !works(&[J::Matador]),
			g,
			jokers,
			workers,
		}
	}

	fn face(&self, c: &PlayingCard) -> bool {
		c.is_face(self.pareidolia)
	}

	/// What the cards at the hand positions `mask` come to, laid in the order of `cards` by their ids if there are any.
	pub fn positions(&self, mask: u32, cards: &[u32], slate: &mut Slate) -> Option<Made> {
		let g = self.g;
		g.check(Action::Play(CardMask::from_bits(mask))).ok()?;
		let hand = &g.areas.hand.cards;
		let of = |played: bool| {
			let places = hand.iter().enumerate().filter(move |(i, _)| (*i < CardMask::CAPACITY && mask >> i & 1 == 1) == played);
			places.map(|(_, c)| c)
		};
		let (hands, discards) = (g.round.hands_left, g.round.discards_left);
		if cards.is_empty() {
			return self.play(of(true), of(false), hands, discards, slate);
		}
		let laid = cards.iter().filter_map(|id| hand.iter().find(|c| c.core.id == *id));
		self.play(laid, of(false), hands, discards, slate)
	}

	/// What the cards `played` come to, with the cards `held` besides and so many hands and discards left before it.
	pub fn play<'c>(
		&self,
		played: impl Iterator<Item = &'c PlayingCard>,
		held: impl Iterator<Item = &'c PlayingCard> + Clone,
		hands: f64,
		discards: f64,
		slate: &mut Slate,
	) -> Option<Made> {
		use Joker as J;
		if !self.told {
			return None;
		}
		let g = self.g;
		let Slate { cards, numbers } = slate;
		cards.clear();
		cards.extend(played);
		numbers.clear();
		numbers.extend_from_slice(&self.numbers);
		let n = cards.len();
		if n == 0 || n > LONGEST {
			return None;
		}
		let made = hand_eval::evaluate(&std::array::from_fn::<_, LONGEST, _>(|i| &cards[i.min(n - 1)])[..n], self.flags);
		let top = made.top?;
		let hand = top.hand;
		let stones = cards.iter().enumerate().filter(|(_, c)| c.is_stone()).fold(0, |m, (i, _)| m | 1 << i);
		let scoring = if self.splash { (1 << n) - 1 } else { u32::from(top.mask) | stones };
		let mut level = g.hands[hand];
		level.played += 1.0;
		level.played_this_round += 1.0;
		let tallies = self.tallies.map(|others| {
			let (played, held) = (tally(cards.iter()), tally(held.clone()));
			std::array::from_fn(|k| others[k] + played[k] + held[k])
		});

		let mut money = g.run.dollars;
		if self.boss == Some(BlindKind::Tooth) {
			money -= n as f64;
		}
		let barred = match self.boss {
			Some(BlindKind::Psychic) => n < 5,
			Some(BlindKind::Eye) => g.blind.eye_hands.contains(hand),
			Some(BlindKind::Mouth) => g.blind.only_hand.is_some_and(|only| only != hand),
			Some(BlindKind::Arm) if level.level > 1.0 => {
				self.raise(&mut level, hand, -1.0);
				false
			}
			Some(BlindKind::Ox) if hand == g.round.most_played_hand => {
				money -= g.run.dollars;
				false
			}
			_ => false,
		};
		let mut sum = Sum {
			chips: 0.0,
			mult: 0.0,
			paid: 0.0,
			drawn: [0; STREAMS.len()],
			steamodded: g.setup.steamodded,
		};
		if !barred {
			self.before(cards, scoring, hand, &made, &mut level, numbers, &mut sum)?;
			(sum.chips, sum.mult) = (level.chips, level.mult);
			if self.boss == Some(BlindKind::Flint) {
				sum.mult = (sum.mult * 0.5 + 0.5).floor().max(1.0);
				sum.chips = (sum.chips * 0.5 + 0.5).floor().max(0.0);
			}
			self.count_played(cards, scoring, hands - 1.0, numbers, &mut sum)?;
			self.count_held(held.clone(), &mut sum)?;
			let turn = Turn {
				cards,
				scoring,
				hand,
				made,
				level,
				held,
				hands: hands - 1.0,
				discards,
				money: money + g.run.dollar_buffer.unwrap_or(0.0) + sum.paid,
			};
			self.count_jokers(&turn, tallies, numbers, &mut sum);
			if g.setup.back == Back::Plasma {
				let half = ((sum.chips + sum.mult) / 2.0).floor();
				(sum.chips, sum.mult) = (half, half);
			}
		}
		let mut gone = false;
		for (place, w) in self.workers.iter().enumerate() {
			match w {
				Some(w) if w.copied || w.at != place => {}
				Some(Worker { joker: J::IceCream, .. }) => {
					gone |= numbers[place].chips - 5.0 <= 0.0;
					numbers[place].chips -= 5.0;
				}
				Some(Worker { joker: J::Selzer, .. }) => gone |= self.jokers[place].ability.extra - 1.0 <= 0.0,
				Some(Worker { joker: J::SixthSense, .. }) => {
					gone |= n == 1 && g.round.hands_played == 0.0 && cards[0].has_rank(Rank::Six);
				}
				_ => {}
			}
		}
		Some(Made {
			chips: sum.chips,
			mult: sum.mult,
			money: money - g.run.dollars + sum.paid,
			gone,
		})
	}

	/// Raises the `level` of `hand` by so many.
	fn raise(&self, level: &mut HandLevel, hand: HandType, by: f64) {
		let mut hands = self.g.hands;
		hands[hand] = *level;
		hands.level_up(hand, by);
		*level = hands[hand];
	}

	/// What the jokers do as the hand is played, before anything counts.
	#[allow(clippy::too_many_arguments)]
	fn before(
		&self,
		cards: &mut [PlayingCard],
		scoring: u32,
		hand: HandType,
		made: &PokerHands,
		level: &mut HandLevel,
		numbers: &mut [Numbers],
		sum: &mut Sum,
	) -> Option<()> {
		use Joker as J;
		// These bosses look at a card anew once it is changed.
		let looks = |b: BlindKind| {
			use BlindKind as B;
			matches!(b, B::Club | B::Goad | B::Head | B::Window | B::Plant | B::Pillar | B::FinalLeaf)
		};
		let unsure = self.boss.is_some_and(looks);
		for w in self.workers.iter().flatten() {
			if w.joker == J::TodoList && self.jokers[w.at].ability.to_do == Some(hand) {
				sum.paid += 4.0;
			}
			if w.joker == J::Space && self.odds > 0.0 && self.luck.draw(Chance::Space, sum) < self.odds / 4.0 {
				self.raise(level, hand, 1.0);
			}
			if w.joker == J::Dna && self.g.round.hands_played == 0.0 && cards.len() == 1 {
				return None;
			}
			if w.copied {
				continue;
			}
			let own = &mut numbers[w.at];
			match w.joker {
				J::Trousers if made.has(HandType::TwoPair) || made.has(HandType::FullHouse) => own.mult += 2.0,
				J::Square if cards.len() == 4 => own.chips += 4.0,
				J::Runner if made.has(HandType::Straight) => own.chips += 15.0,
				J::MidasMask => {
					for i in bits(scoring) {
						if self.face(&cards[i]) {
							if unsure {
								return None;
							}
							cards[i].enhancement = Enhancement::Gold;
						}
					}
				}
				J::Vampire => {
					let mut drained = 0u32;
					for i in bits(scoring) {
						let c = &mut cards[i];
						if c.enhancement != Enhancement::Base && !c.core.debuff && !c.vampired {
							if unsure {
								return None;
							}
							drained += 1;
							c.vampired = true;
							c.enhancement = Enhancement::Base;
						}
					}
					if drained > 0 {
						own.x_mult += 0.1 * f64::from(drained);
					}
				}
				J::RideTheBus => {
					if bits(scoring).any(|i| self.face(&cards[i])) {
						own.mult = 0.0;
					} else {
						own.mult += 1.0;
					}
				}
				J::Obelisk => {
					let most = HandType::ALL.iter().all(|&h| {
						let other = &self.g.hands[h];
						h == hand || other.played < level.played || !other.visible
					});
					if !most {
						own.x_mult += 0.2;
					} else if own.x_mult > 1.0 {
						own.x_mult = 1.0;
					}
				}
				J::GreenJoker => own.mult += 1.0,
				_ => {}
			}
		}
		Some(())
	}

	/// The scoring cards, each as often as it counts, with what the jokers add for it.
	fn count_played(
		&self,
		cards: &mut [PlayingCard],
		scoring: u32,
		hands: f64,
		numbers: &mut [Numbers],
		sum: &mut Sum,
	) -> Option<()> {
		use Joker as J;
		let first = bits(scoring).next();
		let first_face = bits(scoring).find(|&i| self.face(&cards[i]));
		for i in bits(scoring) {
			if cards[i].core.debuff {
				continue;
			}
			let c = &cards[i];
			let again = |w: &Worker| match w.joker {
				J::SockAndBuskin if self.face(c) => 1,
				J::HangingChad if first == Some(i) => 2,
				J::Dusk if hands == 0.0 => 1,
				J::Selzer => 1,
				J::Hack if c.effective_rank().is_some_and(|r| r <= Rank::Five) => 1,
				_ => 0,
			};
			let times = 1 + u32::from(c.seal == Some(Seal::Red)) + self.workers.iter().flatten().map(again).sum::<u32>();
			for _ in 0..times {
				let c = &cards[i];
				let chips = c.chip_bonus();
				if chips > 0.0 {
					sum.chips += chips;
				}
				let (mut coins, mut hit) = (if c.seal == Some(Seal::Gold) { 3.0 } else { 0.0 }, false);
				if c.enhancement == Enhancement::Lucky && self.odds > 0.0 {
					if self.luck.draw(Chance::LuckyMult, sum) < self.odds / 5.0 {
						sum.mult += c.enhancement.mult();
						hit = true;
					}
					if self.luck.draw(Chance::LuckyMoney, sum) < self.odds / 15.0 {
						coins += c.enhancement.p_dollars();
						hit = true;
					}
				}
				sum.paid += coins;
				if c.enhancement == Enhancement::Mult {
					sum.mult += c.enhancement.mult();
				}
				if c.enhancement.x_mult() > 1.0 {
					sum.times(c.enhancement.x_mult());
				}
				if let Some(edition) = c.core.edition {
					sum.chips += edition.chips().unwrap_or(0.0);
					sum.mult += edition.mult().unwrap_or(0.0);
					sum.times(edition.x_mult().unwrap_or(1.0));
				}
				for w in self.workers.iter().flatten() {
					match w.joker {
						J::Hiker => cards[i].perma_bonus += 5.0,
						J::Wee if cards[i].has_rank(Rank::Two) && !w.copied => numbers[w.at].chips += 8.0,
						J::LuckyCat if hit && !w.copied => numbers[w.at].x_mult += 0.25,
						J::Photograph if first_face == Some(i) => sum.times(2.0),
						_ => self.count_card(&cards[i], w.joker, sum)?,
					}
				}
			}
		}
		Some(())
	}

	/// What the joker `j` adds for the scoring card `c`.
	fn count_card(&self, c: &PlayingCard, j: Joker, sum: &mut Sum) -> Option<()> {
		use Joker as J;
		let round = &self.g.round;
		let suit = |s: Suit| c.is_suit(s, SuitTest::Scoring, self.flags.smeared);
		let number = |test: &dyn Fn(u8) -> bool| c.effective_rank().is_some_and(|r| r <= Rank::Ten && test(r.id()));
		match j {
			J::Idol if c.effective_rank() == Some(round.idol_card.rank) && suit(round.idol_card.suit) => sum.times(2.0),
			J::ScaryFace if self.face(c) => sum.chips += 30.0,
			J::Smiley if self.face(c) => sum.mult += 5.0,
			J::Ticket if c.enhancement == Enhancement::Gold => sum.paid += 4.0,
			J::Business if self.odds > 0.0 && self.rich && self.face(c) => return None,
			J::Scholar if c.has_rank(Rank::Ace) => {
				sum.chips += 20.0;
				sum.mult += 4.0;
			}
			J::WalkieTalkie if c.has_rank(Rank::Ten) || c.has_rank(Rank::Four) => {
				sum.chips += 10.0;
				sum.mult += 4.0;
			}
			J::Fibonacci
				if matches!(
					c.effective_rank(),
					Some(Rank::Two | Rank::Three | Rank::Five | Rank::Eight | Rank::Ace)
				) =>
			{
				sum.mult += 8.0;
			}
			J::EvenSteven if number(&|id| id % 2 == 0) => sum.mult += 4.0,
			J::OddTodd if number(&|id| id % 2 == 1) || c.has_rank(Rank::Ace) => sum.chips += 31.0,
			J::Triboulet if c.has_rank(Rank::Queen) || c.has_rank(Rank::King) => sum.times(2.0),
			J::GreedyJoker if suit(Suit::Diamonds) => sum.mult += 3.0,
			J::LustyJoker if suit(Suit::Hearts) => sum.mult += 3.0,
			J::WrathfulJoker if suit(Suit::Spades) => sum.mult += 3.0,
			J::GluttenousJoker if suit(Suit::Clubs) => sum.mult += 3.0,
			J::RoughGem if suit(Suit::Diamonds) => sum.paid += 1.0,
			J::OnyxAgate if suit(Suit::Clubs) => sum.mult += 7.0,
			J::Arrowhead if suit(Suit::Spades) => sum.chips += 50.0,
			J::Bloodstone if self.odds > 0.0 && suit(Suit::Hearts) => {
				if self.luck.draw(Chance::Bloodstone, sum) < self.odds / 2.0 {
					sum.times(1.5);
				}
			}
			J::Ancient if suit(round.ancient_suit) => sum.times(1.5),
			_ => {}
		}
		Some(())
	}

	/// The cards held in hand.
	fn count_held<'c>(&self, held: impl Iterator<Item = &'c PlayingCard> + Clone, sum: &mut Sum) -> Option<()> {
		use Joker as J;
		// The last of the lowest cards.
		let ranked = held.clone().enumerate().filter(|(_, c)| !c.is_stone());
		let lowest = if self.looks { ranked.min_by_key(|&(i, c)| (c.rank, std::cmp::Reverse(i))).map(|l| l.0) } else { None };
		for (i, c) in held.enumerate() {
			let steel = c.enhancement == Enhancement::Steel && !c.core.debuff;
			if !steel && !self.looks {
				continue;
			}
			let counts = |w: &Worker| match w.joker {
				J::ShootTheMoon => c.has_rank(Rank::Queen),
				J::Baron => c.has_rank(Rank::King),
				J::RaisedFist => lowest == Some(i),
				_ => false,
			};
			let workers = || self.workers.iter().flatten();
			if self.odds > 0.0 && self.rich && self.face(c) && workers().any(|w| w.joker == J::ReservedParking) {
				return None;
			}
			// A debuffed card that a joker looks for adds nothing.
			if c.core.debuff || !(steel || workers().any(counts)) {
				continue;
			}
			let mimes = workers().filter(|w| w.joker == J::Mime).count();
			for _ in 0..1 + usize::from(c.seal == Some(Seal::Red)) + mimes {
				if steel {
					sum.times(c.enhancement.h_x_mult());
				}
				for w in workers().filter(|w| counts(w)) {
					match w.joker {
						J::ShootTheMoon => sum.mult += 13.0,
						J::Baron => sum.times(1.5),
						_ => sum.mult += 2.0 * c.rank.nominal(),
					}
				}
			}
		}
		Some(())
	}

	/// The jokers from left to right, then the planets that Observatory counts.
	fn count_jokers<'c, H: Iterator<Item = &'c PlayingCard> + Clone>(
		&self,
		turn: &Turn<'_, H>,
		tallies: Option<[f64; 3]>,
		numbers: &[Numbers],
		sum: &mut Sum,
	) {
		for (place, c) in self.jokers.iter().enumerate() {
			let edition = c.core.edition.filter(|_| !c.core.debuff);
			sum.chips += edition.and_then(Edition::chips).unwrap_or(0.0);
			sum.mult += edition.and_then(Edition::mult).unwrap_or(0.0);
			if let Some(w) = self.workers[place] {
				match self.own(w, &numbers[w.at], turn, tallies, sum) {
					Gain::Nothing => {}
					Gain::Mult(m) => sum.mult += m,
					Gain::Chips(c) => sum.chips += c,
					Gain::Times(x) => sum.times(x),
				}
			}
			if c.joker().is_some_and(|j| j.rarity() == Rarity::Uncommon) {
				for w in self.workers.iter().flatten() {
					if w.joker == Joker::Baseball && w.at != place {
						sum.times(1.5);
					}
				}
			}
			if let Some(x) = edition.and_then(Edition::x_mult) {
				sum.times(x);
			}
		}
		if self.g.history.used_vouchers.contains(Voucher::Observatory) {
			for c in &self.g.areas.consumables {
				if matches!(c.kind, Kind::Planet(p) if p.hand() == turn.hand) {
					sum.times(1.5);
				}
			}
		}
	}

	/// What the joker `w` adds on its own.
	fn own<'c, H: Iterator<Item = &'c PlayingCard> + Clone>(
		&self,
		w: Worker,
		n: &Numbers,
		turn: &Turn<'_, H>,
		tallies: Option<[f64; 3]>,
		sum: &mut Sum,
	) -> Gain {
		use Joker as J;
		let (g, j) = (self.g, w.joker);
		let card = self.jokers[w.at];
		if j == J::LoyaltyCard && lua_mod(4.0 - (g.run.hands_played - card.core.hands_played_at_create), 6.0) == 5.0 {
			return Gain::Times(4.0);
		}
		let needs = needs(j);
		let has = needs.as_ref().is_none_or(|(h, _)| turn.made.has(*h));
		if j != J::SeeingDouble && n.x_mult > 1.0 && has {
			return Gain::Times(n.x_mult);
		}
		if let Some((_, gain)) = needs {
			return if has { gain } else { Gain::Nothing };
		}
		let [steel, stone, enhanced] = tallies.unwrap_or_default();
		let when = |holds: bool, gain: Gain| if holds { gain } else { Gain::Nothing };
		match j {
			J::Half => when(turn.cards.len() <= 3, Gain::Mult(20.0)),
			J::Abstract => {
				let owned = self.jokers.iter().filter(|c| matches!(c.kind, Kind::Joker(_))).count();
				Gain::Mult(owned as f64 * 3.0)
			}
			J::Acrobat => when(turn.hands == 0.0, Gain::Times(3.0)),
			J::MysticSummit => when(turn.discards == 0.0, Gain::Mult(15.0)),
			J::Misprint => Gain::Mult((self.luck.draw(Chance::Misprint, sum) * 24.0).floor()),
			J::Banner => when(turn.discards > 0.0, Gain::Chips(turn.discards * 30.0)),
			J::Stuntman => Gain::Chips(250.0),
			J::Supernova => Gain::Mult(turn.level.played),
			J::FlowerPot => when(self.all_suits(turn.cards, turn.scoring), Gain::Times(3.0)),
			J::SeeingDouble => when(self.club_and_other(turn.cards, turn.scoring), Gain::Times(2.0)),
			J::BlueJoker => Gain::Chips(2.0 * g.areas.deck.len() as f64),
			J::Erosion => {
				let rest = g.areas.deck.len() + g.areas.play.len() + g.areas.discard.len();
				let all = rest + turn.cards.len() + turn.held.clone().count();
				let missing = g.run.starting_deck_size - all as f64;
				when(missing > 0.0, Gain::Mult(4.0 * missing))
			}
			J::Bull => when(turn.money > 0.0, Gain::Chips(2.0 * turn.money)),
			J::Blackboard => {
				let smeared = self.flags.smeared;
				let black = |c: &PlayingCard| [Suit::Clubs, Suit::Spades].iter().any(|&s| c.is_suit(s, SuitTest::Flush, smeared));
				when(turn.held.clone().all(black), Gain::Times(3.0))
			}
			J::Stencil => when(g.areas.joker_room(), Gain::Times(n.x_mult)),
			J::FortuneTeller => when(g.history.consumable_usage_tarot > 0.0, Gain::Mult(g.history.consumable_usage_tarot)),
			J::GrosMichel => Gain::Mult(15.0),
			J::Cavendish => Gain::Times(3.0),
			J::CardSharp => when(turn.level.played_this_round > 1.0, Gain::Times(3.0)),
			J::Bootstraps => {
				let fives = (turn.money / 5.0).floor();
				when(fives >= 1.0, Gain::Mult(2.0 * fives))
			}
			J::Wee | J::Square | J::Runner | J::IceCream | J::Castle => Gain::Chips(n.chips),
			J::Stone => when(stone > 0.0, Gain::Chips(25.0 * stone)),
			J::SteelJoker => when(steel > 0.0, Gain::Times(1.0 + 0.2 * steel)),
			J::DriversLicense => when(enhanced >= 16.0, Gain::Times(3.0)),
			J::Joker
			| J::Ceremonial
			| J::Swashbuckler
			| J::Trousers
			| J::RideTheBus
			| J::Flash
			| J::Popcorn
			| J::GreenJoker
			| J::RedCard => when(n.mult > 0.0, Gain::Mult(n.mult)),
			J::Caino => when(card.ability.caino_xmult > 1.0, Gain::Times(card.ability.caino_xmult)),
			_ => Gain::Nothing,
		}
	}

	/// Whether the scoring cards are of all four suits, Wild cards where the others leave a gap.
	fn all_suits(&self, cards: &[PlayingCard], scoring: u32) -> bool {
		let mut seen = [false; 4];
		for wild in [false, true] {
			let test = if wild { SuitTest::Scoring } else { SuitTest::IgnoreDebuff };
			for c in bits(scoring).map(|i| &cards[i]).filter(|c| (c.enhancement == Enhancement::Wild) == wild) {
				let free = |s: &&Suit| c.is_suit(**s, test, self.flags.smeared) && !seen[**s as usize];
				if let Some(&s) = [Suit::Hearts, Suit::Diamonds, Suit::Spades, Suit::Clubs].iter().find(free) {
					seen[s as usize] = true;
				}
			}
		}
		seen == [true; 4]
	}

	/// Whether a Club scores and a card of another suit, Wild cards where the others leave a gap.
	fn club_and_other(&self, cards: &[PlayingCard], scoring: u32) -> bool {
		let mut seen = [false; 4];
		let of = |wild: bool| bits(scoring).map(|i| &cards[i]).filter(move |c| (c.enhancement == Enhancement::Wild) == wild);
		for c in of(false) {
			for s in Suit::ALL {
				seen[s as usize] |= c.is_suit(s, SuitTest::Scoring, self.flags.smeared);
			}
		}
		for c in of(true) {
			let free = |s: &&Suit| c.is_suit(**s, SuitTest::Scoring, self.flags.smeared) && !seen[**s as usize];
			if let Some(&s) = [Suit::Clubs, Suit::Diamonds, Suit::Spades, Suit::Hearts].iter().find(free) {
				seen[s as usize] = true;
			}
		}
		let other = [Suit::Hearts, Suit::Diamonds, Suit::Spades].iter().any(|&s| seen[s as usize]);
		seen[Suit::Clubs as usize] && other
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::blinds::synthetic;
	use sim::data::{ALL_BLINDS, ALL_JOKERS, ALL_PLANETS};
	use sim::inject::{Consumable, Inject};
	use sim::rng::{PseudoRandom, Xorshift, splitmix64};

	/// A round with all that can count for a play drawn at random.
	fn round(seed: u64) -> Option<Game> {
		let mut r = Xorshift::new(splitmix64(seed ^ 77));
		let mut g = synthetic(seed)?;
		for _ in 0..r.below(3) {
			let copier = r.chance(0.3);
			let joker = if copier { [Joker::Blueprint, Joker::Brainstorm][r.below(2)] } else { ALL_JOKERS[r.below(ALL_JOKERS.len())] };
			g.inject(Inject::joker(joker));
		}
		for _ in 0..r.below(4) {
			let (from, to) = (r.below(g.areas.jokers.len().max(1)), r.below(g.areas.jokers.len().max(1)));
			let _ = g.step(Action::MoveJoker { from: from as u8, to: to as u8 });
		}
		if r.chance(0.3) {
			g.history.used_vouchers.insert(Voucher::Observatory);
			for _ in 0..1 + r.below(2) {
				let card = Consumable::Planet(ALL_PLANETS[r.below(ALL_PLANETS.len())]);
				g.inject(Inject::Consumable { card, edition: None });
			}
		}
		for c in &mut g.areas.jokers {
			c.core.debuff = r.chance(0.06);
			c.ability.to_do = c.ability.to_do.map(|_| [HandType::Pair, HandType::HighCard][r.below(2)]);
			c.core.hands_played_at_create = r.below(4) as f64;
			// Those that copy others bear no numbers.
			if r.chance(0.5) && !c.is_joker(Joker::Blueprint) && !c.is_joker(Joker::Brainstorm) {
				c.ability.mult += r.below(9) as f64;
				c.ability.chips += r.below(40) as f64;
				c.ability.x_mult += if c.ability.x_mult > 0.0 { r.below(5) as f64 * 0.25 } else { 0.0 };
			}
		}
		let favoured = [Enhancement::Steel, Enhancement::Glass, Enhancement::Stone, Enhancement::Wild, Enhancement::Gold][r.below(5)];
		for c in g.areas.hand.cards.iter_mut().chain(&mut g.areas.deck) {
			match r.below(24) {
				0 => c.core.edition = Some([Edition::Foil, Edition::Holo, Edition::Polychrome][r.below(3)]),
				1 => c.perma_bonus = r.below(9) as f64 * 5.0,
				2 => c.seal = Some([Seal::Red, Seal::Gold][r.below(2)]),
				3 | 4 => c.enhancement = favoured,
				5 => c.core.debuff = true,
				6 => c.played_this_ante = true,
				7 => (c.rank, c.suit) = (Rank::ALL[r.below(13)], Suit::ALL[r.below(4)]),
				_ => {}
			}
		}
		if r.chance(0.5) {
			g.blind.kind = Some(ALL_BLINDS[r.below(ALL_BLINDS.len())]);
			g.blind.disabled = r.chance(0.1);
		}
		for h in HandType::ALL {
			g.hands[h].played = r.below(6) as f64;
			g.hands[h].played_this_round = r.below(3) as f64;
			if r.chance(0.2) {
				g.blind.eye_hands.insert(h);
			}
		}
		g.blind.only_hand = r.chance(0.5).then(|| [HandType::Pair, HandType::HighCard][r.below(2)]);
		g.round.most_played_hand = [HandType::Pair, HandType::HighCard][r.below(2)];
		(g.round.hands_left, g.round.hands_played) = (1.0 + r.below(3) as f64, r.below(2) as f64);
		g.round.discards_left = r.below(3) as f64;
		(g.run.hands_played, g.run.skips) = (r.below(12) as f64, r.below(3) as f64);
		g.history.consumable_usage_tarot = r.below(5) as f64;
		g.run.dollars = r.below(60) as f64 - 10.0;
		g.setup.steamodded = r.chance(0.2);
		Some(g)
	}

	/// Plays of one card and of cards that make a hand together come up as often as any others.
	fn choose(g: &Game, r: &mut Xorshift) -> u32 {
		let cards = &g.areas.hand.cards;
		let first = &cards[r.below(cards.len())];
		let goes = |c: &PlayingCard, by: usize| match by {
			0 => c.rank == first.rank,
			1 => c.is_suit(first.suit, SuitTest::Flush, false),
			_ => true,
		};
		let (by, most) = (r.below(3), 1 + r.below(LONGEST));
		let mut mask = 0u32;
		for _ in 0..24 {
			let i = r.below(cards.len());
			if goes(&cards[i], by) && (mask.count_ones() as usize) < most {
				mask |= 1 << i;
			}
		}
		mask.max(1)
	}

	#[test]
	fn a_play_comes_to_what_the_engine_makes_of_it() {
		let (mut told, mut asked) = (0, 0);
		let mut seen = std::collections::HashSet::new();
		let mut slate = Slate::default();
		for (seed, mut g) in (0..12_000).filter_map(|seed| round(seed).map(|g| (seed, g))) {
			let mut r = Xorshift::new(splitmix64(seed));
			g.rng.clone_from(&PseudoRandom::new_untraced(&format!("PLAY{seed}")));
			for luck in [false, true] {
				for _ in 0..3 {
					let mask = choose(&g, &mut r);
					let mut copy = g.clone();
					if !luck {
						copy.run.probabilities = 0.0;
					}
					let Ok(score) = copy.preview_hand(CardMask::from_bits(mask)) else { continue };
					asked += 1;
					let Some(made) = Table::new(&g, &[], &g.rng, luck).positions(mask, &[], &mut slate) else { continue };
					told += 1;
					let of = |g: &Game| g.areas.jokers.iter().map(|c| (c.kind, c.core.debuff, c.ability.x_mult)).collect::<Vec<_>>();
					let cards = (0..g.areas.hand.cards.len()).filter(|i| mask >> i & 1 == 1).map(|i| &g.areas.hand.cards[i]);
					let about = || format!("{seed} {luck} {:?} {:?} {:?}", g.blind.kind, of(&g), cards.collect::<Vec<_>>());
					assert_eq!((made.chips, made.mult), (copy.run.last_hand_chips, copy.run.last_hand_mult), "{}", about());
					assert_eq!(made.score(), score);
					if !luck {
						assert_eq!(made.money, copy.run.dollars - g.run.dollars, "{}", about());
						if !made.gone {
							let numbers: Vec<Numbers> = copy.areas.jokers.iter().map(Numbers::of).collect();
							assert_eq!(slate.numbers, numbers, "{}", about());
						}
					}
					seen.extend(g.areas.jokers.iter().filter(|c| !c.core.debuff).filter_map(Card::joker));
				}
			}
		}
		assert!(told * 10 > asked * 9, "{told} of {asked}");
		let left: Vec<Joker> = ALL_JOKERS.into_iter().filter(|j| !seen.contains(j)).collect();
		assert_eq!(left, [Joker::Matador]);
	}

	/// The jokers and the cards can be laid in another order than they are in.
	#[test]
	fn a_play_can_be_worked_out_in_another_order() {
		let mut slate = Slate::default();
		let mut told = 0;
		for (seed, g) in (20_000..23_000).filter_map(|seed| round(seed).map(|g| (seed, g))) {
			let mut r = Xorshift::new(splitmix64(seed));
			let mask = choose(&g, &mut r);
			let mut order: Vec<u32> = g.areas.jokers.iter().map(|c| c.core.id).collect();
			let mut cards: Vec<u32> = (0..32).filter(|i| mask >> i & 1 == 1).map(|i| g.areas.hand.cards[i].core.id).collect();
			for list in [&mut order, &mut cards] {
				for i in (1..list.len()).rev() {
					list.swap(i, r.below(i + 1));
				}
			}
			let mut copy = g.clone();
			copy.run.probabilities = 0.0;
			copy.areas.jokers.sort_by_key(|c| order.iter().position(|&id| id == c.core.id));
			copy.areas.hand.cards.sort_by_key(|c| cards.iter().position(|&id| id == c.core.id).unwrap_or(LONGEST));
			let score = copy.preview_play(CardMask::first(cards.len()));
			if let Some(made) = Table::new(&g, &order, &g.rng, false).positions(mask, &cards, &mut slate) {
				assert_eq!(Ok(made.score()), score);
				told += 1;
			}
		}
		assert!(told > 2_000, "{told}");
	}
}
