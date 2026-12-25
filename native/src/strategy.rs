//! The strategic game: a run reduced to its decisions between the hands. The in-round player plays the blinds; the
//! agent chooses blinds, shops, opens packs and uses consumables. Everything on the table is one token, which states
//! what acting on it would change: the money, the typical score of each poker hand, and the chance to clear the
//! blinds ahead. Only outcomes the player could work out are stated; an action with a random outcome shows its price.

use sim::card::{AnyCard, Card, CardLike, Forced, Kind, Sticker, SuitTest};
use sim::data::{BlindKind, Booster, Edition, Enhancement, HandType, Joker, PackKind, Rank, Spectral, Suit, Tarot};
use sim::game::{Blind, BlindSlot, Phase, State};
use sim::rng::{PseudoRandom, splitmix64};
use sim::{Action, CardMask, Game, PlayingCard};

use crate::odds::{Ahead, LEVELS, Player, Row, Typical, Work, assumed};

/// Tokens of one observation at most.
pub const TOKENS: usize = 40;
pub const GLOBAL: usize = 256;
/// Blinds ahead whose clear chance is stated.
pub const AHEAD: usize = 6;
/// What an action would change: whether it is offered, whether its effect is known, the typical scores, the chances
/// ahead, the money.
const EFFECT: usize = 2 + LEVELS + AHEAD + 3;
const PLAIN: usize = 23;
const FACE: usize = 29;
pub const ITEM: usize = PLAIN + FACE + 2 * EFFECT;
/// Actions on no token: go on, and reroll the shop.
pub const VERBS: usize = 2;
/// The verbs, then two actions per token.
pub const ACTIONS: usize = VERBS + 2 * TOKENS;
/// Blinds of a won run.
pub const PLACES: usize = 24;

const TAROTS: u16 = 150;
const PLANETS: u16 = TAROTS + 22;
const SPECTRALS: u16 = PLANETS + 12;
const VOUCHERS: u16 = SPECTRALS + 18;
const PACKS: u16 = VOUCHERS + 32;
const TAGS: u16 = PACKS + 15;
const BLINDS: u16 = TAGS + 24;
const PLAYING: u16 = BLINDS + 30;
/// Token identities, the last one for no token.
pub const IDS: usize = PLAYING as usize + 2;

/// Where a token is; as an embedding index.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Place {
	Joker,
	Consumable,
	Shop,
	Voucher,
	Booster,
	Pack,
	Target,
	Tag,
	Boss,
}
pub const AREAS: usize = 9;

#[derive(Clone, Copy, Debug)]
enum Act {
	Game(Action),
	/// Death: the hand card `from` becomes a copy of `to`. The game copies the rightmost card, so `to` moves there.
	Copy {
		pack: bool,
		index: u8,
		from: u8,
		to: u8,
	},
	/// Play the blind as it is.
	Play,
}

#[derive(Clone)]
pub struct Token {
	pub id: u16,
	pub area: u8,
	pub x: [f32; ITEM],
}

/// One observation and the actions it offers, each with its index.
#[derive(Clone)]
pub struct View {
	pub global: [f32; GLOBAL],
	pub tokens: Vec<Token>,
	acts: Vec<(u16, Act)>,
}

impl View {
	fn new() -> View {
		View {
			global: [0.0; GLOBAL],
			tokens: Vec::with_capacity(TOKENS),
			acts: Vec::with_capacity(TOKENS),
		}
	}

	pub fn offered(&self) -> impl Iterator<Item = usize> + '_ {
		self.acts.iter().map(|&(i, _)| usize::from(i))
	}
}

/// How strong the build is: typical scores as binary logarithms and the chances to clear the blinds ahead.
#[derive(Clone, Copy)]
struct Power {
	levels: [f32; LEVELS],
	ahead: [f32; AHEAD],
}

/// Buffers one thread reuses.
#[derive(Default)]
pub struct Desk {
	pub work: Work,
	stage: Option<Game>,
	trial: Option<Game>,
}

/// The blind the run faces, counted from the first of ante 1.
pub fn place(g: &Game) -> usize {
	let slot = if g.flow.phase == Phase::Round {
		g.blind.kind.map_or(BlindSlot::Small, BlindSlot::of)
	} else {
		g.blind_select.next_slot()
	};
	((g.run.ante - 1) * 3 + slot.index() as i32).clamp(0, PLACES as i32 - 1) as usize
}

/// The blinds from the next one on, as far as the player knows them.
fn upcoming(g: &Game) -> [Ahead; AHEAD] {
	const BASE: [f64; 8] = [300.0, 1000.0, 3200.0, 9000.0, 25000.0, 60000.0, 110_000.0, 200_000.0];
	let first = place(g);
	let (hands, discards) = (g.round.base_hands, g.round.base_discards);
	let size = g.areas.hand.limit.limit;
	std::array::from_fn(|k| {
		let at = first + k;
		let (ante, slot) = (at / 3, BlindSlot::ALL[at % 3]);
		let chips = BASE.get(ante).map_or(0.0, |b| b * g.setup.starting_params.ante_scaling);
		let known = (k < 3 && ante as i32 + 1 == g.run.ante).then(|| g.blind_select.kind(slot));
		let mult = known.map_or([1.0, 1.5, 2.0][slot.index()], |b| b.def().mult);
		let boss = known.filter(|b| b.is_boss());
		let next = if k == 0 {
			(g.round.bonus_next_hands, g.round.bonus_discards)
		} else {
			(0.0, 0.0)
		};
		Ahead {
			chips: (chips * mult) as f32,
			hands: if boss == Some(BlindKind::Needle) {
				1
			} else {
				(hands + next.0).max(1.0) as usize
			},
			discards: if boss == Some(BlindKind::Water) {
				0
			} else {
				(discards + next.1).max(0.0) as usize
			},
			size: (size - f64::from(u8::from(boss == Some(BlindKind::Manacle)))).max(1.0) as usize,
			boss,
		}
	})
}

/// `g` as a round would find it, the whole deck together and a mixed hand held: what scores are asked about.
fn set_stage<'a>(g: &Game, stage: &'a mut Option<Game>) -> &'a mut Game {
	let s = stage.get_or_insert_with(|| g.clone());
	s.clone_from(g);
	let a = &mut s.areas;
	a.deck.append(&mut a.hand.cards);
	a.deck.append(&mut a.discard);
	a.deck.append(&mut a.play);
	a.deck.sort_unstable_by_key(|c| c.core.id);
	for c in &mut a.deck {
		c.forced = Forced::No;
		c.core.debuff = false;
		c.core.face_down = false;
	}
	let n = a.deck.len();
	let held = 8.min(n);
	// Evenly over the deck, from the back so that the places stay valid.
	for k in (0..held).rev() {
		let c = a.deck.remove(k * n / held);
		a.hand.cards.push(c);
	}
	s.flow.phase = Phase::Round;
	s.flow.state = State::SelectingHand;
	s.blind = Blind::default();
	s.round.chips = 0.0;
	s.round.hands_left = s.round.base_hands.max(1.0);
	s.round.discards_left = s.round.base_discards;
	s.round.hands_played = 0.0;
	s.round.discards_used = 0.0;
	s
}

fn typical(g: &Game, desk: &mut Desk, luck: &PseudoRandom) -> Typical {
	let stage = set_stage(g, &mut desk.stage);
	Typical::new(stage, luck, &mut desk.work.scratch)
}

fn power(g: &Game, player: &Player, desk: &mut Desk, luck: &PseudoRandom) -> (Power, Typical) {
	let blinds = upcoming(g);
	let t = typical(g, desk, luck);
	let stage = desk.stage.as_mut().expect("typical sets the stage");
	stage.areas.deck.append(&mut stage.areas.hand.cards);
	let mut ahead = [1.0; AHEAD];
	let levels = player.ahead(stage, &t, &blinds, &mut ahead);
	(Power { levels, ahead }, t)
}

/// Jokers that multiply go after those that add; Ceremonial Dagger goes last, where it has no neighbour to destroy.
fn turn(c: &Card) -> u8 {
	use Joker as J;
	let Some(j) = c.joker() else { return 0 };
	let times =
		matches!(
			j,
			J::Stencil
				| J::LoyaltyCard
				| J::SteelJoker
				| J::Blackboard
				| J::Constellation
				| J::Cavendish
				| J::CardSharp
				| J::Madness | J::Vampire
				| J::Hologram
				| J::Baron | J::Obelisk
				| J::Photograph
				| J::LuckyCat
				| J::Baseball
				| J::Ancient | J::Ramen
				| J::Campfire
				| J::Acrobat | J::Throwback
				| J::Bloodstone
				| J::Glass | J::FlowerPot
				| J::Idol | J::SeeingDouble
				| J::HitTheRoad
				| J::Duo | J::Trio
				| J::Family | J::Order
				| J::Tribe | J::DriversLicense
				| J::Caino | J::Triboulet
				| J::Yorick
		);
	match j {
		J::Ceremonial => 3,
		_ if times => 2,
		_ if c.core.edition == Some(Edition::Polychrome) => 1,
		_ => 0,
	}
}

fn put_in_order(g: &mut Game, order: &[u32]) {
	for (to, id) in order.iter().enumerate() {
		let from = g
			.areas
			.jokers
			.iter()
			.position(|c| c.core.id == *id)
			.expect("the order names every joker");
		if from != to {
			let (from, to) = (from as u8, to as u8);
			let _ = g.step(Action::MoveJoker { from, to });
		}
	}
}

/// Orders the jokers for score: adders before multipliers, copying jokers where the typical scores are highest.
fn arrange(g: &mut Game, desk: &mut Desk, luck: &PseudoRandom, copies: bool) {
	let jokers = &g.areas.jokers;
	if jokers.len() < 2 || jokers.iter().any(|c| c.core.face_down) {
		return;
	}
	let mut order: Vec<(u8, u32)> = jokers.iter().map(|c| (turn(c), c.core.id)).collect();
	order.sort_by_key(|&(t, _)| t);
	let mut order: Vec<u32> = order.into_iter().map(|(_, id)| id).collect();
	let copying = |j: Joker| jokers.iter().find(|c| c.is_active_joker(j)).map(|c| c.core.id);
	let copiers = [copying(Joker::Blueprint), copying(Joker::Brainstorm)];
	if copies && copiers.iter().any(Option::is_some) {
		let value = |order: &[u32], desk: &mut Desk| -> f32 {
			let mut trial = desk.trial.take().unwrap_or_else(|| g.clone());
			trial.clone_from(g);
			put_in_order(&mut trial, order);
			let total = typical(&trial, desk, luck).total();
			desk.trial = Some(trial);
			total
		};
		let mut best = value(&order, desk);
		for (k, id) in copiers.into_iter().enumerate() {
			let Some(id) = id else { continue };
			let rest: Vec<u32> = order.iter().copied().filter(|&o| o != id).collect();
			for at in 0..rest.len() {
				let mut try_ = rest.clone();
				if k == 0 {
					// Blueprint copies its right neighbour.
					try_.insert(at, id);
				} else {
					// Brainstorm copies the leftmost joker.
					let first = try_.remove(at);
					try_.insert(0, first);
					try_.push(id);
				}
				let v = value(&try_, desk);
				if v > best + 1e-3 {
					best = v;
					order = try_;
				}
			}
		}
	}
	put_in_order(g, &order);
}

/// What a consumable would be used on.
#[derive(Clone, Copy)]
enum Target {
	Cards(CardMask),
	Copy { from: usize, to: usize },
}

/// Target sets worth offering for a consumable of `kind`, at most four.
fn targets(g: &Game, kind: Kind, t: &Typical) -> Vec<Target> {
	let hand = &g.areas.hand.cards;
	let smeared = g.areas.eval_flags().smeared;
	let deck: Vec<&PlayingCard> = g.areas.deck.iter().chain(hand).collect();
	let share = |s: Suit| {
		deck.iter().filter(|c| c.is_suit(s, SuitTest::Flush, smeared)).count() as f32 / deck.len().max(1) as f32
	};
	let shares = Suit::ALL.map(share);
	let rank_worth = |r: Rank| -> f32 {
		let same = deck.iter().filter(|c| c.effective_rank() == Some(r)).count() as f32;
		t.pair(usize::from(r.id())).max(1.0).log2() + 0.12 * same
	};
	let worth = |c: &PlayingCard| -> f32 {
		let suit = Suit::ALL
			.into_iter()
			.zip(shares)
			.filter(|&(s, _)| c.is_suit(s, SuitTest::Flush, smeared))
			.map(|(_, share)| share)
			.fold(0.0, f32::max);
		c.effective_rank().map_or(0.0, rank_worth)
			+ 1.5 * suit
			+ if c.enhancement == Enhancement::Base { 0.0 } else { 0.8 }
			+ if c.core.edition.is_some() { 1.0 } else { 0.0 }
			+ if c.seal.is_some() { 0.5 } else { 0.0 }
	};
	let mut order: Vec<(f32, usize)> = hand
		.iter()
		.enumerate()
		.take(CardMask::CAPACITY)
		.filter(|(_, c)| !c.core.face_down)
		.map(|(i, c)| (worth(c), i))
		.collect();
	order.sort_by(|a, b| b.0.total_cmp(&a.0));
	let best = |keep: &dyn Fn(&PlayingCard) -> bool| -> Vec<usize> {
		order.iter().map(|&(_, i)| i).filter(|&i| keep(&hand[i])).collect()
	};
	let set = |cards: &[usize]| {
		let mut m = CardMask::EMPTY;
		cards.iter().for_each(|&i| m.insert(i));
		Target::Cards(m)
	};
	let sets = |from: &[usize], picks: &[&[usize]]| -> Vec<Target> {
		picks
			.iter()
			.filter(|p| p.iter().all(|&k| k < from.len()))
			.map(|p| set(&p.iter().map(|&k| from[k]).collect::<Vec<_>>()))
			.collect()
	};
	let ones: [&[usize]; 4] = [&[0], &[1], &[2], &[3]];
	let twos: [&[usize]; 4] = [&[0, 1], &[0, 2], &[1, 2], &[0]];
	let plain = best(&|c| c.enhancement == Enhancement::Base);
	let mut low = best(&|_| true);
	low.reverse();
	match kind {
		Kind::Tarot(Tarot::Magician | Tarot::Empress | Tarot::Heirophant) => sets(&plain, &twos),
		Kind::Tarot(Tarot::Lovers | Tarot::Chariot | Tarot::Justice) => sets(&plain, &ones),
		Kind::Tarot(Tarot::Devil) => {
			let ends: Vec<usize> = plain
				.iter()
				.take(2)
				.chain(plain.iter().rev().take(2))
				.copied()
				.collect();
			sets(&ends, &ones[..ends.len().min(4)])
		}
		Kind::Tarot(Tarot::Tower) => sets(&low, &ones[..3]),
		Kind::Tarot(Tarot::HangedMan) => sets(&low, &twos),
		Kind::Tarot(Tarot::Strength) => {
			let gain = |i: usize| -> f32 {
				let r = hand[i].effective_rank().map_or(0, |r| r.id());
				Rank::ALL
					.into_iter()
					.find(|q| q.id() == r + 1)
					.zip(hand[i].effective_rank())
					.map_or(-1.0, |(up, now)| rank_worth(up) - rank_worth(now))
			};
			let mut up: Vec<usize> = order.iter().map(|&(_, i)| i).collect();
			up.sort_by(|&a, &b| gain(b).total_cmp(&gain(a)));
			sets(&up, &twos)
		}
		Kind::Tarot(Tarot::Death) => {
			let high = best(&|_| true);
			[(0, 0), (0, 1), (1, 0), (0, 2)]
				.into_iter()
				.filter(|&(l, h)| l < low.len() && h < high.len() && low[l] != high[h])
				.map(|(l, h)| Target::Copy {
					from: low[l],
					to: high[h],
				})
				.collect()
		}
		Kind::Tarot(tarot @ (Tarot::Star | Tarot::Moon | Tarot::Sun | Tarot::World)) => {
			let suit = match tarot {
				Tarot::Star => Suit::Diamonds,
				Tarot::Moon => Suit::Clubs,
				Tarot::Sun => Suit::Hearts,
				_ => Suit::Spades,
			};
			let other = best(&|c| !c.is_suit(suit, SuitTest::Flush, smeared));
			match other.len() {
				0 => Vec::new(),
				1..=3 => vec![set(&other)],
				n => {
					let mut out = sets(&other, &[&[0, 1, 2], &[1, 2, 3], &[0, 1, 3]]);
					if n > 4 {
						out.push(set(&other[n - 3..]));
					}
					out
				}
			}
		}
		Kind::Spectral(Spectral::Talisman | Spectral::DejaVu | Spectral::Trance | Spectral::Medium) => {
			sets(&best(&|c| c.seal.is_none()), &ones)
		}
		Kind::Spectral(Spectral::Aura) => sets(&best(&|c| c.core.edition.is_none()), &ones),
		Kind::Spectral(Spectral::Cryptid) => sets(&best(&|_| true), &ones),
		_ => Vec::new(),
	}
}

/// Whether a consumable of `kind` is used on hand cards the player picks.
fn takes_cards(kind: Kind) -> bool {
	match kind {
		Kind::Tarot(t) => t.def().max_highlighted.is_some(),
		Kind::Spectral(s) => s == Spectral::Aura || s.def().max_highlighted.is_some(),
		_ => false,
	}
}

fn identity(kind: Kind) -> u16 {
	match kind {
		Kind::Joker(j) => j.index() as u16,
		Kind::Tarot(t) => TAROTS + t.index() as u16,
		Kind::Planet(p) => PLANETS + p.index() as u16,
		Kind::Spectral(s) => SPECTRALS + s.index() as u16,
		Kind::Voucher(v) => VOUCHERS + v.index() as u16,
		Kind::Booster(b) => PACKS + pack(b),
	}
}

/// A booster's kind and size, whichever of its pictures it has.
fn pack(b: Booster) -> u16 {
	let def = b.def();
	let size = match (def.choose, def.cost) {
		(2, _) => 2,
		(_, 6) => 1,
		_ => 0,
	};
	pack_kind(def.kind) as u16 * 3 + size
}

/// Adds a playing card's rank, suit, enhancement and seal, `w` times. A stone card shows neither rank nor suit.
fn draw_face(c: &PlayingCard, w: f32, x: &mut [f32]) {
	if let Some(r) = c.effective_rank() {
		x[usize::from(r.id()) - 2] += w;
		x[13 + c.suit as usize] += w;
	}
	if c.enhancement != Enhancement::Base {
		x[17 + c.enhancement as usize - 1] += w;
	}
	if let Some(s) = c.seal {
		x[25 + s as usize] += w;
	}
}

fn log1p(v: f64) -> f32 {
	v.max(0.0).ln_1p() as f32
}

/// What every card shows: edition, stickers, prices and the numbers printed on it.
fn describe(c: &dyn CardLike, dollars: f64, x: &mut [f32; ITEM]) {
	let core = c.core();
	if let Some(e) = core.edition {
		x[e as usize - 1] = 1.0;
	}
	x[8] = f32::from(u8::from(core.debuff));
	x[10] = (core.cost / 10.0) as f32;
	x[11] = (core.sell_cost / 10.0) as f32;
	x[12] = f32::from(u8::from(core.cost <= dollars));
	if let Some(card) = c.as_card() {
		let a = &card.ability;
		match a.sticker {
			Some(Sticker::Eternal) => x[4] = 1.0,
			Some(Sticker::Perishable { tally }) => {
				x[5] = 1.0;
				x[7] = (tally / 5.0) as f32;
			}
			None => {}
		}
		x[6] = f32::from(u8::from(a.rental));
		x[13] = log1p(a.mult) / 4.0;
		x[14] = (a.x_mult.max(1.0).log2() / 3.0) as f32;
		x[15] = log1p(a.chips) / 6.0;
		x[16] = (a.extra / 10.0).clamp(-2.0, 2.0) as f32;
		x[17] = (a.dollars / 10.0).clamp(0.0, 2.0) as f32;
		x[18] = (a.loyalty_remaining / 6.0) as f32;
		x[19] = (a.caino_xmult.max(1.0).log2() / 3.0) as f32;
		x[20] = log1p(a.extra_value) / 3.0;
	}
}

/// The state of play at a strategic decision, from which its view is built.
struct Scene<'a> {
	g: &'a Game,
	player: &'a Player,
	luck: &'a PseudoRandom,
	now: Power,
	t: Typical,
}

impl Scene<'_> {
	/// The effect of `act`: always the money, and the build's power where the outcome is certain.
	fn effect(&self, act: Action, cost: f64, certain: bool, desk: &mut Desk, x: &mut [f32]) {
		x[0] = 1.0;
		let mut dollars = self.g.run.dollars - cost;
		if certain {
			let mut trial = desk.trial.take().unwrap_or_else(|| self.g.clone());
			trial.clone_from(self.g);
			if trial.step(act).is_ok() {
				dollars = trial.run.dollars;
				arrange(&mut trial, desk, self.luck, false);
				let (then, _) = power(&trial, self.player, desk, self.luck);
				x[1] = 1.0;
				for k in 0..LEVELS {
					x[2 + k] = ((then.levels[k] - self.now.levels[k]) / 2.0).clamp(-2.0, 2.0);
				}
				for k in 0..AHEAD {
					x[2 + LEVELS + k] = then.ahead[k] - self.now.ahead[k];
				}
			}
			desk.trial = Some(trial);
		}
		let money = &mut x[2 + LEVELS + AHEAD..];
		money[0] = (dollars / 20.0).clamp(-1.0, 3.0) as f32;
		money[1] = ((dollars - self.g.run.dollars) / 10.0).clamp(-3.0, 3.0) as f32;
		money[2] = ((dollars / 5.0).floor() / 5.0).clamp(0.0, 2.0) as f32;
	}
}

fn side(slot: usize) -> std::ops::Range<usize> {
	let at = PLAIN + FACE + slot * EFFECT;
	at..at + EFFECT
}

/// One run played to its next strategic decision.
pub struct Run {
	pub game: Game,
	/// Counts the run's random choices that are the agent's own (assumed deals), so that they never repeat.
	seed: u64,
	turn: u64,
	/// The consumables for the blind in play are settled.
	settled: bool,
	pub view: View,
	/// Whether the run is over, and won.
	pub over: Option<bool>,
	/// Strategic decisions taken.
	pub decisions: u32,
	/// Inputs of the in-round estimates, blind by blind, with whether it was cleared and the hands left over.
	pub rounds: Vec<(Vec<Row>, bool, f32)>,
	pub record: bool,
}

const LONGEST_RUN: u32 = 1500;

impl Run {
	pub fn new(game: Game, seed: u64) -> Run {
		Run {
			game,
			seed,
			turn: 0,
			settled: false,
			view: View::new(),
			over: None,
			decisions: 0,
			rounds: Vec::new(),
			record: false,
		}
	}

	fn next_seed(&mut self) -> u64 {
		self.turn += 1;
		splitmix64(self.seed ^ splitmix64(self.turn))
	}

	/// Takes the action `index` of the view and goes on to the next decision.
	pub fn act(&mut self, index: usize, player: &Player, desk: &mut Desk) -> bool {
		let Some(&(_, act)) = self.view.acts.iter().find(|&&(i, _)| usize::from(i) == index) else {
			return false;
		};
		self.decisions += 1;
		self.apply(act, desk);
		self.advance(player, desk);
		true
	}

	fn apply(&mut self, act: Act, desk: &mut Desk) {
		let jokers = |g: &Game| g.areas.jokers.iter().map(|c| c.core.id).collect::<Vec<_>>();
		let before = jokers(&self.game);
		let done = match act {
			Act::Play => {
				self.settled = true;
				Ok(())
			}
			Act::Game(a) => self.game.step(a),
			Act::Copy { pack, index, from, to } => {
				let last = (self.game.areas.hand.cards.len() - 1) as u8;
				let moved = if to == last {
					Ok(())
				} else {
					self.game.step(Action::MoveHand { from: to, to: last })
				};
				let from = if from > to { from - 1 } else { from };
				let mut targets = CardMask::EMPTY;
				targets.insert(usize::from(from));
				targets.insert(usize::from(last));
				moved.and_then(|()| {
					self.game.step(if pack {
						Action::PickPackCard { index, targets }
					} else {
						Action::UseConsumable { index, targets }
					})
				})
			}
		};
		debug_assert!(done.is_ok(), "{act:?}: {done:?}");
		if done.is_err() {
			// An offered action the game refuses would be offered again forever.
			self.over = Some(false);
		}
		if jokers(&self.game) != before {
			let luck = PseudoRandom::new_untraced("arrange");
			arrange(&mut self.game, desk, &luck, true);
		}
	}

	/// Plays on to the next decision that offers a choice, or to the end of the run.
	pub fn advance(&mut self, player: &Player, desk: &mut Desk) {
		while self.over.is_none() {
			if self.game.is_terminal() || self.decisions > LONGEST_RUN {
				self.over = Some(self.game.run_won());
				return;
			}
			match self.game.flow.phase {
				Phase::RoundEval => {
					let _ = self.game.step(Action::CashOut);
				}
				Phase::Round if self.settled || !self.has_plans() => {
					self.settled = false;
					let luck = PseudoRandom::new_untraced("arrange");
					arrange(&mut self.game, desk, &luck, true);
					let mut rows = Vec::new();
					let seed = self.next_seed();
					let record = self.record;
					let cleared = player.play(&mut self.game, seed, 0.0, &mut desk.work, |row| {
						if record {
							rows.push(*row);
						}
					});
					if record {
						self.rounds.push((rows, cleared, self.game.round.hands_left as f32));
					}
					if !cleared {
						self.over = Some(false);
					}
				}
				_ => {
					self.look(player, desk);
					match self.view.acts[..] {
						[] => self.over = Some(false),
						[(_, only)] => self.apply(only, desk),
						_ => return,
					}
				}
			}
		}
	}

	/// Whether something held could be used on the hand just dealt.
	fn has_plans(&self) -> bool {
		self.game.areas.consumables.iter().any(|c| takes_cards(c.kind))
			|| self.game.blind.is_boss()
				&& self
					.game
					.areas
					.jokers
					.iter()
					.any(|c| c.is_active_joker(Joker::Luchador))
	}

	/// Builds the view of the decision at hand.
	fn look(&mut self, player: &Player, desk: &mut Desk) {
		let mut copy = None;
		let g = assumed(&self.game, &mut copy, "look");
		let luck = PseudoRandom::new_untraced("look");
		let (now, t) = power(g, player, desk, &luck);
		let scene = Scene {
			g,
			player,
			luck: &luck,
			now,
			t,
		};
		let view = &mut self.view;
		view.tokens.clear();
		view.acts.clear();
		let phase = g.flow.phase;
		let dollars = g.run.dollars - g.run.bankrupt_at;
		let add = |view: &mut View, id: u16, area: Place, x: [f32; ITEM]| -> Option<usize> {
			(view.tokens.len() < TOKENS).then(|| {
				view.tokens.push(Token {
					id,
					area: area as u8,
					x,
				});
				view.tokens.len() - 1
			})
		};
		let offer = |view: &mut View, token: usize, slot: usize, act: Act| {
			view.acts.push(((VERBS + 2 * token + slot) as u16, act));
		};
		let legal = |a: Action| g.check(a).is_ok();

		match phase {
			Phase::BlindSelect => view.acts.push((0, Act::Game(Action::SelectBlind))),
			Phase::Shop => view.acts.push((0, Act::Game(Action::EndShop))),
			Phase::Pack if legal(Action::SkipPack) => view.acts.push((0, Act::Game(Action::SkipPack))),
			Phase::Round => view.acts.push((0, Act::Play)),
			_ => {}
		}
		if phase == Phase::Shop && legal(Action::Reroll) {
			view.acts.push((1, Act::Game(Action::Reroll)));
		}

		// Jokers: sell. Outside the shop only where it can matter at once.
		let buffoon = phase == Phase::Pack && g.pack.open.is_some_and(|p| p.kind == PackKind::Buffoon);
		let n = g.areas.jokers.len();
		for (i, c) in g.areas.jokers.iter().enumerate() {
			let mut x = [0.0; ITEM];
			if c.core.face_down {
				x[9] = 1.0;
				let _ = add(view, IDS as u16 - 1, Place::Joker, x);
				continue;
			}
			describe(c, dollars, &mut x);
			x[21] = i as f32 / n as f32;
			let sell = Action::SellJoker(i as u8);
			let can = match phase {
				Phase::Shop => true,
				Phase::Pack => buffoon,
				Phase::Round => c.is_active_joker(Joker::Luchador),
				_ => false,
			};
			let can = can && legal(sell);
			if can {
				// A ready Invisible Joker leaves a copy of a random joker.
				let random = c.is_active_joker(Joker::Invisible) && c.ability.invis_rounds >= 2.0;
				let certain = phase != Phase::Round && !random;
				scene.effect(sell, -c.core.sell_cost, certain, desk, &mut x[side(1)]);
			}
			if let Some(k) = add(view, identity(c.kind), Place::Joker, x)
				&& can
			{
				offer(view, k, 1, Act::Game(sell));
			}
		}

		for (i, c) in g.areas.consumables.iter().enumerate() {
			let mut x = [0.0; ITEM];
			describe(c, dollars, &mut x);
			let use_ = Action::UseConsumable {
				index: i as u8,
				targets: CardMask::EMPTY,
			};
			let sell = Action::SellConsumable(i as u8);
			let can_use = phase == Phase::Shop && !takes_cards(c.kind) && legal(use_);
			let can_sell = phase == Phase::Shop && legal(sell);
			if can_use {
				scene.effect(use_, 0.0, is_level(c.kind), desk, &mut x[side(0)]);
			}
			if can_sell {
				scene.effect(sell, -c.core.sell_cost, false, desk, &mut x[side(1)]);
			}
			if let Some(k) = add(view, identity(c.kind), Place::Consumable, x) {
				if can_use {
					offer(view, k, 0, Act::Game(use_));
				}
				if can_sell {
					offer(view, k, 1, Act::Game(sell));
				}
			}
		}

		if phase == Phase::Shop {
			for (i, c) in g.areas.shop_jokers.iter().enumerate() {
				let mut x = [0.0; ITEM];
				describe(c, dollars, &mut x);
				let i = i as u8;
				let buy = Action::BuyShopCard(i);
				let at_once = Action::BuyAndUse {
					index: i,
					targets: CardMask::EMPTY,
				};
				let cost = c.core().cost;
				let (id, joker, consumable) = match c {
					AnyCard::Card(card) => (identity(card.kind), card.joker().is_some(), card.kind.is_consumable()),
					AnyCard::Playing(card) => {
						draw_face(card, 1.0, &mut x[PLAIN..PLAIN + FACE]);
						(PLAYING, false, false)
					}
				};
				let can_buy = legal(buy);
				let can_use = consumable && legal(at_once);
				if can_buy {
					scene.effect(buy, cost, joker, desk, &mut x[side(0)]);
				}
				if can_use {
					let level = c.as_card().is_some_and(|c| is_level(c.kind));
					scene.effect(at_once, cost, level, desk, &mut x[side(1)]);
				}
				if let Some(k) = add(view, id, Place::Shop, x) {
					if can_buy {
						offer(view, k, 0, Act::Game(buy));
					}
					if can_use {
						offer(view, k, 1, Act::Game(at_once));
					}
				}
			}
			for (i, c) in g.areas.shop_vouchers.iter().enumerate() {
				let mut x = [0.0; ITEM];
				describe(c, dollars, &mut x);
				let redeem = Action::RedeemVoucher(i as u8);
				let can = legal(redeem);
				if can {
					scene.effect(redeem, c.core.cost, true, desk, &mut x[side(0)]);
				}
				if let Some(k) = add(view, identity(c.kind), Place::Voucher, x)
					&& can
				{
					offer(view, k, 0, Act::Game(redeem));
				}
			}
			for (i, c) in g.areas.shop_boosters.iter().enumerate() {
				let mut x = [0.0; ITEM];
				describe(c, dollars, &mut x);
				let open = Action::OpenBooster(i as u8);
				let can = legal(open);
				if can {
					scene.effect(open, c.core.cost, false, desk, &mut x[side(0)]);
				}
				if let Some(k) = add(view, identity(c.kind), Place::Booster, x)
					&& can
				{
					offer(view, k, 0, Act::Game(open));
				}
			}
		}

		if phase == Phase::Pack {
			for (i, c) in g.areas.pack_cards.iter().enumerate() {
				let mut x = [0.0; ITEM];
				describe(c, dollars, &mut x);
				let index = i as u8;
				let pick = Action::PickPackCard {
					index,
					targets: CardMask::EMPTY,
				};
				let (id, certain) = match c {
					AnyCard::Card(card) => (identity(card.kind), card.joker().is_some() || is_level(card.kind)),
					AnyCard::Playing(card) => {
						draw_face(card, 1.0, &mut x[PLAIN..PLAIN + FACE]);
						(PLAYING, false)
					}
				};
				let aimed = c.as_card().is_some_and(|c| takes_cards(c.kind));
				let can = !aimed && legal(pick);
				if can {
					scene.effect(pick, 0.0, certain, desk, &mut x[side(0)]);
				}
				let Some(k) = add(view, id, Place::Pack, x) else {
					continue;
				};
				if can {
					offer(view, k, 0, Act::Game(pick));
				}
			}
			for (i, c) in g.areas.pack_cards.iter().enumerate() {
				if let Some(card) = c.as_card()
					&& takes_cards(card.kind)
				{
					aim(&scene, card.kind, true, i as u8, view);
				}
			}
		}
		if phase == Phase::Round {
			for (i, c) in g.areas.consumables.iter().enumerate() {
				if takes_cards(c.kind) {
					aim(&scene, c.kind, false, i as u8, view);
				}
			}
		}

		// The boss to come, and the tags for skipping.
		let boss = g.blind_select.boss;
		let mut x = [0.0; ITEM];
		x[13] = (boss.def().mult / 4.0) as f32;
		let reroll = Action::RerollBoss;
		let can = phase == Phase::BlindSelect && legal(reroll);
		if can {
			scene.effect(reroll, 10.0, false, desk, &mut x[side(0)]);
		}
		if let Some(k) = add(view, BLINDS + boss.index() as u16, Place::Boss, x)
			&& can
		{
			offer(view, k, 0, Act::Game(reroll));
		}
		for slot in [BlindSlot::Small, BlindSlot::Big] {
			let Some(tag) = g.blind_select.skip_tags.of(slot) else {
				continue;
			};
			if g.blind_select.states[slot].is_done() || phase == Phase::Round {
				continue;
			}
			let mut x = [0.0; ITEM];
			x[21] = slot.index() as f32;
			let can = phase == Phase::BlindSelect && g.blind_select.on_deck == Some(slot) && legal(Action::SkipBlind);
			if can {
				scene.effect(Action::SkipBlind, 0.0, false, desk, &mut x[side(0)]);
			}
			if let Some(k) = add(view, TAGS + tag.index() as u16, Place::Tag, x)
				&& can
			{
				offer(view, k, 0, Act::Game(Action::SkipBlind));
			}
		}
		survey(&scene, &mut view.global);
	}
}

/// Whether using a consumable of `kind` only raises hand levels.
fn is_level(kind: Kind) -> bool {
	matches!(kind, Kind::Planet(_) | Kind::Spectral(Spectral::BlackHole))
}

/// Offers the target sets of a consumable, a token each.
fn aim(scene: &Scene<'_>, kind: Kind, pack: bool, index: u8, view: &mut View) {
	let hand = &scene.g.areas.hand.cards;
	for target in targets(scene.g, kind, &scene.t) {
		let mut x = [0.0; ITEM];
		let face = PLAIN..PLAIN + FACE;
		let act = match target {
			Target::Cards(targets) => {
				let n = targets.len();
				for i in targets.indices() {
					draw_face(&hand[i], 1.0 / n as f32, &mut x[face.clone()]);
				}
				x[22] = n as f32 / 3.0;
				let a = if pack {
					Action::PickPackCard { index, targets }
				} else {
					Action::UseConsumable { index, targets }
				};
				if scene.g.check(a).is_err() {
					continue;
				}
				Act::Game(a)
			}
			Target::Copy { from, to } => {
				let mut both = CardMask::EMPTY;
				both.insert(from);
				both.insert(to);
				let a = if pack {
					Action::PickPackCard { index, targets: both }
				} else {
					Action::UseConsumable { index, targets: both }
				};
				if scene.g.check(a).is_err() {
					continue;
				}
				draw_face(&hand[to], 1.0, &mut x[face.clone()]);
				draw_face(&hand[from], -0.5, &mut x[face]);
				x[22] = 1.0;
				Act::Copy {
					pack,
					index,
					from: from as u8,
					to: to as u8,
				}
			}
		};
		x[side(0)][0] = 1.0;
		if view.tokens.len() == TOKENS {
			return;
		}
		view.tokens.push(Token {
			id: identity(kind),
			area: Place::Target as u8,
			x,
		});
		view.acts.push(((VERBS + 2 * (view.tokens.len() - 1)) as u16, act));
	}
}

/// Writes numbers and one-hot groups one after another.
struct Pen<'a> {
	x: &'a mut [f32; GLOBAL],
	at: usize,
}

impl Pen<'_> {
	fn put(&mut self, v: impl Into<f64>) {
		self.x[self.at] = v.into() as f32;
		self.at += 1;
	}

	fn one_of(&mut self, k: usize, n: usize) {
		if k < n {
			self.x[self.at + k] = 1.0;
		}
		self.at += n;
	}
}

/// Everything about the run that is not on the table.
fn survey(scene: &Scene<'_>, x: &mut [f32; GLOBAL]) {
	let g = scene.g;
	x.fill(0.0);
	let mut p = Pen { x, at: 0 };
	p.one_of(
		match g.flow.phase {
			Phase::BlindSelect => 0,
			Phase::Shop => 1,
			Phase::Pack => 2,
			_ => 3,
		},
		4,
	);
	p.one_of(g.setup.back.index(), 16);
	p.one_of(g.run.ante.clamp(0, 9) as usize, 10);
	p.one_of(place(g) % 3, 3);
	let d = g.run.dollars;
	p.put((d / 50.0).clamp(-1.0, 3.0));
	p.put(d.max(0.0).ln_1p() / 4.0);
	p.put((d / 5.0).floor().clamp(0.0, 10.0) / 5.0);
	p.put(d.clamp(0.0, 10.0) / 10.0);
	p.put(g.run.interest_cap / 50.0);
	p.put(g.round.base_hands / 4.0);
	p.put(g.round.base_discards / 4.0);
	p.put(g.areas.hand.limit.limit / 8.0);
	let limits = &g.areas.limits;
	p.put(limits.jokers.limit / 5.0);
	p.put(g.areas.jokers.len() as f64 / 5.0);
	p.put((limits.jokers.limit - g.areas.jokers.len() as f64).clamp(-1.0, 5.0) / 2.0);
	p.put(limits.consumables.limit / 2.0);
	p.put((limits.consumables.limit - g.areas.consumables.len() as f64).clamp(-1.0, 4.0) / 2.0);
	p.put(g.shop.reroll_cost / 10.0);
	p.put(g.shop.free_rerolls);
	p.put(g.shop.discount_percent / 50.0);
	p.put(g.run.probabilities - 1.0);
	p.put(g.run.skips / 5.0);
	p.put(f64::from(g.run.round) / 24.0);
	p.put(f64::from(g.pack.choices.unwrap_or(0)) / 2.0);
	p.one_of(g.pack.open.map_or(5, |o| usize::from(pack_kind(o.kind))), 5);
	p.put((g.history.consumable_usage_tarot / 10.0).min(3.0));
	p.put((g.history.consumable_usage_planet / 10.0).min(3.0));
	p.put(f64::from(g.history.planets_used.count()) / 9.0);
	// The build against the blinds ahead.
	let ahead = upcoming(g);
	let bar = f64::from(ahead[2].chips.max(1.0)).log2();
	for (l, blind) in scene.now.levels.iter().zip(std::iter::repeat(bar)) {
		p.put((f64::from(*l) - blind) / 6.0);
	}
	for l in scene.now.levels {
		p.put(l / 20.0);
	}
	for c in scene.now.ahead {
		p.put(c);
	}
	for c in scene.now.ahead {
		let c = c.clamp(1e-4, 1.0 - 1e-4);
		p.put((c / (1.0 - c)).ln() / 6.0);
	}
	for b in &ahead[..3] {
		p.put(b.chips.max(1.0).log2() / 20.0);
	}
	let played: f64 = g.hands.iter().map(|h| h.played).sum::<f64>().max(1.0);
	for h in HandType::ALL {
		p.put((g.hands[h].level - 1.0) / 8.0);
		p.put(g.hands[h].played / played);
	}
	for v in sim::data::ALL_VOUCHERS {
		p.put(u8::from(g.history.used_vouchers.contains(v)));
	}
	let tags = p.at;
	for t in &g.tags.held {
		p.x[tags + t.kind.index()] += 1.0;
	}
	p.at += 24;
	// The whole deck, in play or not.
	let a = &g.areas;
	let cards = || a.deck.iter().chain(&a.hand.cards).chain(&a.discard).chain(&a.play);
	let deck = p.at;
	let mut n = 0.0f32;
	for c in cards() {
		n += 1.0;
		if let Some(r) = c.effective_rank() {
			p.x[deck + usize::from(r.id()) - 2] += 0.125;
		}
		for (k, s) in Suit::ALL.into_iter().enumerate() {
			if c.is_suit(s, SuitTest::Flush, false) {
				p.x[deck + 13 + k] += 1.0 / 26.0;
			}
		}
		if c.enhancement != Enhancement::Base {
			p.x[deck + 17 + c.enhancement as usize - 1] += 0.1;
		}
		if let Some(s) = c.seal {
			p.x[deck + 25 + s as usize] += 0.2;
		}
		if let Some(e) = c.core.edition {
			p.x[deck + 29 + e as usize - 1] += 0.2;
		}
	}
	p.at += 33;
	p.put(n / 52.0);
	p.put(scene.t.last() / 4.0);
	p.put(scene.t.dry() / 4.0);
	debug_assert!(p.at <= GLOBAL, "{} numbers", p.at);
}

fn pack_kind(k: PackKind) -> u8 {
	match k {
		PackKind::Arcana => 0,
		PackKind::Celestial => 1,
		PackKind::Spectral => 2,
		PackKind::Standard => 3,
		PackKind::Buffoon => 4,
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::odds::Estimate;
	use sim::Stake;
	use sim::data::Back;
	use sim::rng::Xorshift;

	fn player() -> Player {
		let mut r = Xorshift::new(5);
		let w: Vec<f32> = (0..Estimate::PARAMETERS)
			.map(|_| (r.below(2001) as f32 / 1000.0 - 1.0) * 0.1)
			.collect();
		Player {
			estimate: Estimate::new(&w).unwrap(),
			hand_worth: 0.004,
			effort: None,
		}
	}

	/// Plays random strategic choices with a build strong and rich enough to see several antes.
	fn wander(seed: u64, back: Back, mut visit: impl FnMut(&Run, &Player, &mut Desk)) {
		let (player, mut desk) = (player(), Desk::default());
		let mut r = Xorshift::new(splitmix64(seed));
		let mut game = Game::new_run(&format!("WANDER{seed}"), back, Stake::Gold);
		for hand in HandType::ALL {
			game.hands.level_up(hand, 15.0);
		}
		game.run.dollars = 80.0;
		let mut run = Run::new(game, seed);
		run.advance(&player, &mut desk);
		while run.over.is_none() {
			visit(&run, &player, &mut desk);
			let offered: Vec<usize> = run.view.offered().collect();
			assert!(run.act(offered[r.below(offered.len())], &player, &mut desk));
		}
	}

	/// The view states nothing the player cannot see: it stays the same when the hidden state is dealt again and
	/// when the round targets of jokers nobody shows change.
	#[test]
	fn a_view_ignores_the_hidden_state() {
		let (mut n, mut deepest) = (0, 0);
		for (seed, back) in Back::simulated().chain(Back::simulated()).enumerate() {
			wander(seed as u64, back, |run, player, desk| {
				n += 1;
				deepest = deepest.max(run.game.run.ante);
				let mut other = Run::new(run.game.clone(), run.seed);
				let g = &mut other.game;
				g.resample_hidden(&format!("again{n}"));
				let shown = |j: Joker| {
					let a = &run.game.areas;
					let row = a.shop_jokers.iter().chain(&a.pack_cards).filter_map(CardLike::as_card);
					a.jokers.iter().chain(row).any(|c| c.is_joker(j))
				};
				if !shown(Joker::Ancient) {
					g.round.ancient_suit = Suit::ALL[n % 4];
				}
				if !shown(Joker::Castle) {
					g.round.castle_suit = Suit::ALL[n % 4];
				}
				other.look(player, desk);
				assert_eq!(run.view.global, other.view.global, "{back:?} decision {n}");
				assert_eq!(run.view.tokens.len(), other.view.tokens.len());
				for (a, b) in run.view.tokens.iter().zip(&other.view.tokens) {
					assert_eq!((a.id, a.area, a.x), (b.id, b.area, b.x), "{back:?} decision {n}");
				}
				assert!(run.view.offered().eq(other.view.offered()));
			});
		}
		assert!(n > 1000 && deepest >= 4, "{n} decisions, ante {deepest}");
	}

	#[test]
	fn every_offered_action_is_one_the_game_takes() {
		for seed in 0..40u64 {
			let back = Back::simulated().nth(seed as usize % 15).unwrap();
			wander(100 + seed, back, |run, player, desk| {
				for index in run.view.offered() {
					let mut other = Run::new(run.game.clone(), run.seed);
					other.look(player, desk);
					let &(_, act) = other.view.acts.iter().find(|&&(i, _)| usize::from(i) == index).unwrap();
					other.apply(act, desk);
					assert!(other.over.is_none(), "{act:?} refused");
				}
			});
		}
	}
}
