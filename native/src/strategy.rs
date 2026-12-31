//! A run reduced to its decisions: which blinds, what to buy, open and use between them, and what to play and discard
//! among the moves the in-round player finds worth a look. Everything on the table is one token, which states what acting on
//! it would change: the money, the typical score of each poker hand, and the chance to clear the blinds ahead. Only outcomes
//! the player could work out are stated; an action with a random outcome shows its price.

use std::sync::Arc;

use sim::actions::forced_mask;
use sim::card::{AnyCard, Card, CardLike, Forced, Kind, Sticker, SuitTest};
use sim::data::{
	BlindKind, Booster, Edition, Enhancement, HandType, Joker, PackKind, Rank, Seal, Spectral, Suit, TagKind, Tarot, Voucher,
};
use sim::game::{Blind, BlindSlot, HandLevels, Phase, Round, State};
use sim::hand_eval::evaluate;
use sim::rng::{PseudoRandom, splitmix64};
use sim::{Action, ActionError, CardMask, Game, PlayingCard};

use crate::odds::{
	Ahead, Cards, Choice, InRound, LEVELS, Move, Near, Player, REACHED, Row, Shown, Typical, Work, assumed, copies, hide, lay_out, looks, pose,
	put_in_order, redeal, renumber, spare, undrawn,
};
use crate::spoils::Spoils;

mod live;

/// The version of what a network is told and of what it answers with: the inputs, identities, areas and actions below, and the
/// inputs of the in-round estimate. It goes up whenever one of them moves or comes to mean something else, also where their
/// number stays the same: the weights of a checkpoint would still fit then, and nothing else would tell.
pub const INPUTS: u32 = 2;
/// Tokens of one observation at most.
pub const TOKENS: usize = 144;
/// The global inputs from here on say what cards are held, and after `FACE` of them what cards may still be drawn.
const CARDS: usize = 256;
/// And from here on what jokers in sight ask for, and which poker hands the round has seen.
const ASKED: usize = CARDS + 2 * FACE + 6;
/// And from here on which tarot or planet was used last: The Fool makes another one.
const LAST: usize = ASKED + 2 * 13 + 3 * 4 + 2 * HandType::ALL.len() + 3;
/// And from here on which voucher of this ante is known to wait in the shops to come.
const WAITS: usize = LAST + (SPECTRALS - TAROTS) as usize;
/// And from here on what the shop still has on sale while a pack from it lies open.
const SHELF: usize = WAITS + (PACKS - VOUCHERS) as usize;
/// And from here on what can be spent and what money brings, and what the run has seen: hands, planets, Gros Michel.
const PAST: usize = SHELF + 9;
/// And from here on which cards by suit and rank are held, and then which may still be drawn.
const FACES: usize = PAST + 6 + HandType::ALL.len() + (SPECTRALS - PLANETS) as usize;
pub const GLOBAL: usize = FACES + 2 * 52;
/// Blinds ahead whose clear chance is stated.
pub const AHEAD: usize = 6;
/// What an action would change: whether it is offered, whether its effect is known, the typical scores, the chances
/// ahead, the money.
pub const EFFECT: usize = 2 + LEVELS + AHEAD + 3;
const PLAIN: usize = 23;
const FACE: usize = 29;
/// The inputs of a token from here on say what cards a move leaves in hand.
const KEPT: usize = PLAIN + FACE;
/// And from here on what else comes of it, or of a consumable used in a round.
const TURN: usize = KEPT + FACE;
/// And from here on how the round may go on after it: the hands expected to be left over, and how far the next cards may go.
const NEXT: usize = TURN + 18;
/// And from here on the poker hand that a boss or a tag names, its level, and its share of the hands played; of a consumable for
/// a blind in danger the best hand there is after it, what that scores of what the blind still asks for, and how much more that is.
const NAMED: usize = NEXT + 1 + REACHED;
/// And from here on whether a target is one for the pack that lies open, the editions of the cards of a move or a target, the chips
/// they gained for good, whether they are debuffed, whether one that is more than a plain card is written over; and how far a joker
/// that waits has got.
const MORE: usize = NAMED + HandType::ALL.len() + 4;
/// The inputs of a token that say what it is; the others say what acting on it would change.
pub const TOLD: usize = MORE + 8;
pub const ITEM: usize = TOLD + 2 * EFFECT;
/// The one of them that takes such changes to know: the joker whose sale costs the build the least.
pub const WEAKEST: usize = 22;
/// Actions on no token: go on, and reroll the shop.
pub const VERBS: usize = 2;
/// The verbs, then two actions per token.
pub const ACTIONS: usize = VERBS + 2 * TOKENS;
/// Blinds of a won run.
pub const PLACES: usize = 24;
/// The global input that says a blind is about to be played.
pub const ROUND: usize = 3;
/// The global input from which on the log-odds to clear the blinds ahead are stated.
pub const LIKELY: usize = 83;
/// The global inputs from here on say where the round stands whose moves the network chooses.
pub const SPARE: usize = 235;
/// Plays and discards shown at each decision of a round: nearly all there are where games count, else the best and a few of the
/// rest, which take less time to learn from.
const ALL: [Shown; 2] = [Shown { best: 32, alike: 5, more: 0, of: 32 }; 2];
const SOME: [Shown; 2] = [Shown { best: 12, alike: 3, more: 6, of: 40 }, Shown { best: 10, alike: 1, more: 8, of: 40 }];
/// A blind less likely to be cleared than this is in danger: what a consumable does for it is worth the time to work out.
const OPEN: f32 = 0.9;
/// Sets of cards offered then for a consumable by what they do for the blind, at most, and the cards of the hand looked at.
const TIMELY: usize = 3;
const SPAN: usize = 13;

/// The money the `tag` of a skipped blind pays at once, and again for every Double Tag held.
fn pays(g: &Game, tag: TagKind) -> f64 {
	let held = g.tags.held.iter().filter(|t| t.kind == TagKind::Double).count();
	let after = (0..=held).fold(g.run.dollars, |dollars, _| match tag {
		TagKind::Skip => dollars + 5.0 * (g.run.skips + 1.0),
		TagKind::Economy => dollars + dollars.clamp(0.0, 40.0),
		TagKind::Handy => dollars + g.run.hands_played,
		TagKind::Garbage => dollars + g.run.unused_discards,
		_ => dollars,
	});
	after - g.run.dollars
}

/// Ways a decision was come to: by nothing before it, by a verb in one of four phases, by either action on a token.
pub const WAYS: usize = 1 + 4 * VERBS + 2 * AREAS;

const TAROTS: u16 = 150;
const PLANETS: u16 = TAROTS + 22;
const SPECTRALS: u16 = PLANETS + 12;
const VOUCHERS: u16 = SPECTRALS + 18;
const PACKS: u16 = VOUCHERS + 32;
const TAGS: u16 = PACKS + 15;
const BLINDS: u16 = TAGS + 24;
const PLAYING: u16 = BLINDS + 30;
/// Moves of a round, by the poker hand they play; the last one plays none.
const MOVES: u16 = PLAYING + 1;
/// Token identities, the last one for no token.
pub const IDS: usize = MOVES as usize + HandType::ALL.len() + 2;
const NOBODY: u16 = IDS as u16 - 1;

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
	Play,
	Discard,
}
pub const AREAS: usize = 11;
/// The area of the tags, whose one action is to skip the blind that pays them.
pub const TAG: usize = Place::Tag as usize;
/// The first of the areas whose tokens are moves of a round.
pub const MOVE: usize = Place::Play as usize;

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
	/// Sell a joker to make room, then take another card.
	Swap {
		joker: u8,
		then: Action,
	},
	/// Play or discard some cards of the round.
	Move(Move),
}

impl Act {
	fn acting(self, g: &Game) -> Vec<Joker> {
		if let Act::Game(action) = self { acting(g, action) } else { Vec::new() }
	}

	/// The first committing action, after any rearrangement needed for the targets.
	fn first(self, g: &Game) -> (Option<Action>, Action) {
		match self {
			Act::Game(a) => (None, a),
			Act::Copy { pack, index, from, to } => {
				// A selection has no place for cards past its last one, however large the hand is.
				let last = (g.areas.hand.cards.len().min(CardMask::CAPACITY) - 1) as u8;
				let movement = (to != last).then_some(Action::MoveHand { from: to, to: last });
				let from = if from > to { from - 1 } else { from };
				let mut targets = CardMask::EMPTY;
				targets.insert(usize::from(from));
				targets.insert(usize::from(last));
				let action = if pack {
					Action::PickPackCard { index, targets }
				} else {
					Action::UseConsumable { index, targets }
				};
				(movement, action)
			}
			Act::Swap { joker, .. } => (None, Action::SellJoker(joker)),
			Act::Move(m) => (None, m.action()),
		}
	}

	fn take(self, g: &mut Game) -> Result<(), ActionError> {
		let (movement, action) = self.first(g);
		if let Some(movement) = movement {
			g.step(movement)?;
		}
		g.step(action)?;
		if let Act::Swap { then, .. } = self {
			g.step(then)?;
		}
		Ok(())
	}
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

impl Power {
	/// The logarithm of the chance to clear all the blinds ahead.
	fn promise(&self) -> f32 {
		self.ahead.iter().map(|c| c.max(1e-4).ln()).sum()
	}
}

/// Buffers one thread reuses.
#[derive(Default)]
pub struct Desk {
	pub work: Work,
	stage: Option<Game>,
	trial: Option<Game>,
	cards: Cards,
	memo: Memo,
}

/// All that decides what hands score, as [`set_stage`] leaves it.
struct Build {
	cards: Arc<Cards>,
	jokers: Arc<Vec<Card>>,
	/// The consumables, if a voucher has the planets among them count.
	held: Option<Vec<Kind>>,
	hands: HandLevels,
	round: Round,
	/// Money, tarots used, probabilities, hands played, skips, the deck's first size, joker slots, the size of a hand.
	numbers: [f64; 8],
}

impl Build {
	fn numbers(stage: &Game) -> [f64; 8] {
		let (r, slots, size) = (&stage.run, stage.areas.limits.jokers.limit, stage.areas.hand.limit.limit);
		let tarots = stage.history.consumable_usage_tarot;
		[r.dollars, tarots, r.probabilities, r.hands_played, r.skips, r.starting_deck_size, slots, size]
	}

	fn held(stage: &Game) -> Option<impl Iterator<Item = Kind> + '_> {
		let counts = stage.history.used_vouchers.contains(Voucher::Observatory);
		counts.then(|| stage.areas.consumables.iter().map(|c| c.kind))
	}

	/// The build on `stage` with its `cards`; it shares them, and its jokers, with one of those `known`, if they are the same.
	fn on(stage: &Game, cards: &Cards, known: &Memo) -> Build {
		let builds = || known.0.iter().rev().map(|(_, k)| &k.build);
		let deck = builds().map(|b| &b.cards).find(|c| ***c == *cards);
		let jokers = builds().map(|b| &b.jokers).find(|j| ***j == stage.areas.jokers);
		Build {
			cards: deck.map_or_else(|| Arc::new(cards.clone()), Arc::clone),
			jokers: jokers.map_or_else(|| Arc::new(stage.areas.jokers.clone()), Arc::clone),
			held: Build::held(stage).map(Iterator::collect),
			hands: stage.hands,
			round: stage.round,
			numbers: Build::numbers(stage),
		}
	}

	/// The hand whose level alone sets `stage` apart, whatever its cards and jokers are, nothing if all are the same.
	fn alike(&self, stage: &Game) -> Option<Option<HandType>> {
		let mut hands = HandType::ALL.into_iter().filter(|&h| self.hands[h] != stage.hands[h]);
		let hand = hands.next();
		let like = hands.next().is_none()
			&& hand.is_none_or(|h| self.hands[h].played == stage.hands[h].played)
			&& self.numbers == Build::numbers(stage)
			&& self.round == stage.round
			&& match (&self.held, Build::held(stage)) {
				(Some(mine), Some(held)) => mine.iter().copied().eq(held),
				(mine, held) => mine.is_none() && held.is_none(),
			};
		like.then_some(hand)
	}
}

/// Jokers that count the cards in hand while others score, or have them score.
const COUNT_HELD: [Joker; 6] =
	[Joker::Baron, Joker::ShootTheMoon, Joker::RaisedFist, Joker::Blackboard, Joker::ReservedParking, Joker::Splash];
/// Jokers that count what the cards of the whole deck are.
const COUNT_DECK: [Joker; 3] = [Joker::SteelJoker, Joker::Stone, Joker::DriversLicense];
/// Jokers that count the hands or the discards that are left.
const COUNT_TURNS: [Joker; 4] = [Joker::Dusk, Joker::Acrobat, Joker::Banner, Joker::MysticSummit];
/// Jokers that never change what a hand scores but by the cards in hand, the hands and the discards they give.
const IDLE: [Joker; 38] = [
	Joker::Juggler,
	Joker::Drunkard,
	Joker::MerryAndy,
	Joker::Troubadour,
	Joker::TurtleBean,
	Joker::CreditCard,
	Joker::Marble,
	Joker::J8Ball,
	Joker::Chaos,
	Joker::DelayedGrat,
	Joker::Egg,
	Joker::Burglar,
	Joker::SixthSense,
	Joker::Faceless,
	Joker::Superposition,
	Joker::Seance,
	Joker::RiffRaff,
	Joker::Vagabond,
	Joker::Cloud9,
	Joker::Rocket,
	Joker::Luchador,
	Joker::Gift,
	Joker::Mail,
	Joker::ToTheMoon,
	Joker::Hallucination,
	Joker::Golden,
	Joker::DietCola,
	Joker::Trading,
	Joker::MrBones,
	Joker::Certificate,
	Joker::RingMaster,
	Joker::Invisible,
	Joker::Satellite,
	Joker::Cartomancer,
	Joker::Astronomer,
	Joker::Burnt,
	Joker::Chicot,
	Joker::Perkeo,
];
/// Hands a round takes by and large, as far as jokers go that lose something with every one.
const TAKEN: usize = 3;

/// A build with its typical scores, those of the blinds ahead that find it in another state than the one before, those against a
/// boss that debuffs cards, hands or jokers in every way that is looked at, and its power against the `blinds`.
struct Known {
	build: Arc<Build>,
	typical: Typical,
	later: Vec<(usize, Typical)>,
	opposed: Option<(BlindKind, Vec<Typical>)>,
	blinds: [Ahead; AHEAD],
	/// See [`Way::hands`].
	hands: usize,
	power: Power,
}

/// What the scores `t` of a build tell of one that differs from it in the level of `hand` at most.
fn near(t: &Typical, hand: Option<HandType>) -> Near<'_> {
	hand.map_or(Near::Same(t), |hand| Near::Level(t, hand))
}

/// The builds looked at lately, each with the decisions taken since it was last asked for. An action changes one thing, so
/// most of what the others would lead to stays as it was: after a reroll all that is still on offer, after a purchase the
/// build it promised, in the next shop much of what was looked at in this one.
#[derive(Clone, Default)]
struct Memo(Vec<(u8, Arc<Known>)>);

impl Memo {
	/// Decisions a build is remembered for: from one shop to the next.
	const KEPT: u8 = 5;

	fn turn(&mut self) {
		self.0.retain_mut(|(idle, _)| {
			*idle += 1;
			*idle <= Memo::KEPT
		});
	}

	/// The build on `stage` with its `cards`, best of all rated against `blinds`; else one that differs in the level of the hand
	/// returned with it.
	fn find(&mut self, stage: &Game, cards: &Cards, blinds: &[Ahead; AHEAD]) -> Option<(Arc<Known>, Option<HandType>)> {
		let mut best: Option<(u8, usize, Option<HandType>)> = None;
		// Most of them share their jokers.
		let mut jokers: Option<(*const Vec<Card>, bool)> = None;
		for (i, (_, k)) in self.0.iter().enumerate().rev() {
			if *k.build.cards != *cards {
				continue;
			}
			let held = Arc::as_ptr(&k.build.jokers);
			if jokers.is_none_or(|j| j.0 != held) {
				jokers = Some((held, *k.build.jokers == stage.areas.jokers));
			}
			if jokers.is_some_and(|j| !j.1) {
				continue;
			}
			let Some(hand) = k.build.alike(stage) else { continue };
			let fits = match hand {
				None if k.blinds == *blinds => 2,
				None => 1,
				Some(_) => 0,
			};
			if best.is_none_or(|b| fits > b.0) {
				best = Some((fits, i, hand));
			}
			if fits == 2 {
				break;
			}
		}
		let (_, i, hand) = best?;
		self.0[i].0 = 0;
		Some((Arc::clone(&self.0[i].1), hand))
	}
}

/// The blind the run faces, which it is in or comes to next.
fn facing(g: &Game) -> BlindSlot {
	if g.flow.phase == Phase::Round {
		g.blind.kind.map_or(BlindSlot::Small, BlindSlot::of)
	} else {
		g.blind_select.next_slot()
	}
}

/// The blind the run faces, counted from the first of ante 1.
pub fn place(g: &Game) -> usize {
	((g.run.ante - 1) * 3 + facing(g).index() as i32).clamp(0, PLACES as i32 - 1) as usize
}

/// Whether the joker `c` does not perish before the blind `k` rounds from now.
fn lasts(c: &Card, k: usize) -> bool {
	!c.core.debuff && !matches!(c.ability.sticker, Some(Sticker::Perishable { tally }) if tally <= k as f64)
}

/// The hands, the discards and the cards in hand that the joker `c` gives a round.
fn gives(c: &Card) -> [f64; 3] {
	match c.joker() {
		Some(Joker::Juggler) => [0.0, 0.0, 1.0],
		Some(Joker::Drunkard) => [0.0, 1.0, 0.0],
		Some(Joker::MerryAndy) => [0.0, 3.0, -1.0],
		Some(Joker::Troubadour) => [-1.0, 0.0, 2.0],
		Some(Joker::Stuntman) => [0.0, 0.0, -2.0],
		Some(Joker::TurtleBean) => [0.0, 0.0, c.ability.extra],
		_ => [0.0; 3],
	}
}

/// How many jokers act as Burglar when the blind `k` rounds from now begins, which gives up all discards for three more hands.
/// Those that copy others are put to copy the first there is of the jokers that act then (see [`pose`]).
fn burglars(g: &Game, k: usize) -> usize {
	let active = |j: Joker| g.areas.jokers.iter().filter(|c| c.is_joker(j) && lasts(c, k)).count();
	let own = active(Joker::Burglar);
	let first = || acting(g, Action::SelectBlind).into_iter().find(|&j| active(j) > 0);
	if own > 0 && first() == Some(Joker::Burglar) {
		own + active(Joker::Blueprint) + active(Joker::Brainstorm)
	} else {
		own
	}
}

/// The blinds from the next one on, as far as the player knows them.
fn upcoming(g: &Game) -> [Ahead; AHEAD] {
	const BASE: [f64; 8] = [300.0, 1000.0, 3200.0, 9000.0, 25000.0, 60000.0, 110_000.0, 200_000.0];
	let first = facing(g).index();
	// What jokers give that have perished or worn off by then.
	let lost = |k: usize| {
		let mut lost = [0.0; 3];
		for c in g.areas.jokers.iter().filter(|c| !c.core.debuff) {
			let gone = match c.joker() {
				_ if !lasts(c, k) => gives(c),
				Some(Joker::TurtleBean) => [0.0, 0.0, c.ability.extra.min(k as f64)],
				_ => continue,
			};
			lost.iter_mut().zip(gone).for_each(|(l, g)| *l += g);
		}
		lost
	};
	// The size of a hand, and the cards more that Juggle Tag brings the next round alone.
	let (round, juggled) = (g.flow.phase == Phase::Round, g.round.temp_handsize.unwrap_or(0.0));
	let taken = f64::from(u8::from(round && g.blind.active(BlindKind::Manacle)));
	let disabled = round && g.blind.disabled;
	let size = g.areas.hand.limit.limit - juggled + taken;
	let tags = g.tags.held.iter().filter(|t| t.kind == TagKind::Juggle).count();
	let more = if round { juggled } else { 3.0 * tags as f64 };
	std::array::from_fn(|k| {
		let [fewer, spent, smaller] = lost(k);
		let (hands, discards) = (g.round.base_hands - fewer, g.round.base_discards - spent);
		let size = size - smaller + if k == 0 { more } else { 0.0 };
		let chicot = g.areas.jokers.iter().any(|c| c.is_joker(Joker::Chicot) && lasts(c, k));
		let burglars = burglars(g, k);
		let (ante, slot) = (g.run.ante + ((first + k) / 3) as i32, BlindSlot::ALL[(first + k) % 3]);
		let base = match usize::try_from(ante - 1) {
			Ok(ante) => BASE.get(ante).copied().unwrap_or(0.0),
			Err(_) => 100.0,
		};
		let chips = base * g.setup.starting_params.ante_scaling;
		let known = (ante == g.run.ante).then(|| g.blind_select.kind(slot));
		// Chicot has a boss ask for no more than others do, and otherwise do nothing.
		let mult = known.map_or([1.0, 1.5, 2.0][slot.index()], |b| if chicot { b.def().mult.min(2.0) } else { b.def().mult });
		let boss = known.filter(|b| b.is_boss() && !chicot && !(k == 0 && disabled));
		// The Water has taken the discards before Burglar does, and gives them back.
		let kept = chicot && known == Some(BlindKind::Water);
		let next = if k == 0 {
			(g.round.bonus_next_hands, g.round.bonus_discards)
		} else {
			(0.0, 0.0)
		};
		Ahead {
			chips: (chips * mult) as f32,
			hands: 3 * burglars
				+ if boss == Some(BlindKind::Needle) {
					1
				} else {
					(hands + next.0).max(1.0) as usize
				},
			discards: if boss == Some(BlindKind::Water) || burglars > 0 && !kept {
				0
			} else {
				(discards + next.1).max(0.0) as usize
			},
			size: (size - f64::from(u8::from(boss == Some(BlindKind::Manacle)))).max(1.0) as usize,
			boss,
		}
	})
}

/// `g` as a round would find it, the whole deck together and a mixed hand held: what scores are asked about. What none of the
/// jokers held counts is the same on every stage, so that builds that score alike are alike; so is what lies under stones.
fn set_stage<'a>(g: &Game, stage: &'a mut Option<Game>) -> &'a mut Game {
	let s = stage.get_or_insert_with(|| g.clone());
	s.clone_from(g);
	let a = &mut s.areas;
	a.deck.append(&mut a.hand.cards);
	a.deck.append(&mut a.discard);
	a.deck.append(&mut a.play);
	a.deck.iter_mut().filter(|c| c.is_stone()).for_each(hide);
	a.deck.sort_unstable_by_key(looks);
	let pillar = s.blind_select.kind(BlindSlot::Boss) == BlindKind::Pillar;
	for c in &mut a.deck {
		c.forced = Forced::No;
		c.core.debuff = false;
		c.core.face_down = false;
		c.wheel_flipped = false;
		c.played_this_ante &= pillar;
		c.times_played = 0;
	}
	let n = a.deck.len();
	if n < 16 {
		// Evenly over the deck, from the back so that the places stay valid.
		let held = 8.min(n);
		for k in (0..held).rev() {
			let c = a.deck.remove(k * n / held);
			a.hand.cards.push(c);
		}
	} else {
		// Evenly over the ranks, from the lowest to the kings, for what looks at the cards held. The last of them make room for
		// those that are played: what stays is mixed all the same.
		let mut order: Vec<usize> = (0..n).collect();
		order.sort_by_key(|&i| (a.deck[i].effective_rank(), i));
		let mut held = [4, 7, 0, 5, 2, 6, 1, 3].map(|k| order[(k * n * 10 + 38) / 77]);
		a.hand.cards.extend(held.iter().map(|&i| a.deck[i]));
		held.sort_unstable();
		for i in held.into_iter().rev() {
			a.deck.remove(i);
		}
	}
	s.flow.phase = Phase::Round;
	s.flow.state = State::SelectingHand;
	s.blind = Blind::default();
	s.round.chips = 0.0;
	let burglars = burglars(g, 0);
	s.round.hands_left = s.round.base_hands.max(1.0) + 3.0 * burglars as f64;
	s.round.discards_left = if burglars > 0 { 0.0 } else { s.round.base_discards };
	s.round.hands_played = 0.0;
	s.round.discards_used = 0.0;
	level_out(s, g.flow.phase == Phase::Round);
	s
}

/// Sets what changes with every blind, but counts for nothing with the jokers on the stage `s`, to the same as ever. Hands
/// have been played before only in a `round` at play: a blind to come begins with none.
fn level_out(s: &mut Game, round: bool) {
	use Joker as J;
	let held = [
		&[J::Bull, J::Bootstraps][..],
		&[J::FortuneTeller],
		&[J::LoyaltyCard],
		&[J::Throwback],
		&[J::Erosion],
		&[J::Stencil],
		&[J::Swashbuckler],
		&[J::Supernova, J::Obelisk],
		&[J::CardSharp],
		&[J::Idol],
		&[J::Ancient],
	];
	let held = held.map(|kinds| s.areas.jokers.iter().any(|c| kinds.iter().any(|&j| c.is_joker(j))));
	let [money, tarots, hands, skips, size, slots, sales, plays, repeats, idol, ancient] = held;
	let level = |x: &mut f64, counts: bool, to: f64| {
		if !counts {
			*x = to;
		}
	};
	// Not so little that Vagabond would make cards of it.
	level(&mut s.run.dollars, money, 100.0);
	level(&mut s.history.consumable_usage_tarot, tarots, 0.0);
	level(&mut s.run.hands_played, hands, 0.0);
	level(&mut s.run.skips, skips, 0.0);
	level(&mut s.run.starting_deck_size, size, 52.0);
	level(&mut s.areas.limits.jokers.limit, slots, 5.0);
	for h in s.hands.iter_mut() {
		level(&mut h.played, plays, 0.0);
		level(&mut h.played_this_round, repeats && round, 0.0);
	}
	for c in &mut s.areas.jokers {
		let core = &mut c.core;
		(core.base_cost, core.extra_cost, core.cost, c.ability.extra_value) = (0.0, 0.0, 0.0, 0.0);
		level(&mut core.sell_cost, sales, 0.0);
		level(&mut core.hands_played_at_create, hands, 0.0);
	}
	let r = &mut s.round;
	if !idol {
		(r.idol_card.rank, r.idol_card.suit, r.idol_card.id) = (Rank::Ace, Suit::Spades, None);
	}
	if !ancient {
		r.ancient_suit = Suit::Spades;
	}
	(r.mail_rank.rank, r.mail_rank.id, r.castle_suit) = (Rank::Ace, None, Suit::Spades);
	(r.most_played_hand, r.cash_out, r.temp_handsize) = (HandType::HighCard, 0.0, None);
	(r.bonus_next_hands, r.bonus_discards) = (0.0, 0.0);
	(r.facing_blind, r.last_blind_boss) = (false, false);
}

fn typical(g: &Game, desk: &mut Desk, luck: &PseudoRandom) -> Typical {
	let stage = set_stage(g, &mut desk.stage);
	Typical::new(stage, luck, &mut desk.work.scratch)
}

/// Whether the joker `c` can count for more in some of the blinds ahead than in others.
fn fades(c: &Card) -> bool {
	use Joker as J;
	let Some(j) = c.joker().filter(|_| !c.core.debuff) else { return false };
	let wears = [J::Popcorn, J::IceCream, J::Selzer, J::TurtleBean, J::GrosMichel, J::Campfire, J::HitTheRoad, J::CardSharp];
	let perishes = matches!(c.ability.sticker, Some(Sticker::Perishable { .. }));
	perishes || wears.contains(&j) || COUNT_TURNS.contains(&j)
}

/// The way of a build through the `blinds` ahead, the next of which is the `first` of its ante.
#[derive(Clone, Copy)]
struct Way<'b> {
	blinds: &'b [Ahead; AHEAD],
	first: usize,
	/// The hands that the next one takes, as far as jokers wear off with them.
	hands: usize,
	/// Whether something counts the cards that stay in hand, or there can be too few of them for a play of five.
	held: bool,
}

impl<'b> Way<'b> {
	fn new(g: &Game, blinds: &'b [Ahead; AHEAD]) -> Way<'b> {
		let hands = if g.flow.phase == Phase::Round { g.round.hands_left.max(1.0) as usize } else { blinds[0].hands };
		let a = &g.areas;
		let steel = |c: &PlayingCard| c.enhancement == Enhancement::Steel;
		let held = a.jokers.iter().any(|c| COUNT_HELD.iter().any(|&j| c.is_active_joker(j)))
			|| blinds.iter().any(|b| b.size < 5)
			|| a.deck.iter().chain(&a.hand.cards).chain(&a.play).chain(&a.discard).any(steel);
		Way { blinds, first: facing(g).index(), hands: TAKEN.min(hands), held }
	}

	/// Whether all blinds meet the `stage` as it is.
	fn is_steady(&self, stage: &Game) -> bool {
		let a = &stage.areas;
		!a.jokers.iter().any(fades) && !(self.held && self.blinds.iter().any(|b| b.size as f64 != a.hand.limit.limit))
	}

	/// Takes the `stage` from the blind before to the `k`th: with the round between them jokers wear off and then perish, and
	/// what counts the cards in hand, the hands and the discards finds those of this blind. Returns whether hands can score
	/// otherwise by that.
	fn step(&self, stage: &mut Game, k: usize) -> bool {
		use Joker as J;
		let mut changed = false;
		if k > 0 {
			let hands = if k == 1 { self.hands } else { TAKEN.min(self.blinds[k - 1].hands) } as f64;
			let after_boss = (self.first + k) % 3 == 0;
			for h in stage.hands.iter_mut().filter(|h| h.played_this_round > 0.0) {
				(h.played_this_round, changed) = (0.0, true);
			}
			let (mut slots, mut odds) = (0.0, stage.run.probabilities);
			stage.areas.jokers.retain_mut(|c| {
				let Some(j) = c.joker().filter(|_| !c.core.debuff) else { return true };
				let was = (c.ability.mult, c.ability.chips, c.ability.x_mult);
				let a = &mut c.ability;
				// What is left of one that comes to its end some day.
				let left = match j {
					J::Popcorn => {
						a.mult -= 4.0;
						a.mult
					}
					J::IceCream => {
						a.chips -= 5.0 * hands;
						a.chips
					}
					J::Selzer => {
						a.extra -= hands;
						a.extra
					}
					J::TurtleBean => {
						a.extra -= 1.0;
						a.extra
					}
					// It counts as long as it is more likely than not to be there still.
					J::GrosMichel => {
						a.extra -= (1.0 - odds / 6.0).max(1e-9).ln();
						std::f64::consts::LN_2 - a.extra
					}
					_ => f64::INFINITY,
				};
				if j == J::HitTheRoad || j == J::Campfire && after_boss {
					a.x_mult = 1.0;
				}
				let gone = left <= 0.0;
				if let Some(Sticker::Perishable { tally }) = a.sticker.as_mut().filter(|_| !gone) {
					*tally -= 1.0;
					c.core.debuff = *tally <= 0.0;
				}
				let negative = c.core.edition == Some(Edition::Negative);
				if c.core.debuff || gone {
					changed |= gone || !IDLE.contains(&j) || !negative && c.core.edition.is_some();
					odds *= if j == J::Oops { 0.5 } else { 1.0 };
					slots += f64::from(u8::from(gone && negative));
				}
				changed |= was != (c.ability.mult, c.ability.chips, c.ability.x_mult);
				!gone
			});
			stage.areas.limits.jokers.limit -= slots;
			stage.run.probabilities = odds;
		}
		let (limit, size) = (&mut stage.areas.hand.limit, self.blinds[k].size as f64);
		if self.held && limit.limit != size {
			limit.change(size - limit.limit);
			changed = true;
		}
		if stage.areas.jokers.iter().any(|c| COUNT_TURNS.iter().any(|&j| c.is_active_joker(j))) {
			let turns = (self.blinds[k].hands as f64, self.blinds[k].discards as f64);
			let round = &mut stage.round;
			changed |= turns != (round.hands_left, round.discards_left);
			(round.hands_left, round.discards_left) = turns;
		}
		changed
	}

	/// Takes the `stage` from the next blind to the `at`th.
	fn walk(&self, stage: &mut Game, at: usize) {
		for k in 0..=at {
			self.step(stage, k);
		}
	}
}

/// Whether `boss` changes what hands score with `jokers`.
fn bends(boss: BlindKind, jokers: &[Card]) -> bool {
	use BlindKind as B;
	match boss {
		B::Arm
		| B::Flint
		| B::Club
		| B::Goad
		| B::Head
		| B::Window
		| B::Plant
		| B::Pillar
		| B::FinalLeaf
		| B::FinalHeart => true,
		// Every play is of five cards then.
		B::Psychic => {
			let counts = |c: &Card| COUNT_HELD.iter().chain(&[Joker::Half, Joker::Square]).any(|&j| c.is_active_joker(j));
			jokers.iter().any(counts)
		}
		_ => false,
	}
}

/// Sets `stage` against `boss`: the cards it debuffs are.
fn oppose(stage: &mut Game, boss: BlindKind) {
	let smeared = stage.areas.eval_flags().smeared;
	let pareidolia = stage.areas.jokers.iter().any(|c| c.is_active_joker(Joker::Pareidolia));
	let a = &mut stage.areas;
	for c in a.deck.iter_mut().chain(&mut a.hand.cards) {
		let suit = |s| c.is_suit(s, SuitTest::IgnoreDebuff, smeared);
		c.core.debuff = match boss {
			BlindKind::Club => suit(Suit::Clubs),
			BlindKind::Goad => suit(Suit::Spades),
			BlindKind::Head => suit(Suit::Hearts),
			BlindKind::Window => suit(Suit::Diamonds),
			BlindKind::Plant => c.is_face_from_boss(pareidolia),
			BlindKind::Pillar => c.played_this_ante,
			BlindKind::FinalLeaf => true,
			_ => false,
		};
	}
	stage.blind = Blind {
		kind: Some(boss),
		..Blind::default()
	};
}

fn power(g: &Game, player: &Player, desk: &mut Desk, luck: &PseudoRandom) -> (Power, Typical) {
	let blinds = upcoming(g);
	let stage = set_stage(g, &mut desk.stage);
	desk.cards.set(stage);
	let found = desk.memo.find(stage, &desk.cards, &blinds);
	let way = Way::new(g, &blinds);
	if let Some((known, None)) = &found
		&& known.blinds == blinds
		&& (known.later.is_empty() || known.hands == way.hands)
	{
		return (known.power, known.typical);
	}
	let build = match &found {
		Some((k, None)) => Arc::clone(&k.build),
		_ => Arc::new(Build::on(stage, &desk.cards, &desk.memo)),
	};
	let known = found.as_ref().map(|(k, hand)| near(&k.typical, *hand));
	let typical = Typical::work_out(stage, luck, &mut desk.work.scratch, known);
	let (mut ahead, mut later, mut opposed) = ([1.0; AHEAD], Vec::new(), None);
	// Where the build changes on the way, every blind meets it as it is by then.
	let steady = way.is_steady(stage);
	let levels = rate(player, stage, &typical, &blinds[..if steady { AHEAD } else { 0 }], &mut ahead);
	// What is known of a build on its way to other blinds tells nothing of this one, unless it stays the same all along.
	let found = found.filter(|(k, _)| steady || k.blinds == blinds && k.hands == way.hands);
	if !steady {
		let mut t = typical;
		for k in 0..AHEAD {
			if way.step(stage, k) {
				let known = found.as_ref().and_then(|(known, hand)| Some(near(&known.later.iter().find(|l| l.0 == k)?.1, *hand)));
				t = Typical::work_out(stage, luck, &mut desk.work.scratch, known);
				later.push((k, t));
			}
			rate(player, stage, &t, &blinds[k..=k], &mut ahead[k..=k]);
		}
	}
	for (k, blind) in blinds.iter().enumerate() {
		let Some(boss) = blind.boss.filter(|&b| bends(b, &g.areas.jokers)) else { continue };
		let known = |way: usize| {
			let (k, hand) = found.as_ref()?;
			let (_, ways) = k.opposed.as_ref().filter(|o| o.0 == boss)?;
			ways.get(way).map(|t| near(t, *hand))
		};
		if matches!(boss, BlindKind::FinalHeart | BlindKind::FinalLeaf) {
			let (chance, _, ways) = against(g, boss, k, &blinds, player, desk, luck, &known);
			(ahead[k], opposed) = (chance, Some((boss, ways)));
			continue;
		}
		let stage = set_stage(g, &mut desk.stage);
		way.walk(stage, k);
		oppose(stage, boss);
		let t = Typical::work_out(stage, luck, &mut desk.work.scratch, known(0));
		rate(player, stage, &t, &blinds[k..=k], &mut ahead[k..=k]);
		opposed = Some((boss, vec![t]));
	}
	let power = Power { levels, ahead };
	let hands = way.hands;
	let known = Known {
		build,
		typical,
		later,
		opposed,
		blinds,
		hands,
		power,
	};
	desk.memo.0.push((0, Arc::new(known)));
	(power, typical)
}

/// The chances against `blinds` with the deck of `stage` and the typical scores `t`.
fn rate(player: &Player, stage: &mut Game, t: &Typical, blinds: &[Ahead], ahead: &mut [f32]) -> [f32; LEVELS] {
	let kept = stage.areas.deck.len();
	stage.areas.deck.append(&mut stage.areas.hand.cards);
	let levels = player.ahead(stage, t, blinds, ahead);
	let a = &mut stage.areas;
	a.hand.cards.extend(a.deck.drain(kept..));
	levels
}

/// The chance of the build of `g` to clear the `at`th of the `blinds`, that of a last `boss` that looks at the jokers. The
/// debuff of Verdant Leaf ends when a joker is sold: also the joker to sell, if that is the better way. With them the typical
/// scores in every way that is looked at, one after another: what is `known` of each tells them.
#[expect(clippy::too_many_arguments)]
fn against<'k>(
	g: &Game,
	boss: BlindKind,
	at: usize,
	blinds: &[Ahead; AHEAD],
	player: &Player,
	desk: &mut Desk,
	luck: &PseudoRandom,
	known: &dyn Fn(usize) -> Option<Near<'k>>,
) -> (f32, Option<usize>, Vec<Typical>) {
	let (blind, way) = (&blinds[at], Way::new(g, blinds));
	let mut met = None;
	way.walk(set_stage(g, &mut met), at);
	let jokers = &met.expect("the stage is set").areas.jokers;
	let mut ways = Vec::with_capacity(jokers.len() + 1);
	// How strong the build is, all in one number, and the chance it has, changed by `set`.
	let mut tried = |set: &dyn Fn(&mut Game), blind: &Ahead| -> (f32, f32) {
		let stage = set_stage(g, &mut desk.stage);
		way.walk(stage, at);
		set(stage);
		let t = Typical::work_out(stage, luck, &mut desk.work.scratch, known(ways.len()));
		ways.push(t);
		let mut chance = [0.0];
		rate(player, stage, &t, std::slice::from_ref(blind), &mut chance);
		(t.total(), chance[0])
	};
	if boss == BlindKind::FinalHeart && !jokers.is_empty() {
		// Every hand disables another joker, whichever still does something; the only one it always can.
		let perished = |c: &Card| matches!(c.ability.sticker, Some(Sticker::Perishable { tally }) if tally <= 0.0);
		let mut without = |out: Option<usize>| {
			let set = |stage: &mut Game| {
				for (i, c) in stage.areas.jokers.iter_mut().enumerate() {
					c.core.debuff = out == Some(i) || perished(c);
				}
			};
			tried(&set, blind).1
		};
		let open: Vec<usize> = (0..jokers.len()).filter(|&k| jokers.len() == 1 || !perished(&jokers[k])).collect();
		let chance = match open.len() {
			0 => without(None),
			n => open.into_iter().map(|k| without(Some(k))).sum::<f32>() / n as f32,
		};
		return (chance, None, ways);
	}
	let (mut best, mut sale) = (tried(&|stage| oppose(stage, boss), blind), None);
	if boss == BlindKind::FinalLeaf {
		let free = Ahead { boss: None, ..*blind };
		for k in (0..jokers.len()).filter(|&k| jokers[k].ability.sticker != Some(Sticker::Eternal)) {
			let sell = |stage: &mut Game| {
				stage.areas.jokers.remove(k);
			};
			let sold = tried(&sell, &free);
			if sold.0 > best.0 {
				(best, sale) = (sold, Some(k));
			}
		}
	}
	(best.1, sale, ways)
}

/// Jokers that multiply go after those that add; Ceremonial Dagger goes last, where it has no neighbour to destroy.
pub(crate) fn turn(c: &Card) -> u8 {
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

/// The joker that `id` copies where the jokers stand in this `order`: Blueprint its right neighbour, Brainstorm the leftmost.
fn copied(order: &[u32], id: u32, brainstorm: bool) -> Option<u32> {
	let at = if brainstorm { 0 } else { order.iter().position(|&o| o == id)? + 1 };
	order.get(at).copied().filter(|&o| o != id)
}

/// Orders the jokers for score: adders before multipliers, copying jokers where the typical scores are highest. The jokers
/// `before` a purchase or a sale stood like that already: one that copies goes on to copy the same as then or turns to one
/// that is new, if the other is still there.
fn arrange(g: &mut Game, before: &[u32], desk: &mut Desk) {
	let jokers = &g.areas.jokers;
	if jokers.len() < 2 || jokers.iter().any(|c| c.core.face_down) {
		return;
	}
	let mut order: Vec<(u8, u32)> = jokers.iter().map(|c| (turn(c), c.core.id)).collect();
	order.sort_by_key(|&(t, _)| t);
	let mut order: Vec<u32> = order.into_iter().map(|(_, id)| id).collect();
	for (joker, brainstorm) in [(Joker::Blueprint, false), (Joker::Brainstorm, true)] {
		let Some(id) = jokers.iter().find(|c| c.is_active_joker(joker)).map(|c| c.core.id) else { continue };
		let mut tries: Vec<Vec<u32>> = copies(&order, id, brainstorm).collect();
		if let Some(same) = copied(before, id, brainstorm).filter(|c| order.contains(c)) {
			let open = |c: u32| c == same || !before.contains(&c);
			tries.retain(|order| copied(order, id, brainstorm).is_some_and(open));
		}
		if tries.len() > 1 {
			let luck = PseudoRandom::new_untraced("arrange");
			let mut trial = g.clone();
			let mut best = f32::NEG_INFINITY;
			for try_ in tries {
				put_in_order(&mut trial, &try_);
				let value = typical(&trial, desk, &luck).total();
				if value > best + 1e-3 {
					(best, order) = (value, try_);
				}
			}
		} else if let Some(only) = tries.pop() {
			order = only;
		}
	}
	spare(g, &mut order);
	put_in_order(g, &order);
}

/// The jokers that act as the player takes `action`, as far as there is room for what they make; what brings the most first.
fn acting(g: &Game, action: Action) -> Vec<Joker> {
	let a = &g.areas;
	let slots = a.limits.consumables.limit - a.consumables.len() as f64;
	let seats = a.limits.jokers.limit - a.jokers.len() as f64;
	let all: &[(bool, Joker)] = match action {
		Action::SelectBlind => &[
			(seats >= 3.0, Joker::RiffRaff),
			(true, Joker::Burglar),
			(slots >= 2.0, Joker::Cartomancer),
			(true, Joker::Certificate),
		],
		Action::OpenBooster(_) => &[(slots >= 1.0, Joker::Hallucination)],
		Action::EndShop => &[(!a.consumables.is_empty(), Joker::Perkeo)],
		_ => &[],
	};
	all.iter().filter(|x| x.0).map(|x| x.1).collect()
}

/// What a consumable would be used on.
#[derive(Clone, Copy, PartialEq)]
enum Target {
	Cards(CardMask),
	Copy { from: usize, to: usize },
}

/// What each card in hand is worth to the deck, and what it gains with a rank more.
struct Worths {
	cards: Vec<f32>,
	gains: Vec<f32>,
}

fn worths(g: &Game, t: &Typical) -> Worths {
	let hand = &g.areas.hand.cards;
	let smeared = g.areas.eval_flags().smeared;
	// What a consumable changes stays, and so counts among all cards, those of this round discarded unseen included.
	let deck: Vec<&PlayingCard> = g.areas.deck.iter().chain(hand).chain(&g.areas.discard).collect();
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
	let gain = |c: &PlayingCard| -> f32 {
		let r = c.effective_rank().map_or(0, |r| r.id());
		Rank::ALL
			.into_iter()
			.find(|q| q.id() == r + 1)
			.zip(c.effective_rank())
			.map_or(-1.0, |(up, now)| rank_worth(up) - rank_worth(now))
	};
	Worths {
		cards: hand.iter().map(worth).collect(),
		gains: hand.iter().map(gain).collect(),
	}
}

/// Target sets worth offering for a consumable of `kind`, at most four.
fn targets(g: &Game, kind: Kind, worths: &Worths) -> Vec<Target> {
	let hand = &g.areas.hand.cards;
	let smeared = g.areas.eval_flags().smeared;
	let mut order: Vec<(f32, usize)> = hand
		.iter()
		.enumerate()
		.take(CardMask::CAPACITY)
		.filter(|(_, c)| !c.core.face_down)
		.map(|(i, _)| (worths.cards[i], i))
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
	// Cards that have none yet, if there are any: a second one replaces the first.
	let lacking = |has: &dyn Fn(&PlayingCard) -> bool| {
		let without = best(&|c| !has(c));
		if without.is_empty() { best(&|_| true) } else { without }
	};
	let plain = lacking(&|c| c.enhancement != Enhancement::Base);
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
			let mut up: Vec<usize> = order.iter().map(|&(_, i)| i).collect();
			up.sort_by(|&a, &b| worths.gains[b].total_cmp(&worths.gains[a]));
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
			let suit = suit_of(tarot);
			let other = best(&|c| !c.is_suit(suit, SuitTest::Flush, smeared));
			match other.len() {
				0 => sets(&low, &ones[..1]),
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
			sets(&lacking(&|c| c.seal.is_some()), &ones)
		}
		Kind::Spectral(Spectral::Aura) => sets(&best(&|c| c.core.edition.is_none()), &ones),
		Kind::Spectral(Spectral::Cryptid) => sets(&best(&|_| true), &ones),
		_ => Vec::new(),
	}
}

/// The suit that The Star, The Moon, The Sun or The World gives cards.
fn suit_of(tarot: Tarot) -> Suit {
	match tarot {
		Tarot::Star => Suit::Diamonds,
		Tarot::Moon => Suit::Clubs,
		Tarot::Sun => Suit::Hearts,
		_ => Suit::Spades,
	}
}

/// All target sets for a consumable of `kind` that can make a play score more at once, each with what the deck gains by it.
fn all_targets(g: &Game, kind: Kind, worths: &Worths) -> Vec<(Target, f32)> {
	let hand = &g.areas.hand.cards;
	let smeared = g.areas.eval_flags().smeared;
	let seen: Vec<usize> = (0..hand.len().min(SPAN)).filter(|&i| !hand[i].core.face_down).collect();
	let mut out = Vec::new();
	// Every set of so many of the cards `from`, by the sum of what each brings.
	let mut sets = |from: &[usize], sizes: std::ops::RangeInclusive<usize>, brings: &dyn Fn(usize) -> f32| {
		for m in 1u32..1 << from.len() {
			if sizes.contains(&(m.count_ones() as usize)) {
				let picked = from.iter().enumerate().filter(|(k, _)| m >> k & 1 == 1);
				let (set, sum) = picked.fold((0, 0.0), |(set, sum), (_, &i)| (set | 1 << i, sum + brings(i)));
				out.push((Target::Cards(CardMask::from_bits(set)), sum));
			}
		}
	};
	let card = |i: usize| worths.cards[i];
	match kind {
		Kind::Tarot(Tarot::Empress | Tarot::Heirophant) => sets(&seen, 2..=2, &card),
		Kind::Tarot(Tarot::Lovers | Tarot::Chariot | Tarot::Justice) => sets(&seen, 1..=1, &card),
		Kind::Tarot(Tarot::Tower) => sets(&seen, 1..=1, &|i| -card(i)),
		Kind::Tarot(Tarot::Strength) => sets(&seen, 1..=2, &|i| worths.gains[i]),
		Kind::Tarot(tarot @ (Tarot::Star | Tarot::Moon | Tarot::Sun | Tarot::World)) => {
			let suit = suit_of(tarot);
			let other: Vec<usize> = seen.into_iter().filter(|&i| !hand[i].is_suit(suit, SuitTest::Flush, smeared)).collect();
			sets(&other, 3..=3, &card);
		}
		Kind::Spectral(Spectral::DejaVu | Spectral::Cryptid) => sets(&seen, 1..=1, &card),
		Kind::Tarot(Tarot::Death) => {
			let pairs = seen.iter().flat_map(|&from| seen.iter().map(move |&to| (from, to))).filter(|(from, to)| from != to);
			out.extend(pairs.map(|(from, to)| (Target::Copy { from, to }, card(to) - card(from))));
		}
		_ => {}
	}
	out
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
		x[MORE + 7] = match card.joker() {
			Some(Joker::Yorick) => (a.yorick_discards / 23.0) as f32,
			Some(Joker::Invisible) => (a.invis_rounds / 2.0).min(1.0) as f32,
			_ => 0.0,
		};
	}
}

/// What the playing cards `cards` are beside their faces.
fn draw_rest<'c>(cards: impl Iterator<Item = &'c PlayingCard>, x: &mut [f32; ITEM]) {
	let (mut n, mut chips) = (0.0f32, 0.0);
	let mut sum = [0.0f32; 4];
	for c in cards.filter(|c| !c.core.face_down) {
		n += 1.0;
		chips += c.perma_bonus;
		match c.core.edition {
			Some(Edition::Foil) => sum[0] += 1.0,
			Some(Edition::Holo) => sum[1] += 1.0,
			Some(Edition::Polychrome) => sum[2] += 1.0,
			_ => {}
		}
		sum[3] += f32::from(u8::from(c.core.debuff));
	}
	for k in 0..3 {
		x[MORE + 1 + k] = sum[k] / n.max(1.0);
	}
	x[MORE + 4] = log1p(chips) / 5.0;
	x[MORE + 5] = sum[3] / n.max(1.0);
}

/// What a move of the round `g` is and leads to, beside the `best`-rated one.
fn tell_move(g: &Game, c: &Choice, best: &Choice) -> [f32; ITEM] {
	let mut x = [0.0; ITEM];
	let m = &c.m;
	let need = (g.blind.chips - g.round.chips).max(1.0) as f32;
	let share = |score: f32| ((score.max(1.0) / need).log2() / 4.0).clamp(-2.0, 1.0);
	let clear = m.clear.clamp(1e-4, 1.0 - 1e-4);
	let (plays, n) = (f64::from(u8::from(m.play)), m.mask.count_ones());
	x[0] = plays as f32;
	x[1] = n as f32 / 5.0;
	x[2] = if m.play { share(m.score) } else { -2.0 };
	x[3] = f32::from(u8::from(m.play && m.score >= need));
	x[4] = m.clear;
	x[5] = (clear / (1.0 - clear)).ln() / 6.0;
	x[6] = ((m.worth - best.m.worth) * 10.0).clamp(-2.0, 0.0);
	x[7] = (m.paid / 10.0).clamp(-1.0, 2.0);
	x[8] = ((g.round.hands_left - plays) / 4.0) as f32;
	x[9] = ((g.round.discards_left - 1.0 + plays) / 4.0) as f32;
	x[10] = share(m.made);
	x[11] = (m.mask & !m.core).count_ones() as f32 / 5.0;
	x[12] = (c.grown[0] / 10.0).clamp(-2.0, 2.0);
	x[13] = (c.grown[1] / 50.0).clamp(-2.0, 2.0);
	x[14] = (c.grown[2] * 2.0).clamp(-2.0, 2.0);
	// How far the in-round player prefers another move: a start for whoever chooses.
	x[WEAKEST] = ((m.worth - best.m.worth) * 10.0).clamp(-2.0, 0.0);
	let hand = &g.areas.hand.cards;
	for i in (0..hand.len().min(32)).filter(|i| m.mask >> i & 1 == 1 && !hand[*i].core.face_down) {
		draw_face(&hand[i], 1.0 / n as f32, &mut x[PLAIN..PLAIN + FACE]);
	}
	let dollars = g.run.dollars + f64::from(m.paid);
	let e = &mut x[side(0)];
	(e[0], e[1]) = (1.0, 1.0);
	e[2 + LEVELS] = m.clear - best.m.clear;
	let money = &mut e[2 + LEVELS + AHEAD..];
	money[0] = (dollars / 20.0).clamp(-1.0, 3.0) as f32;
	money[1] = (m.paid / 10.0).clamp(-3.0, 3.0);
	money[2] = ((dollars / 5.0).floor() / 5.0).clamp(0.0, 2.0) as f32;
	x
}

/// What the move `m` of the round `g` does besides scoring: the cards it leaves in hand, what they pay in the end, and what
/// seals and jokers make of those it takes.
fn tell_rest(g: &Game, spoils: &Spoils, m: &Move, x: &mut [f32; ITEM]) {
	let hand = &g.areas.hand.cards;
	let within = |mask: u32, i: usize| i < 32 && mask >> i & 1 == 1;
	for (_, c) in hand.iter().enumerate().filter(|&(i, c)| !within(m.mask, i) && !c.core.face_down) {
		draw_face(c, 0.25, &mut x[KEPT..KEPT + FACE]);
	}
	let count = |of: &dyn Fn(usize, &PlayingCard) -> bool| hand.iter().enumerate().filter(|&(i, c)| of(i, c)).count() as f32;
	let live = |c: &PlayingCard| !c.core.face_down && !c.core.debuff;
	let any = |j: Joker| g.areas.jokers.iter().any(|c| c.is_active_joker(j));
	let slots = g.areas.limits.consumables.limit - g.areas.consumables.len() as f64;
	let (room, n) = (slots.max(0.0) as f32, m.mask.count_ones() as usize);
	let (r, held) = (&g.round, spoils.held(m.mask));
	x[NEXT] = (m.left / 4.0).clamp(0.0, 2.0);
	x[NEXT + 1..NAMED].copy_from_slice(&m.reach);
	draw_rest(hand.iter().enumerate().filter(|&(i, _)| within(m.mask, i)).map(|(_, c)| c), x);
	let e = &mut x[TURN..NEXT];
	e[0] = (held / 10.0).clamp(0.0, 3.0);
	// With Mime every seal works once more, as long as there is room.
	let sealed = count(&|i, c| !within(m.mask, i) && live(c) && c.seal == Some(Seal::Blue));
	e[1] = (sealed * (1.0 + spoils.mimes)).min(room) / 2.0;
	e[2] = count(&|i, c| within(m.mask, i) && c.core.face_down) / 5.0;
	e[3] = count(&|i, c| within(m.mask, i) && !c.core.face_down && c.core.debuff) / 5.0;
	e[4] = count(&|i, c| !within(m.mask, i) && !c.core.face_down && c.core.debuff) / 5.0;
	let gap = (g.areas.hand.limit.limit.max(0.0) as usize).saturating_sub(hand.len() - n);
	let drawn = if g.blind.active(BlindKind::Serpent) { 3 } else { gap };
	e[5] = drawn.min(g.areas.deck.len()) as f32 / 8.0;
	if !m.play {
		e[6] = count(&|i, c| within(m.mask, i) && live(c) && c.seal == Some(Seal::Purple)).min(room) / 2.0;
		if r.discards_used <= 0.0 {
			e[7] = f32::from(u8::from(n == 1 && any(Joker::Trading)));
			if any(Joker::Burnt) {
				// The first poker hand discarded gains a level.
				let cards: Vec<&PlayingCard> = (0..hand.len()).filter(|&i| within(m.mask, i)).map(|i| &hand[i]).collect();
				let known = cards.iter().all(|c| !c.core.face_down);
				if let Some(top) = evaluate(&cards, g.areas.eval_flags()).top.filter(|_| known) {
					let (hand, played) = (&g.hands[top.hand], g.hands.iter().map(|h| h.played).sum::<f64>());
					(e[8], e[9]) = ((hand.level / 10.0) as f32, (hand.played / played.max(1.0)) as f32);
					tell_named(g, top.hand, x);
				}
			}
		}
		return;
	}
	if m.clear >= 1.0 {
		e[10] = ((held + spoils.hand * (r.hands_left as f32 - 1.0)) / 10.0).clamp(0.0, 3.0);
	}
	e[11] = f32::from(u8::from(HandType::ALL.get(m.hand) == Some(&r.most_played_hand)));
	let scores = |of: &dyn Fn(&PlayingCard) -> bool| count(&|i, c| within(m.core, i) && live(c) && of(c)) / 5.0;
	// Midas Mask gilds before the cards score and stands before Vampire, which takes that, too: neither leaves glass to break.
	let (midas, all) = (any(Joker::MidasMask), any(Joker::Pareidolia));
	let gilded = |c: &PlayingCard| midas && c.is_face(all);
	if any(Joker::Vampire) {
		e[14] = scores(&|c| c.enhancement != Enhancement::Base || gilded(c));
	} else {
		e[12] = scores(&|c| c.enhancement == Enhancement::Glass && !gilded(c));
		e[13] = scores(&|c| c.enhancement != Enhancement::Gold && gilded(c));
	}
	if n == 1 && r.hands_played <= 0.0 {
		let six = count(&|i, c| within(m.mask, i) && !c.core.face_down && c.effective_rank() == Some(Rank::Six)) > 0.0;
		e[15] = f32::from(u8::from(any(Joker::Dna) || any(Joker::SixthSense) && six));
	}
}

/// The cards held in `g`, and in a round, for which there are `spoils`, those that may still be drawn.
fn tell_cards(g: &Game, spoils: Option<&Spoils>, x: &mut [f32]) {
	let (held, x) = x.split_at_mut(FACE);
	let (unseen, more) = x.split_at_mut(FACE);
	let hand = &g.areas.hand.cards;
	hand.iter().filter(|c| !c.core.face_down).for_each(|c| draw_face(c, 0.25, held));
	let Some(spoils) = spoils else { return };
	undrawn(g).chain(hand.iter().filter(|c| c.core.face_down)).for_each(|c| draw_face(c, 0.125, unseen));
	let count = |of: &dyn Fn(&PlayingCard) -> bool| hand.iter().filter(|c| of(c)).count() as f32;
	more[0] = count(&|c| c.core.face_down) / 4.0;
	more[1] = count(&|c| !c.core.face_down && c.core.debuff) / 4.0;
	more[2] = f32::from(u8::from(g.round.hands_played <= 0.0));
	more[3] = f32::from(u8::from(g.round.discards_used <= 0.0));
	let slots = g.areas.limits.consumables.limit - g.areas.consumables.len() as f64;
	more[4] = (slots / 2.0).clamp(0.0, 1.0) as f32;
	more[5] = (spoils.held(0) / 10.0).clamp(0.0, 3.0);
}

/// What the jokers in sight of `g` ask for this round, the poker hands it has seen, and how many cards The Pillar would debuff.
fn tell_asked(g: &Game, x: &mut [f32; GLOBAL]) {
	let (a, r) = (&g.areas, &g.round);
	let offered = a.shop_jokers.iter().chain(&a.pack_cards).filter_map(CardLike::as_card);
	let seen = || a.jokers.iter().chain(offered.clone()).filter(|c| !c.core.face_down);
	let rank = |j: Joker, r: Rank| if seen().any(|c| c.is_joker(j)) { usize::from(r.id()) - 2 } else { usize::MAX };
	let suit = |j: Joker, s: Suit| if seen().any(|c| c.is_joker(j)) { s as usize } else { usize::MAX };
	let mut p = Pen { x, at: ASKED };
	p.one_of(rank(Joker::Idol, r.idol_card.rank), 13);
	p.one_of(suit(Joker::Idol, r.idol_card.suit), 4);
	p.one_of(rank(Joker::Mail, r.mail_rank.rank), 13);
	p.one_of(suit(Joker::Castle, r.castle_suit), 4);
	p.one_of(suit(Joker::Ancient, r.ancient_suit), 4);
	for hand in seen().filter(|c| c.is_joker(Joker::TodoList)).filter_map(|c| c.ability.to_do) {
		p.x[p.at + hand.index()] = 1.0;
	}
	p.at += HandType::ALL.len();
	for h in HandType::ALL {
		let played = if g.flow.phase == Phase::Round { g.hands[h].played_this_round } else { 0.0 };
		p.put(played.min(2.0) / 2.0);
	}
	let waited = a.jokers.iter().filter(|c| !c.core.face_down && c.is_joker(Joker::Invisible)).map(|c| c.ability.invis_rounds);
	p.put(waited.fold(0.0, f64::max).min(2.0) / 2.0);
	let share = |cards: &mut dyn Iterator<Item = &PlayingCard>| {
		let (played, n) = cards.fold((0.0, 0.0), |(played, n), c| (played + f64::from(u8::from(c.played_this_ante)), n + 1.0));
		played / f64::max(n, 1.0)
	};
	p.put(share(&mut a.deck.iter().chain(&a.hand.cards).chain(&a.discard).chain(&a.play)));
	p.put(share(&mut undrawn(g)));
	debug_assert_eq!(p.at, LAST);
	if let Some(kind) = g.history.last_tarot_planet {
		x[LAST + usize::from(identity(kind) - TAROTS)] = 1.0;
	}
	if let Some(v) = g.shop.voucher.filter(|_| g.shop.voucher_seen) {
		x[WAITS + v.index()] = 1.0;
	}
	if g.flow.phase == Phase::Pack {
		tell_shelf(g, &mut x[SHELF..PAST]);
	}
	tell_past(g, x);
	let hand = &a.hand.cards;
	let mut lay = |c: &PlayingCard, at: usize| {
		if let Some(r) = c.effective_rank() {
			x[at + 13 * c.suit as usize + usize::from(r.id()) - 2] += 0.5;
		}
	};
	hand.iter().filter(|c| !c.core.face_down).for_each(|c| lay(c, FACES));
	undrawn(g).chain(hand.iter().filter(|c| c.core.face_down)).for_each(|c| lay(c, FACES + 52));
}

/// What can be spent and what money brings, and what the run has seen that other numbers do not tell.
fn tell_past(g: &Game, x: &mut [f32; GLOBAL]) {
	let (r, s) = (&g.run, &g.shop);
	let mut p = Pen { x, at: PAST };
	p.put(((r.dollars - r.bankrupt_at) / 50.0).clamp(-1.0, 3.0));
	p.put(-r.bankrupt_at / 20.0);
	p.put(if g.setup.modifiers.no_interest { 0.0 } else { r.interest_amount / 2.0 });
	// What the reroll after the next one costs.
	let again = s.temp_reroll_cost.unwrap_or(s.base_reroll_cost) + s.reroll_cost_increase;
	p.put((if s.free_rerolls > 1.0 { 0.0 } else { again + f64::from(u8::from(s.free_rerolls <= 0.0)) }) / 10.0);
	p.put(g.hands.iter().map(|h| h.played).sum::<f64>().ln_1p() / 5.0);
	let most = g.hands.iter().map(|h| h.played).fold(0.0, f64::max);
	for h in HandType::ALL {
		p.put(((most - g.hands[h].played) / 10.0).min(2.0));
	}
	for planet in sim::data::ALL_PLANETS {
		p.put(u8::from(g.history.planets_used.contains(planet)));
	}
	p.put(u8::from(g.history.gros_michel_extinct));
	debug_assert_eq!(p.at, FACES);
}

/// What the shop still has on sale while a pack from it lies open: how much of it, and at what prices.
fn tell_shelf(g: &Game, x: &mut [f32]) {
	let a = &g.areas;
	let dollars = g.run.dollars - g.run.bankrupt_at;
	let costs = |joker: bool| {
		let some = a.shop_jokers.iter().filter(move |c| c.as_card().is_some_and(|c| c.joker().is_some()) == joker);
		some.map(|c| c.core().cost)
	};
	let least = |all: &mut dyn Iterator<Item = f64>| all.min_by(f64::total_cmp).unwrap_or(0.0) / 10.0;
	x[0] = costs(true).count() as f32 / 2.0;
	x[1] = least(&mut costs(true)) as f32;
	x[2] = (costs(true).fold(0.0, f64::max) / 10.0) as f32;
	x[3] = costs(true).filter(|&c| c <= dollars).count() as f32 / 2.0;
	x[4] = costs(false).count() as f32 / 2.0;
	x[5] = least(&mut costs(false)) as f32;
	x[6] = least(&mut a.shop_vouchers.iter().map(|c| c.core.cost)) as f32;
	x[7] = a.shop_boosters.len() as f32 / 2.0;
	x[8] = least(&mut a.shop_boosters.iter().map(|c| c.core.cost)) as f32;
}

/// The poker hand `hand` that a boss or a tag names.
fn tell_named(g: &Game, hand: HandType, x: &mut [f32; ITEM]) {
	let played: f64 = g.hands.iter().map(|h| h.played).sum::<f64>().max(1.0);
	x[NAMED + hand.index()] = 1.0;
	x[NAMED + HandType::ALL.len()] = ((g.hands[hand].level - 1.0) / 8.0) as f32;
	x[NAMED + HandType::ALL.len() + 1] = (g.hands[hand].played / played) as f32;
}

/// Where the round `g` stands before its move `turn`.
fn tell_round(g: &Game, turn: u32, x: &mut [f32]) {
	let need = (g.blind.chips - g.round.chips).max(1.0);
	x[0] = 1.0;
	x[1] = (g.round.hands_left / 4.0) as f32;
	x[2] = (g.round.discards_left / 4.0) as f32;
	x[3] = (need.log2() / 20.0) as f32;
	x[4] = (need / g.blind.chips.max(1.0)) as f32;
	x[5] = undrawn(g).count() as f32 / 52.0;
	x[6] = f32::from(u8::from(turn == 0));
	x[7] = g.areas.hand.cards.len() as f32 / 8.0;
	x[8] = turn as f32 / 8.0;
	let mut ranks = [0u8; 15];
	for c in g.areas.hand.cards.iter().filter(|c| !c.core.face_down) {
		for (k, s) in Suit::ALL.into_iter().enumerate() {
			x[9 + k] += f32::from(u8::from(c.is_suit(s, SuitTest::Flush, false))) / 8.0;
		}
		if let Some(r) = c.effective_rank() {
			ranks[usize::from(r.id())] += 1;
		}
	}
	for (k, n) in [2, 3, 4].into_iter().enumerate() {
		x[13 + k] = ranks.iter().filter(|&&r| r >= n).count() as f32 / 2.0;
	}
}

/// A joker that can go for another one.
struct Sale {
	joker: u8,
	token: usize,
	/// What the build promises without it (see [`Power::promise`]).
	left: f32,
	/// What can be spent then, and whether there is room for a joker.
	budget: f64,
	room: bool,
}

/// The one of the `sales` that costs the build the least.
fn least<'a>(sales: impl Iterator<Item = &'a Sale>) -> Option<&'a Sale> {
	sales.reduce(|a, b| if b.left > a.left { b } else { a })
}

/// The state of play at a strategic decision, from which its view is built.
struct Scene<'a> {
	/// Whether to leave out what acts would change (see [`Run::plain`]).
	plain: bool,
	g: &'a Game,
	player: &'a Player,
	luck: &'a PseudoRandom,
	now: Power,
	t: Typical,
	/// The round at play, whose blind counts as it stands, and the chance to clear it as rated at once.
	round: Option<(&'a InRound, f32)>,
	/// The hand positions that score in the best-rated play, and whether it clears the blind.
	lead: Option<(u32, bool)>,
	close: bool,
	/// Where games do not count, what draws the one target set of a consumable that is shown beside the best; else all are.
	draw: Option<u64>,
}

impl Scene<'_> {
	/// The effect of `act`, which the game takes: always the money, and the build's power where the outcome is certain.
	fn effect(&self, act: Act, cost: f64, certain: bool, desk: &mut Desk, x: &mut [f32]) {
		if self.plain {
			return;
		}
		x[0] = 1.0;
		if !certain || self.outcome(act, desk, x).is_none() {
			self.money(self.g.run.dollars - cost, x);
		}
	}

	/// The hand positions in `after`, what `act` led to in a round, of the cards it changed or added; all of them if plays
	/// without those can score otherwise than before, too.
	fn touched(&self, act: Act, after: &Game) -> u32 {
		let (index, targets) = match act {
			Act::Game(Action::UseConsumable { index, targets }) if targets.len() > 0 => (index, targets),
			Act::Copy { index, from, .. } => (index, CardMask::from_bits(1 << from)),
			// A level raised and money made count for any play.
			_ => return u32::MAX,
		};
		let g = self.g;
		let counts = |c: &Card| COUNT_HELD.iter().chain(&COUNT_DECK).chain(&[Joker::FortuneTeller]).any(|&j| c.is_joker(j));
		let steel = |c: &PlayingCard| c.enhancement == Enhancement::Steel;
		let used = g.areas.consumables[usize::from(index)].kind;
		let (before, hand) = (&g.areas.hand.cards, &after.areas.hand.cards);
		// Some jokers count the cards that come to the deck or leave it.
		let others = used == Kind::Tarot(Tarot::Chariot) || before.len() != hand.len();
		if others || g.areas.jokers.iter().any(counts) || before.iter().any(steel) {
			return u32::MAX;
		}
		let same = |c: &PlayingCard| before.iter().position(|b| b.core.id == c.core.id).is_some_and(|i| !targets.contains(i));
		(0..hand.len().min(CardMask::CAPACITY)).filter(|&i| !same(&hand[i])).fold(0, |m, i| m | 1 << i)
	}

	/// What `act` leads to: the money and the build's power. Nothing if the game refuses it, or if it ends the round or has
	/// cards drawn, which leaves more to chance. Where that has a say otherwise it is not the chance the run will meet.
	fn outcome(&self, act: Act, desk: &mut Desk, x: &mut [f32]) -> Option<Power> {
		let mut trial = desk.trial.take().unwrap_or_else(|| self.g.clone());
		trial.clone_from(self.g);
		trial.rng.clone_from(self.luck);
		// The cards a larger hand has drawn at once are the next ones of the run, which nobody has seen.
		let drawn = |g: &Game| g.areas.deck.len() != self.g.areas.deck.len();
		let goes_on = |g: &Game| self.round.is_none() || g.flow.phase == Phase::Round && !drawn(g);
		let then = (act.take(&mut trial).is_ok() && goes_on(&trial)).then(|| {
			let ids = |g: &Game| g.areas.jokers.iter().map(|c| c.core.id).collect::<Vec<_>>();
			let before = ids(self.g);
			if ids(&trial) != before {
				arrange(&mut trial, &before, desk);
			}
			let (mut then, _) = power(&trial, self.player, desk, self.luck);
			if let Some((round, now)) = self.round {
				lay_out(&mut trial);
				let part = (!self.close && now < 1.0).then(|| self.touched(act, &trial));
				let chance = if round.clears(&trial, part, &mut desk.work) {
					1.0
				} else if self.close || now >= 1.0 {
					round.chance(&trial, self.player, &mut desk.work)
				} else {
					now
				};
				then.ahead[0] = self.now.ahead[0] + chance - now;
			}
			x[1] = 1.0;
			for k in 0..LEVELS {
				x[2 + k] = ((then.levels[k] - self.now.levels[k]) / 2.0).clamp(-2.0, 2.0);
			}
			for k in 0..AHEAD {
				x[2 + LEVELS + k] = then.ahead[k] - self.now.ahead[k];
			}
			self.money(trial.run.dollars, x);
			then
		});
		desk.trial = Some(trial);
		then
	}

	/// The money an action leaves.
	fn money(&self, dollars: f64, x: &mut [f32]) {
		let money = &mut x[2 + LEVELS + AHEAD..];
		money[0] = (dollars / 20.0).clamp(-1.0, 3.0) as f32;
		money[1] = ((dollars - self.g.run.dollars) / 10.0).clamp(-3.0, 3.0) as f32;
		money[2] = ((dollars / 5.0).floor() / 5.0).clamp(0.0, 2.0) as f32;
	}

	/// What taking the joker on sale for `cost` or in a pack by `then` leads to: beside the jokers held, or else, with no room
	/// for it or too little money, in place of the one of the `sales` that make way for it which is missed the least. One
	/// that is `negative` needs no room. Returns the act and its slot, if there is a way.
	fn joker(
		&self,
		then: Action,
		cost: f64,
		negative: bool,
		sales: &[Sale],
		desk: &mut Desk,
		x: &mut [f32; ITEM],
	) -> Option<(usize, Act)> {
		let (slot, act) = if self.g.check(then).is_ok() {
			(0, Act::Game(then))
		} else {
			let makes_way = |s: &&Sale| (negative || s.room) && (cost <= 0.0 || cost <= s.budget);
			(1, Act::Swap { joker: least(sales.iter().filter(makes_way))?.joker, then })
		};
		if !self.plain {
			let x = &mut x[side(slot)];
			self.outcome(act, desk, x)?;
			x[0] = 1.0;
		}
		Some((slot, act))
	}
}

fn side(slot: usize) -> std::ops::Range<usize> {
	let at = TOLD + slot * EFFECT;
	at..at + EFFECT
}

/// A decision as a network is shown it, without the game behind it.
pub struct Glimpse {
	pub view: View,
	/// The blind the run faces, the last one if it is won.
	pub place: usize,
	pub came: (usize, u16),
	/// Whether the run is over, and won.
	pub over: Option<bool>,
	/// Its part in the mean of all that chance might have brought; what is missing to 1 is that of what really came.
	pub share: f32,
}

/// How often to deal again what chance brings: the cards a round draws, and shops, packs and bosses.
#[derive(Clone, Copy, Default)]
pub struct Again {
	pub cards: usize,
	pub shops: usize,
}

/// One run played to its next decision.
pub struct Run {
	pub game: Game,
	/// Counts the run's random choices that are the agent's own (assumed deals), so that they never repeat.
	seed: u64,
	turn: u64,
	pub view: View,
	/// Whether the run is over, and won.
	pub over: Option<bool>,
	/// Decisions taken.
	pub decisions: u32,
	/// The way this decision was come to (see [`WAYS`]) and the identity of the token acted on.
	pub came: (usize, u16),
	/// Inputs of the in-round estimates, blind by blind, with whether it was cleared and the hands left over.
	pub rounds: Vec<(Vec<Row>, bool, f32)>,
	pub record: bool,
	/// Whether to stop after every blind, even with nothing to decide: what the run is worth there tells the decisions before
	/// the blind apart from the luck in it.
	pub pause: bool,
	/// Whether views only say what is on the table, not what acting on it would change: that takes most of the work.
	pub plain: bool,
	/// Whether to work out what the blind at play comes to after a consumable is used, not only whether that clears it at
	/// once: it takes as long as a decision, and wins more. Where the blind is in danger (see [`OPEN`]) it is done anyhow.
	pub close: bool,
	/// On how many deals of what is hidden to follow up the moves of a round, but for those far behind (see [`Player::foresee`]).
	pub deals: usize,
	/// Whether only the round at play, or else the next, is played out. What comes after it is told plainly: nobody chooses there.
	pub once: bool,
	memo: Memo,
	/// The round at play.
	round: Option<InRound>,
	/// Whether one has come to its end since the last decision.
	pub fought: bool,
	/// How often what the step at hand brings is dealt again, and the decisions other deals would have led to: against them it
	/// shows what of the change was luck.
	again: Again,
	pub others: Vec<Glimpse>,
}

const LONGEST_RUN: u32 = 1500;

impl Run {
	pub fn new(game: Game, seed: u64) -> Run {
		Run {
			game,
			seed,
			turn: 0,
			view: View::new(),
			over: None,
			decisions: 0,
			came: (0, NOBODY),
			rounds: Vec::new(),
			record: false,
			pause: false,
			plain: false,
			close: false,
			deals: 0,
			once: false,
			memo: Memo::default(),
			round: None,
			fought: false,
			again: Again::default(),
			others: Vec::new(),
		}
	}

	pub fn glimpse(self, share: f32) -> Glimpse {
		Glimpse {
			place: if self.over == Some(true) { PLACES - 1 } else { place(&self.game) },
			came: self.came,
			over: self.over,
			view: self.view,
			share,
		}
	}

	/// The run with all that is hidden dealt anew by `seed`. Its views are plain ones.
	fn dealt_anew(&self, seed: u64) -> Run {
		let mut game = self.game.clone();
		renumber(&mut game);
		redeal(&mut game, &format!("branch{seed:x}"));
		let mut run = Run::new(game, seed);
		(run.pause, run.plain) = (self.pause, true);
		(run.came, run.fought) = (self.came, self.fought);
		run.round = self.round.as_ref().map(InRound::without_rows);
		run
	}

	/// The seed of the `k`th other deal at this decision. The run's own choices stay what they are without other deals.
	fn other(&self, k: u64) -> u64 {
		splitmix64(splitmix64(self.seed ^ splitmix64(!u64::from(self.decisions))) ^ splitmix64(k))
	}

	/// A copy of the run after the action `index`, with all that is hidden dealt anew before: the `k`th of the other deals, which
	/// are the same for all actions. Only the round at play, or else the next, is to be played out.
	pub fn branch(&self, index: usize, k: u64, player: &Player, desk: &mut Desk) -> Run {
		let mut run = self.dealt_anew(self.other(k));
		(run.pause, run.plain, run.once) = (true, false, true);
		(run.close, run.deals) = (self.close, self.deals);
		run.memo = self.memo.clone();
		let (act, came) = self.chosen(index);
		(run.came, run.fought) = (came, false);
		run.apply(act, desk);
		run.advance(player, desk);
		run
	}

	/// How often to deal again what the `act` leads to, where chance decides that: the cards of a round, a new shop, a pack,
	/// a boss.
	fn deals(&self, act: Act) -> usize {
		match act {
			Act::Game(Action::CashOut | Action::Reroll | Action::OpenBooster(_) | Action::RerollBoss) => self.again.shops,
			Act::Game(Action::SkipBlind) => {
				let b = &self.game.blind_select;
				let tag = b.on_deck.and_then(|slot| b.skip_tags.of(slot));
				let draws = matches!(
					tag,
					Some(
						TagKind::Boss
							| TagKind::Standard
							| TagKind::Charm | TagKind::Meteor
							| TagKind::Buffoon
							| TagKind::Ethereal
							| TagKind::TopUp
					)
				);
				if draws { self.again.shops } else { 0 }
			}
			// Nothing is drawn after a play that clears the blind.
			Act::Move(m) if m.play && m.clear >= 1.0 => 0,
			Act::Move(_) | Act::Game(Action::SelectBlind) => self.again.cards,
			_ => 0,
		}
	}

	/// Takes the `act`, the one chosen or the only one there is, and adds the decisions it would have led to on other deals.
	/// These share the part that is left to what really comes evenly with it.
	fn take(&mut self, act: Act, player: &Player, desk: &mut Desk) {
		let (n, first) = (self.deals(act), self.others.len() as u64);
		let share = (1.0 - self.others.iter().map(|g| g.share).sum::<f32>()) / (n + 1) as f32;
		for k in first..first + n as u64 {
			let mut run = self.dealt_anew(self.other(k));
			// Their builds are the same but for what the act changes.
			run.memo = std::mem::take(&mut self.memo);
			run.apply(act, desk);
			run.advance(player, desk);
			self.memo = std::mem::take(&mut run.memo);
			self.others.push(run.glimpse(share));
		}
		self.apply(act, desk);
	}

	fn next_seed(&mut self) -> u64 {
		self.turn += 1;
		splitmix64(self.seed ^ splitmix64(self.turn))
	}

	/// Takes the action `index`, one the view offers, and goes on to the next decision. What chance brings on the way is dealt
	/// `again`.
	pub fn act(&mut self, index: usize, again: Again, player: &Player, desk: &mut Desk) {
		self.others.clear();
		if self.over.is_some() {
			// The run ended before its first decision.
			return;
		}
		self.again = again;
		let (act, came) = self.chosen(index);
		self.decisions += 1;
		self.fought = false;
		self.came = came;
		self.take(act, player, desk);
		self.advance(player, desk);
	}

	/// The act offered as `index`, and the way that leads to the decision after it (see [`Run::came`]).
	fn chosen(&self, index: usize) -> (Act, (usize, u16)) {
		let offered = self.view.acts.iter().find(|&&(i, _)| usize::from(i) == index);
		let &(_, act) = offered.expect("an offered action");
		let came = match index.checked_sub(VERBS) {
			None => (1 + phase_index(&self.game) * VERBS + index, NOBODY),
			Some(k) => {
				let token = &self.view.tokens[k / 2];
				(1 + 4 * VERBS + 2 * usize::from(token.area) + k % 2, token.id)
			}
		};
		(act, came)
	}

	/// Makes the move `m` of the round in play.
	fn make(&mut self, m: &Move, desk: &mut Desk) {
		let Some(round) = &mut self.round else { return };
		if !round.make(&mut self.game, m, &mut desk.work) {
			// An offered action the game refuses would be offered again forever.
			self.over = Some(false);
		}
		self.settle();
	}

	/// Settles the blind if the round in play is over: by a move, or by a sale that has the boss ask for less.
	fn settle(&mut self) {
		if self.over.is_none() && self.game.flow.phase == Phase::Round {
			return;
		}
		let Some(round) = self.round.take() else { return };
		let cleared = self.over.is_none() && self.game.flow.phase != Phase::GameOver;
		if let Some(rows) = round.rows {
			self.rounds.push((rows, cleared, self.game.round.hands_left as f32));
		}
		self.fought = true;
		self.plain |= self.once;
		if !cleared {
			self.over = Some(false);
		}
	}

	fn apply(&mut self, act: Act, desk: &mut Desk) {
		if let Act::Move(m) = act {
			return self.make(&m, desk);
		}
		if let Some(round) = &mut self.round {
			round.forget();
		}
		let jokers = |g: &Game| g.areas.jokers.iter().map(|c| c.core.id).collect::<Vec<_>>();
		let before = jokers(&self.game);
		// Those that copy others copy what acts now.
		let acts = act.acting(&self.game);
		let posed = pose(&mut self.game, &acts).is_some();
		let done = act.take(&mut self.game);
		debug_assert!(done.is_ok(), "{act:?}: {done:?}");
		if done.is_err() {
			// An offered action the game refuses would be offered again forever.
			self.over = Some(false);
		}
		// Where the boss has turned and shuffled them nobody can tell any more which is which.
		if posed && !self.game.areas.jokers.iter().any(|c| c.core.face_down) {
			put_in_order(&mut self.game, &before);
		}
		if jokers(&self.game) != before {
			arrange(&mut self.game, &before, desk);
		}
		self.settle();
	}

	/// Against Verdant Leaf, sells the joker it takes to end the debuff of all cards, if that helps.
	fn shed(&mut self, player: &Player, desk: &mut Desk) {
		if let Some(sale) = self.leaf_sale(player, desk) {
			let _ = self.game.step(sale);
		}
	}

	fn leaf_sale(&self, player: &Player, desk: &mut Desk) -> Option<Action> {
		let g = &self.game;
		if !g.blind.active(BlindKind::FinalLeaf) {
			return None;
		}
		let luck = PseudoRandom::new_untraced("look");
		let (_, sale, _) = against(g, BlindKind::FinalLeaf, 0, &upcoming(g), player, desk, &luck, &|_| None);
		sale.map(|k| Action::SellJoker(k as u8))
	}

	/// Plays on to the next decision that offers a choice, or to the end of the run.
	pub fn advance(&mut self, player: &Player, desk: &mut Desk) {
		while self.over.is_none() {
			if self.game.is_terminal() || self.decisions > LONGEST_RUN {
				self.over = Some(self.game.run_won());
				return;
			}
			match self.game.flow.phase {
				Phase::RoundEval => self.take(Act::Game(Action::CashOut), player, desk),
				Phase::Round if self.round.is_none() => {
					self.shed(player, desk);
					arrange(&mut self.game, &[], desk);
					self.round = Some(InRound::new(self.next_seed(), self.record));
				}
				_ => {
					if self.round.is_some() {
						lay_out(&mut self.game);
					}
					self.look(player, desk);
					match self.view.acts[..] {
						[] => self.over = Some(false),
						[(_, only)] if !(self.pause && self.fought) => self.take(only, player, desk),
						_ => return,
					}
				}
			}
		}
	}

	/// Builds the view of the decision at hand.
	fn look(&mut self, player: &Player, desk: &mut Desk) {
		let mut copy = None;
		let g = assumed(&self.game, &mut copy, "look");
		let luck = PseudoRandom::new_untraced("look");
		desk.memo = std::mem::take(&mut self.memo);
		if !self.plain {
			desk.memo.turn();
		}
		let (mut now, t) = power(g, player, desk, &luck);
		// Who chooses the moves is shown those worth a look, and knows the blind by where the round stands.
		let (moves, rated) = match &mut self.round {
			Some(round) if g.flow.phase == Phase::Round => {
				let [plays, discards] = if self.close { ALL } else { SOME };
				round.options(g, player, &mut desk.work, plays, discards, self.deals)
			}
			_ => (Vec::new(), 0.0),
		};
		if let Some(best) = moves.first() {
			now.ahead[0] = best.m.clear;
		}
		let plain = self.plain;
		let scene = Scene {
			plain,
			g,
			player,
			luck: &luck,
			now,
			t,
			round: self.round.as_ref().map(|round| (round, rated)),
			lead: moves.iter().find(|c| c.m.play).map(|c| (c.m.core, c.m.clear >= 1.0)),
			close: self.close || rated < OPEN,
			draw: (!self.close).then(|| splitmix64(!self.other(0))),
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
			_ => {}
		}
		if phase == Phase::Shop && legal(Action::Reroll) {
			view.acts.push((1, Act::Game(Action::Reroll)));
		}

		// Jokers: sell. Outside the shop only where it can matter at once.
		let makes_joker = |c: &AnyCard| {
			matches!(
				c.as_card().map(|c| c.kind),
				Some(Kind::Tarot(Tarot::Judgement) | Kind::Spectral(Spectral::Soul | Spectral::Wraith))
			)
		};
		// Where the pack cannot be skipped and no card of it be picked, room for Ankh can be the way out.
		let ankh = |c: &AnyCard| c.as_card().is_some_and(|c| c.kind == Kind::Spectral(Spectral::Ankh));
		let stranded = || {
			let cards = &g.areas.pack_cards;
			!legal(Action::SkipPack) && cards.iter().any(ankh) && !(0..cards.len()).any(|i| legal(bare_pick(i)))
		};
		let buffoon = phase == Phase::Pack
			&& (g.pack.open.is_some_and(|p| p.kind == PackKind::Buffoon) || g.areas.pack_cards.iter().any(makes_joker) || stranded());
		let n = g.areas.jokers.len();
		// Every card sold adds to what Campfire multiplies by, which can save a round in danger.
		let burns = phase == Phase::Round && rated < OPEN && g.areas.jokers.iter().any(|c| c.is_active_joker(Joker::Campfire));
		let slots = g.areas.limits.jokers.limit;
		let full = n as f64 >= slots;
		let negative = |c: &Card| c.core.edition == Some(Edition::Negative);
		let mut sales: Vec<Sale> = Vec::new();
		for (i, c) in g.areas.jokers.iter().enumerate() {
			let mut x = [0.0; ITEM];
			if c.core.face_down {
				x[9] = 1.0;
				let _ = add(view, NOBODY, Place::Joker, x);
				continue;
			}
			describe(c, dollars, &mut x);
			x[21] = i as f32 / n as f32;
			let sell = Action::SellJoker(i as u8);
			// Where a play wins the round as it stands, what costs rent then or comes to its end can go before.
			let won = scene.lead.is_some_and(|lead| lead.1);
			let due = phase == Phase::Round && (won && passes(c) || burns && !c.is_active_joker(Joker::Campfire));
			let can = match phase {
				Phase::Shop => true,
				Phase::Pack => buffoon,
				Phase::Round => due || c.is_active_joker(Joker::Luchador),
				_ => false,
			};
			let can = can && legal(sell);
			// A ready Invisible Joker leaves a copy of a random one of the others.
			let random = n > 1 && c.is_active_joker(Joker::Invisible) && c.ability.invis_rounds >= 2.0;
			// Any will do for a swap where nothing is said of what that brings.
			let mut left = (plain && !random).then_some(0.0);
			if can && !plain {
				let x = &mut x[side(1)];
				x[0] = 1.0;
				// Joker Stencil gains by a sale with room for more jokers, too, and what the build does without can go for its price.
				if phase != Phase::Round && !random {
					left = scene.outcome(Act::Game(sell), desk, x).map(|left| left.promise());
				}
				let told = left.is_some() || due && !random && scene.outcome(Act::Game(sell), desk, x).is_some();
				if !told {
					scene.money(g.run.dollars + c.core.sell_cost, x);
				}
			}
			if let Some(k) = add(view, identity(c.kind), Place::Joker, x)
				&& can
			{
				offer(view, k, 1, Act::Game(sell));
				// The slot of a negative joker goes with it, and so does the credit of Credit Card.
				let credit = if c.is_active_joker(Joker::CreditCard) { 20.0 } else { 0.0 };
				sales.extend(left.map(|left| Sale {
					joker: i as u8,
					token: k,
					left,
					budget: dollars + c.core.sell_cost - credit,
					room: n as f64 - 1.0 < slots - f64::from(u8::from(negative(c))),
				}));
			}
		}
		// The joker whose sale costs the build the least, where one has to go before another comes.
		let weakest = least(sales.iter().filter(|s| full && s.room));
		if let Some(s) = weakest.filter(|_| !plain) {
			view.tokens[s.token].x[WEAKEST] = 1.0;
		}
		let weakest = weakest.map(|s| s.joker);

		// What a consumable bought or sold changes for the build: some jokers count the money, Campfire the cards sold, and
		// Observatory the planets held.
		let active = |j: Joker| g.areas.jokers.iter().any(|c| c.is_active_joker(j));
		let (rich, burning) = (active(Joker::Bull) || active(Joker::Bootstraps), active(Joker::Campfire));
		let observatory = g.history.used_vouchers.contains(Voucher::Observatory);
		let counts = |kind: Kind| rich || observatory && matches!(kind, Kind::Planet(_));

		let cramped = cramped(g);
		for (i, c) in g.areas.consumables.iter().enumerate() {
			let mut x = [0.0; ITEM];
			describe(c, dollars, &mut x);
			let use_ = Action::UseConsumable {
				index: i as u8,
				targets: CardMask::EMPTY,
			};
			let sell = Action::SellConsumable(i as u8);
			let can_use = matches!(phase, Phase::Shop | Phase::Pack | Phase::Round) && !takes_cards(c.kind) && legal(use_);
			let makes_way = cramped && c.core.edition != Some(Edition::Negative);
			let can_sell = (phase == Phase::Shop || makes_way || burns) && legal(sell);
			if can_use {
				let cost = takes(c.kind, g.run.dollars);
				scene.effect(Act::Game(use_), cost, settled(c.kind), desk, &mut x[side(0)]);
			}
			if can_sell {
				scene.effect(Act::Game(sell), -c.core.sell_cost, burning || counts(c.kind), desk, &mut x[side(1)]);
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
				if let Some(card) = c.as_card().filter(|c| c.joker().is_some()) {
					let act = scene.joker(buy, cost, negative(card), &sales, desk, &mut x);
					if let Some((k, (slot, act))) = add(view, identity(card.kind), Place::Shop, x).zip(act) {
						offer(view, k, slot, act);
					}
					continue;
				}
				let (id, consumable) = match c {
					AnyCard::Card(card) => (identity(card.kind), card.kind.is_consumable()),
					AnyCard::Playing(card) => {
						draw_face(card, 1.0, &mut x[PLAIN..PLAIN + FACE]);
						(PLAYING, false)
					}
				};
				let can_buy = legal(buy);
				let can_use = consumable && legal(at_once);
				if can_buy {
					let told = !consumable || c.as_card().is_some_and(|c| counts(c.kind));
					scene.effect(Act::Game(buy), cost, told, desk, &mut x[side(0)]);
				}
				if can_use {
					let left = g.run.dollars - cost;
					let (more, settled) = c.as_card().map_or((0.0, false), |c| (takes(c.kind, left), settled(c.kind)));
					scene.effect(Act::Game(at_once), cost + more, settled, desk, &mut x[side(1)]);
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
					scene.effect(Act::Game(redeem), c.core.cost, true, desk, &mut x[side(0)]);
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
					scene.effect(Act::Game(open), c.core.cost, false, desk, &mut x[side(0)]);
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
				if let Some(card) = c.as_card().filter(|c| c.joker().is_some()) {
					let act = scene.joker(pick, 0.0, negative(card), &sales, desk, &mut x);
					if let Some((k, (slot, act))) = add(view, identity(card.kind), Place::Pack, x).zip(act) {
						offer(view, k, slot, act);
					}
					continue;
				}
				let (id, cost, settled) = match c {
					AnyCard::Card(card) => (identity(card.kind), takes(card.kind, g.run.dollars), settled(card.kind)),
					AnyCard::Playing(card) => {
						draw_face(card, 1.0, &mut x[PLAIN..PLAIN + FACE]);
						(PLAYING, 0.0, true)
					}
				};
				let aimed = c.as_card().is_some_and(|c| takes_cards(c.kind));
				let can = !aimed && legal(pick);
				if can {
					scene.effect(Act::Game(pick), cost, settled, desk, &mut x[side(0)]);
				}
				// The joker it makes needs room.
				let swap = weakest.filter(|_| !can && makes_joker(c)).map(|joker| Act::Swap { joker, then: pick });
				if let Some((Act::Swap { joker, .. }, card)) = swap.zip(c.as_card()) {
					let sold = g.areas.jokers[usize::from(joker)].core.sell_cost;
					let cost = takes(card.kind, g.run.dollars + sold) - sold;
					scene.effect(Act::Game(pick), cost, false, desk, &mut x[side(1)]);
				}
				let Some(k) = add(view, id, Place::Pack, x) else {
					continue;
				};
				if can {
					offer(view, k, 0, Act::Game(pick));
				}
				if let Some(act) = swap {
					offer(view, k, 1, act);
				}
			}
			for (i, c) in g.areas.pack_cards.iter().enumerate() {
				if let Some(card) = c.as_card()
					&& takes_cards(card.kind)
				{
					aim(&scene, card.kind, true, i as u8, view, desk);
				}
			}
		}
		let spoils = (phase == Phase::Round && self.round.is_some()).then(|| Spoils::new(g));
		for (c, spoils) in moves.iter().zip(spoils.iter().cycle()) {
			let area = if c.m.play { Place::Play } else { Place::Discard };
			let mut x = tell_move(g, c, &moves[0]);
			tell_rest(g, spoils, &c.m, &mut x);
			if let Some(k) = add(view, MOVES + c.m.hand as u16, area, x) {
				offer(view, k, 0, Act::Move(c.m));
			}
		}
		// What is held changes cards in hand at any time: in a round, or while a pack lies open.
		if matches!(phase, Phase::Round | Phase::Pack) {
			for (i, c) in g.areas.consumables.iter().enumerate() {
				if takes_cards(c.kind) {
					aim(&scene, c.kind, false, i as u8, view, desk);
				}
			}
		}

		// The boss to come, and the tags of the blinds before it, some of which can be worth the blind.
		let boss = g.blind_select.boss;
		let mut x = [0.0; ITEM];
		x[13] = (boss.def().mult / 4.0) as f32;
		let named = match boss {
			BlindKind::Ox => Some(g.round.most_played_hand),
			BlindKind::Mouth => g.blind.only_hand.filter(|_| g.blind.kind == Some(boss)),
			_ => None,
		};
		if let Some(hand) = named {
			tell_named(g, hand, &mut x);
		}
		let reroll = Action::RerollBoss;
		let can = phase == Phase::BlindSelect && legal(reroll);
		if can {
			scene.effect(Act::Game(reroll), 10.0, false, desk, &mut x[side(0)]);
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
			if let Some(hand) = g.tags.orbital(g.run.ante, slot).filter(|_| tag == TagKind::Orbital) {
				tell_named(g, hand, &mut x);
			}
			let can = phase == Phase::BlindSelect && g.blind_select.on_deck == Some(slot);
			if can {
				// Here and not among what the action changes: the gate that decides on skips reads nothing else.
				x[11] = (pays(g, tag) / 10.0) as f32;
			}
			if let Some(k) = add(view, TAGS + tag.index() as u16, Place::Tag, x)
				&& can
			{
				offer(view, k, 0, Act::Game(Action::SkipBlind));
			}
		}
		survey(&scene, &mut view.global);
		tell_cards(g, spoils.as_ref(), &mut view.global[CARDS..ASKED]);
		tell_asked(g, &mut view.global);
		if let Some(round) = self.round.as_ref().filter(|_| phase == Phase::Round) {
			tell_round(g, round.turn, &mut view.global[SPARE..CARDS]);
		}
		if phase == Phase::Pack {
			withhold(g, view);
		}
		self.memo = std::mem::take(&mut desk.memo);
	}

	/// Has every build looked at anew, as another estimate asks for.
	pub fn forget(&mut self) {
		self.memo = Memo::default();
	}
}

/// Takes back the acts of the `view` after which the pack that lies open in `g` could not be left any more, unless all of them
/// are such. What they would have been done with stays on the table. Where chance has a say in it, as with the joker Ankh keeps,
/// those stay that leave a way out most often.
fn withhold(g: &Game, view: &mut View) {
	// No card destroys more than five of the hand.
	if g.areas.hand.cards.len() > 5 {
		return;
	}
	let mut g = g.clone();
	// Chance counts only once the hand is gone.
	let tries = if g.areas.hand.cards.is_empty() { 16 } else { 1 };
	let mut ways = vec![0; view.acts.len()];
	for k in 0..tries {
		// Not the chance the run will meet.
		g.rng = PseudoRandom::new_untraced(&format!("way{k}"));
		for (n, &(_, act)) in ways.iter_mut().zip(&view.acts) {
			*n += usize::from(leads_out(&g, act));
		}
	}
	let most = ways.iter().copied().max().unwrap_or(0);
	if most == 0 {
		return;
	}
	let View { tokens, acts, .. } = view;
	let mut ways = ways.into_iter();
	acts.retain(|&(index, _)| {
		let kept = ways.next() == Some(most);
		if !kept {
			// It is on a token: the one verb there is with a pack open is to skip it.
			let k = usize::from(index) - VERBS;
			tokens[k / 2].x[side(k % 2)].fill(0.0);
		}
		kept
	});
}

/// To pick the card `index` of a pack with no cards in hand.
fn bare_pick(index: usize) -> Action {
	Action::PickPackCard {
		index: index as u8,
		targets: CardMask::EMPTY,
	}
}

/// Whether the pack that lies open in `g` can still be left after `act`.
fn leads_out(g: &Game, act: Act) -> bool {
	let picks = match act {
		Act::Game(Action::SkipPack) => return true,
		Act::Game(action) | Act::Swap { then: action, .. } => matches!(action, Action::PickPackCard { .. }),
		Act::Copy { pack, .. } => pack,
		Act::Move(_) => false,
	};
	// The last pick closes the pack.
	if picks && g.pack.choices.is_none_or(|n| n <= 1) {
		return true;
	}
	let mut after = g.clone();
	act.take(&mut after).is_ok() && can_leave(&after)
}

/// Whether the pack that lies open in `g` can be left. If it cannot be skipped there are no cards in hand, and none are drawn
/// before it closes: the picks left must go to cards that ask for none, for which a joker or a consumable may have to be sold.
fn can_leave(g: &Game) -> bool {
	if g.check(Action::SkipPack).is_ok() {
		return true;
	}
	let a = &g.areas;
	let makes_way = |c: &Card| c.core.edition != Some(Edition::Negative);
	let crowded = !a.joker_room() && a.pack_cards.iter().filter_map(CardLike::as_card).any(|c| needs_joker_room(c.kind));
	let picks = (0..a.pack_cards.len()).map(bare_pick);
	let jokers = a.jokers.iter().enumerate().filter(|(_, c)| crowded && makes_way(c));
	let cramped = cramped(g);
	let consumables = a.consumables.iter().enumerate().filter(|(_, c)| cramped && makes_way(c));
	picks
		.chain(jokers.map(|(i, _)| Action::SellJoker(i as u8)))
		.chain(consumables.map(|(i, _)| Action::SellConsumable(i as u8)))
		.any(|action| g.check(action).is_ok() && leads_out(g, Act::Game(action)))
}

/// Whether a consumable of `kind` can only be used with room for another joker.
fn needs_joker_room(kind: Kind) -> bool {
	matches!(
		kind,
		Kind::Tarot(Tarot::Judgement) | Kind::Spectral(Spectral::Soul | Spectral::Wraith | Spectral::Ankh)
	)
}

/// Whether the joker `c` costs rent at the end of the round, or is of no use after it.
fn passes(c: &Card) -> bool {
	let a = &c.ability;
	let over = match c.joker() {
		Some(Joker::Popcorn) => a.mult <= 4.0,
		Some(Joker::IceCream) => a.chips <= 5.0,
		Some(Joker::Selzer | Joker::TurtleBean) => a.extra <= 1.0,
		_ => false,
	};
	over || a.rental || matches!(a.sticker, Some(Sticker::Perishable { tally }) if tally <= 1.0)
}

/// Whether there is less room for consumables than what lies on the table may make: seals held or to be thrown away and jokers
/// in a round, cards of a pack that lies open.
fn cramped(g: &Game) -> bool {
	let a = &g.areas;
	let room = (a.limits.consumables.limit - a.consumables.len() as f64).max(0.0);
	let any = |j: Joker| a.jokers.iter().any(|c| c.is_active_joker(j));
	match g.flow.phase {
		Phase::Round => {
			let sealed = |s: Seal| {
				let live = a.hand.cards.iter().filter(|c| !c.core.face_down && !c.core.debuff && c.seal == Some(s));
				live.count() as f64
			};
			let blue = sealed(Seal::Blue) * if any(Joker::Mime) { 2.0 } else { 1.0 };
			let purple = if g.round.discards_left > 0.0 { sealed(Seal::Purple) } else { 0.0 };
			let makes = [Joker::J8Ball, Joker::Vagabond, Joker::Superposition, Joker::Seance, Joker::SixthSense];
			blue.max(purple) > room || room < 1.0 && makes.into_iter().any(any)
		}
		Phase::Pack => a.pack_cards.iter().filter_map(CardLike::as_card).any(|c| match c.kind {
			Kind::Tarot(Tarot::Emperor | Tarot::HighPriestess) => room < 2.0,
			Kind::Tarot(Tarot::Fool) => room < 1.0,
			_ => false,
		}),
		_ => false,
	}
}

/// Whether what a consumable of `kind`, used on no cards, does is certain: it raises hand levels, or brings money.
fn settled(kind: Kind) -> bool {
	matches!(
		kind,
		Kind::Planet(_) | Kind::Spectral(Spectral::BlackHole) | Kind::Tarot(Tarot::Hermit | Tarot::Temperance)
	)
}

/// The money that using a consumable of `kind` takes from a player with `dollars`, where the rest of what it does is up to
/// chance.
fn takes(kind: Kind, dollars: f64) -> f64 {
	match kind {
		Kind::Spectral(Spectral::Wraith) => dollars,
		Kind::Spectral(Spectral::Immolate) => -20.0,
		_ => 0.0,
	}
}

/// The targets `all` with the cards the boss holds on to among them, `forced`, each in place of another.
fn with_forced(all: Vec<Target>, forced: CardMask) -> Vec<Target> {
	let mut out: Vec<Target> = Vec::with_capacity(all.len());
	let mut add = |target: Target| {
		if !out.contains(&target) {
			out.push(target);
		}
	};
	for target in all {
		match target {
			Target::Cards(set) => {
				let mut free = set.bits() & !forced.bits();
				for _ in 0..(forced.bits() & !set.bits()).count_ones() {
					free &= free.wrapping_sub(1);
				}
				add(Target::Cards(CardMask::from_bits(free | forced.bits())));
			}
			Target::Copy { from, to } => match forced.indices().next() {
				Some(held) if held != from && held != to => {
					add(Target::Copy { from: held, to });
					add(Target::Copy { from, to: held });
				}
				_ => add(target),
			},
		}
	}
	out
}

/// Using the consumable at `index` on `target`, and all the hand positions that takes; from the `pack` that lies open if so.
fn using(target: &Target, pack: bool, index: u8) -> (Act, Action) {
	let on = |targets: CardMask| match pack {
		true => Action::PickPackCard { index, targets },
		false => Action::UseConsumable { index, targets },
	};
	match *target {
		Target::Cards(targets) => (Act::Game(on(targets)), on(targets)),
		Target::Copy { from, to } => {
			let mut both = CardMask::EMPTY;
			both.insert(from);
			both.insert(to);
			let (from, to) = (from as u8, to as u8);
			(Act::Copy { pack, index, from, to }, on(both))
		}
	}
}

/// What the best play scores after `act` in the `round` at play, and the hand it is. Nothing if the game refuses it, or if the
/// round is over then.
fn best_after(scene: &Scene<'_>, round: &InRound, act: Act, desk: &mut Desk) -> Option<(f64, usize)> {
	let mut trial = desk.trial.take().unwrap_or_else(|| scene.g.clone());
	trial.clone_from(scene.g);
	trial.rng.clone_from(scene.luck);
	let then = (act.take(&mut trial).is_ok() && trial.flow.phase == Phase::Round).then(|| {
		lay_out(&mut trial);
		round.strongest(&trial, &mut desk.work)
	});
	desk.trial = Some(trial);
	then
}

/// Of all target sets for the consumable at `index`, of `kind`, those after which a play scores the most of what the blind of the
/// `round`, which is in danger, still asks for. Of those that clear it the deck gains most from come first.
fn timely(scene: &Scene<'_>, round: &InRound, kind: Kind, index: u8, worths: &Worths, desk: &mut Desk) -> Vec<Target> {
	let g = scene.g;
	let need = g.blind.chips - g.round.chips;
	let mut rated: Vec<(f64, f32, Target)> = Vec::new();
	for (target, gain) in all_targets(g, kind, worths) {
		let (act, asked) = using(&target, false, index);
		let then = if g.check(asked).is_ok() { best_after(scene, round, act, desk) } else { None };
		rated.extend(then.map(|(most, _)| ((most / need).min(1.0), gain, target)));
	}
	rated.sort_by(|a, b| b.0.total_cmp(&a.0).then(b.1.total_cmp(&a.1)));
	rated.into_iter().take(TIMELY).map(|r| r.2).collect()
}

/// Offers the target sets of a consumable, a token each.
fn aim(scene: &Scene<'_>, kind: Kind, pack: bool, index: u8, view: &mut View, desk: &mut Desk) {
	let hand = &scene.g.areas.hand.cards;
	let worths = worths(scene.g, &scene.t);
	let mut all = targets(scene.g, kind, &worths);
	if let Some(forced) = forced_mask(hand) {
		all = with_forced(all, forced);
	}
	all.retain(|target| scene.g.check(using(target, pack, index).1).is_ok());
	if let Some(draw) = scene.draw.filter(|_| all.len() > 2) {
		// Every set takes about as long to work out as all moves of a round.
		let other = splitmix64(draw ^ u64::from(index) << 1 ^ u64::from(pack)) % (all.len() as u64 - 1);
		all.swap(1, 1 + other as usize);
		all.truncate(2);
	}
	let danger = scene.round.filter(|&(_, now)| !pack && now < OPEN).map(|(round, _)| round);
	if let Some(round) = danger {
		for target in timely(scene, round, kind, index, &worths, desk) {
			if !all.contains(&target) {
				all.push(target);
			}
		}
	}
	let need = (scene.g.blind.chips - scene.g.round.chips).max(1.0);
	let share = |score: f64| ((score.max(1.0) / need).log2() / 4.0).clamp(-2.0, 1.0) as f32;
	let before = danger.map_or(0.0, |round| share(round.strongest(scene.g, &mut desk.work).0));
	// How many of the cards it changes score in the play to come, and whether that ends the round.
	let mark = |cards: u32, x: &mut [f32; ITEM]| {
		if let Some((core, clears)) = scene.lead {
			x[TURN + 16] = (core & cards).count_ones() as f32 / cards.count_ones().max(1) as f32;
			x[TURN + 17] = f32::from(u8::from(clears));
		}
	};
	for target in all {
		let mut x = [0.0; ITEM];
		x[MORE] = f32::from(u8::from(pack));
		let face = PLAIN..PLAIN + FACE;
		let (act, _) = using(&target, pack, index);
		match target {
			Target::Cards(targets) => {
				let n = targets.len();
				for i in targets.indices() {
					draw_face(&hand[i], 1.0 / n as f32, &mut x[face.clone()]);
				}
				x[21] = n as f32 / 3.0;
				draw_rest(targets.indices().map(|i| &hand[i]), &mut x);
				mark(targets.bits(), &mut x);
			}
			Target::Copy { from, to } => {
				draw_face(&hand[to], 1.0, &mut x[face.clone()]);
				draw_face(&hand[from], -0.5, &mut x[face]);
				x[21] = 1.0;
				draw_rest(std::iter::once(&hand[to]), &mut x);
				let over = &hand[from];
				let plain = over.enhancement == Enhancement::Base && over.seal.is_none() && over.core.edition.is_none();
				x[MORE + 6] = f32::from(u8::from(!plain));
				mark(1 << from, &mut x);
			}
		}
		if view.tokens.len() == TOKENS {
			return;
		}
		// Only Aura leaves its outcome to chance.
		let certain = kind != Kind::Spectral(Spectral::Aura);
		if let Some((most, best)) = danger.filter(|_| certain).and_then(|round| best_after(scene, round, act, desk)) {
			x[NAMED + best] = 1.0;
			x[NAMED + HandType::ALL.len() + 2] = share(most);
			x[NAMED + HandType::ALL.len() + 3] = share(most) - before;
		}
		scene.effect(act, 0.0, certain, desk, &mut x[side(0)]);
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

fn phase_index(g: &Game) -> usize {
	match g.flow.phase {
		Phase::BlindSelect => 0,
		Phase::Shop => 1,
		Phase::Pack => 2,
		_ => ROUND,
	}
}

/// Everything about the run that is not on the table.
fn survey(scene: &Scene<'_>, x: &mut [f32; GLOBAL]) {
	let g = scene.g;
	x.fill(0.0);
	let mut p = Pen { x, at: 0 };
	p.one_of(phase_index(g), 4);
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
	debug_assert_eq!(p.at, LIKELY);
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
	p.put(g.setup.starting_params.ante_scaling.log2() / 3.0);
	// Which ranks are enhanced, and which have seals or editions.
	for c in cards() {
		if let Some(r) = c.effective_rank() {
			let k = p.at + usize::from(r.id()) - 2;
			p.x[k] += if c.enhancement == Enhancement::Base { 0.0 } else { 0.25 };
			p.x[k + 13] += if c.seal.is_none() && c.core.edition.is_none() { 0.0 } else { 0.25 };
		}
	}
	p.at += 26;
	assert!(p.at <= SPARE, "{} numbers", p.at);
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
	use sim::data::{ALL_BLINDS, ALL_JOKERS, ALL_TAGS, Back, Planet, Seal};
	use sim::inject::{Consumable, Inject};
	use sim::rng::Xorshift;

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

	#[test]
	fn live_moves_refer_to_the_cards_after_each_rearrangement() {
		let mut g = Game::new_run("TARGETS", Back::Red, Stake::Gold);
		g.inject(Inject::Consumable { card: Consumable::Tarot(Tarot::Death), edition: None });
		g.inject(Inject::joker(Joker::Cavendish));
		g.inject(Inject::joker(Joker::Joker));
		g.step(Action::SelectBlind).unwrap();
		g.areas.hand.cards[0].enhancement = Enhancement::Glass;
		let dump = g.to_dump();
		let (run, decision) = Run::live(&dump.to_string(), Some("select"), 1, &player(), &mut Desk::default()).unwrap();
		let decision: serde_json::Value = serde_json::from_str(&decision).unwrap();
		let mut copies = 0;
		for candidate in decision["candidates"].as_array().unwrap() {
			let index = candidate["index"].as_u64().unwrap() as usize;
			let mut trial = Game::from_dump(&dump).unwrap();
			let (last, moves) = candidate["steps"].as_array().unwrap().split_last().unwrap();
			for command in moves {
				let movement = command.as_str().unwrap().parse().unwrap();
				assert!(matches!(movement, Action::MoveHand { .. } | Action::MoveJoker { .. }));
				trial.step(movement).unwrap();
			}
			let action = last.as_str().unwrap().parse().unwrap();
			trial.check(action).unwrap();
			let ids = |g: &Game, mask: CardMask| mask.indices().map(|i| g.areas.hand.cards[i].core.id).collect::<Vec<_>>();
			match (run.chosen(index).0, action) {
				(Act::Copy { from, to, .. }, Action::UseConsumable { targets, .. }) => {
					let hand = &run.game.areas.hand.cards;
					assert_eq!(ids(&trial, targets), [hand[from as usize].core.id, hand[to as usize].core.id]);
					copies += 1;
				}
				(Act::Move(m), Action::Play(mask) | Action::Discard(mask)) => {
					let mut before = ids(&run.game, CardMask::from_bits(m.mask));
					let mut after = ids(&trial, mask);
					before.sort_unstable();
					after.sort_unstable();
					assert_eq!(before, after);
				}
				(Act::Game(a), _) => assert_eq!(a, action),
				_ => panic!("unexpected command {action}"),
			}
		}
		assert!(copies > 0);
	}

	#[test]
	fn live_advice_stops_before_cash_out_and_before_a_swap_purchase() {
		let (player, mut desk) = (player(), Desk::default());
		let mut g = Game::new_run("BOUNDARY", Back::Red, Stake::Gold);
		g.step(Action::SelectBlind).unwrap();
		g.blind.chips = 1.0;
		g.step(Action::Play(CardMask::first(1))).unwrap();
		let (run, decision) = Run::live(&g.to_dump().to_string(), Some("play 1"), 1, &player, &mut desk).unwrap();
		let decision: serde_json::Value = serde_json::from_str(&decision).unwrap();
		assert_eq!(run.game.flow.phase, Phase::RoundEval);
		assert_eq!(decision["candidates"][0]["steps"], serde_json::json!(["cash_out"]));
		assert_eq!(decision["history"], false);

		let mut g = shop("DEAR").game;
		g.inject(Inject::joker(Joker::Cavendish));
		g.areas.shop_jokers[0] = AnyCard::Card(g.areas.jokers.pop().unwrap());
		g.inject(Inject::joker(Joker::Egg));
		g.areas.limits.jokers.limit = 1.0;
		let (_, decision) = Run::live(&g.to_dump().to_string(), Some("reroll"), 1, &player, &mut desk).unwrap();
		let decision: serde_json::Value = serde_json::from_str(&decision).unwrap();
		let swap = decision["candidates"].as_array().unwrap().iter().find(|c| c["reread"] == true).unwrap();
		assert_eq!(swap["steps"], serde_json::json!(["sell_joker 0"]));
	}

	/// Plays random choices with a build strong and rich enough to see several antes.
	fn wander(seed: u64, back: Back, mut visit: impl FnMut(&Run, &Player, &mut Desk)) {
		let (player, mut desk) = (player(), Desk::default());
		let mut r = Xorshift::new(splitmix64(seed));
		let mut game = Game::new_run(&format!("WANDER{seed}"), back, Stake::Gold);
		for hand in HandType::ALL {
			game.hands.level_up(hand, 15.0);
		}
		game.run.dollars = 80.0;
		if seed % 3 == 0 {
			for joker in [Joker::Cavendish, Joker::Joker, Joker::Blueprint, Joker::Brainstorm] {
				game.inject(Inject::joker(joker));
			}
		}
		let mut run = Run::new(game, seed);
		run.close = seed % 2 == 0;
		run.deals = if seed % 5 == 0 { 2 } else { 0 };
		run.advance(&player, &mut desk);
		while run.over.is_none() {
			visit(&run, &player, &mut desk);
			let offered: Vec<usize> = run.view.offered().collect();
			run.act(offered[r.below(offered.len())], Again::default(), &player, &mut desk);
		}
	}

	/// The run where `run` is, to be looked at anew.
	fn twin(run: &Run) -> Run {
		let mut other = Run::new(run.game.clone(), run.seed);
		(other.round, other.close) = (run.round.clone(), run.close);
		(other.deals, other.decisions) = (run.deals, run.decisions);
		other
	}

	/// The run where `run` is with another hidden state, the `n`th: what lies unseen, and what jokers that nobody shows ask for.
	fn unseen(run: &Run, n: usize, player: &Player, desk: &mut Desk) -> Run {
		let mut other = twin(run);
		let g = &mut other.game;
		g.resample_hidden(&format!("again{n}"));
		let shown = |j: Joker| {
			let a = &run.game.areas;
			let row = a.shop_jokers.iter().chain(&a.pack_cards).filter_map(CardLike::as_card);
			a.jokers.iter().chain(row).any(|c| c.is_joker(j))
		};
		let (suit, rank) = (Suit::ALL[n % 4], Rank::ALL[n % 13]);
		if !shown(Joker::Ancient) {
			g.round.ancient_suit = suit;
		}
		if !shown(Joker::Castle) {
			g.round.castle_suit = suit;
		}
		if !shown(Joker::Mail) {
			(g.round.mail_rank.rank, g.round.mail_rank.id) = (rank, Some(rank));
		}
		if !shown(Joker::Idol) {
			let idol = &mut g.round.idol_card;
			(idol.rank, idol.suit, idol.id) = (rank, suit, Some(rank));
		}
		other.look(player, desk);
		other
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
				let other = unseen(run, n, player, desk);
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

	/// Nor does it matter which of the cards the game knows by which number: no player sees that.
	#[test]
	fn a_view_ignores_the_numbers_of_cards() {
		let mut n = 0;
		for (seed, back) in Back::simulated().enumerate() {
			wander(300 + seed as u64, back, |run, player, desk| {
				n += 1;
				let mut copied = None;
				let mut looked = |stride: usize| {
					let mut other = twin(run);
					other.round.iter_mut().for_each(InRound::forget);
					// Which deals a second look at the moves would draw does hang on them: any are as good.
					other.deals = 0;
					let a = &mut other.game.areas;
					let mut cards: Vec<_> = a.deck.iter_mut().chain(&mut a.hand.cards).chain(&mut a.discard).collect();
					let ids: Vec<u32> = cards.iter().map(|c| c.core.id).collect();
					for (i, c) in cards.iter_mut().enumerate() {
						c.core.id = ids[(i * stride + stride / 2) % ids.len()];
					}
					other.look(player, desk);
					let index = other.view.offered().nth(n % other.view.acts.len()).unwrap();
					let copy = other.branch(index, n as u64, player, desk);
					assert_eq!(copied.get_or_insert(copy.view.global), &copy.view.global, "{back:?} decision {n}: a copy");
					(shown(&other), other.view.offered().collect::<Vec<_>>())
				};
				// Steps of a prime that divides no deck reach every card once.
				let first = looked(1);
				for stride in [97, 101] {
					let next = looked(stride);
					for (k, (a, b)) in first.0.0.iter().zip(&next.0.0).enumerate() {
						assert!(a == b, "{back:?} decision {n}: input {k} of the state, {a} and {b}");
					}
					for (a, b) in first.0.1.iter().zip(&next.0.1) {
						let k = (0..ITEM).find(|&k| a[k] != b[k]);
						assert!(k.is_none(), "{back:?} decision {n}: input {k:?} of a token, {a:?} and {b:?}");
					}
					assert_eq!(first.1, next.1, "{back:?} decision {n}");
				}
			});
		}
		assert!(n > 1000, "{n} decisions");
	}

	/// With the draw pile empty, a tarot that destroys the last cards held ends the round, and that is when Gros Michel may go
	/// extinct: what the tarot is said to lead to leaves open whether it will.
	#[test]
	fn a_tarot_that_ends_the_round_tells_nothing_of_what_chance_brings() {
		let (player, mut desk) = (player(), Desk::default());
		let mut g = Game::new_run("BANANA", Back::Red, Stake::Gold);
		g.inject(Inject::joker(Joker::GrosMichel));
		g.inject(Inject::joker(Joker::MrBones));
		g.inject(Inject::Consumable {
			card: Consumable::Tarot(Tarot::HangedMan),
			edition: None,
		});
		let mut run = Run::new(g, 1);
		run.advance(&player, &mut desk);
		while run.game.flow.phase != Phase::Round {
			run.act(0, Again::default(), &player, &mut desk);
		}
		// Mr. Bones saves the run.
		run.game.round.chips = run.game.blind.chips / 2.0;
		let a = &mut run.game.areas;
		a.discard.append(&mut a.deck);
		a.discard.extend(a.hand.cards.drain(2..));
		let mut extinct = 0;
		let mut view = |k: usize| {
			let mut other = twin(&run);
			other.game.rng = PseudoRandom::new(&format!("CHANCE{k}"));
			other.look(&player, &mut desk);
			let ends = |a: &Act| matches!(a, Act::Game(Action::UseConsumable { targets, .. }) if targets.len() == 2);
			let &(i, act) = other.view.acts.iter().find(|(_, a)| ends(a)).expect("the tarot is offered on both cards");
			// Its effect is not said to be known.
			assert_eq!(other.view.tokens[(usize::from(i) - VERBS) / 2].x[side(0)][..2], [1.0, 0.0]);
			let mut after = other.game.clone();
			act.take(&mut after).unwrap();
			extinct += usize::from(!after.areas.jokers.iter().any(|c| c.is_joker(Joker::GrosMichel)));
			shown(&other)
		};
		let first = view(0);
		assert!((1..60).all(|k| view(k) == first));
		assert!((1..59).contains(&extinct), "extinct {extinct} times");
	}

	/// A joker that copies takes its place by what the build scores, and that counts nothing of what lies under stones.
	#[test]
	fn the_order_of_jokers_tells_nothing_of_the_cards_under_stones() {
		let mut desk = Desk::default();
		let mut order = |k: usize| {
			let mut g = Game::new_run("STONES", Back::Red, Stake::Gold);
			for joker in [Joker::Blueprint, Joker::GreedyJoker, Joker::LustyJoker, Joker::WrathfulJoker, Joker::Splash, Joker::Vampire] {
				g.inject(Inject::joker(joker));
			}
			// A few clubs, which no joker here counts, some of them pairs, and stones, all of one suit underneath: another for
			// every `k`.
			for (i, c) in g.areas.deck.iter_mut().enumerate() {
				let (suit, made) = if i % 8 == 0 { (Suit::Clubs, Enhancement::Base) } else { (Suit::ALL[k % 4], Enhancement::Stone) };
				(c.rank, c.suit, c.orig_suit, c.enhancement) = (Rank::ALL[i / 8 % 3], suit, suit, made);
			}
			arrange(&mut g, &[], &mut desk);
			g.areas.jokers.iter().map(Card::joker).collect::<Vec<_>>()
		};
		let first = order(0);
		assert!((1..4).all(|k| order(k) == first));
	}

	/// The cards a move takes and those it leaves are all that are held, and what stays in hand pays at the end of the round.
	#[test]
	fn a_move_is_told_with_the_cards_it_leaves() {
		let (mut n, mut paid) = (0, 0);
		for (seed, back) in Back::simulated().enumerate() {
			wander(400 + seed as u64, back, |run, _, _| {
				let g = &run.game;
				if g.flow.phase != Phase::Round || g.areas.hand.cards.iter().any(|c| c.core.face_down || c.is_stone()) {
					return;
				}
				for &(i, act) in &run.view.acts {
					let Act::Move(m) = act else { continue };
					let x = &run.view.tokens[(usize::from(i) - VERBS) / 2].x;
					for k in 0..FACE {
						let all = x[KEPT + k] * 4.0 + x[PLAIN + k] * m.mask.count_ones() as f32;
						assert!((all - 4.0 * run.view.global[CARDS + k]).abs() < 1e-3, "{back:?} {k}");
					}
					if m.play && m.clear >= 1.0 {
						// No hand follows one that wins the round.
						assert!(x[NEXT + 1..NAMED].iter().all(|&p| p == 0.0) && x[NEXT] == (g.round.hands_left as f32 - 1.0) / 4.0);
					}
					let pays = |c: &PlayingCard| c.enhancement == Enhancement::Gold && !c.core.debuff && c.seal.is_none();
					let left = g.areas.hand.cards.iter().enumerate().filter(|&(i, c)| m.mask >> i & 1 == 0 && pays(c)).count();
					assert!(x[TURN] >= (0.3 * left as f32).min(3.0) - 1e-4);
					(n, paid) = (n + 1, paid + usize::from(left > 0));
				}
			});
		}
		assert!(n > 1000 && paid > 20, "{paid} of {n}");
	}

	/// Nor do the copies that are played on know more than the player: whatever is really hidden, they come to the same.
	#[test]
	fn a_branch_ignores_the_hidden_state() {
		let (mut n, mut ended) = (0, 0);
		for (seed, back) in Back::simulated().enumerate() {
			wander(100 + seed as u64, back, |run, player, desk| {
				n += 1;
				let other = unseen(run, n, player, desk);
				let index = run.view.offered().nth(n % run.view.acts.len()).unwrap();
				let a = run.branch(index, n as u64, player, desk);
				let b = other.branch(index, n as u64, player, desk);
				ended += usize::from(a.fought);
				let state = |r: &Run| (r.over, r.fought, r.game.round.chips, r.game.run.dollars, r.view.global);
				assert_eq!(state(&a), state(&b), "{back:?} decision {n}");
				let asked = |r: &Run| {
					let r = &r.game.round;
					(r.ancient_suit, r.castle_suit, r.mail_rank, r.idol_card)
				};
				assert_eq!(asked(&a), asked(&b), "{back:?} decision {n}");
				let tokens = |r: &Run| r.view.tokens.iter().map(|t| (t.id, t.area, t.x)).collect::<Vec<_>>();
				assert_eq!(tokens(&a), tokens(&b), "{back:?} decision {n}");
			});
		}
		assert!(n > 1000 && ended > 50 && ended < n, "{ended} of {n}");
	}

	/// Whoever plays a copy on is shown what the player of the run itself would be.
	#[test]
	fn a_branch_is_looked_at_as_closely_as_its_run() {
		let (mut n, mut closely) = (0, 0);
		for (seed, back) in Back::simulated().enumerate() {
			wander(200 + seed as u64, back, |run, player, desk| {
				let index = run.view.offered().nth(n % run.view.acts.len()).unwrap();
				let copy = run.branch(index, 0, player, desk);
				if copy.over.is_some() || copy.fought {
					return;
				}
				n += 1;
				closely += usize::from(run.close && run.deals > 0);
				let mut other = twin(&copy);
				(other.close, other.deals) = (run.close, run.deals);
				other.look(player, desk);
				let tokens = |r: &Run| r.view.tokens.iter().map(|t| (t.id, t.area, t.x)).collect::<Vec<_>>();
				assert_eq!(tokens(&copy), tokens(&other), "{back:?} decision {n}");
			});
		}
		assert!(n > 1000 && closely > 50, "{closely} of {n}");
	}

	/// What Vampire on sale would score with stays the same whatever lies under the stones.
	#[test]
	fn a_view_ignores_what_lies_under_stones() {
		let (player, mut desk) = (player(), Desk::default());
		let mut g = Game::new_run("STONES", Back::Red, Stake::Gold);
		for hand in HandType::ALL {
			g.hands.level_up(hand, 30.0);
		}
		g.inject(Inject::joker(Joker::Splash));
		let mut run = Run::new(g, 1);
		run.advance(&player, &mut desk);
		while run.game.flow.phase != Phase::Shop {
			let first = run.view.offered().next().unwrap();
			run.act(first, Again::default(), &player, &mut desk);
		}
		run.game.inject(Inject::joker(Joker::Vampire));
		let mut vampire = run.game.areas.jokers.pop().unwrap();
		vampire.core.cost = 1.0;
		run.game.areas.shop_jokers[0] = AnyCard::Card(vampire);
		let mut view = |k: usize| {
			let mut g = run.game.clone();
			for (i, c) in g.areas.deck.iter_mut().enumerate().filter(|(i, _)| i % 2 == 0) {
				c.enhancement = Enhancement::Stone;
				(c.rank, c.suit) = (Rank::ALL[(i + 5 * k) % 13], Suit::ALL[(i + k) % 4]);
			}
			let mut run = Run::new(g, 1);
			run.look(&player, &mut desk);
			let sale = run.view.tokens.iter().find(|t| t.id == Joker::Vampire.index() as u16).expect("Vampire is on sale");
			assert_eq!(sale.x[side(0)][1], 1.0);
			(run.view.global, run.view.tokens.iter().map(|t| t.x).collect::<Vec<_>>())
		};
		let first = view(0);
		for k in 1..6 {
			assert!(view(k) == first, "{k}");
		}
	}

	/// Another card under the `i`th stone for every `k`.
	fn under(c: &mut PlayingCard, i: usize, k: usize) {
		let suit = Suit::ALL[(i + k) % 4];
		(c.enhancement, c.rank, c.suit, c.orig_suit) = (Enhancement::Stone, Rank::ALL[(i + 5 * k) % 13], suit, suit);
	}

	/// A run in its first round that holds a tarot, all of its cards stones: only what lies under them is another for every `k`.
	fn stones(k: usize) -> Run {
		let (player, mut desk) = (player(), Desk::default());
		let mut g = Game::new_run("STONES", Back::Red, Stake::Gold);
		g.areas.deck.iter_mut().for_each(|c| c.enhancement = Enhancement::Stone);
		g.inject(Inject::Consumable {
			card: Consumable::Tarot(Tarot::Devil),
			edition: None,
		});
		let mut run = Run::new(g, 1);
		run.advance(&player, &mut desk);
		run.act(0, Again::default(), &player, &mut desk);
		let a = &mut run.game.areas;
		a.deck.iter_mut().chain(&mut a.hand.cards).enumerate().for_each(|(i, c)| under(c, i, k));
		run.look(&player, &mut desk);
		run
	}

	/// A run with Vampire that is offered a stone, in the shop or in a pack: only what lies under it is another for every `k`.
	fn stone_on_offer(k: usize, pack: bool) -> Run {
		let (player, mut desk) = (player(), Desk::default());
		let mut run = shop("STONE");
		run.game.inject(Inject::joker(Joker::Vampire));
		run.game.inject(Inject::joker(Joker::Splash));
		if pack {
			run.game.areas.shop_boosters[0].kind = Kind::Booster(Booster::StandardNormal1);
			run.look(&player, &mut desk);
			let open = run.view.acts.iter().find(|(_, a)| matches!(a, Act::Game(Action::OpenBooster(0))));
			run.act(usize::from(open.expect("offered").0), Again::default(), &player, &mut desk);
		}
		// It makes eight: a build is rated with all of these in hand, the one with the highest number first.
		run.game.areas.deck.truncate(7);
		let mut stone = PlayingCard::new(1000, Suit::Spades, Rank::Two);
		under(&mut stone, 0, k);
		let a = &mut run.game.areas;
		(if pack { &mut a.pack_cards } else { &mut a.shop_jokers })[0] = AnyCard::Playing(stone);
		run.look(&player, &mut desk);
		run
	}

	fn shown(run: &Run) -> ([f32; GLOBAL], Vec<[f32; ITEM]>) {
		(run.view.global, run.view.tokens.iter().map(|t| t.x).collect())
	}

	/// Nor does what a tarot would make of a stone bare the card under it.
	#[test]
	fn a_tarot_on_a_stone_tells_nothing_of_its_card() {
		let first = stones(0);
		assert!(first.view.tokens.iter().any(|t| t.area == Place::Target as u8 && t.x[side(0)][1] == 1.0));
		assert!((1..6).all(|k| shown(&stones(k)) == shown(&first)));
	}

	/// Nor does what a stone on offer would be worth.
	#[test]
	fn a_stone_on_offer_tells_nothing_of_its_card() {
		for pack in [false, true] {
			let first = shown(&stone_on_offer(0, pack));
			assert!((1..6).all(|k| shown(&stone_on_offer(k, pack)) == first), "{pack}");
		}
	}

	/// Nor do copies in which a tarot was used on one, others were drawn, or one was bought or picked: there any card can lie
	/// under it.
	#[test]
	fn a_branch_tells_nothing_of_the_card_under_a_stone() {
		type Case = (fn(usize) -> Run, fn(&Act) -> bool);
		let cases: [Case; 4] = [
			(stones, |act| matches!(act, Act::Game(Action::UseConsumable { .. }))),
			(stones, |act| matches!(act, Act::Move(m) if !m.play)),
			(|k| stone_on_offer(k, false), |act| matches!(act, Act::Game(Action::BuyShopCard(0)))),
			(|k| stone_on_offer(k, true), |act| matches!(act, Act::Game(Action::PickPackCard { index: 0, .. }))),
		];
		for (n, (run, which)) in cases.into_iter().enumerate() {
			let after = |k: usize, deal: u64| {
				let run = run(k);
				let &(index, _) = run.view.acts.iter().find(|(_, act)| which(act)).expect("offered");
				let copy = run.branch(usize::from(index), deal, &player(), &mut Desk::default());
				let a = &copy.game.areas;
				let cards: Vec<PlayingCard> = a.deck.iter().chain(&a.hand.cards).chain(&a.discard).copied().collect();
				assert!(n > 0 || cards.iter().any(|c| !c.is_stone()), "the tarot bares a card");
				(cards, shown(&copy))
			};
			for deal in 0..3 {
				let first = after(0, deal);
				assert!((1..6).all(|k| after(k, deal) == first), "case {n}, deal {deal}");
			}
			let last = |deal| after(0, deal).0.into_iter().max_by_key(|c| c.core.id).map(|c| (c.rank, c.suit));
			assert!((1..6).any(|deal| last(deal) != last(0)), "case {n}");
		}
	}

	/// While the boss holds on to a card, tarots are offered on that one, whatever it is worth.
	#[test]
	fn a_tarot_can_be_used_on_the_card_a_boss_holds() {
		let mut g = Game::new_run("BELL", Back::Red, Stake::Gold);
		g.areas.limits.consumables.limit = 3.0;
		for tarot in [Tarot::Justice, Tarot::Empress, Tarot::Death] {
			g.inject(Inject::Consumable {
				card: Consumable::Tarot(tarot),
				edition: None,
			});
		}
		g.blind_select.boss = BlindKind::FinalBell;
		for slot in [BlindSlot::Small, BlindSlot::Big] {
			g.blind_select.states[slot] = sim::game::BlindStatus::Defeated;
		}
		g.blind_select.states[BlindSlot::Boss] = sim::game::BlindStatus::Select;
		g.blind_select.on_deck = Some(BlindSlot::Boss);
		g.step(Action::SelectBlind).unwrap();
		let held = forced_mask(&g.areas.hand.cards).expect("Cerulean Bell holds a card");
		// It is worth neither the most nor the least.
		let mut others = [Rank::Two, Rank::Three, Rank::Four, Rank::Jack, Rank::Queen, Rank::King, Rank::Ace].into_iter();
		for (i, c) in g.areas.hand.cards.iter_mut().enumerate() {
			c.rank = if held.bits() >> i & 1 == 1 { Rank::Eight } else { others.next().unwrap() };
			c.suit = Suit::ALL[i % 4];
		}
		let mut run = Run::new(g, 1);
		run.advance(&player(), &mut Desk::default());
		let (mut sets, mut copies) = (Vec::new(), 0);
		for (_, act) in &run.view.acts {
			match *act {
				Act::Game(Action::UseConsumable { targets, .. }) => sets.push(targets.bits()),
				Act::Copy { from, to, .. } => {
					assert!(held.bits() == 1 << from || held.bits() == 1 << to);
					copies += 1;
				}
				_ => {}
			}
		}
		assert!(sets.iter().all(|s| s & held.bits() == held.bits()), "{sets:?}");
		assert!([1, 2].iter().all(|n| sets.iter().any(|s| s.count_ones() == *n)) && copies > 1, "{sets:?} {copies}");
	}

	/// A card can be turned into another in a hand of more cards than a selection has places for.
	#[test]
	fn a_card_can_be_copied_in_a_huge_hand() {
		let mut g = Game::new_run("HUGE", Back::Red, Stake::Gold);
		g.inject(Inject::Consumable {
			card: Consumable::Tarot(Tarot::Death),
			edition: None,
		});
		g.step(Action::SelectBlind).unwrap();
		while g.areas.hand.cards.len() < CardMask::CAPACITY + 8 {
			let card = g.areas.deck.pop().unwrap();
			g.areas.hand.cards.push(card);
		}
		let mut run = Run::new(g, 1);
		run.advance(&player(), &mut Desk::default());
		let face = |c: &PlayingCard| (c.rank, c.suit);
		let mut copies = 0;
		for &(_, act) in &run.view.acts {
			if let Act::Copy { to, .. } = act {
				let wanted = face(&run.game.areas.hand.cards[usize::from(to)]);
				let count = |g: &Game| g.areas.hand.cards.iter().filter(|c| face(c) == wanted).count();
				let mut after = run.game.clone();
				act.take(&mut after).unwrap();
				assert_eq!(count(&after), count(&run.game) + 1);
				copies += 1;
			}
		}
		assert!(copies > 1, "{copies}");
	}

	/// A consumable that has a play clear the blind is said to: by the cards it changes, in the order they are played in, or by
	/// the level it raises, and with all that jokers make of it.
	#[test]
	fn a_consumable_that_clears_the_blind_is_said_to() {
		use Rank::{Eight, Five, Jack, King, Six, Ten, Three, Two};
		// What using `card` on the positions `on` adds to the chance to clear the blind with a pair of `rank` as the last hand.
		let gain = |jokers: &[Joker], card: Consumable, on: u32, rank: Rank, second: Enhancement, need: f64| {
			let mut g = Game::new_run("GAIN", Back::Red, Stake::Gold);
			for &joker in jokers {
				g.inject(Inject::joker(joker));
			}
			g.inject(Inject::Consumable { card, edition: None });
			g.step(Action::SelectBlind).unwrap();
			for (i, (c, rank)) in g.areas.hand.cards.iter_mut().zip([rank, rank, Two, Three, Five, Six, Eight, Ten]).enumerate() {
				(c.rank, c.suit) = (rank, Suit::ALL[i % 4]);
			}
			g.areas.hand.cards[1].enhancement = second;
			(g.round.hands_left, g.round.discards_left, g.blind.chips) = (1.0, 0.0, need);
			let mut run = Run::new(g, 1);
			run.advance(&player(), &mut Desk::default());
			let used = |a: &Act| matches!(a, Act::Game(Action::UseConsumable { targets, .. }) if targets.bits() == on);
			let k = usize::from(run.view.acts.iter().find(|(_, a)| used(a)).expect("offered").0) - VERBS;
			run.view.tokens[k / 2].x[side(k % 2)][2 + LEVELS]
		};
		let (justice, strength) = (Consumable::Tarot(Tarot::Justice), Consumable::Tarot(Tarot::Strength));
		let (plain, mult) = (Enhancement::Base, Enhancement::Mult);
		for (jokers, card, on, rank, second, most) in [
			// (10 + 20) x (2 + 4) x 2, with the glass card behind the other one.
			(&[][..], justice, 0b1, King, mult, 360.0),
			// The first card scores three times: (10 + 40) x 2 x 2 x 2 x 2, and (10 + 40) x (2 + 12) x 2.
			(&[Joker::HangingChad], justice, 0b1, King, plain, 800.0),
			(&[Joker::HangingChad], justice, 0b1, King, mult, 1400.0),
			// Two queens: (10 + 20) x 2 x 2 x 2.
			(&[Joker::Triboulet], strength, 0b11, Jack, plain, 240.0),
			// (25 + 20) x 3.
			(&[], Consumable::Planet(Planet::Mercury), 0, King, plain, 135.0),
		] {
			let gains = [most, most + 1.0].map(|need| gain(jokers, card, on, rank, second, need));
			assert_eq!(gains, [1.0, 0.0], "{card:?} with {jokers:?}");
		}
		assert_eq!(gain(&[], justice, 0b1000_0000, King, mult, 300.0), 0.0);
	}

	/// Where the blind is in danger, a consumable is offered for the cards that save the round, whatever they are worth to the
	/// deck; elsewhere for those alone that the deck gains most from.
	#[test]
	fn consumables_go_where_they_save_the_round() {
		use Rank::{Ace, Five, Four, Jack, King, Nine, Queen, Six, Two};
		// The targets offered for `card`, by the hand positions they take, each with what it adds to the chance to clear a blind that
		// asks for `need` with the last hand.
		let offered = |card: Tarot, hand: [Rank; 8], need: f64| -> Vec<(u32, f32)> {
			let mut g = Game::new_run("SAVE", Back::Red, Stake::Gold);
			g.inject(Inject::Consumable { card: Consumable::Tarot(card), edition: None });
			g.step(Action::SelectBlind).unwrap();
			for (i, (c, rank)) in g.areas.hand.cards.iter_mut().zip(hand).enumerate() {
				(c.rank, c.suit) = (rank, Suit::ALL[i % 4]);
			}
			(g.round.hands_left, g.round.discards_left, g.blind.chips) = (1.0, 0.0, need);
			let mut run = Run::new(g, 1);
			run.advance(&player(), &mut Desk::default());
			// A plain view tells the same but for what acts would change.
			let mut other = twin(&run);
			other.plain = true;
			other.look(&player(), &mut Desk::default());
			let told = |v: &View| v.tokens.iter().map(|t| (t.id, t.area, t.x[..TOLD].to_vec())).collect::<Vec<_>>();
			assert_eq!((run.view.global, told(&run.view)), (other.view.global, told(&other.view)));
			let on = |a: &Act| match *a {
				Act::Game(Action::UseConsumable { targets, .. }) => Some(targets.bits()),
				Act::Copy { from, to, .. } => Some(1 << from | 1 << to),
				_ => None,
			};
			let gain = |k: usize| run.view.tokens[(k - VERBS) / 2].x[side((k - VERBS) % 2)][2 + LEVELS];
			run.view.acts.iter().filter_map(|(k, a)| Some((on(a)?, gain(usize::from(*k))))).collect()
		};
		let fives = [Ace, King, Queen, Jack, Nine, Five, Five, Two];
		let fours = [Ace, King, Queen, Jack, Nine, Four, Four, Two];
		for (card, hand, need, saves) in [
			// A pair of fives with one of glass: (10 + 10) x 2 x 2.
			(Tarot::Justice, fives, 80.0, &[1 << 5, 1 << 6][..]),
			// A third four: (30 + 12) x 3.
			(Tarot::Death, fours, 126.0, &[1 << 5 | 1 << 7, 1 << 6 | 1 << 7][..]),
			// A third six: (30 + 18) x 3.
			(Tarot::Strength, [Ace, King, Queen, Jack, Six, Five, Six, Two], 144.0, &[1 << 5][..]),
		] {
			let all = offered(card, hand, need);
			let sure: Vec<u32> = all.iter().filter(|x| x.1 == 1.0).map(|x| x.0).collect();
			assert!(saves.iter().any(|s| sure.contains(s)), "{card:?}: {all:?}");
			// No set twice, and nothing more where any play clears it.
			let mut sets: Vec<u32> = all.iter().map(|x| x.0).collect();
			sets.sort_unstable();
			sets.dedup();
			assert!(sets.len() == all.len() || card == Tarot::Death, "{card:?}: {all:?}");
			assert!(all.len() <= 4 + TIMELY && offered(card, hand, 5.0).len() <= 4);
			assert!(!offered(card, hand, 5.0).iter().any(|x| saves.contains(&x.0)) || card == Tarot::Strength);
		}
	}

	/// What the player can read on the table is told: what The Fool would make, the hand an Orbital Tag raises, the voucher that waits.
	#[test]
	fn what_is_in_plain_sight_is_told() {
		let look = |g: Game| {
			let mut run = Run::new(g, 1);
			run.advance(&player(), &mut Desk::default());
			run.view
		};
		let mut g = Game::new_run("SIGHT", Back::Red, Stake::Gold);
		let global = look(g.clone()).global;
		assert!(global[LAST..PAST].iter().all(|&x| x == 0.0));
		// Each of the 52 cards may be drawn, and none is held.
		assert!(global[FACES..FACES + 52].iter().all(|&x| x == 0.0) && global[FACES + 52..].iter().all(|&x| x == 0.5));
		g.history.last_tarot_planet = Some(Kind::Planet(Planet::Venus));
		g.shop.voucher = Some(Voucher::Hieroglyph);
		assert!(look(g.clone()).global[WAITS..PAST].iter().all(|&x| x == 0.0), "nobody has seen the voucher");
		g.shop.voucher_seen = true;
		let told: Vec<usize> = (LAST..PAST).filter(|&k| look(g.clone()).global[k] != 0.0).collect();
		assert_eq!(told, [LAST + 22 + Planet::Venus.index(), WAITS + Voucher::Hieroglyph.index()]);
		g.blind_select.skip_tags.small = Some(TagKind::Orbital);
		g.tags.orbital_choices = vec![sim::game::OrbitalChoices { ante: g.run.ante, hands: Default::default() }];
		g.tags.orbital_choices[0].hands[BlindSlot::Small] = Some(HandType::Flush);
		g.hands.level_up(HandType::Flush, 2.0);
		let view = look(g);
		let tag = view.tokens.iter().find(|t| t.id == TAGS + TagKind::Orbital.index() as u16).expect("on offer");
		let named: Vec<usize> = (0..HandType::ALL.len()).filter(|&k| tag.x[NAMED + k] != 0.0).collect();
		assert_eq!((named, tag.x[NAMED + HandType::ALL.len()]), (vec![HandType::Flush.index()], 0.25));
	}

	/// Jokers that copy others copy what acts as a blind begins or cards are thrown away, and stand as before after that. Ceremonial
	/// Dagger finds none of them beside it.
	#[test]
	fn copying_jokers_follow_what_happens() {
		let (player, mut desk) = (player(), Desk::default());
		let begin = |jokers: &[Joker], desk: &mut Desk| {
			let mut g = Game::new_run("POSE", Back::Red, Stake::Gold);
			for &joker in jokers {
				g.inject(Inject::joker(joker));
			}
			let mut run = Run::new(g, 1);
			run.advance(&player, desk);
			run.act(0, Again::default(), &player, desk);
			run
		};
		let hands = |jokers: &[Joker], desk: &mut Desk| begin(jokers, desk).game.round.hands_left;
		let plain = hands(&[], &mut desk);
		for (jokers, more) in [
			(&[Joker::Burglar][..], 3.0),
			(&[Joker::Burglar, Joker::Joker, Joker::Blueprint], 6.0),
			(&[Joker::Joker, Joker::Burglar, Joker::Brainstorm], 6.0),
			(&[Joker::Brainstorm, Joker::Joker, Joker::Burglar, Joker::Blueprint], 9.0),
		] {
			assert_eq!(hands(jokers, &mut desk) - plain, more, "{jokers:?}");
		}
		// Amber Acorn turns the jokers and shuffles them, and so they stay.
		let mut moved = 0;
		for seed in 0..8 {
			let mut g = Game::new_run(&format!("ACORN{seed}"), Back::Red, Stake::Gold);
			for joker in [Joker::Blueprint, Joker::Joker, Joker::Certificate] {
				g.inject(Inject::joker(joker));
			}
			for slot in [BlindSlot::Small, BlindSlot::Big] {
				g.blind_select.states[slot] = sim::game::BlindStatus::Defeated;
			}
			g.blind_select.states[BlindSlot::Boss] = sim::game::BlindStatus::Select;
			(g.blind_select.boss, g.blind_select.on_deck) = (BlindKind::FinalAcorn, Some(BlindSlot::Boss));
			let order = |g: &Game| g.areas.jokers.iter().map(|c| c.core.id).collect::<Vec<_>>();
			let stood = order(&g);
			let (mut run, mut as_is) = (Run::new(g.clone(), 1), g);
			assert!(pose(&mut as_is, &[Joker::Certificate]).is_some());
			as_is.step(Action::SelectBlind).unwrap();
			run.apply(Act::Game(Action::SelectBlind), &mut desk);
			assert!(run.game.areas.jokers.iter().all(|c| c.core.face_down));
			assert_eq!(order(&run.game), order(&as_is));
			moved += u32::from(order(&as_is) != stood);
		}
		assert!(moved > 0);
		for copier in [Joker::Blueprint, Joker::Brainstorm] {
			let run = begin(&[Joker::Ceremonial, copier, Joker::Cavendish, Joker::Burglar], &mut desk);
			assert_eq!((run.game.areas.jokers.len(), run.game.round.hands_left - plain), (4, 6.0), "{copier:?}");
			let mut g = run.game.clone();
			g.inject(Inject::joker(Joker::Mail));
			g.areas.hand.cards.iter_mut().for_each(|c| c.rank = Rank::Two);
			(g.round.mail_rank.rank, g.round.discards_left) = (Rank::Two, 1.0);
			let order = |g: &Game| g.areas.jokers.iter().map(|c| c.core.id).collect::<Vec<_>>();
			let (stood, dollars) = (order(&g), g.run.dollars);
			let mut run = Run::new(g, 1);
			run.advance(&player, &mut desk);
			let stands = order(&run.game);
			let toss = run.view.acts.iter().find(|(_, a)| matches!(a, Act::Move(m) if !m.play));
			let Some(&(k, Act::Move(m))) = toss else { panic!("cards can be thrown away") };
			let pays = 10.0 * m.mask.count_ones() as f32;
			assert_eq!(m.paid, pays);
			run.act(usize::from(k), Again::default(), &player, &mut desk);
			assert_eq!((run.game.run.dollars - dollars, order(&run.game)), (f64::from(pays), stands), "{copier:?}, first {stood:?}");
		}
		// Of two jokers that pay for the same discard they copy one: 5 for the king and as much by Blueprint, 5 for the faces.
		for (jokers, pays) in [
			(&[Joker::Blueprint, Joker::Mail, Joker::Faceless][..], 15.0),
			(&[Joker::Faceless, Joker::Mail], 10.0),
			(&[Joker::Faceless, Joker::Joker, Joker::Blueprint], 10.0),
			(&[Joker::Blueprint, Joker::Joker, Joker::Mail], 10.0),
		] {
			let mut run = begin(jokers, &mut desk);
			let ranks = [Rank::King, Rank::Queen, Rank::Jack];
			run.game.areas.hand.cards.iter_mut().zip(ranks).for_each(|(c, r)| c.rank = r);
			run.game.round.mail_rank.rank = Rank::King;
			let said = Spoils::new(&run.game).discard(0b111);
			let (mut round, before) = (InRound::new(1, false), run.game.run.dollars);
			let toss = Move { play: false, mask: 0b111, ..run.view.acts.iter().find_map(|(_, a)| if let Act::Move(m) = a { Some(*m) } else { None }).expect("a move") };
			assert!(round.make(&mut run.game, &toss, &mut desk.work));
			assert_eq!((said, run.game.run.dollars - before), (pays, f64::from(pays)), "{jokers:?}");
		}
	}

	/// A joker for rent can be sold in a round only where a play wins it as it stands, and what that costs the round is told; a consumable
	/// only where there is no room for the planet of a blue seal.
	#[test]
	fn sales_in_a_round_make_way_or_save_the_rent() {
		use Rank::{Eight, Five, Jack, Nine, Queen, Six, Three, Two};
		let offered = |need: f64, discards: f64, consumables: usize, seal: Option<Seal>| {
			let mut g = Game::new_run("RENT", Back::Red, Stake::Gold);
			g.inject(Inject::joker(Joker::Joker));
			g.areas.jokers[0].ability.rental = true;
			for _ in 0..consumables {
				g.inject(Inject::Consumable { card: Consumable::Tarot(Tarot::Lovers), edition: None });
			}
			g.step(Action::SelectBlind).unwrap();
			for (i, (c, rank)) in g.areas.hand.cards.iter_mut().zip([Two, Three, Five, Six, Eight, Nine, Jack, Queen]).enumerate() {
				(c.rank, c.suit) = (rank, Suit::ALL[i % 4]);
			}
			g.areas.hand.cards[0].seal = seal;
			(g.round.hands_left, g.round.discards_left, g.blind.chips) = (1.0, discards, need);
			let mut run = Run::new(g, 1);
			run.advance(&player(), &mut Desk::default());
			let sale = |k: u16| run.view.tokens[(usize::from(k) - VERBS) / 2].x[side(1)][2 + LEVELS];
			let sales = run.view.acts.iter();
			let jokers: Vec<f32> = sales.clone().filter(|(_, a)| matches!(a, Act::Game(Action::SellJoker(_)))).map(|&(k, _)| sale(k)).collect();
			(jokers, sales.filter(|(_, a)| matches!(a, Act::Game(Action::SellConsumable(_)))).count())
		};
		// The highest card is a queen: (5 + 10) x (1 + 4) with the joker, 15 without it.
		assert_eq!(offered(75.0, 0.0, 2, None), (vec![-1.0], 0));
		assert_eq!(offered(15.0, 0.0, 2, Some(Seal::Blue)), (vec![0.0], 2));
		assert_eq!(offered(15.0, 0.0, 1, Some(Seal::Blue)), (vec![0.0], 0));
		assert_eq!(offered(5000.0, 0.0, 2, Some(Seal::Purple)), (vec![], 0));
		assert_eq!(offered(5000.0, 1.0, 2, Some(Seal::Purple)), (vec![], 2));
	}

	/// Luchador, sold against The Wall, ends the round where half of what the boss asks for is scored: what comes after is no
	/// part of it.
	#[test]
	fn a_sale_can_end_the_round() {
		let (player, mut desk) = (player(), Desk::default());
		let mut g = Game::new_run("WALL", Back::Red, Stake::Gold);
		g.inject(Inject::joker(Joker::Luchador));
		g.blind_select.boss = BlindKind::Wall;
		for slot in [BlindSlot::Small, BlindSlot::Big] {
			g.blind_select.states[slot] = sim::game::BlindStatus::Defeated;
		}
		g.blind_select.states[BlindSlot::Boss] = sim::game::BlindStatus::Select;
		g.blind_select.on_deck = Some(BlindSlot::Boss);
		g.step(Action::SelectBlind).unwrap();
		g.round.chips = 0.6 * g.blind.chips;
		let mut run = Run::new(g, 1);
		run.record = true;
		run.advance(&player, &mut desk);
		assert!(run.round.is_some());
		let act = run.view.acts.iter().find(|(_, a)| matches!(a, Act::Game(Action::SellJoker(0))));
		run.act(usize::from(act.expect("offered").0), Again::default(), &player, &mut desk);
		assert_eq!((run.game.flow.phase, run.over), (Phase::Shop, None));
		assert!(run.round.is_none() && run.fought);
		assert!(matches!(run.rounds[..], [(_, true, _)]));
	}

	/// A sale can make the hand larger, and cards are drawn for it at once: which ones nobody can know before.
	#[test]
	fn a_sale_that_draws_cards_does_not_tell_which() {
		let (player, mut desk) = (player(), Desk::default());
		for (joker, boss) in [(Joker::Stuntman, None), (Joker::MerryAndy, None), (Joker::Luchador, Some(BlindKind::Manacle))] {
			let mut g = Game::new_run("DRAWN", Back::Red, Stake::Gold);
			// With Campfire any sale can save a round in danger, and is offered then.
			g.inject(Inject::joker(Joker::Campfire));
			g.inject(Inject::joker(joker));
			if let Some(boss) = boss {
				g.blind_select.boss = boss;
				for slot in [BlindSlot::Small, BlindSlot::Big] {
					g.blind_select.states[slot] = sim::game::BlindStatus::Defeated;
				}
				g.blind_select.states[BlindSlot::Boss] = sim::game::BlindStatus::Select;
				g.blind_select.on_deck = Some(BlindSlot::Boss);
			}
			g.step(Action::SelectBlind).unwrap();
			g.blind.chips = 5000.0;
			let mut run = Run::new(g, 1);
			run.advance(&player, &mut desk);
			let sales = run.view.acts.iter().filter_map(|&(_, act)| match act {
				Act::Game(sale @ Action::SellJoker(_)) => Some(sale),
				_ => None,
			});
			let sales: Vec<Action> = sales.collect();
			let [sale] = sales[..] else { panic!("{joker:?}: {sales:?}") };
			let mut after = run.game.clone();
			after.step(sale).unwrap();
			assert!(after.areas.deck.len() < run.game.areas.deck.len(), "{joker:?} has cards drawn");
			for n in 1..9 {
				assert!(shown(&unseen(&run, n, &player, &mut desk)) == shown(&run), "{joker:?}, {n}");
			}
		}
	}

	/// The first shop of a run with strong hands and $50.
	fn shop(seed: &str) -> Run {
		let (player, mut desk) = (player(), Desk::default());
		let mut g = Game::new_run(seed, Back::Red, Stake::Gold);
		for hand in HandType::ALL {
			g.hands.level_up(hand, 30.0);
		}
		g.run.dollars = 50.0;
		let mut run = Run::new(g, 1);
		run.advance(&player, &mut desk);
		while run.game.flow.phase != Phase::Shop {
			let first = run.view.offered().next().unwrap();
			run.act(first, Again::default(), &player, &mut desk);
		}
		run
	}

	/// What a sale does to the build is told with room for more jokers as well: with Joker Stencil any other joker sold multiplies.
	#[test]
	fn a_sale_is_told_with_room_to_spare() {
		let sale = |jokers: &[Joker]| {
			let mut run = shop("STENCIL");
			jokers.iter().for_each(|&j| run.game.inject(Inject::joker(j)));
			run.look(&player(), &mut Desk::default());
			let last = &run.view.tokens[jokers.len() - 1];
			assert_eq!((last.id, last.x[WEAKEST]), (identity(Kind::Joker(jokers[jokers.len() - 1])), 0.0));
			let x = &last.x[side(1)];
			assert_eq!(x[1], 1.0, "{jokers:?}");
			x[2..2 + LEVELS].to_vec()
		};
		assert!(sale(&[Joker::Joker, Joker::Egg]).iter().all(|&l| l == 0.0));
		assert!(sale(&[Joker::Stencil, Joker::Egg]).iter().all(|&l| (l - 1.25f32.log2() / 2.0).abs() < 1e-3));
	}

	/// A joker that costs more than there is can be had for one that is sold and brings enough.
	#[test]
	fn a_joker_too_dear_can_be_had_for_another() {
		use Joker::{CreditCard, Egg};
		let (player, mut desk) = (player(), Desk::default());
		// Which joker goes for one that costs eight dollars, and the money left then.
		let mut offer = |dollars: f64, held: &[(Joker, f64)]| {
			let mut run = shop("DEAR");
			run.game.inject(Inject::joker(Joker::Cavendish));
			let mut dear = run.game.areas.jokers.pop().unwrap();
			dear.core.cost = 8.0;
			run.game.areas.shop_jokers[0] = AnyCard::Card(dear);
			for &(joker, price) in held {
				run.game.inject(Inject::joker(joker));
				let held = run.game.areas.jokers.last_mut().unwrap();
				(held.core.sell_cost, held.ability.invis_rounds) = (price, 2.0);
			}
			run.game.run.dollars = dollars;
			run.look(&player, &mut desk);
			let (index, sold) = run.view.acts.iter().find_map(|&(i, act)| match act {
				Act::Swap { joker, then: Action::BuyShopCard(0) } => Some((i, Some(joker))),
				Act::Game(Action::BuyShopCard(0)) => Some((i, None)),
				_ => None,
			})?;
			run.act(usize::from(index), Again::default(), &player, &mut desk);
			assert!(run.over.is_none() && run.game.areas.jokers.iter().any(|c| c.is_joker(Joker::Cavendish)));
			Some((sold.map(|k| held[usize::from(k)].0), run.game.run.dollars))
		};
		assert_eq!(offer(10.0, &[(Egg, 4.0)]), Some((None, 2.0)));
		assert_eq!(offer(5.0, &[(Egg, 2.0)]), None);
		assert_eq!(offer(5.0, &[(Egg, 2.0), (Joker::Joker, 4.0)]), Some((Some(Joker::Joker), 1.0)));
		assert!(offer(5.0, &[(Joker::Joker, 4.0), (Egg, 3.0)]).is_some_and(|(sold, _)| sold.is_some()));
		// The credit goes with Credit Card.
		assert_eq!(offer(-15.0, &[(CreditCard, 4.0)]), None);
		assert_eq!(offer(-15.0, &[(CreditCard, 4.0), (Egg, 3.0)]), Some((Some(Egg), -20.0)));
		// Which joker Invisible Joker leaves a copy of is up to chance, unless there is none.
		assert_eq!(offer(5.0, &[(Joker::Invisible, 4.0)]), Some((Some(Joker::Invisible), 1.0)));
		assert_eq!(offer(5.0, &[(Joker::Invisible, 4.0), (Egg, 2.0)]), None);
	}

	/// Card Sharp counts for a hand from the second time on that it is played in a blind to come, whatever was played in the last.
	#[test]
	fn card_sharp_counts_for_hands_played_again() {
		let (player, luck) = (player(), PseudoRandom::new_untraced("test"));
		let told = |jokers: &[Joker], played: f64, boss: BlindKind| {
			let mut g = Game::new_run("SHARP", Back::Red, Stake::Gold);
			jokers.iter().for_each(|&j| g.inject(Inject::joker(j)));
			g.hands[HandType::Pair].played_this_round = played;
			g.blind_select.boss = boss;
			power(&g, &player, &mut Desk::default(), &luck).0
		};
		for boss in [BlindKind::Needle, BlindKind::Eye] {
			let sharp = [Joker::CardSharp];
			let (bare, sharp, after) = (told(&[], 0.0, boss), told(&sharp, 0.0, boss), told(&sharp, 2.0, boss));
			assert_eq!((sharp.levels, sharp.ahead), (after.levels, after.ahead));
			// Three hands out of four come to three times as much, to nine times where Blueprint copies it.
			let raised = |p: &Power, by: f32| (0..LEVELS).all(|k| (p.levels[k] - bare.levels[k] - by.log2()).abs() < 1e-3);
			assert!(raised(&sharp, 2.5), "{:?} {:?}", bare.levels, sharp.levels);
			assert!(raised(&told(&[Joker::Blueprint, Joker::CardSharp], 0.0, boss), 7.0));
			assert!(raised(&told(&[Joker::CardSharp, Joker::Blueprint], 0.0, boss), 2.5));
			// Not where there is a single hand, or none counts twice.
			let changed = |k: usize| (sharp.ahead[k] - bare.ahead[k]).abs() > 1e-5;
			assert!(changed(0) && changed(1) && !changed(2), "{boss:?} {:?} {:?}", bare.ahead, sharp.ahead);
		}
	}

	/// The blinds to come ask for what they do and have the hands and discards they do once Burglar, those that copy it then,
	/// and Chicot are through with them.
	#[test]
	fn burglar_counts_in_the_blinds_to_come() {
		use Joker::{Blueprint, Brainstorm, Burglar, Chicot, RiffRaff};
		let (player, mut desk) = (player(), Desk::default());
		let cases: [(&[Joker], BlindKind); 12] = [
			(&[Burglar], BlindKind::Hook),
			(&[Burglar, Blueprint], BlindKind::Hook),
			(&[Blueprint, Brainstorm, Burglar], BlindKind::Hook),
			(&[Burglar, RiffRaff, Blueprint], BlindKind::Hook),
			(&[Burglar], BlindKind::Needle),
			(&[Burglar, Brainstorm], BlindKind::Water),
			(&[Burglar, Chicot], BlindKind::Water),
			(&[Chicot, Burglar], BlindKind::Water),
			(&[Chicot, Burglar], BlindKind::Needle),
			(&[Chicot], BlindKind::Needle),
			(&[Chicot], BlindKind::Wall),
			(&[Chicot], BlindKind::FinalVessel),
		];
		for (jokers, boss) in cases {
			let mut g = Game::new_run("BURGLAR", Back::Red, Stake::Gold);
			g.areas.limits.jokers.limit = 7.0;
			jokers.iter().for_each(|&j| g.inject(Inject::joker(j)));
			g.blind_select.boss = boss;
			for slot in [BlindSlot::Small, BlindSlot::Big] {
				g.blind_select.states[slot] = sim::game::BlindStatus::Defeated;
			}
			g.blind_select.states[BlindSlot::Boss] = sim::game::BlindStatus::Select;
			g.blind_select.on_deck = Some(BlindSlot::Boss);
			let told = upcoming(&g)[0];
			let mut run = Run::new(g, 1);
			run.advance(&player, &mut desk);
			while run.game.flow.phase == Phase::BlindSelect {
				run.act(0, Again::default(), &player, &mut desk);
			}
			let (r, chips) = (&run.game.round, run.game.blind.chips);
			let told = (told.hands as f64, told.discards as f64, f64::from(told.chips));
			assert_eq!((r.hands_left, r.discards_left, chips), told, "{jokers:?} {boss:?}");
		}
	}

	/// What a consumable that is bought or sold changes is told where a joker counts the money or the cards sold.
	#[test]
	fn a_consumable_that_comes_or_goes_is_told_where_it_counts() {
		let (player, mut desk) = (player(), Desk::default());
		let mut told = |joker: Joker| {
			let mut run = shop("COUNTED");
			run.game.inject(Inject::joker(joker));
			for _ in 0..2 {
				run.game.inject(Inject::Consumable { card: Consumable::Tarot(Tarot::Star), edition: None });
			}
			let mut star = run.game.areas.consumables.pop().unwrap();
			star.core.cost = 3.0;
			run.game.areas.shop_jokers[0] = AnyCard::Card(star);
			run.look(&player, &mut desk);
			let effect = |place: Place, slot: usize| {
				let t = run.view.tokens.iter().find(|t| t.area == place as u8).expect("on the table");
				let x = &t.x[side(slot)];
				(x[1], x[2..2 + LEVELS].iter().sum::<f32>())
			};
			(effect(Place::Consumable, 1), effect(Place::Shop, 0))
		};
		assert_eq!(told(Joker::Joker), ((0.0, 0.0), (0.0, 0.0)));
		let (sold, bought) = told(Joker::Bull);
		assert!(sold.0 == 1.0 && sold.1 > 0.0 && bought.0 == 1.0 && bought.1 < 0.0, "{sold:?} {bought:?}");
		let (sold, bought) = told(Joker::Campfire);
		assert!(sold.0 == 1.0 && sold.1 > 0.0 && bought == (0.0, 0.0), "{sold:?} {bought:?}");
		// So it is in a round, where one can go to make room for what a Blue Seal brings.
		let mut run = Run::new(Game::new_run("COUNTED", Back::Red, Stake::Gold), 1);
		run.advance(&player, &mut desk);
		run.act(0, Again::default(), &player, &mut desk);
		assert_eq!(run.game.flow.phase, Phase::Round);
		run.game.inject(Inject::joker(Joker::Bull));
		for _ in 0..2 {
			run.game.inject(Inject::Consumable { card: Consumable::Tarot(Tarot::Star), edition: None });
		}
		run.game.areas.hand.cards[0].seal = Some(Seal::Blue);
		run.look(&player, &mut desk);
		let sold = run.view.tokens.iter().find(|t| t.area == Place::Consumable as u8).expect("on the table");
		let x = &sold.x[side(1)];
		assert!(x[1] == 1.0 && x[2..2 + LEVELS].iter().sum::<f32>() > 0.0, "{x:?}");
	}

	/// Wraith bought and used takes its price and all the money that is left.
	#[test]
	fn wraith_is_said_to_take_what_is_left() {
		let (player, mut desk) = (player(), Desk::default());
		let mut run = shop("WRAITH");
		run.game.inject(Inject::Consumable {
			card: Consumable::Spectral(Spectral::Wraith),
			edition: None,
		});
		let mut wraith = run.game.areas.consumables.pop().unwrap();
		wraith.core.cost = 4.0;
		run.game.areas.shop_jokers[0] = AnyCard::Card(wraith);
		run.game.run.dollars = 10.0;
		run.look(&player, &mut desk);
		let act = run.view.acts.iter().find(|(_, a)| matches!(a, Act::Game(Action::BuyAndUse { index: 0, .. })));
		let index = usize::from(act.expect("offered").0);
		let k = index - VERBS;
		assert_eq!(run.view.tokens[k / 2].x[side(k % 2)][2 + LEVELS + AHEAD + 1], -1.0);
		run.act(index, Again::default(), &player, &mut desk);
		assert_eq!(run.game.run.dollars, 0.0);
	}

	/// A consumable held that picks its cards itself can be used on the hand an open pack shows.
	#[test]
	fn a_held_consumable_can_be_used_while_a_pack_is_open() {
		let (player, mut desk) = (player(), Desk::default());
		let mut run = shop("PACK");
		run.game.areas.shop_boosters[0].kind = Kind::Booster(Booster::ArcanaNormal1);
		run.game.inject(Inject::Consumable {
			card: Consumable::Spectral(Spectral::Immolate),
			edition: None,
		});
		run.look(&player, &mut desk);
		let cards = |g: &Game| g.areas.deck.len() + g.areas.hand.cards.len() + g.areas.discard.len();
		let before = cards(&run.game);
		for which in [
			(|a| matches!(a, Action::OpenBooster(0))) as fn(&Action) -> bool,
			|a| matches!(a, Action::UseConsumable { index: 0, targets } if targets.len() == 0),
		] {
			let act = run.view.acts.iter().find(|(_, a)| matches!(a, Act::Game(a) if which(a)));
			run.act(usize::from(act.expect("offered").0), Again::default(), &player, &mut desk);
		}
		assert_eq!((run.game.flow.phase, cards(&run.game)), (Phase::Pack, before - 5));
	}

	/// A run with the pack `kind` open that shows `cards`, `hand` cards in hand, and some `held` consumables and jokers.
	fn opened(kind: Booster, cards: &[Consumable], hand: usize, held: &[Consumable], jokers: &[Joker]) -> Run {
		let (player, mut desk) = (player(), Desk::default());
		let mut run = shop("PACK");
		run.game.areas.shop_boosters[0].kind = Kind::Booster(kind);
		run.look(&player, &mut desk);
		let open = run.view.acts.iter().find(|(_, a)| matches!(a, Act::Game(Action::OpenBooster(0))));
		run.act(usize::from(open.expect("offered").0), Again::default(), &player, &mut desk);
		let hold = |g: &mut Game, card: Consumable| g.inject(Inject::Consumable { card, edition: None });
		let g = &mut run.game;
		g.areas.hand.cards.truncate(hand);
		g.areas.pack_cards.clear();
		for &card in cards {
			hold(g, card);
			let card = g.areas.consumables.pop().unwrap();
			g.areas.pack_cards.push(AnyCard::Card(card));
		}
		held.iter().for_each(|&card| hold(g, card));
		jokers.iter().for_each(|&j| g.inject(Inject::joker(j)));
		run.look(&player, &mut desk);
		run
	}

	/// The acts on offer that pick the pack's card `index`.
	fn picks(run: &Run, index: u8) -> Vec<(u16, Act)> {
		let on = |a: &Action| matches!(a, Action::PickPackCard { index: i, .. } if *i == index);
		let picks = |act: &Act| match act {
			Act::Game(a) | Act::Swap { then: a, .. } => on(a),
			Act::Copy { pack, index: i, .. } => *pack && *i == index,
			Act::Move(_) => false,
		};
		run.view.acts.iter().filter(|(_, act)| picks(act)).copied().collect()
	}

	const IMMOLATE: Consumable = Consumable::Spectral(Spectral::Immolate);
	const HANGED: Consumable = Consumable::Tarot(Tarot::HangedMan);
	/// Each of them is used on cards in hand.
	const AIMED: [Consumable; 3] = [
		Consumable::Spectral(Spectral::Cryptid),
		Consumable::Spectral(Spectral::Talisman),
		Consumable::Spectral(Spectral::Trance),
	];

	/// A card that destroys the whole hand is not offered while another pick is due that no card is left for. It stays in sight,
	/// and nothing else of the view moves.
	#[test]
	fn no_pick_leaves_a_pack_without_a_way_out() {
		let mega = |cards: &[Consumable], hand: usize, jokers: &[Joker]| opened(Booster::SpectralMega1, cards, hand, &[], jokers);
		let [a, b, c] = AIMED;
		let run = mega(&[IMMOLATE, a, b, c], 5, &[]);
		assert_eq!(run.game.pack.choices, Some(2));
		assert!(picks(&run, 0).is_empty() && !picks(&run, 1).is_empty());
		let shown: Vec<&Token> = run.view.tokens.iter().filter(|t| t.area == Place::Pack as u8).collect();
		assert_eq!(shown.iter().map(|t| t.id).collect::<Vec<_>>(), [IMMOLATE, a, b, c].map(|c| identity(c.into())));
		assert!(shown[0].x[TOLD..].iter().all(|&x| x == 0.0));
		// One card is left in hand, or a pick that needs none.
		assert!(!picks(&mega(&[IMMOLATE, a, b, c], 6, &[]), 0).is_empty());
		let hole = Consumable::Spectral(Spectral::BlackHole);
		assert!(!picks(&mega(&[IMMOLATE, a, b, hole], 5, &[]), 0).is_empty());
		// It can be the last pick.
		let mut run = mega(&[IMMOLATE, a, b, c], 5, &[]);
		let (first, _) = picks(&run, 2)[0];
		run.act(usize::from(first), Again::default(), &player(), &mut Desk::default());
		assert_eq!((run.game.flow.phase, run.game.pack.choices), (Phase::Pack, Some(1)));
		let (last, _) = picks(&run, 0)[0];
		run.act(usize::from(last), Again::default(), &player(), &mut Desk::default());
		assert!(run.over.is_none() && run.game.flow.phase == Phase::Shop);
	}

	/// A pick that needs room for a joker is a way out where one can be sold, and the run gets there.
	#[test]
	fn a_joker_sold_can_be_the_way_out_of_a_pack() {
		let (player, mut desk) = (player(), Desk::default());
		let [a, b, _] = AIMED;
		for card in [Spectral::Wraith, Spectral::Ankh] {
			for eternal in [false, true] {
				let mut run = opened(Booster::SpectralMega1, &[IMMOLATE, a, b, Consumable::Spectral(card)], 5, &[], &[Joker::Joker; 5]);
				if eternal {
					run.game.areas.jokers.iter_mut().for_each(|c| c.ability.sticker = Some(Sticker::Eternal));
					run.look(&player, &mut desk);
				}
				assert!(!run.game.areas.joker_room());
				assert_eq!(picks(&run, 0).is_empty(), eternal, "{card:?}");
				if eternal {
					continue;
				}
				run.act(usize::from(picks(&run, 0)[0].0), Again::default(), &player, &mut desk);
				assert!(run.game.areas.hand.cards.is_empty());
				let sale = |run: &Run| run.view.acts.iter().find(|(_, a)| matches!(a, Act::Game(Action::SellJoker(_)))).copied();
				while run.over.is_none() && run.game.flow.phase == Phase::Pack {
					let (next, _) = picks(&run, 2).first().copied().or_else(|| sale(&run)).expect("a way on");
					run.act(usize::from(next), Again::default(), &player, &mut desk);
				}
				assert!(run.over.is_none(), "{card:?}");
			}
		}
	}

	/// While another card can be picked no sale is offered for Ankh: there is nothing to choose then.
	#[test]
	fn a_sale_for_ankh_is_offered_only_where_nothing_else_can_be_picked() {
		let cards = [IMMOLATE, Consumable::Spectral(Spectral::Ankh), Consumable::Spectral(Spectral::Hex), AIMED[0]];
		let mut run = opened(Booster::SpectralMega1, &cards, 5, &[], &[Joker::Joker; 5]);
		run.act(usize::from(picks(&run, 0)[0].0), Again::default(), &player(), &mut Desk::default());
		assert!(run.over.is_none() && run.game.flow.phase == Phase::Shop);
	}

	/// Ankh keeps any of the jokers: where the way out hangs on which, a pick that leaves one whatever comes goes first.
	#[test]
	fn a_way_out_of_a_pack_is_not_left_to_chance() {
		let [a, b, _] = AIMED;
		let cards = [Consumable::Spectral(Spectral::Ankh), Consumable::Spectral(Spectral::Wraith), a, b];
		for free in 0..5 {
			let mut run = opened(Booster::SpectralMega1, &cards, 0, &[], &[]);
			for k in 0..5 {
				let edition = (k == free).then_some(Edition::Negative);
				run.game.inject(Inject::Joker { joker: Joker::Joker, edition, eternal: k != free });
			}
			run.look(&player(), &mut Desk::default());
			assert!(run.game.areas.joker_room());
			assert!(!picks(&run, 1).is_empty() && picks(&run, 0).is_empty(), "{free}");
		}
	}

	/// Nor does a consumable held, which leaves all picks due: one is enough to be stuck, and with two both need a card.
	#[test]
	fn no_consumable_held_leaves_a_pack_without_a_way_out() {
		let used = |run: &Run| {
			let used = |act: &Act| match act {
				Act::Game(Action::UseConsumable { targets, .. }) => Some(targets.len()),
				_ => None,
			};
			run.view.acts.iter().filter_map(|(_, act)| used(act)).collect::<Vec<_>>()
		};
		let [a, b, c] = AIMED;
		let hole = Consumable::Spectral(Spectral::BlackHole);
		let soul = Consumable::Spectral(Spectral::Soul);
		let with = |kind: Booster, cards: &[Consumable], hand: usize, held: Consumable| used(&opened(kind, cards, hand, &[held], &[]));
		let (one, two) = (Booster::SpectralNormal1, Booster::SpectralMega1);
		assert!(with(one, &[a, b], 5, IMMOLATE).is_empty());
		assert_eq!(with(one, &[a, b], 6, IMMOLATE), [0]);
		assert_eq!(with(one, &[a, hole], 5, IMMOLATE), [0]);
		assert!(with(two, &[a, b, c, hole], 5, IMMOLATE).is_empty());
		assert_eq!(with(two, &[a, b, soul, hole], 5, IMMOLATE), [0]);
		// The Hanged Man takes two at most, and may still take one of two.
		assert!(with(one, &[a, b], 1, HANGED).is_empty());
		let some = with(one, &[a, b], 2, HANGED);
		assert!(!some.is_empty() && some.iter().all(|&n| n == 1), "{some:?}");
		assert!(with(one, &[a, hole], 2, HANGED).contains(&2));
	}

	/// As the last pick both are offered whatever they leave in hand.
	#[test]
	fn the_last_pick_can_take_the_whole_hand() {
		let [a, ..] = AIMED;
		assert!(!picks(&opened(Booster::SpectralNormal1, &[IMMOLATE, a], 5, &[], &[]), 0).is_empty());
		let whole = |act: &Act| matches!(act, Act::Game(Action::PickPackCard { targets, .. }) if targets.len() == 2);
		let run = opened(Booster::ArcanaNormal1, &[HANGED, Consumable::Tarot(Tarot::Devil)], 2, &[], &[]);
		assert!(picks(&run, 0).iter().any(|(_, act)| whole(act)));
		let run = opened(Booster::ArcanaMega1, &[HANGED, Consumable::Tarot(Tarot::Devil)], 2, &[], &[]);
		assert!(!picks(&run, 0).iter().any(|(_, act)| whole(act)));
	}

	/// With no way out at all what there is to do is offered as ever.
	#[test]
	fn a_pack_without_a_way_out_still_offers_what_there_is() {
		let [a, b, c] = AIMED;
		let hole = Consumable::Spectral(Spectral::BlackHole);
		let run = opened(Booster::SpectralMega1, &[a, b, c, hole], 0, &[], &[]);
		assert_eq!(run.view.acts.len(), 1);
		assert!(!picks(&run, 3).is_empty());
	}

	/// Other deals show what a step brought by luck: the cards of a round, the shop after it, a new one, the cards of a pack.
	#[test]
	fn whatever_chance_brings_is_dealt_again() {
		let (player, mut desk) = (player(), Desk::default());
		let mut g = Game::new_run("AGAIN", Back::Red, Stake::Gold);
		g.run.dollars = 50.0;
		let mut run = Run::new(g, 1);
		run.pause = true;
		run.advance(&player, &mut desk);
		let again = Again { cards: 2, shops: 3 };
		let mut begun = false;
		while run.game.flow.phase != Phase::Shop {
			let first = run.view.offered().next().unwrap();
			let (act, _) = run.chosen(first);
			run.act(first, again, &player, &mut desk);
			let open = run.others.iter().filter(|g| g.over.is_none()).count();
			let shares: f32 = run.others.iter().map(|g| g.share).sum();
			if matches!(act, Act::Move(m) if m.play && m.clear >= 1.0) {
				// The shop shares the whole with its other deals.
				assert_eq!((open, shares), (3, 0.75));
				continue;
			}
			// Other cards make other moves worth a look, as they are drawn from the same deck.
			assert_eq!(run.others.len(), if run.game.flow.phase == Phase::Shop { 5 } else { 2 }, "{act:?}");
			assert!((shares - if run.others.len() == 5 { 11.0 / 12.0 } else { 2.0 / 3.0 }).abs() < 1e-6);
			let moves = |v: &View| v.tokens.iter().filter(|t| usize::from(t.area) >= MOVE).map(|t| t.x).collect::<Vec<_>>();
			begun |= run.others.iter().all(|g| moves(&g.view) != moves(&run.view));
			// A blind too large for the build would end this too soon.
			run.game.blind.chips = run.game.blind.chips.min(run.game.round.chips + 40.0);
		}
		assert!(begun);
		for (which, n) in [
			((|a| matches!(a, Action::Reroll)) as fn(&Action) -> bool, 3),
			(|a| matches!(a, Action::OpenBooster(_)), 3),
			(|a| matches!(a, Action::SkipPack), 0),
		] {
			let act = run.view.acts.iter().find(|(_, a)| matches!(a, Act::Game(a) if which(a)));
			let index = usize::from(act.expect("a shop with packs, and one opened").0);
			run.act(index, again, &player, &mut desk);
			assert_eq!(run.others.iter().filter(|g| g.over.is_none()).count(), n);
		}
		// Where the blind offers no choice, leaving the shop leads right to its first cards.
		run.game.blind_select.skip_tags.big = None;
		run.act(0, again, &player, &mut desk);
		assert_eq!((run.game.flow.phase, run.others.len()), (Phase::Round, 2));
		assert!(run.others.iter().all(|g| g.share == 1.0 / 3.0 && g.over.is_none()));
	}

	/// Mr. Bones saves a run at a quarter of what the blind asks for. With Misprint luck decides whether a last hand that cannot
	/// clear the blind gets there: such a loss is told of with the deals that would have kept the run going.
	#[test]
	fn a_last_hand_that_can_only_save_the_run_is_dealt_again() {
		use sim::Rank::{Ace, Eight, Four, Queen, Six, Ten, Three, Two};
		let (player, mut desk) = (player(), Desk::default());
		let mut g = Game::new_run("BONES", Back::Red, Stake::Gold);
		for joker in [Joker::Misprint, Joker::MrBones] {
			g.inject(Inject::joker(joker));
		}
		g.step(Action::SelectBlind).unwrap();
		let ranks = [Ace, Queen, Ten, Eight, Six, Four, Three, Two];
		for (k, (c, rank)) in g.areas.hand.cards.iter_mut().zip(ranks).enumerate() {
			(c.rank, c.suit) = (rank, Suit::ALL[k % 4]);
		}
		// The ace scores 16 x 24 at most, and is enough for Mr. Bones from 16 x 8 on.
		(g.round.hands_left, g.round.discards_left, g.blind.chips) = (1.0, 0.0, 500.0);
		let mut run = Run::new(g, 1);
		run.pause = true;
		run.advance(&player, &mut desk);
		let ace = run.view.acts.iter().find(|(_, a)| matches!(a, Act::Move(m) if m.play && m.mask & 1 != 0));
		let (index, act) = ace.expect("offered");
		assert!(matches!(act, Act::Move(m) if m.clear == 0.0));
		run.act(usize::from(*index), Again { cards: 7, shops: 0 }, &player, &mut desk);
		assert_eq!(run.others.len(), 7);
		let lost = run.others.iter().filter(|g| g.over == Some(false)).count();
		assert!(0 < lost && lost < 7, "{lost}");
	}

	/// A build is rated as if it were the first one, whatever others are known that differ from it in some cards.
	#[test]
	fn builds_with_other_cards_are_rated_as_if_anew() {
		let (player, luck) = (player(), PseudoRandom::new_untraced("look"));
		let mut r = Xorshift::new(11);
		let mut desk = Desk::default();
		for seed in 0..500 {
			let backs: Vec<Back> = Back::simulated().collect();
			let mut g = Game::new_run(&format!("TRIED{seed}"), backs[seed % backs.len()], Stake::Gold);
			for _ in 0..r.below(6) {
				g.inject(Inject::joker(ALL_JOKERS[r.below(ALL_JOKERS.len())]));
				let sticker = &mut g.areas.jokers.last_mut().unwrap().ability.sticker;
				*sticker = (r.below(3) == 0).then(|| Sticker::Perishable { tally: 1.0 + r.below(5) as f64 });
			}
			let mut change = |g: &mut Game, steel: bool| {
				let k = r.below(g.areas.deck.len());
				let c = &mut g.areas.deck[k];
				match r.below(6) {
					0 => c.rank = Rank::ALL[r.below(13)],
					1 => c.suit = Suit::ALL[r.below(4)],
					2 => c.seal = Some(Seal::ALL[r.below(Seal::ALL.len())]),
					3 => c.core.edition = Some([Edition::Foil, Edition::Holo, Edition::Polychrome][r.below(3)]),
					_ => {
						let e = Enhancement::ALL[r.below(Enhancement::ALL.len())];
						c.enhancement = if e == Enhancement::Steel && !steel { Enhancement::Glass } else { e };
					}
				}
				r.below(3)
			};
			while change(&mut g, seed % 2 == 0) > 0 {}
			g.blind_select.boss = ALL_BLINDS[seed % ALL_BLINDS.len()];
			desk.memo = Memo::default();
			let mut same = |other: &Game| {
				let (a, b) = (power(other, &player, &mut desk, &luck), power(other, &player, &mut Desk::default(), &luck));
				let jokers = || other.areas.jokers.iter().map(|c| c.kind).collect::<Vec<_>>();
				assert_eq!((a.1, a.0.levels, a.0.ahead), (b.1, b.0.levels, b.0.ahead), "{seed}: {:?}", jokers());
			};
			for _ in 0..6 {
				let mut other = g.clone();
				while change(&mut other, seed % 2 == 0) > 0 {}
				same(&other);
				// The level of a hand raised, and the same build against the blinds after the next.
				other.hands.level_up(HandType::ALL[seed % HandType::ALL.len()], 1.0);
				same(&other);
				other.blind_select.states[BlindSlot::Small] = sim::game::BlindStatus::Skipped;
				other.blind_select.states[BlindSlot::Big] = sim::game::BlindStatus::Select;
				other.blind_select.on_deck = Some(BlindSlot::Big);
				same(&other);
			}
		}
	}

	/// A plain view says the same of what is on the table and offers the same actions, but for the joker that makes room
	/// for another.
	#[test]
	fn a_plain_view_leaves_out_only_what_acts_would_change() {
		let mut n = 0;
		for (seed, back) in Back::simulated().enumerate() {
			wander(500 + seed as u64, back, |run, player, desk| {
				if run.game.flow.phase == Phase::Round {
					return;
				}
				let mut other = twin(run);
				other.plain = true;
				other.look(player, desk);
				assert_eq!(run.view.global, other.view.global);
				assert_eq!(run.view.tokens.len(), other.view.tokens.len());
				for (a, b) in run.view.tokens.iter().zip(&other.view.tokens) {
					let told = |t: &Token| {
						let mut x = t.x[..TOLD].to_vec();
						x[WEAKEST] = 0.0;
						x
					};
					assert_eq!((a.id, a.area, told(a)), (b.id, b.area, told(b)));
					assert!(b.x[TOLD..].iter().all(|x| *x == 0.0));
				}
				let kept = |v: &View| {
					let acts = v.acts.iter().filter(|a| !matches!(a.1, Act::Swap { .. }));
					acts.map(|a| a.0).collect::<Vec<_>>()
				};
				assert_eq!(kept(&run.view), kept(&other.view));
				n += 1;
			});
		}
		assert!(n > 400, "{n}");
	}

	/// What a build is told to come to does not hang on where the deck happens to hold a card.
	#[test]
	fn cards_alike_are_told_alike() {
		let (player, mut desk, luck) = (player(), Desk::default(), PseudoRandom::new_untraced("look"));
		let mut levels = |jokers: &[Joker], change: &dyn Fn(&mut PlayingCard)| {
			let mut g = Game::new_run("ALIKE", Back::Red, Stake::Gold);
			for &joker in jokers {
				g.inject(Inject::joker(joker));
			}
			g.areas.deck.iter_mut().for_each(change);
			power(&g, &player, &mut desk, &luck).0.levels
		};
		let near = |a: [f32; LEVELS], b: [f32; LEVELS]| a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-3);
		let bare = levels(&[], &|_| {});
		for enhancement in [Enhancement::Mult, Enhancement::Glass, Enhancement::Bonus, Enhancement::Steel, Enhancement::Lucky] {
			let with = Suit::ALL.map(|suit| {
				levels(&[], &|c| {
					if c.rank == Rank::Nine && c.suit == suit {
						c.enhancement = enhancement;
					}
				})
			});
			// Pairs, two of four cards. Which suit makes the best flush is another matter.
			assert!(with.iter().all(|w| (w[1] - with[0][1]).abs() < 1e-3 && (w[7] - with[0][7]).abs() < 1e-3), "{enhancement:?}: {with:?}");
			assert!(with[0][1] > bare[1] + 1e-3, "{enhancement:?}");
		}
		// A flush of any suit has each of its cards as often.
		let foil = Rank::ALL.map(|rank| {
			levels(&[], &|c| {
				if c.rank == rank && c.suit == Suit::Clubs {
					c.core.edition = Some(Edition::Foil);
				}
			})
		});
		assert!(foil.iter().all(|f| (f[5] - foil[0][5]).abs() < 1e-3) && foil[0][5] > bare[5] + 0.1, "{foil:?}");
		// Any steel card helps alike.
		let steel = [Rank::Two, Rank::Eight, Rank::King].map(|rank| {
			levels(&[], &|c| {
				if c.rank == rank && c.suit == Suit::Hearts {
					c.enhancement = Enhancement::Steel;
				}
			})
		});
		assert!(near(steel[0], steel[1]) && near(steel[0], steel[2]), "{steel:?}");
		// Held or not, steel counts for the jokers that count it: sixteen enhanced cards are enough for Driver's License.
		let made_of = |steel: usize, bonus: usize| {
			move |c: &mut PlayingCard| {
				let at = usize::from(c.rank.id()) - 2 + 13 * (c.suit as usize);
				if at < steel {
					c.enhancement = Enhancement::Steel;
				} else if at < steel + bonus {
					c.enhancement = Enhancement::Bonus;
				}
			}
		};
		let more = |a: [f32; LEVELS], b: [f32; LEVELS]| a[1] - b[1];
		let licence = [(13, 3), (13, 2)].map(|(s, b)| more(levels(&[Joker::DriversLicense], &made_of(s, b)), levels(&[], &made_of(s, b))));
		assert!((licence[0] - 3f32.log2()).abs() < 1e-3 && licence[1].abs() < 1e-3, "{licence:?}");
		let counted = more(levels(&[Joker::SteelJoker], &made_of(13, 0)), levels(&[], &made_of(13, 0)));
		assert!((counted - (1.0 + 0.2 * 13.0f32).log2()).abs() < 1e-2, "{counted}");
		// A copy of Mime works as Mime does.
		let mimes = [[Joker::Blueprint, Joker::Mime], [Joker::Mime, Joker::Mime]].map(|j| levels(&j, &made_of(4, 0)));
		assert!(near(mimes[0], mimes[1]), "{mimes:?}");
		assert!(mimes[0][1] > levels(&[Joker::Mime], &made_of(4, 0))[1] + 1e-2);
		// Jokers for one suit are worth as much whichever it is, and those for held cards something.
		let suits = [Joker::GreedyJoker, Joker::LustyJoker, Joker::WrathfulJoker, Joker::GluttenousJoker].map(|j| levels(&[j], &|_| {}));
		assert!(suits.iter().all(|s| near(*s, suits[0])), "{suits:?}");
		assert!(suits[0][1] > bare[1] + 0.1);
		for joker in [Joker::Baron, Joker::ShootTheMoon, Joker::RaisedFist] {
			assert!(levels(&[joker], &|_| {})[1] > bare[1] + 0.1, "{joker:?}");
		}
		// Bloodstone multiplies for half of the hearts of a flush, luck aside.
		let stone = levels(&[Joker::Bloodstone], &|_| {});
		assert!((stone[5] - bare[5] - 5.0 * 1.25f32.log2()).abs() < 1e-2, "{} {}", stone[5], bare[5]);
	}

	/// A run before the small blind of an `ante`, with these tags for it and for the big one.
	fn before_a_blind(tags: [TagKind; 2], ante: i32) -> Run {
		let mut g = Game::new_run("SKIP", Back::Red, Stake::Gold);
		g.run.ante = ante;
		(g.blind_select.skip_tags.small, g.blind_select.skip_tags.big) = (Some(tags[0]), Some(tags[1]));
		let mut run = Run::new(g, 1);
		run.advance(&player(), &mut Desk::default());
		run
	}

	fn skip(run: &Run) -> Option<usize> {
		run.view.acts.iter().find(|(_, a)| matches!(a, Act::Game(Action::SkipBlind))).map(|a| usize::from(a.0))
	}

	/// What the tag of a skipped blind brings by chance is dealt again: where copies of the run come to see different things.
	#[test]
	fn what_a_tag_draws_is_dealt_again() {
		let (player, mut desk) = (player(), Desk::default());
		let mut drawn = 0;
		for tag in ALL_TAGS {
			let mut run = before_a_blind([tag; 2], 2);
			let index = skip(&run).expect("the small blind can be skipped");
			let mut sight = |deal| {
				let copy = run.branch(index, deal, &player, &mut desk);
				(shown(&copy), copy.view.tokens.iter().map(|t| t.id).collect::<Vec<_>>())
			};
			let first = sight(0);
			let chance = (1..4).any(|deal| sight(deal) != first);
			run.act(index, Again { cards: 2, shops: 3 }, &player, &mut desk);
			assert_eq!(run.others.len(), if chance { 3 } else { 0 }, "{tag:?}");
			drawn += usize::from(chance);
		}
		assert_eq!(drawn, 7);
	}

	/// A blind may be skipped for its tag in any ante, but only while it is up, and never the boss.
	#[test]
	fn a_blind_can_be_skipped_for_its_tag() {
		let mut run = before_a_blind([TagKind::Investment, TagKind::Skip], 1);
		assert_eq!(run.view.acts.len(), 2);
		let index = skip(&run).expect("the small blind can be skipped");
		run.act(index, Again::default(), &player(), &mut Desk::default());
		assert_eq!((place(&run.game), run.game.tags.held.len()), (1, 1));
		let (money, index) = (run.game.run.dollars, skip(&run).expect("so can the big one"));
		run.act(index, Again::default(), &player(), &mut Desk::default());
		assert_eq!((place(&run.game), run.game.run.dollars - money), (2, 10.0));
		assert_eq!(run.game.flow.phase, Phase::Round);
		for run in [before_a_blind([TagKind::Voucher, TagKind::Investment], 1), before_a_blind([TagKind::Double; 2], 7)] {
			assert_eq!((run.game.flow.phase, run.view.acts.len()), (Phase::BlindSelect, 2));
			assert!(skip(&run).is_some());
		}
		// Every Double Tag held has it paid again.
		for (tag, held, paid) in [
			(TagKind::Economy, 0, 10.0),
			(TagKind::Economy, 1, 30.0),
			(TagKind::Skip, 0, 5.0),
			(TagKind::Skip, 2, 15.0),
			(TagKind::Handy, 0, 40.0),
			(TagKind::Handy, 1, 80.0),
			(TagKind::Garbage, 1, 8.0),
		] {
			let mut run = before_a_blind([tag; 2], 1);
			for id in 0..held {
				run.game.tags.held.push(sim::game::Tag {
					kind: TagKind::Double,
					triggered: false,
					orbital_hand: None,
					id: 100 + id,
				});
			}
			(run.game.run.dollars, run.game.run.hands_played, run.game.run.unused_discards) = (10.0, 40.0, 4.0);
			run.look(&player(), &mut Desk::default());
			let index = skip(&run).expect("the small blind can be skipped");
			let stated = run.view.tokens[(index - VERBS) / 2].x[11];
			let mut after = run.game.clone();
			after.step(Action::SkipBlind).unwrap();
			assert_eq!((after.run.dollars - 10.0, stated), (paid, paid as f32 / 10.0), "{tag:?} with {held}");
		}
	}

	/// A hand whose cards all have an enhancement can still be given another one, and what that brings is stated. Where games do
	/// not count the best card for it is shown and one of the others, any of them.
	#[test]
	fn a_card_that_has_everything_can_still_be_changed() {
		let sets = |seed: u64, close: bool| {
			let mut g = Game::new_run("CHANGE", Back::Red, Stake::Gold);
			for c in &mut g.areas.deck {
				c.enhancement = Enhancement::Bonus;
			}
			// In danger those that help the most at once are shown as well.
			for hand in HandType::ALL {
				g.hands.level_up(hand, 15.0);
			}
			g.inject(Inject::Consumable {
				card: Consumable::Tarot(Tarot::Justice),
				edition: None,
			});
			let mut run = Run::new(g, seed);
			run.close = close;
			run.advance(&player(), &mut Desk::default());
			if run.game.flow.phase == Phase::BlindSelect {
				run.act(0, Again::default(), &player(), &mut Desk::default());
			}
			let targets = (0..run.view.tokens.len()).filter(|&k| run.view.tokens[k].area == Place::Target as u8);
			let told = targets.inspect(|&k| {
				assert_eq!(run.view.tokens[k].x[side(0)][1], 1.0);
				assert!(run.view.offered().any(|i| i == VERBS + 2 * k));
			});
			told.map(|k| run.view.tokens[k].x[PLAIN..PLAIN + FACE].to_vec()).collect::<Vec<_>>()
		};
		let all = sets(1, true);
		assert_eq!(all.len(), 4);
		let mut seen = [0; 4];
		for seed in 0..40 {
			let two = sets(seed, false);
			assert!(two.len() == 2 && two[0] == all[0]);
			seen[all.iter().position(|x| *x == two[1]).unwrap()] += 1;
		}
		assert!(seen[0] == 0 && seen[1..].iter().all(|&n| n >= 5), "{seen:?}");
	}

	/// Where two cards are left to change both are shown, whatever is drawn.
	#[test]
	fn the_last_two_cards_to_change_are_both_shown() {
		let mut g = Game::new_run("CHANGE", Back::Red, Stake::Gold);
		g.inject(Inject::Consumable {
			card: Consumable::Tarot(Tarot::Devil),
			edition: None,
		});
		for seed in 0..20 {
			let mut run = Run::new(g.clone(), seed);
			run.advance(&player(), &mut Desk::default());
			if run.game.flow.phase == Phase::BlindSelect {
				run.act(0, Again::default(), &player(), &mut Desk::default());
			}
			for c in run.game.areas.hand.cards.iter_mut().skip(2) {
				c.enhancement = Enhancement::Bonus;
			}
			run.look(&player(), &mut Desk::default());
			let shown = run.view.tokens.iter().filter(|t| t.area == Place::Target as u8).count();
			assert_eq!(shown, 2, "{seed}");
		}
	}

	/// The blinds ahead are the ones the game sets, below ante 1 too, and a known boss counts with what it debuffs.
	#[test]
	fn the_blinds_ahead_are_the_ones_to_come() {
		let mut g = Game::new_run("AHEAD", Back::Red, Stake::Gold);
		for ante in [0, 1, 7, 8] {
			g.run.ante = ante;
			let base = [100.0, 300.0, 110_000.0, 200_000.0][[0, 1, 7, 8].iter().position(|&a| a == ante).unwrap()];
			let blinds = upcoming(&g);
			assert_eq!(blinds[0].chips, base);
			assert_eq!(blinds[2].boss, Some(g.blind_select.boss));
			assert_eq!(blinds[3].chips, [300.0, 1000.0, 200_000.0, 0.0][[0, 1, 7, 8].iter().position(|&a| a == ante).unwrap()]);
		}
		g.run.ante = 4;
		for c in &mut g.areas.deck {
			(c.rank, c.suit) = (Rank::King, Suit::Hearts);
		}
		let luck = PseudoRandom::new_untraced("test");
		let mut chance = |boss| {
			g.blind_select.boss = boss;
			power(&g, &player(), &mut Desk::default(), &luck).0.ahead
		};
		let (tooth, plant, head) = (chance(BlindKind::Tooth), chance(BlindKind::Plant), chance(BlindKind::Head));
		assert!(tooth[2] != plant[2] && plant == head, "{tooth:?} {plant:?} {head:?}");
		assert_eq!(tooth[..2], plant[..2]);
	}

	/// A joker that perishes counts as ever up to then, and from then on as the game has it once it has perished.
	#[test]
	fn a_joker_counts_until_it_perishes() {
		use Joker as J;
		let (player, luck) = (player(), PseudoRandom::new_untraced("test"));
		let given = [J::Cavendish, J::Juggler, J::Drunkard, J::Oops, J::MerryAndy, J::Troubadour, J::Stuntman, J::TurtleBean, J::Popcorn, J::Burglar, J::Chicot];
		for (n, joker) in given.into_iter().enumerate() {
			for beside in [J::Bloodstone, J::Banner, J::Baron, J::Blueprint] {
				let boss = [BlindKind::Head, BlindKind::Water, BlindKind::Needle, BlindKind::Psychic][n % 4];
				let told = |tally: Option<f64>| {
					let mut g = Game::new_run("PERISH", Back::Red, Stake::Gold);
					[beside, joker].into_iter().for_each(|j| g.inject(Inject::joker(j)));
					g.areas.jokers[1].ability.sticker = tally.map(|tally| Sticker::Perishable { tally });
					g.blind_select.boss = boss;
					// The game looks at what has perished as a blind begins.
					g.step(Action::SelectBlind).unwrap();
					assert_eq!(g.areas.jokers[1].core.debuff, tally == Some(0.0));
					power(&g, &player, &mut Desk::default(), &luck).0.ahead
				};
				let (ever, never) = (told(None), told(Some(0.0)));
				for tally in 1..=5 {
					let ahead = told(Some(tally as f64));
					assert_eq!(ahead[..tally], ever[..tally], "{joker:?} beside {beside:?}, {tally} left");
					assert_eq!(ahead[tally..], never[tally..], "{joker:?} beside {beside:?}, {tally} left");
				}
			}
		}
	}

	/// What wears off with the rounds counts in every blind for what is left of it by then.
	#[test]
	fn what_wears_off_counts_for_what_is_left() {
		use Joker as J;
		let (player, luck) = (player(), PseudoRandom::new_untraced("test"));
		// The chances with a joker that bears these numbers, with none if there is none, and with so many more cards in hand.
		let told = |joker: Option<(Joker, [f64; 4])>, more: f64, boss: BlindKind| {
			let mut g = Game::new_run("WEAR", Back::Red, Stake::Gold);
			g.blind_select.boss = boss;
			g.areas.hand.limit.change(more);
			if let Some((joker, numbers)) = joker {
				g.inject(Inject::joker(joker));
				let a = &mut g.areas.jokers[0].ability;
				[a.mult, a.chips, a.x_mult, a.extra] = numbers;
			}
			power(&g, &player, &mut Desk::default(), &luck).0.ahead
		};
		let hook = BlindKind::Hook;
		let none = told(None, 0.0, hook);
		// A joker, and one that adds the same but keeps it with the number it has by every blind, or nothing once it is gone.
		type Left = fn(f64) -> Option<(Joker, [f64; 4])>;
		let cases: [(Joker, [f64; 4], Left); 8] = [
			(J::Popcorn, [20.0, 0.0, 1.0, 0.0], |k| (k < 5.0).then_some((J::Flash, [20.0 - 4.0 * k, 0.0, 1.0, 0.0]))),
			(J::IceCream, [0.0, 100.0, 1.0, 0.0], |k| Some((J::Castle, [0.0, 100.0 - 15.0 * k, 1.0, 0.0]))),
			(J::IceCream, [0.0, 20.0, 1.0, 0.0], |k| (k < 2.0).then_some((J::Castle, [0.0, 20.0 - 15.0 * k, 1.0, 0.0]))),
			(J::Selzer, [0.0, 0.0, 1.0, 10.0], |k| (k < 4.0).then_some((J::Selzer, [0.0, 0.0, 1.0, 1000.0]))),
			(J::GrosMichel, [15.0, 0.0, 1.0, 0.0], |k| (k < 4.0).then_some((J::Flash, [15.0, 0.0, 1.0, 0.0]))),
			(J::Campfire, [0.0, 0.0, 3.0, 0.0], |k| (k < 3.0).then_some((J::Constellation, [0.0, 0.0, 3.0, 0.0]))),
			(J::HitTheRoad, [0.0, 0.0, 2.0, 0.0], |k| (k < 1.0).then_some((J::Constellation, [0.0, 0.0, 2.0, 0.0]))),
			(J::Cavendish, [0.0, 0.0, 1.0, 0.0], |_| Some((J::Constellation, [0.0, 0.0, 3.0, 0.0]))),
		];
		for (joker, numbers, left) in cases {
			let ahead = told(Some((joker, numbers)), 0.0, hook);
			for (k, told_of) in ahead.into_iter().enumerate() {
				assert_eq!(told_of, told(left(k as f64), 0.0, hook)[k], "{joker:?} {numbers:?}, blind {k}");
			}
			assert_ne!(ahead[0], none[0], "{joker:?}");
		}
		let bean = told(Some((J::TurtleBean, [0.0, 0.0, 1.0, 5.0])), 0.0, hook);
		(0..AHEAD).for_each(|k| assert_eq!(bean[k], told(None, 5.0 - k as f64, hook)[k], "Turtle Bean, blind {k}"));
		// A single hand is the last one, and without discards none is left.
		for (boss, joker, like) in [
			(BlindKind::Needle, J::Acrobat, (J::Cavendish, [0.0, 0.0, 1.0, 0.0])),
			(BlindKind::Water, J::MysticSummit, (J::Flash, [15.0, 0.0, 1.0, 0.0])),
		] {
			let (counts, same) = (told(Some((joker, [0.0, 0.0, 1.0, 0.0])), 0.0, boss), told(Some(like), 0.0, boss));
			assert!(counts[2] == same[2] && counts[1] != same[1], "{joker:?} {counts:?} {same:?}");
		}
	}

	/// Jokers wear off before they perish, no faster than the hands left allow, and by the odds of every round.
	#[test]
	fn the_way_goes_round_by_round() {
		use Joker as J;
		let (player, luck) = (player(), PseudoRandom::new_untraced("test"));
		let told = |jokers: &[Joker], set: &dyn Fn(&mut Game)| {
			let mut g = Game::new_run("ROUNDS", Back::Red, Stake::Gold);
			jokers.iter().for_each(|&j| g.inject(Inject::joker(j)));
			g.step(Action::SelectBlind).unwrap();
			set(&mut g);
			power(&g, &player, &mut Desk::default(), &luck).0.ahead
		};
		let sticker = |tally: f64| Some(Sticker::Perishable { tally });
		// Popcorn that comes to its end leaves its place, even in the round it would have perished in.
		let eaten = told(&[J::Popcorn, J::Abstract], &|g| {
			let a = &mut g.areas.jokers[0].ability;
			(a.mult, a.sticker) = (4.0, sticker(1.0));
		});
		assert_eq!(eaten[1..], told(&[J::Abstract], &|_| {})[1..]);
		// The last hand of a round takes no more than five chips, three later ones all that are left.
		let melted = told(&[J::IceCream], &|g| (g.areas.jokers[0].ability.chips, g.round.hands_left) = (10.0, 1.0));
		assert_eq!(melted[1], told(&[J::Castle], &|g| g.areas.jokers[0].ability.chips = 5.0)[1]);
		assert_eq!(melted[2..], told(&[], &|_| {})[2..]);
		// Where Gros Michel is twice as likely to go in the first round it is gone by the fourth blind, else by the fifth: Oops
		// perishes before that is drawn if it lies to the left.
		let without = told(&[J::Oops], &|g| (g.areas.jokers[0].core.debuff, g.run.probabilities) = (true, 1.0));
		for (oops, end) in [(1, 3), (0, 4)] {
			let jokers = if oops == 0 { [J::Oops, J::GrosMichel] } else { [J::GrosMichel, J::Oops] };
			let michel = told(&jokers, &|g| g.areas.jokers[oops].ability.sticker = sticker(1.0));
			assert!(michel[end - 1] != without[end - 1] && michel[end] == without[end], "{jokers:?}");
		}
		// Which hands were played counts for Card Sharp in this round alone.
		let played = told(&[J::CardSharp], &|g| g.hands[HandType::Pair].played_this_round = 1.0);
		assert_eq!(played[1..], told(&[J::CardSharp], &|_| {})[1..]);
		// A larger hand holds more kings in the next round alone.
		let tag = sim::game::Tag { kind: TagKind::Juggle, triggered: false, orbital_hand: None, id: 1 };
		let kings = |juggled: bool, more: f64| {
			let mut g = Game::new_run("ROUNDS", Back::Red, Stake::Gold);
			g.inject(Inject::joker(J::Baron));
			g.areas.hand.limit.change(more);
			g.tags.held.extend(juggled.then_some(tag));
			power(&g, &player, &mut Desk::default(), &luck).0.ahead
		};
		assert_eq!(kings(true, 0.0)[0], kings(false, 3.0)[0]);
		assert_eq!(kings(true, 0.0)[1..], kings(false, 0.0)[1..]);
		// What is known of a build with more hands left tells nothing of one that wears off less.
		let mut desk = Desk::default();
		let mut g = Game::new_run("ROUNDS", Back::Red, Stake::Gold);
		g.inject(Inject::joker(J::IceCream));
		g.step(Action::SelectBlind).unwrap();
		g.areas.jokers[0].ability.chips = 10.0;
		for hands in [2.0, 1.0] {
			g.round.hands_left = hands;
			let ahead = power(&g, &player, &mut desk, &luck).0.ahead;
			assert_eq!(ahead, power(&g, &player, &mut Desk::default(), &luck).0.ahead, "{hands} left");
		}
		// A build is told by the blind it meets, not by how many others it was before: the hand just played is forgotten by the
		// second blind, and what Campfire has by the fourth.
		let mut desk = Desk::default();
		let mut g = Game::new_run("ROUNDS", Back::Red, Stake::Gold);
		[J::CardSharp, J::Campfire].into_iter().for_each(|j| g.inject(Inject::joker(j)));
		g.step(Action::SelectBlind).unwrap();
		g.areas.jokers[1].ability.x_mult = 2.0;
		for (played, hands) in [(0.0, 4.0), (1.0, 3.0)] {
			(g.hands[HandType::Pair].played_this_round, g.round.hands_left) = (played, hands);
			let ahead = power(&g, &player, &mut desk, &luck).0.ahead;
			assert_eq!(ahead, power(&g, &player, &mut Desk::default(), &luck).0.ahead, "{played} played");
		}
	}

	/// The size of a hand is told for every blind without what holds for one round alone.
	#[test]
	fn a_hand_is_larger_or_smaller_for_one_round() {
		let sizes = |g: &Game| upcoming(g).map(|b| b.size);
		let mut g = Game::new_run("SIZES", Back::Red, Stake::Gold);
		g.blind_select.boss = BlindKind::Manacle;
		assert_eq!(sizes(&g), [8, 8, 7, 8, 8, 8]);
		g.tags.held.push(sim::game::Tag { kind: TagKind::Juggle, triggered: false, orbital_hand: None, id: 1 });
		assert_eq!(sizes(&g), [11, 8, 7, 8, 8, 8]);
		g.step(Action::SelectBlind).unwrap();
		assert_eq!((g.areas.hand.limit.limit, sizes(&g)), (11.0, [11, 8, 7, 8, 8, 8]));
		let mut g = Game::new_run("SIZES", Back::Red, Stake::Gold);
		g.blind_select.boss = BlindKind::Manacle;
		for slot in [BlindSlot::Small, BlindSlot::Big] {
			g.blind_select.states[slot] = sim::game::BlindStatus::Defeated;
		}
		g.blind_select.states[BlindSlot::Boss] = sim::game::BlindStatus::Select;
		g.blind_select.on_deck = Some(BlindSlot::Boss);
		g.inject(Inject::joker(Joker::Luchador));
		g.step(Action::SelectBlind).unwrap();
		assert_eq!((g.areas.hand.limit.limit, sizes(&g)[..3].to_vec()), (7.0, vec![7, 8, 8]));
		g.step(Action::SellJoker(0)).unwrap();
		assert_eq!((g.areas.hand.limit.limit, sizes(&g)[..3].to_vec()), (8.0, vec![8, 8, 8]));
	}

	/// The jokers said to change no score do not, whatever others are held.
	#[test]
	fn idle_jokers_change_no_score() {
		let luck = PseudoRandom::new_untraced("test");
		let (mut r, mut desk) = (Xorshift::new(5), Desk::default());
		let backs: Vec<Back> = Back::simulated().collect();
		let others: Vec<Joker> = ALL_JOKERS.into_iter().filter(|j| !COUNT_TURNS.contains(j)).collect();
		for (n, joker) in IDLE.into_iter().cycle().take(40 * IDLE.len()).enumerate() {
			let mut g = Game::new_run(&format!("IDLE{n}"), backs[n % backs.len()], Stake::Gold);
			(0..3).for_each(|_| g.inject(Inject::joker(others[r.below(others.len())])));
			g.inject(Inject::joker(joker));
			let at = r.below(g.areas.jokers.len());
			let c = g.areas.jokers.pop().unwrap();
			g.areas.jokers.insert(at, c);
			let with = typical(&g, &mut desk, &luck);
			g.areas.jokers[at].core.debuff = true;
			let others = || g.areas.jokers.iter().map(|c| c.kind).collect::<Vec<_>>();
			assert_eq!(with, typical(&g, &mut desk, &luck), "{joker:?} among {:?}", others());
		}
	}

	/// Crimson Heart disables a build's only joker; Verdant Leaf leaves the cards alone once the joker that is missed
	/// least is sold.
	#[test]
	fn the_last_bosses_count_with_what_they_do() {
		let mut g = Game::new_run("LAST", Back::Red, Stake::Gold);
		g.inject(Inject::joker(Joker::Cavendish));
		let luck = PseudoRandom::new_untraced("test");
		let chance = |g: &Game| power(g, &player(), &mut Desk::default(), &luck).0.ahead;
		g.blind_select.boss = BlindKind::FinalHeart;
		let mut other = g.clone();
		other.areas.jokers[0].core.debuff = true;
		assert_eq!(chance(&g)[2], chance(&other)[2]);
		assert_ne!(chance(&g)[0], chance(&other)[0]);
		// Which of two jokers it disables first plays no part, even where one of them changes what makes a hand.
		let pair = |jokers: [Joker; 2]| {
			let mut g = Game::new_run("LAST", Back::Red, Stake::Gold);
			for joker in jokers {
				g.inject(Inject::joker(joker));
			}
			g.blind_select.boss = BlindKind::FinalHeart;
			chance(&g)[2]
		};
		let (one, two) = (pair([Joker::FourFingers, Joker::Joker]), pair([Joker::Joker, Joker::FourFingers]));
		assert!((one - two).abs() < 1e-6, "{one} {two}");
		// A joker that has perished already is none it can take away: the other one is, as if it were alone.
		let mut two = Game::new_run("LAST", Back::Red, Stake::Gold);
		for joker in [Joker::Jolly, Joker::Cavendish] {
			two.inject(Inject::joker(joker));
		}
		two.areas.jokers[0].ability.sticker = Some(Sticker::Perishable { tally: 0.0 });
		two.areas.jokers[0].core.debuff = true;
		two.blind_select.boss = BlindKind::FinalHeart;
		assert_eq!(chance(&two)[2], chance(&g)[2]);

		g.inject(Inject::joker(Joker::Joker));
		g.blind_select.boss = BlindKind::FinalLeaf;
		for slot in [BlindSlot::Small, BlindSlot::Big] {
			g.blind_select.states[slot] = sim::game::BlindStatus::Defeated;
		}
		g.blind_select.states[BlindSlot::Boss] = sim::game::BlindStatus::Select;
		g.blind_select.on_deck = Some(BlindSlot::Boss);
		g.step(Action::SelectBlind).unwrap();
		assert!(g.areas.hand.cards.iter().all(|c| c.core.debuff));
		let mut run = Run::new(g, 1);
		run.shed(&player(), &mut Desk::default());
		let a = &run.game.areas;
		assert!(a.jokers.iter().map(|c| c.kind).eq([Kind::Joker(Joker::Cavendish)]));
		assert!(a.hand.cards.iter().all(|c| !c.core.debuff));
	}

	/// What a token says an action brings is what the build is worth once it is taken, copying jokers included.
	#[test]
	fn an_action_brings_what_is_stated() {
		let (mut n, luck) = (0, PseudoRandom::new_untraced("look"));
		for (seed, back) in Back::simulated().enumerate() {
			wander(300 + seed as u64, back, |run, player, desk| {
				// The money it leaves is known even where the rest is up to chance.
				for &(index, act) in &run.view.acts {
					let Some(k) = usize::from(index).checked_sub(VERBS) else { continue };
					let x = &run.view.tokens[k / 2].x[side(k % 2)];
					if matches!(act, Act::Move(_)) || x[0] != 1.0 {
						continue;
					}
					let mut other = twin(run);
					other.apply(act, desk);
					let brought = (other.game.run.dollars - run.game.run.dollars) as f32 / 10.0;
					assert_eq!(x[2 + LEVELS + AHEAD + 1], brought.clamp(-3.0, 3.0), "{act:?}");
				}
				if !matches!(run.game.flow.phase, Phase::Shop | Phase::Pack) {
					return;
				}
				let mut copy = None;
				let g = assumed(&run.game, &mut copy, "look");
				let now = power(g, player, &mut Desk::default(), &luck).0;
				for &(index, act) in &run.view.acts {
					let Some(k) = usize::from(index).checked_sub(VERBS) else { continue };
					let x = &run.view.tokens[k / 2].x[side(k % 2)];
					if x[1] != 1.0 {
						continue;
					}
					let mut other = twin(run);
					other.game = g.clone();
					other.apply(act, desk);
					let then = power(&other.game, player, &mut Desk::default(), &luck).0;
					let stated: Vec<f32> = x[2..2 + LEVELS + AHEAD].to_vec();
					let levels = (0..LEVELS).map(|k| ((then.levels[k] - now.levels[k]) / 2.0).clamp(-2.0, 2.0));
					let ahead = (0..AHEAD).map(|k| then.ahead[k] - now.ahead[k]);
					assert_eq!(stated, levels.chain(ahead).collect::<Vec<_>>(), "{act:?} with {:?}", run.game.areas.jokers.iter().map(|c| c.kind).collect::<Vec<_>>());
					n += 1;
				}
			});
		}
		assert!(n > 2000, "{n}");
	}

	#[test]
	fn every_offered_action_is_one_the_game_takes() {
		for seed in 0..40u64 {
			let back = Back::simulated().nth(seed as usize % 15).unwrap();
			wander(100 + seed, back, |run, player, desk| {
				for index in run.view.offered() {
					let mut other = twin(run);
					other.look(player, desk);
					let &(_, act) = other.view.acts.iter().find(|&&(i, _)| usize::from(i) == index).unwrap();
					other.apply(act, desk);
					// A last hand may well be lost.
					assert!(other.over.is_none() || other.game.flow.phase == Phase::GameOver, "{act:?} refused");
				}
			});
		}
	}
}
