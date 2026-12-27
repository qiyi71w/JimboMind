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
use sim::game::{Blind, BlindSlot, HandLevels, Phase, Round, Scratch, State};
use sim::hand_eval::evaluate;
use sim::rng::{PseudoRandom, splitmix64};
use sim::{Action, ActionError, CardMask, Game, PlayingCard};

use crate::odds::{
	Ahead, Choice, InRound, LEVELS, Move, Player, Row, Typical, Work, assumed, copies, hide, lay_out, looks, put_in_order, redeal, undrawn,
};
use crate::spoils::Spoils;

/// Tokens of one observation at most.
pub const TOKENS: usize = 48;
/// The global inputs from here on say what cards are held, and after `FACE` of them what cards may still be drawn.
const CARDS: usize = 256;
pub const GLOBAL: usize = CARDS + 2 * FACE + 6;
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
/// The inputs of a token that say what it is; the others say what acting on it would change.
pub const TOLD: usize = TURN + 18;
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
/// Plays and discards shown at each decision of a round at most.
const PLAYS: usize = 8;
const DISCARDS: usize = 16;
/// The tags for which skipping a blind is offered, up to the ante `LURED`. For any other, or later on, the money, the shop
/// and the cards that go with a blind win more games.
const LURES: [TagKind; 10] = [
	TagKind::Investment,
	TagKind::Holo,
	TagKind::Coupon,
	TagKind::Charm,
	TagKind::Buffoon,
	TagKind::Foil,
	TagKind::Polychrome,
	TagKind::Skip,
	TagKind::Economy,
	TagKind::TopUp,
];
const LURED: i32 = 2;

/// The money the `tag` of a skipped blind pays at once, and again for every Double Tag held.
fn pays(g: &Game, tag: TagKind) -> f64 {
	let held = g.tags.held.iter().filter(|t| t.kind == TagKind::Double).count();
	let after = (0..=held).fold(g.run.dollars, |dollars, _| match tag {
		TagKind::Skip => dollars + 5.0 * (g.run.skips + 1.0),
		TagKind::Economy => dollars + dollars.clamp(0.0, 40.0),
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
	fn take(self, g: &mut Game) -> Result<(), ActionError> {
		match self {
			Act::Game(a) => g.step(a),
			Act::Copy { pack, index, from, to } => {
				// A selection has no place for cards past its last one, however large the hand is.
				let last = (g.areas.hand.cards.len().min(CardMask::CAPACITY) - 1) as u8;
				if to != last {
					g.step(Action::MoveHand { from: to, to: last })?;
				}
				let from = if from > to { from - 1 } else { from };
				let mut targets = CardMask::EMPTY;
				targets.insert(usize::from(from));
				targets.insert(usize::from(last));
				g.step(if pack {
					Action::PickPackCard { index, targets }
				} else {
					Action::UseConsumable { index, targets }
				})
			}
			Act::Swap { joker, then } => {
				g.step(Action::SellJoker(joker))?;
				g.step(then)
			}
			Act::Move(m) => g.step(m.action()),
		}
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
	memo: Memo,
}

/// All that decides what hands score, as [`set_stage`] leaves it.
struct Build {
	cards: Arc<Vec<PlayingCard>>,
	jokers: Vec<Card>,
	/// The consumables, if a voucher has the planets among them count.
	held: Option<Vec<Kind>>,
	hands: HandLevels,
	round: Round,
	/// Money, tarots used, probabilities, hands played, skips, the deck's first size, joker slots.
	numbers: [f64; 7],
}

impl Build {
	fn numbers(stage: &Game) -> [f64; 7] {
		let (r, slots) = (&stage.run, stage.areas.limits.jokers.limit);
		let tarots = stage.history.consumable_usage_tarot;
		[r.dollars, tarots, r.probabilities, r.hands_played, r.skips, r.starting_deck_size, slots]
	}

	fn held(stage: &Game) -> Option<impl Iterator<Item = Kind> + '_> {
		let counts = stage.history.used_vouchers.contains(Voucher::Observatory);
		counts.then(|| stage.areas.consumables.iter().map(|c| c.kind))
	}

	/// The build on `stage`; it shares its cards with one of those `known`, if they are the same.
	fn on<'a>(stage: &Game, known: impl Iterator<Item = &'a Known>) -> Build {
		let a = &stage.areas;
		let (all, n) = (|| a.deck.iter().chain(&a.hand.cards), a.deck.len() + a.hand.cards.len());
		let deck = known.map(|k| &k.build.cards).find(|c| c.len() == n && c.iter().eq(all()));
		Build {
			cards: deck.map_or_else(|| Arc::new(all().copied().collect()), Arc::clone),
			jokers: a.jokers.clone(),
			held: Build::held(stage).map(Iterator::collect),
			hands: stage.hands,
			round: stage.round,
			numbers: Build::numbers(stage),
		}
	}

	/// The hand whose level alone sets `stage` apart, whatever its cards are, nothing if they are the same.
	fn alike(&self, stage: &Game) -> Option<Option<HandType>> {
		if self.jokers != stage.areas.jokers {
			return None;
		}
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

	fn has_cards_of(&self, stage: &Game) -> bool {
		let a = &stage.areas;
		self.cards.len() == a.deck.len() + a.hand.cards.len() && self.cards.iter().eq(a.deck.iter().chain(&a.hand.cards))
	}
}

/// Jokers that count the cards in hand while others score, or have them score.
const COUNT_HELD: [Joker; 6] =
	[Joker::Baron, Joker::ShootTheMoon, Joker::RaisedFist, Joker::Blackboard, Joker::ReservedParking, Joker::Splash];
/// Jokers that count what the cards of the whole deck are.
const COUNT_DECK: [Joker; 3] = [Joker::SteelJoker, Joker::Stone, Joker::DriversLicense];

/// A build with its typical scores, those against a boss that debuffs cards or hands, and its power against the `blinds`.
struct Known {
	build: Arc<Build>,
	typical: Typical,
	opposed: Option<(BlindKind, Typical)>,
	blinds: [Ahead; AHEAD],
	power: Power,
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

	/// The build on `stage`, best of all rated against `blinds`; else one that differs in the level of the hand returned
	/// with it.
	fn find(&mut self, stage: &Game, blinds: &[Ahead; AHEAD]) -> Option<(Arc<Known>, Option<HandType>)> {
		let mut best: Option<(u8, usize, Option<HandType>)> = None;
		for (i, (_, k)) in self.0.iter().enumerate().rev() {
			let Some(hand) = k.build.alike(stage).filter(|_| k.build.has_cards_of(stage)) else { continue };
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

/// The blinds from the next one on, as far as the player knows them.
fn upcoming(g: &Game) -> [Ahead; AHEAD] {
	const BASE: [f64; 8] = [300.0, 1000.0, 3200.0, 9000.0, 25000.0, 60000.0, 110_000.0, 200_000.0];
	let first = facing(g).index();
	let (hands, discards) = (g.round.base_hands, g.round.base_discards);
	let size = g.areas.hand.limit.limit;
	let chicot = g.areas.jokers.iter().any(|c| c.is_active_joker(Joker::Chicot));
	std::array::from_fn(|k| {
		let (ante, slot) = (g.run.ante + ((first + k) / 3) as i32, BlindSlot::ALL[(first + k) % 3]);
		let base = match usize::try_from(ante - 1) {
			Ok(ante) => BASE.get(ante).copied().unwrap_or(0.0),
			Err(_) => 100.0,
		};
		let chips = base * g.setup.starting_params.ante_scaling;
		let known = (ante == g.run.ante && !(chicot && slot == BlindSlot::Boss)).then(|| g.blind_select.kind(slot));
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
	level_out(s);
	s
}

/// Sets what changes with every blind, but counts for nothing with the jokers on the stage `s`, to the same as ever.
fn level_out(s: &mut Game) {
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
		level(&mut h.played_this_round, repeats, 0.0);
	}
	for c in &mut s.areas.jokers {
		let core = &mut c.core;
		(core.base_cost, core.extra_cost, core.cost, c.ability.extra_value) = (0.0, 0.0, 0.0, 0.0);
		level(&mut core.sell_cost, sales, 0.0);
		level(&mut core.hands_played_at_create, hands, 0.0);
		if let Some(Sticker::Perishable { tally }) = &mut c.ability.sticker {
			*tally = tally.min(1.0);
		}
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

/// Whether `boss` changes what hands score.
fn bends(boss: BlindKind) -> bool {
	use BlindKind as B;
	matches!(
		boss,
		B::Arm
			| B::Flint
			| B::Club
			| B::Goad
			| B::Head
			| B::Window
			| B::Plant
			| B::Pillar
			| B::FinalLeaf
			| B::FinalHeart
	)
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
	let near = desk.memo.find(stage, &blinds);
	if let Some((known, None)) = &near
		&& known.blinds == blinds
	{
		return (known.power, known.typical);
	}
	let scores = |stage: &Game, of: &dyn Fn(&Known) -> Option<&Typical>, scratch: &mut Scratch| {
		match near.as_ref().and_then(|(k, hand)| Some((of(k)?, *hand))) {
			Some((t, None)) => *t,
			known => Typical::work_out(stage, luck, scratch, known.and_then(|(t, hand)| Some((t, hand?)))),
		}
	};
	let build = match &near {
		Some((k, None)) => Arc::clone(&k.build),
		_ => Arc::new(Build::on(stage, desk.memo.0.iter().map(|(_, k)| &**k))),
	};
	let typical = scores(stage, &|k| Some(&k.typical), &mut desk.work.scratch);
	let (mut ahead, mut opposed) = ([1.0; AHEAD], None);
	let levels = rate(player, stage, &typical, &blinds, &mut ahead);
	for (blind, ahead) in blinds.iter().zip(&mut ahead) {
		let Some(boss) = blind.boss.filter(|&b| bends(b)) else { continue };
		if matches!(boss, BlindKind::FinalHeart | BlindKind::FinalLeaf) {
			*ahead = against(g, boss, blind, player, desk, luck).0;
			continue;
		}
		let stage = set_stage(g, &mut desk.stage);
		oppose(stage, boss);
		let t = scores(stage, &|k| k.opposed.as_ref().filter(|o| o.0 == boss).map(|o| &o.1), &mut desk.work.scratch);
		rate(player, stage, &t, std::slice::from_ref(blind), std::slice::from_mut(ahead));
		opposed = Some((boss, t));
	}
	let power = Power { levels, ahead };
	let known = Known {
		build,
		typical,
		opposed,
		blinds,
		power,
	};
	desk.memo.0.push((0, Arc::new(known)));
	(power, typical)
}

/// The chances against `blinds` with the deck of `stage` and the typical scores `t`.
fn rate(player: &Player, stage: &mut Game, t: &Typical, blinds: &[Ahead], ahead: &mut [f32]) -> [f32; LEVELS] {
	stage.areas.deck.append(&mut stage.areas.hand.cards);
	player.ahead(stage, t, blinds, ahead)
}

/// The chance of the build of `g` to clear the `blind` of a last `boss` that looks at the jokers. The debuff of Verdant Leaf
/// ends when a joker is sold: also the joker to sell, if that is the better way.
fn against(
	g: &Game,
	boss: BlindKind,
	blind: &Ahead,
	player: &Player,
	desk: &mut Desk,
	luck: &PseudoRandom,
) -> (f32, Option<usize>) {
	let jokers = &g.areas.jokers;
	// How strong the build is, all in one number, and the chance it has, changed by `set`.
	let mut tried = |set: &dyn Fn(&mut Game), blind: &Ahead| -> (f32, f32) {
		let stage = set_stage(g, &mut desk.stage);
		set(stage);
		let t = Typical::new(stage, luck, &mut desk.work.scratch);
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
		return (chance, None);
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
	(best.1, sale)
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
	put_in_order(g, &order);
}

/// What a consumable would be used on.
#[derive(Clone, Copy, PartialEq)]
enum Target {
	Cards(CardMask),
	Copy { from: usize, to: usize },
}

/// Target sets worth offering for a consumable of `kind`, at most four.
fn targets(g: &Game, kind: Kind, t: &Typical) -> Vec<Target> {
	let hand = &g.areas.hand.cards;
	let smeared = g.areas.eval_flags().smeared;
	// What it changes stays, and so counts among all cards, those of this round discarded unseen included.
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
	let e = &mut x[TURN..TOLD];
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
}

impl Scene<'_> {
	/// The effect of `act`, which the game takes: always the money, and the build's power where the outcome is certain.
	fn effect(&self, act: Act, cost: f64, certain: bool, desk: &mut Desk, x: &mut [f32]) {
		if self.plain {
			return;
		}
		x[0] = 1.0;
		if !certain || self.outcome(act, 0.0, desk, x).is_none() {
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

	/// What `act` leads to with `lent` dollars more to pay it: the money and the build's power. Nothing if the game
	/// refuses it even so. Where chance has a say it is not the chance the run will meet.
	fn outcome(&self, act: Act, lent: f64, desk: &mut Desk, x: &mut [f32]) -> Option<Power> {
		let mut trial = desk.trial.take().unwrap_or_else(|| self.g.clone());
		trial.clone_from(self.g);
		trial.rng.clone_from(self.luck);
		trial.run.dollars += lent;
		let then = act.take(&mut trial).is_ok().then(|| {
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
			self.money(trial.run.dollars - lent, x);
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

	/// What taking the joker on sale for `cost` or in a pack by `then` leads to, whether the player can pay it or not:
	/// beside the jokers held while there is room, else in place of the `weakest`. Returns the act and its slot if it
	/// is open to the player.
	fn joker(
		&self,
		then: Action,
		cost: f64,
		room: bool,
		weakest: Option<u8>,
		desk: &mut Desk,
		x: &mut [f32; ITEM],
	) -> Option<(usize, Act)> {
		let (slot, act) = if room {
			(0, Act::Game(then))
		} else {
			(1, Act::Swap { joker: weakest?, then })
		};
		if self.plain {
			let g = self.g;
			let open = match act {
				Act::Swap { joker, .. } => {
					cost <= g.run.dollars - g.run.bankrupt_at + g.areas.jokers[usize::from(joker)].core.sell_cost
				}
				_ => g.check(then).is_ok(),
			};
			return open.then_some((slot, act));
		}
		let x = &mut x[side(slot)];
		if self.outcome(act, 0.0, desk, x).is_some() {
			x[0] = 1.0;
			return Some((slot, act));
		}
		self.outcome(act, 1000.0, desk, x);
		None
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
	/// once: it takes as long as a decision, and wins more.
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
				let pack = matches!(tag, Some(TagKind::Charm | TagKind::Buffoon | TagKind::TopUp));
				if pack { self.again.shops } else { 0 }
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
		let done = act.take(&mut self.game);
		debug_assert!(done.is_ok(), "{act:?}: {done:?}");
		if done.is_err() {
			// An offered action the game refuses would be offered again forever.
			self.over = Some(false);
		}
		if jokers(&self.game) != before {
			arrange(&mut self.game, &before, desk);
		}
		self.settle();
	}

	/// Against Verdant Leaf, sells the joker it takes to end the debuff of all cards, if that helps.
	fn shed(&mut self, player: &Player, desk: &mut Desk) {
		if self.game.blind.active(BlindKind::FinalLeaf) {
			let g = &self.game;
			let luck = PseudoRandom::new_untraced("look");
			let (_, sale) = against(g, BlindKind::FinalLeaf, &upcoming(g)[0], player, desk, &luck);
			if let Some(k) = sale {
				let _ = self.game.step(Action::SellJoker(k as u8));
			}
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
				round.options(g, player, &mut desk.work, PLAYS, DISCARDS, self.deals)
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
			close: self.close,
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
		let buffoon = phase == Phase::Pack
			&& (g.pack.open.is_some_and(|p| p.kind == PackKind::Buffoon) || g.areas.pack_cards.iter().any(makes_joker));
		let n = g.areas.jokers.len();
		let room = |c: &Card| {
			c.core.edition == Some(Edition::Negative) || (n as f64) < g.areas.limits.jokers.limit
		};
		// The joker whose sale costs the build the least: what it is left with, its index and its token.
		let mut weakest: Option<(f32, u8, usize)> = None;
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
			let can = match phase {
				Phase::Shop => true,
				Phase::Pack => buffoon,
				Phase::Round => c.is_active_joker(Joker::Luchador),
				_ => false,
			};
			let can = can && legal(sell);
			let mut left = None;
			if can && !plain {
				let x = &mut x[side(1)];
				x[0] = 1.0;
				// A ready Invisible Joker leaves a copy of a random joker.
				let random = c.is_active_joker(Joker::Invisible) && c.ability.invis_rounds >= 2.0;
				// With room for another joker there is little to sell one for but its price.
				if phase != Phase::Round && !random && n as f64 >= g.areas.limits.jokers.limit {
					left = scene.outcome(Act::Game(sell), 0.0, desk, x);
				}
				if left.is_none() {
					scene.money(g.run.dollars + c.core.sell_cost, x);
				}
			}
			if let Some(k) = add(view, identity(c.kind), Place::Joker, x)
				&& can
			{
				offer(view, k, 1, Act::Game(sell));
				if plain && c.core.edition != Some(Edition::Negative) {
					// Any will do where nothing is said of what a swap brings.
					weakest = weakest.or(Some((0.0, i as u8, k)));
				}
				if let Some(left) = left.filter(|_| c.core.edition != Some(Edition::Negative)) {
					let left = left.promise();
					if weakest.is_none_or(|w| left > w.0) {
						weakest = Some((left, i as u8, k));
					}
				}
			}
		}
		if let Some((_, _, k)) = weakest.filter(|_| !plain) {
			view.tokens[k].x[WEAKEST] = 1.0;
		}
		let weakest = weakest.map(|w| w.1);

		for (i, c) in g.areas.consumables.iter().enumerate() {
			let mut x = [0.0; ITEM];
			describe(c, dollars, &mut x);
			let use_ = Action::UseConsumable {
				index: i as u8,
				targets: CardMask::EMPTY,
			};
			let sell = Action::SellConsumable(i as u8);
			let can_use = matches!(phase, Phase::Shop | Phase::Pack | Phase::Round) && !takes_cards(c.kind) && legal(use_);
			let can_sell = phase == Phase::Shop && legal(sell);
			if can_use {
				let cost = takes(c.kind, g.run.dollars);
				scene.effect(Act::Game(use_), cost, settled(c.kind), desk, &mut x[side(0)]);
			}
			if can_sell {
				scene.effect(Act::Game(sell), -c.core.sell_cost, false, desk, &mut x[side(1)]);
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
					let act = scene.joker(buy, cost, room(card), weakest, desk, &mut x);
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
					scene.effect(Act::Game(buy), cost, !consumable, desk, &mut x[side(0)]);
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
					let act = scene.joker(pick, 0.0, room(card), weakest, desk, &mut x);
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
			let can = phase == Phase::BlindSelect
				&& g.blind_select.on_deck == Some(slot)
				&& g.run.ante <= LURED
				&& LURES.contains(&tag);
			if can {
				scene.effect(Act::Game(Action::SkipBlind), -pays(g, tag), false, desk, &mut x[side(0)]);
			}
			if let Some(k) = add(view, TAGS + tag.index() as u16, Place::Tag, x)
				&& can
			{
				offer(view, k, 0, Act::Game(Action::SkipBlind));
			}
		}
		survey(&scene, &mut view.global);
		tell_cards(g, spoils.as_ref(), &mut view.global[CARDS..]);
		if let Some(round) = self.round.as_ref().filter(|_| phase == Phase::Round) {
			tell_round(g, round.turn, &mut view.global[SPARE..CARDS]);
		}
		self.memo = std::mem::take(&mut desk.memo);
	}

	/// Has every build looked at anew, as another estimate asks for.
	pub fn forget(&mut self) {
		self.memo = Memo::default();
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

/// Offers the target sets of a consumable, a token each.
fn aim(scene: &Scene<'_>, kind: Kind, pack: bool, index: u8, view: &mut View, desk: &mut Desk) {
	let hand = &scene.g.areas.hand.cards;
	let mut all = targets(scene.g, kind, &scene.t);
	if let Some(forced) = forced_mask(hand) {
		all = with_forced(all, forced);
	}
	// How many of the cards it changes score in the play to come, and whether that ends the round.
	let mark = |cards: u32, x: &mut [f32; ITEM]| {
		if let Some((core, clears)) = scene.lead {
			x[TURN + 16] = (core & cards).count_ones() as f32 / cards.count_ones().max(1) as f32;
			x[TURN + 17] = f32::from(u8::from(clears));
		}
	};
	for target in all {
		let mut x = [0.0; ITEM];
		let face = PLAIN..PLAIN + FACE;
		let act = match target {
			Target::Cards(targets) => {
				let n = targets.len();
				for i in targets.indices() {
					draw_face(&hand[i], 1.0 / n as f32, &mut x[face.clone()]);
				}
				x[21] = n as f32 / 3.0;
				mark(targets.bits(), &mut x);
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
				x[21] = 1.0;
				mark(1 << from, &mut x);
				Act::Copy {
					pack,
					index,
					from: from as u8,
					to: to as u8,
				}
			}
		};
		if view.tokens.len() == TOKENS {
			return;
		}
		// Only Aura leaves its outcome to chance.
		scene.effect(act, 0.0, kind != Kind::Spectral(Spectral::Aura), desk, &mut x[side(0)]);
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
	use sim::data::{ALL_BLINDS, ALL_JOKERS, Back, Planet, Seal};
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
			let &(_, act) = other.view.acts.iter().find(|(_, a)| ends(a)).expect("the tarot is offered on both cards");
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
		run.game.blind_select.skip_tags.big = Some(TagKind::Voucher);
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
			for _ in 0..6 {
				let mut other = g.clone();
				while change(&mut other, seed % 2 == 0) > 0 {}
				let (a, b) = (power(&other, &player, &mut desk, &luck), power(&other, &player, &mut Desk::default(), &luck));
				let jokers = || other.areas.jokers.iter().map(|c| c.kind).collect::<Vec<_>>();
				assert_eq!((a.1, a.0.levels, a.0.ahead), (b.1, b.0.levels, b.0.ahead), "{seed}: {:?}", jokers());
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

	/// A blind may be skipped for a few tags in the first two antes, and only while it is up.
	#[test]
	fn some_tags_are_worth_a_blind_early_on() {
		let first = |tags: [TagKind; 2], ante: i32| {
			let mut g = Game::new_run("LURES", Back::Red, Stake::Gold);
			g.run.ante = ante;
			(g.blind_select.skip_tags.small, g.blind_select.skip_tags.big) = (Some(tags[0]), Some(tags[1]));
			let mut run = Run::new(g, 1);
			run.advance(&player(), &mut Desk::default());
			run
		};
		let skip = |run: &Run| run.view.acts.iter().find(|(_, a)| matches!(a, Act::Game(Action::SkipBlind))).map(|a| usize::from(a.0));
		let mut run = first([TagKind::Investment, TagKind::Skip], 1);
		assert_eq!(run.view.acts.len(), 2);
		let index = skip(&run).expect("the small blind can be skipped");
		run.act(index, Again::default(), &player(), &mut Desk::default());
		assert_eq!((place(&run.game), run.game.tags.held.len()), (1, 1));
		let (money, index) = (run.game.run.dollars, skip(&run).expect("so can the big one"));
		run.act(index, Again::default(), &player(), &mut Desk::default());
		assert_eq!((place(&run.game), run.game.run.dollars - money), (2, 10.0));
		assert_eq!(run.game.flow.phase, Phase::Round);
		for run in [first([TagKind::Voucher, TagKind::Investment], 1), first([TagKind::Investment; 2], 3)] {
			assert_eq!((run.game.flow.phase, skip(&run)), (Phase::Round, None));
		}
		// Every Double Tag held has it paid again.
		for (tag, held, paid) in [(TagKind::Economy, 0, 10.0), (TagKind::Economy, 1, 30.0), (TagKind::Skip, 0, 5.0), (TagKind::Skip, 2, 15.0)] {
			let mut run = first([tag; 2], 1);
			for id in 0..held {
				run.game.tags.held.push(sim::game::Tag {
					kind: TagKind::Double,
					triggered: false,
					orbital_hand: None,
					id: 100 + id,
				});
			}
			run.game.run.dollars = 10.0;
			run.look(&player(), &mut Desk::default());
			let index = skip(&run).expect("the small blind can be skipped");
			let stated = run.view.tokens[(index - VERBS) / 2].x[side(0)][2 + LEVELS + AHEAD + 1];
			let mut after = run.game.clone();
			after.step(Action::SkipBlind).unwrap();
			assert_eq!((after.run.dollars - 10.0, stated), (paid, paid as f32 / 10.0), "{tag:?} with {held}");
		}
	}

	/// A hand whose cards all have an enhancement can still be given another one, and what that brings is stated.
	#[test]
	fn a_card_that_has_everything_can_still_be_changed() {
		let mut g = Game::new_run("CHANGE", Back::Red, Stake::Gold);
		for c in &mut g.areas.deck {
			c.enhancement = Enhancement::Bonus;
		}
		g.inject(Inject::Consumable {
			card: Consumable::Tarot(Tarot::Justice),
			edition: None,
		});
		let mut run = Run::new(g, 1);
		run.advance(&player(), &mut Desk::default());
		if run.game.flow.phase == Phase::BlindSelect {
			run.act(0, Again::default(), &player(), &mut Desk::default());
		}
		let targets: Vec<usize> = (0..run.view.tokens.len()).filter(|&k| run.view.tokens[k].area == Place::Target as u8).collect();
		assert_eq!(targets.len(), 4);
		for k in targets {
			assert_eq!(run.view.tokens[k].x[side(0)][1], 1.0);
			assert!(run.view.offered().any(|i| i == VERBS + 2 * k));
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
