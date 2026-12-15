//! What the wrapper's action layer (`BalEnv`: 152 actions, selection verbs that pick cards) can do at a decision
//! point, as engine actions: every legal action id, with every card set its pick rule reaches, mapped to the engine
//! action it takes. A selection is mapped by the cards it names, so the hand moves the wrapper makes to order a
//! play (or to aim Death) do not change which engine action it is.

use std::collections::{BTreeMap, BTreeSet, HashSet};

use sim::balatro::{
	ACT_BUY, ACT_BUY_USE, ACT_CASH_OUT, ACT_DISCARD, ACT_END_SHOP, ACT_JOKER_RIGHT, ACT_OPEN, ACT_PICK, ACT_PLAY,
	ACT_PLAY_HAND, ACT_REDEEM, ACT_REORDER_JOKERS, ACT_REROLL, ACT_REROLL_BOSS, ACT_SELECT_BLIND, ACT_SELL_CONS,
	ACT_SELL_JOKER, ACT_SKIP_BLIND, ACT_SKIP_PACK, ACT_USE_CONS, BalEnv, MAX_PICKS, N_ACTIONS, SEL_F, SPEC_WIDTH,
	SelSpec, sel_verb_index,
};
use sim::game::{Game, State};
use sim::rng::Xorshift;
use sim::{Action, CardMask};

/// The hand cards the wrapper sees and picks from (its selection observation is 8 + 12 + this many floats).
pub const MAX_HAND: usize = SEL_F - 20;

/// Probability that the driver plays the highest-scoring play the wrapper can make, in a round.
const BEST_PLAY: f64 = 0.8;

/// A wrapper step: an action id and its card picks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Choice {
	pub action: i32,
	pub picks: Vec<i32>,
}

pub struct Options {
	/// The engine actions the wrapper can take now, as codes.
	pub codes: BTreeSet<String>,
	/// Each legal action id but the joker reorder, with the engine actions it reaches and a way to take each.
	pub ids: Vec<(usize, Vec<(String, Choice)>)>,
	/// Whether the joker reorder is offered.
	pub reorder: bool,
	/// Legal action ids that take no engine action this tool knows of.
	pub unmapped: Vec<usize>,
}

fn to_index(a: usize) -> u8 {
	u8::try_from(a).expect("an area index fits a byte")
}

/// The fork's `decode_non_select_action`: the engine action of an id that takes no cards.
pub fn plain_action(a: usize) -> Option<Action> {
	Some(match a {
		ACT_SELECT_BLIND => Action::SelectBlind,
		ACT_SKIP_BLIND => Action::SkipBlind,
		ACT_REROLL_BOSS => Action::RerollBoss,
		ACT_CASH_OUT => Action::CashOut,
		ACT_END_SHOP => Action::EndShop,
		ACT_REROLL => Action::Reroll,
		ACT_SKIP_PACK => Action::SkipPack,
		_ if (ACT_BUY..ACT_BUY_USE).contains(&a) => Action::BuyShopCard(to_index(a - ACT_BUY)),
		_ if (ACT_BUY_USE..ACT_REDEEM).contains(&a) => Action::BuyAndUse {
			index: to_index(a - ACT_BUY_USE),
			targets: CardMask::EMPTY,
		},
		_ if (ACT_REDEEM..ACT_OPEN).contains(&a) => Action::RedeemVoucher(to_index(a - ACT_REDEEM)),
		_ if (ACT_OPEN..ACT_PICK).contains(&a) => Action::OpenBooster(to_index(a - ACT_OPEN)),
		_ if (ACT_PICK..ACT_SKIP_PACK).contains(&a) => Action::PickPackCard {
			index: to_index(a - ACT_PICK),
			targets: CardMask::EMPTY,
		},
		_ if (ACT_SELL_JOKER..ACT_SELL_CONS).contains(&a) => Action::SellJoker(to_index(a - ACT_SELL_JOKER)),
		_ if (ACT_SELL_CONS..ACT_USE_CONS).contains(&a) => Action::SellConsumable(to_index(a - ACT_SELL_CONS)),
		_ if (ACT_USE_CONS..ACT_JOKER_RIGHT).contains(&a) => Action::UseConsumable {
			index: to_index(a - ACT_USE_CONS),
			targets: CardMask::EMPTY,
		},
		_ => return None,
	})
}

/// The engine action of selection id `a` with the cards `set` (forced cards included).
pub fn selection_action(a: usize, set: CardMask) -> Option<Action> {
	Some(match a {
		ACT_DISCARD => Action::Discard(set),
		_ if a == ACT_PLAY || (ACT_PLAY_HAND..N_ACTIONS).contains(&a) => Action::Play(set),
		_ if (ACT_USE_CONS..ACT_JOKER_RIGHT).contains(&a) => Action::UseConsumable {
			index: to_index(a - ACT_USE_CONS),
			targets: set,
		},
		_ if (ACT_PICK..ACT_SKIP_PACK).contains(&a) => Action::PickPackCard {
			index: to_index(a - ACT_PICK),
			targets: set,
		},
		_ => return None,
	})
}

/// Verb `v`'s row of the selection specs, `None` if it takes no cards.
pub fn spec_of(specs: &[i32], v: usize) -> Option<SelSpec> {
	let row = &specs[v * SPEC_WIDTH..(v + 1) * SPEC_WIDTH];
	(row[1] >= 0).then(|| SelSpec {
		lo: usize::try_from(row[0]).expect("a count"),
		hi: usize::try_from(row[1]).expect("a count"),
		eligible: row[2].cast_unsigned(),
	})
}

/// The hand cards every selection holds, as the wrapper finds them.
pub fn forced_bits(g: &Game) -> u32 {
	g.areas
		.hand
		.cards
		.iter()
		.take(MAX_HAND)
		.enumerate()
		.filter(|(_, c)| c.forced.is_locked())
		.fold(0, |m, (i, _)| m | (1 << i))
}

/// Every card set verb `v`'s pick rule lets a selection stop at, with a pick order that reaches it.
fn reachable(env: &BalEnv, v: usize, spec: &SelSpec, forced: u32) -> Vec<(u32, Vec<i32>)> {
	let mut out = Vec::new();
	let mut seen = HashSet::new();
	let mut stack = vec![(forced, Vec::new())];
	while let Some((prefix, path)) = stack.pop() {
		if !seen.insert(prefix) {
			continue;
		}
		let rule = env.pick_rule(v, spec, prefix, path.len());
		if rule.can_stop {
			out.push((prefix, path.clone()));
		}
		if path.len() >= MAX_PICKS {
			continue;
		}
		let mut cards = rule.cards;
		while cards != 0 {
			let c = cards.trailing_zeros();
			cards &= cards - 1;
			let mut next = path.clone();
			next.push(i32::try_from(c).expect("a hand position"));
			stack.push((prefix | (1 << c), next));
		}
	}
	out
}

/// The wrapper's options under its legal mask `mask` and selection specs `specs`.
pub fn options(env: &BalEnv, mask: &[u8], specs: &[i32]) -> Options {
	let forced = forced_bits(env.game());
	let mut out = Options {
		codes: BTreeSet::new(),
		ids: Vec::new(),
		reorder: false,
		unmapped: Vec::new(),
	};
	for a in (0..N_ACTIONS).filter(|&a| mask[a] != 0) {
		if a == ACT_REORDER_JOKERS {
			out.reorder = true;
			continue;
		}
		let action = i32::try_from(a).expect("an action id");
		let mut reached = Vec::new();
		match sel_verb_index(a).and_then(|v| spec_of(specs, v).map(|s| (v, s))) {
			Some((v, spec)) => {
				for (set, picks) in reachable(env, v, &spec, forced) {
					if let Some(act) = selection_action(a, CardMask::from_bits(set)) {
						reached.push((act.to_string(), Choice { action, picks }));
					}
				}
			}
			None => {
				if let Some(act) = plain_action(a) {
					reached.push((
						act.to_string(),
						Choice {
							action,
							picks: Vec::new(),
						},
					));
				}
			}
		}
		if reached.is_empty() {
			out.unmapped.push(a);
			continue;
		}
		out.codes.extend(reached.iter().map(|(c, _)| c.clone()));
		out.ids.push((a, reached));
	}
	out
}

/// A random order of jokers for the reorder, as the pick rule allows.
fn reorder_picks(env: &BalEnv, specs: &[i32], rng: &mut Xorshift) -> Vec<i32> {
	let v = sel_verb_index(ACT_REORDER_JOKERS).expect("the reorder is a selection verb");
	let spec = spec_of(specs, v).expect("an offered reorder has a spec");
	let (mut prefix, mut picks) = (0u32, Vec::new());
	loop {
		let rule = env.pick_rule(v, &spec, prefix, picks.len());
		if rule.cards == 0 || (rule.can_stop && rng.chance(0.3)) {
			return picks;
		}
		let n = usize::try_from(rule.cards.count_ones()).expect("a count");
		let mut cards = rule.cards;
		for _ in 0..rng.below(n) {
			cards &= cards - 1;
		}
		let c = cards.trailing_zeros();
		prefix |= 1 << c;
		picks.push(i32::try_from(c).expect("a joker position"));
	}
}

/// The score of playing `code` (a play) on a copy of `g`.
pub fn play_score(g: &Game, code: &str) -> Option<f64> {
	let Ok(Action::Play(m)) = code.parse::<Action>() else {
		return None;
	};
	let mut c = g.clone();
	c.step(Action::Play(m)).ok()?;
	Some(c.run.last_hand_score)
}

/// The driver's next wrapper step, and the engine action it should take (`None` for a joker reorder): in a round
/// usually the highest-scoring play, otherwise a uniformly random legal action id with a random card set.
pub fn choose(opts: &Options, env: &BalEnv, specs: &[i32], rng: &mut Xorshift) -> (Choice, Option<String>) {
	let g = env.game();
	if g.flow.state == State::SelectingHand && rng.chance(BEST_PLAY) {
		let mut best: Option<(f64, &String, &Choice)> = None;
		let plays = opts
			.ids
			.iter()
			.flat_map(|(_, r)| r.iter())
			.filter(|(c, _)| c.starts_with("play "));
		let mut scored = BTreeMap::new();
		for (code, choice) in plays {
			if scored.contains_key(code) {
				continue;
			}
			let s = play_score(g, code).unwrap_or(f64::NEG_INFINITY);
			scored.insert(code, s);
			if best.is_none_or(|(b, _, _)| s > b) {
				best = Some((s, code, choice));
			}
		}
		if let Some((_, code, choice)) = best {
			return (choice.clone(), Some(code.clone()));
		}
	}
	let n = opts.ids.len() + usize::from(opts.reorder);
	let r = rng.below(n);
	if r == opts.ids.len() {
		let choice = Choice {
			action: i32::try_from(ACT_REORDER_JOKERS).expect("an action id"),
			picks: reorder_picks(env, specs, rng),
		};
		return (choice, None);
	}
	let reached = &opts.ids[r].1;
	let (code, choice) = &reached[rng.below(reached.len())];
	(choice.clone(), Some(code.clone()))
}

/// An engine action with the hand positions it names replaced by the ids of the cards there in `g`: the same for
/// the action the wrapper meant and the one it took after moving hand cards.
pub fn identity(g: &Game, a: Action) -> String {
	let ids = |m: CardMask| {
		let mut v: Vec<u32> = m
			.indices()
			.map(|i| g.areas.hand.cards.get(i).map_or(u32::MAX, |c| c.core.id))
			.collect();
		v.sort_unstable();
		format!("{v:?}")
	};
	match a {
		Action::Play(m) => format!("play {}", ids(m)),
		Action::Discard(m) => format!("discard {}", ids(m)),
		Action::UseConsumable { index, targets } => format!("use {index} {}", ids(targets)),
		Action::PickPackCard { index, targets } => format!("pick {index} {}", ids(targets)),
		Action::BuyAndUse { index, targets } => format!("buy_use {index} {}", ids(targets)),
		other => other.to_string(),
	}
}

/// Whether `a` only moves cards (the wrapper's moves to order a play or aim Death, or a joker reorder).
pub fn is_move(a: &Action) -> bool {
	matches!(a, Action::MoveHand { .. } | Action::MoveJoker { .. })
}

/// The engine action `meant` (a code on the game `pre` before a step) and the first non-move of `taken`, the
/// actions the step took, both by the identity of the cards they name (see [`identity`]): equal when the step took
/// the action meant, whatever moves it made first.
pub fn meant_and_taken(pre: &Game, meant: &str, taken: &[Action]) -> (String, Option<String>) {
	let meant_id = meant
		.parse::<Action>()
		.map(|a| identity(pre, a))
		.unwrap_or_else(|_| meant.to_string());
	let mut g = pre.clone();
	for &a in taken {
		if is_move(&a) {
			let _ = g.step(a);
		} else {
			return (meant_id, Some(identity(&g, a)));
		}
	}
	(meant_id, None)
}
