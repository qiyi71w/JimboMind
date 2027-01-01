//! Stop at the decision in a projected game, including actions a run normally takes on its own.

use super::*;
use serde_json::{Value, json};

/// Only commands identifying both the area and the token can recover `Run::chosen`'s history.
/// In particular a play's mask does not say which poker hand the player saw before committing it.
fn history(previous: Option<&str>) -> Result<Option<(usize, u16)>, String> {
	let Some(code) = previous else { return Ok(None) };
	let action = code.parse::<Action>().map_err(|_| "invalid previous command")?;
	Ok(match action {
		Action::SelectBlind => Some((1, NOBODY)),
		Action::EndShop => Some((1 + VERBS, NOBODY)),
		Action::Reroll => Some((1 + VERBS + 1, NOBODY)),
		Action::SkipPack => Some((1 + 2 * VERBS, NOBODY)),
		Action::Play(m) | Action::Discard(m) if !(1..=5).contains(&m.len()) => return Err("invalid previous selection".into()),
		Action::Discard(_) => Some((1 + 4 * VERBS + 2 * Place::Discard as usize, MOVES + HandType::ALL.len() as u16)),
		_ => None,
	})
}

/// Nobody can tell which of the jokers that lie face down is which. The engine deals them anew by their numbers, and those must
/// not tell it either: they take their numbers and places in the order of what is known of them all.
fn cover(g: &mut Game) {
	let mut down: Vec<Card> = g.areas.jokers.iter().filter(|c| c.core.face_down).copied().collect();
	let mut numbers: Vec<u32> = down.iter().map(|c| c.core.id).collect();
	numbers.sort_unstable();
	down.sort_by_cached_key(|c| {
		let mut c = *c;
		(c.core.id, c.core.hands_played_at_create) = (0, 0.0);
		format!("{c:?}")
	});
	let slots = g.areas.jokers.iter_mut().filter(|c| c.core.face_down);
	for ((slot, mut c), id) in slots.zip(down).zip(numbers) {
		c.core.id = id;
		*slot = c;
	}
}

/// Track card identities, never faces. Each move's indices refer to the order left by the preceding move.
struct Order {
	jokers: Vec<u32>,
	hand: Vec<u32>,
}

impl Order {
	fn of(g: &Game) -> Self {
		Self {
			jokers: g.areas.jokers.iter().map(|c| c.core.id).collect(),
			hand: g.areas.hand.cards.iter().map(|c| c.core.id).collect(),
		}
	}

	fn check(&self) -> Result<(), String> {
		for ids in [&self.jokers, &self.hand] {
			if ids.len() > 256 || ids.iter().enumerate().any(|(i, id)| ids[..i].contains(id)) {
				return Err("unsupported or ambiguous card positions".into());
			}
		}
		Ok(())
	}

	fn moves(&self, g: &Game, steps: &mut Vec<String>) -> Result<(), String> {
		fn reorder(
			before: &[u32],
			after: impl Iterator<Item = u32>,
			command: impl Fn(u8, u8) -> Action,
			steps: &mut Vec<String>,
		) -> Result<(), String> {
			let mut ids = std::borrow::Cow::Borrowed(before);
			for (to, id) in after.enumerate() {
				if ids[to] != id {
					let from = ids.iter().position(|&v| v == id).ok_or("unknown card in rearrangement")?;
					ids.to_mut()[to..=from].rotate_right(1);
					steps.push(command(from as u8, to as u8).to_string());
				}
			}
			Ok(())
		}
		reorder(&self.jokers, g.areas.jokers.iter().map(|c| c.core.id), |from, to| Action::MoveJoker { from, to }, steps)?;
		reorder(&self.hand, g.areas.hand.cards.iter().map(|c| c.core.id), |from, to| Action::MoveHand { from, to }, steps)
	}
}

impl Run {
	pub(crate) fn live(dump: &str, previous: Option<&str>, sample: u64, player: &Player, desk: &mut Desk) -> Result<(Run, String), String> {
		let state: Value = serde_json::from_str(dump).map_err(|e| e.to_string())?;
		let mut game = Game::from_dump(&state).map_err(|e| e.to_string())?;
		cover(&mut game);
		if game.is_terminal() {
			return Err("terminal".into());
		}
		let phase = game.flow.phase;
		match phase {
			Phase::Round if game.areas.hand.cards.is_empty() || game.round.hands_left <= 0.0 || game.blind.kind.is_none() => {
				return Err("round is not ready".into());
			}
			Phase::BlindSelect if game.blind_select.on_deck.is_none() => return Err("no blind to select".into()),
			Phase::Pack if game.pack.open.is_none() || game.areas.pack_cards.is_empty() => return Err("pack is not ready".into()),
			_ => {}
		}
		let start = Order::of(&game);
		start.check()?;
		let mut run = Run::new(game, sample);
		run.close = true;
		let came = history(previous)?;
		if let Some(came) = came {
			run.came = came;
		}
		let forced = match phase {
			Phase::RoundEval => Some(Action::CashOut),
			Phase::Round => run.leaf_sale(player, desk),
			_ => None,
		};
		let candidates = if let Some(action) = forced {
			run.game.check(action).map_err(|e| e.to_string())?;
			vec![json!({ "index": -1, "steps": [action.to_string()] })]
		} else {
			let mut prefix = Vec::new();
			if phase == Phase::Round {
				arrange(&mut run.game, &[], desk);
				lay_out(&mut run.game);
				start.moves(&run.game, &mut prefix)?;
				let mut round = InRound::new(run.next_seed(), false);
				round.turn = (run.game.round.hands_played + run.game.round.discards_used) as u32;
				run.round = Some(round);
			}
			run.look(player, desk);
			if run.view.acts.is_empty() {
				return Err("no supported decision".into());
			}
			run.commands(&prefix, desk)?
		};
		let result = json!({ "phase": format!("{phase:?}"), "history": came.is_some(), "candidates": candidates });
		Ok((run, result.to_string()))
	}

	/// A branch can explore a whole swap. Advice stops at the sale, before learning what it did.
	fn commands(&self, prefix: &[String], desk: &mut Desk) -> Result<Vec<Value>, String> {
		let order = Order::of(&self.game);
		let mut candidates = Vec::with_capacity(self.view.acts.len());
		let copy = |slot: &mut Option<Game>| match slot {
			Some(g) => g.clone_from(&self.game),
			None => *slot = Some(self.game.clone()),
		};
		for &(index, act) in &self.view.acts {
			let mut steps = prefix.to_vec();
			let (movement, mut action) = act.first(&self.game);
			let acts = act.acting(&self.game);
			let mut trial = &self.game;
			if matches!(act, Act::Move(_)) || movement.is_some() || !acts.is_empty() {
				copy(&mut desk.trial);
				let g = desk.trial.as_mut().expect("copied the game");
				if let Act::Move(m) = act {
					let round = self.round.as_ref().ok_or("move outside round")?;
					action = round.preview(g, &m, &mut desk.work);
					order.moves(g, &mut steps)?;
				} else if let Some(movement) = movement {
					g.step(movement).map_err(|e| e.to_string())?;
					steps.push(movement.to_string());
				} else if pose(g, &acts).is_some() {
					order.moves(g, &mut steps)?;
				}
				trial = g;
			}
			trial.check(action).map_err(|e| format!("{action}: {e}"))?;
			steps.push(action.to_string());
			let mut candidate = json!({ "index": index, "steps": steps });
			if matches!(act, Act::Swap { .. }) {
				candidate["reread"] = Value::Bool(true);
			}
			candidates.push(candidate);
		}
		Ok(candidates)
	}
}
