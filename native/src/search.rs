//! A closer look at a decision of a round: the player's best-rated moves are tried on sampled deals of the hidden
//! cards, each followed by the player's rating of what it could do next.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use sim::game::Phase;
use sim::{Action, CardMask, Game};

use crate::odds::{
	Luck, Move, Player, Typical, Work, assumed, by_place, conceal, copying, lay_out, line_up, put_cards_in_order, put_in_order,
	redeal, standing,
};
use crate::spoils::Spoils;

/// How many moves to try, and on how many deals.
#[derive(Clone, Copy, Debug)]
pub struct Effort {
	pub moves: usize,
	pub deals: usize,
}

impl Effort {
	/// From the moves to try and the deals to try them on, as Python gives them.
	pub fn new((moves, deals): (usize, usize)) -> PyResult<Effort> {
		if moves < 2 || deals < 4 {
			return Err(PyValueError::new_err("a closer look takes at least 2 moves and 4 deals"));
		}
		Ok(Effort { moves, deals })
	}
}

/// Standard errors by which a move must beat the player's own over the same deals to replace it.
const EDGE: f32 = 1.0;

struct Trial {
	m: Move,
	/// The hands a play changed what they score for: asked of the engine once per move.
	typical: Option<Typical>,
	worth: Vec<f32>,
}

impl Trial {
	fn mean(&self) -> f32 {
		self.worth.iter().sum::<f32>() / self.worth.len() as f32
	}

	/// How far this move beats `other` over the deals both were tried on, less [`EDGE`] standard errors.
	fn lead(&self, other: &Trial) -> f32 {
		let n = self.worth.len().min(other.worth.len());
		let gap = |k: usize| self.worth[k] - other.worth[k];
		let mean = (0..n).map(gap).sum::<f32>() / n as f32;
		let var = (0..n).map(|k| (gap(k) - mean).powi(2)).sum::<f32>() / (n as f32 - 1.0).max(1.0);
		mean - EDGE * (var / n as f32).sqrt()
	}
}

/// A move that does not clear the blind for certain, followed up on deals of what is hidden.
struct Open<'a> {
	m: &'a mut Move,
	/// The orders in which the jokers and the cards played stand for it.
	jokers: &'a [u32],
	cards: Option<Vec<u32>>,
	/// The hands a play changed what they score for: asked of the engine once.
	typical: Option<Typical>,
	/// The deals it was tried on so far, and what they add up to: the chance to clear the blind, and the worth.
	sum: (f32, f32, f32),
}

impl Open<'_> {
	fn worth(&self) -> f32 {
		self.sum.2 / self.sum.0
	}
}

/// How far behind the best a move may be after the first deals to be tried on more.
const BEHIND: f32 = 0.06;

impl Player {
	/// The move to make in `g` after trying the best-rated ones. `view` is `g` as the player may assume it.
	pub fn look(
		&self,
		g: &Game,
		view: &Game,
		t: &Typical,
		luck: &Luck,
		seed: u64,
		effort: Effort,
		w: &mut Work,
	) -> Move {
		if let Some(m) = self.rate(view, t, luck, w, false, &[]) {
			return m;
		}
		w.moves.sort_unstable_by(|a, b| b.worth.total_cmp(&a.worth));
		let (spoils, dollar) = (Spoils::new(view), self.worth_of_a_dollar(g));
		let mut trials: Vec<Trial> = w
			.moves
			.iter()
			.take(effort.moves)
			.map(|&m| Trial {
				m,
				typical: None,
				worth: Vec::with_capacity(effort.deals),
			})
			.collect();
		if trials.len() < 2 {
			return trials[0].m;
		}
		let mut deals: Vec<Game> = Vec::with_capacity(effort.deals);
		let mut next: Option<Game> = None;
		// A quarter of the deals for every move, the rest for the better half.
		for (from, to) in [
			(0, (effort.deals / 4).max(4)),
			((effort.deals / 4).max(4), effort.deals),
		] {
			for k in deals.len()..to {
				let mut deal = g.clone();
				redeal(&mut deal, &format!("s{seed:x}.{k}"));
				conceal(&mut deal);
				deals.push(deal);
			}
			for trial in &mut trials {
				for deal in &deals[from.min(to)..to] {
					let after = next.get_or_insert_with(|| deal.clone());
					after.clone_from(deal);
					let m = trial.m;
					let paid = dollar * m.paid;
					by_place(after);
					let worth = match after.step(m.action()).map(|()| after.flow.phase) {
						Err(_) | Ok(Phase::GameOver) => 0.0,
						Ok(Phase::Round) => (1.0 + paid) * self.stand(after, &[], t, m.play, &mut trial.typical, luck, w).worth,
						Ok(_) => {
							1.0 + paid + dollar * (spoils.hand * after.round.hands_left as f32 + spoils.held(m.mask))
						}
					};
					trial.worth.push(worth);
				}
			}
			// The player's own choice stays first.
			trials[1..].sort_by(|a, b| b.mean().total_cmp(&a.mean()));
			trials.truncate((effort.moves / 2).max(2));
		}
		let own = &trials[0];
		let better = trials[1..]
			.iter()
			.map(|t| (t.lead(own), t))
			.filter(|(lead, _)| *lead > 0.0);
		better.max_by(|a, b| a.0.total_cmp(&b.0)).map_or(own, |(_, t)| t).m
	}

	/// Rates the `moves` of `view`, a round as the player may assume it, again: by the best that can follow each on sampled
	/// deals of what is hidden, all that do not clear the blind for certain on a quarter of the `deals`, four at least, and
	/// those that may still be the best on the rest. The rating it had counts as one deal more. `t` are the scores in `view`.
	#[allow(clippy::too_many_arguments)]
	pub(crate) fn foresee(
		&self,
		view: &Game,
		moves: &mut [Move],
		t: &Typical,
		luck: &Luck,
		seed: u64,
		deals: usize,
		w: &mut Work,
	) {
		let (spoils, dollar) = (Spoils::new(view), self.worth_of_a_dollar(view));
		let orders = copying(view);
		// What clears the blind for certain needs no second look. The others go on as they would be made (see
		// [`crate::odds::InRound::make`]).
		let mut open: Vec<Open<'_>> = Vec::with_capacity(moves.len());
		for m in moves.iter_mut().filter(|m| m.clear < 1.0) {
			let jokers = standing(&orders, m.order);
			let best = if m.play { line_up(view, m.mask, jokers, luck, &mut w.scratch) } else { None };
			let cards = best.map(|best| best.1);
			let sum = (1.0, m.clear, m.worth);
			open.push(Open { m, jokers, cards, typical: None, sum });
		}
		let (mut deal, mut after) = (view.clone(), view.clone());
		let mut least = f32::NEG_INFINITY;
		for k in 0..deals {
			if k == (deals / 4).max(4) {
				// The rest of the deals are for those that may still be the best.
				least = open.iter().map(Open::worth).fold(least, f32::max) - BEHIND;
			}
			deal.clone_from(view);
			redeal(&mut deal, &format!("s{seed:x}.{k}"));
			conceal(&mut deal);
			for o in &mut open {
				if o.worth() < least {
					continue;
				}
				after.clone_from(&deal);
				if !o.jokers.is_empty() {
					put_in_order(&mut after, o.jokers);
				}
				let mut action = o.m.action();
				if let Some(cards) = &o.cards {
					put_cards_in_order(&mut after, cards);
					action = Action::Play(CardMask::first(cards.len()));
				}
				let paid = 1.0 + dollar * o.m.paid;
				by_place(&mut after);
				let (clear, worth) = match after.step(action).map(|()| after.flow.phase) {
					Err(_) | Ok(Phase::GameOver) => (0.0, 0.0),
					Ok(Phase::Round) => {
						lay_out(&mut after);
						let best = self.stand(&after, &copying(&after), t, o.m.play, &mut o.typical, luck, w);
						(best.clear, paid * best.worth)
					}
					Ok(_) => (1.0, paid + dollar * (spoils.hand * after.round.hands_left as f32 + spoils.held(o.m.mask))),
				};
				o.sum = (o.sum.0 + 1.0, o.sum.1 + clear, o.sum.2 + worth);
			}
		}
		for Open { m, sum: (n, clear, worth), .. } in open {
			// Not certain however often it went well: rounding must not make it so.
			(m.clear, m.worth) = ((clear / n).min(0.9999), worth / n);
		}
	}

	/// The best the player can do in `g`, a round, by its own rating, with the jokers in any of the `orders`.
	#[allow(clippy::too_many_arguments)]
	fn stand(
		&self,
		g: &Game,
		orders: &[Vec<u32>],
		t: &Typical,
		played: bool,
		changed: &mut Option<Typical>,
		luck: &Luck,
		w: &mut Work,
	) -> Move {
		let mut copy = None;
		// A deal is a guess already; what lies face down in it stays unknown to the player.
		let view = assumed(g, &mut copy, "stand");
		let t = if played {
			changed.get_or_insert_with(|| Typical::new(view, luck.first(), &mut w.scratch))
		} else {
			t
		};
		let sure = self.rate(view, t, luck, w, false, orders);
		sure.unwrap_or_else(|| *w.moves.iter().max_by(|a, b| a.worth.total_cmp(&b.worth)).expect("rate leaves moves"))
	}
}
