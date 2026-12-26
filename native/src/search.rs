//! A closer look at a decision of a round: the player's best-rated moves are tried on sampled deals of the hidden
//! cards, each followed by the player's rating of what it could do next.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use sim::Game;
use sim::game::Phase;

use crate::odds::{Luck, Move, Player, Typical, Work, assumed, conceal, copying, lay_out, put_in_order};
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
				deal.resample_hidden(&format!("s{seed:x}.{k}"));
				conceal(&mut deal);
				deals.push(deal);
			}
			for trial in &mut trials {
				for deal in &deals[from.min(to)..to] {
					let after = next.get_or_insert_with(|| deal.clone());
					after.clone_from(deal);
					let m = trial.m;
					let paid = dollar * m.paid;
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

	/// Rates the `moves` of `view`, a round as the player may assume it, again: by the best that can follow each on as many
	/// sampled `deals` of what is hidden. The rating it had counts as one deal more. `t` are the scores in `view`.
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
		// What clears the blind for certain needs no second look, unless the order of face-down jokers was a guess.
		let guess = view.areas.jokers.iter().any(|c| c.core.face_down);
		let mut open: Vec<(&mut Move, Option<Typical>)> =
			moves.iter_mut().filter(|m| m.clear < 1.0 || guess).map(|m| (m, None)).collect();
		let mut sums: Vec<(f32, f32)> = open.iter().map(|(m, _)| (m.clear, m.worth)).collect();
		let (mut deal, mut after) = (view.clone(), view.clone());
		for k in 0..deals {
			deal.clone_from(view);
			deal.resample_hidden(&format!("s{seed:x}.{k}"));
			conceal(&mut deal);
			for ((m, typical), sum) in open.iter_mut().zip(&mut sums) {
				after.clone_from(&deal);
				if let Some(k) = usize::from(m.order).checked_sub(1) {
					put_in_order(&mut after, &orders[k]);
				}
				let paid = 1.0 + dollar * m.paid;
				let (clear, worth) = match after.step(m.action()).map(|()| after.flow.phase) {
					Err(_) | Ok(Phase::GameOver) => (0.0, 0.0),
					Ok(Phase::Round) => {
						lay_out(&mut after);
						let best = self.stand(&after, &copying(&after), t, m.play, typical, luck, w);
						(best.clear, paid * best.worth)
					}
					Ok(_) => (1.0, paid + dollar * (spoils.hand * after.round.hands_left as f32 + spoils.held(m.mask))),
				};
				*sum = (sum.0 + clear, sum.1 + worth);
			}
		}
		for ((m, _), (clear, worth)) in open.into_iter().zip(sums) {
			let n = deals as f32 + 1.0;
			(m.clear, m.worth) = (clear / n, worth / n);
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
