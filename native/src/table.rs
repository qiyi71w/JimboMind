//! Many runs side by side for a policy network: observations out, actions in. Games are training seeds only.

use std::sync::atomic::{AtomicU64, Ordering};

use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, ToPyArray};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use sim::balatro::seed_from_index;
use sim::data::Back;
use sim::rng::splitmix64;
use sim::{Game, Stake};

use crate::blinds::estimate;
use crate::odds::{FEATURES, Player, Row};
use crate::search::Effort;
use crate::strategy::{ACTIONS, Desk, GLOBAL, ITEM, PLACES, Run, place};

/// A finished game.
#[derive(Clone, Copy, Default)]
struct End {
	over: bool,
	won: bool,
	/// The blind it ended at, [`PLACES`] if it was won.
	place: i32,
	game: u64,
	deck: i32,
	decisions: i32,
}

struct Seat {
	run: Run,
	game: u64,
	/// No game is left to play here.
	idle: bool,
}

#[pyclass]
pub struct Table {
	seats: Vec<Seat>,
	player: Player,
	/// The seed index of game 0.
	first: u64,
	/// Game `k` is played on deck `decks[k % decks.len()]`.
	decks: Vec<Back>,
	/// Games to play in all, if there is an end.
	games: Option<u64>,
	next: AtomicU64,
	/// The share of the blinds whose estimates are kept for learning.
	record: f64,
}

impl Table {
	/// The next game for a seat, played to its first decision.
	fn deal(&self, desk: &mut Desk) -> Seat {
		let k = self.next.fetch_add(1, Ordering::Relaxed);
		let idle = self.games.is_some_and(|n| k >= n);
		let back = self.decks[(k % self.decks.len() as u64) as usize];
		let index = self.first + k;
		let game = Game::new_run(&seed_from_index(index), back, Stake::Gold);
		let mut run = Run::new(game, splitmix64(index ^ 0x6f77_6e61_6765_6e74));
		run.record = splitmix64(index) as f64 / (u64::MAX as f64) < self.record;
		if idle {
			run.over = Some(false);
		} else {
			run.advance(&self.player, desk);
		}
		Seat { run, game: k, idle }
	}
}

#[pymethods]
impl Table {
	#[new]
	#[pyo3(signature = (seats, weights, first, decks, games=None, hand_worth=0.004, record=0.0, effort=None))]
	#[allow(clippy::too_many_arguments)]
	fn new(
		py: Python<'_>,
		seats: usize,
		weights: PyReadonlyArray1<'_, f32>,
		first: u64,
		decks: Vec<String>,
		games: Option<u64>,
		hand_worth: f32,
		record: f64,
		effort: Option<(usize, usize)>,
	) -> PyResult<Table> {
		let decks = decks
			.iter()
			.map(|d| Back::from_key(d).ok_or_else(|| PyValueError::new_err(format!("unknown deck {d}"))))
			.collect::<PyResult<Vec<_>>>()?;
		if decks.is_empty() {
			return Err(PyValueError::new_err("no decks"));
		}
		let player = Player {
			estimate: estimate(&weights)?,
			hand_worth,
			effort: effort.map(Effort::from),
		};
		let mut table = Table {
			seats: Vec::new(),
			player,
			first,
			decks,
			games,
			next: AtomicU64::new(0),
			record,
		};
		table.seats = py.detach(|| {
			(0..seats)
				.into_par_iter()
				.map_init(Desk::default, |desk, _| table.deal(desk))
				.collect()
		});
		Ok(table)
	}

	/// Changes the in-round player's estimate from the next blind on.
	fn set_estimate(&mut self, weights: PyReadonlyArray1<'_, f32>) -> PyResult<()> {
		self.player.estimate = estimate(&weights)?;
		Ok(())
	}

	/// The decisions at hand. `global` and `offered` have one row per seat; the tokens of all seats follow each other,
	/// `counts` of them per seat. `place` is the blind each run faces; an idle seat offers nothing.
	fn observe<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
		let n = self.seats.len();
		let counts: Vec<i32> = self
			.seats
			.iter()
			.map(|s| if s.idle { 0 } else { s.run.view.tokens.len() as i32 })
			.collect();
		let total = counts.iter().sum::<i32>() as usize;
		let global = PyArray2::<f32>::zeros(py, [n, GLOBAL], false);
		let offered = PyArray2::<bool>::zeros(py, [n, ACTIONS], false);
		let items = PyArray2::<f32>::zeros(py, [total, ITEM], false);
		let ids = PyArray1::<i64>::zeros(py, total, false);
		let areas = PyArray1::<i64>::zeros(py, total, false);
		let places = PyArray1::<i64>::zeros(py, n, false);
		{
			let (mut global, mut offered, mut items) = (global.readwrite(), offered.readwrite(), items.readwrite());
			let (mut ids, mut areas, mut places) = (ids.readwrite(), areas.readwrite(), places.readwrite());
			let (global, offered) = (global.as_slice_mut()?, offered.as_slice_mut()?);
			let (mut items, mut ids, mut areas) = (items.as_slice_mut()?, ids.as_slice_mut()?, areas.as_slice_mut()?);
			let places = places.as_slice_mut()?;
			let mut parts = Vec::with_capacity(n);
			for &c in &counts {
				let c = c as usize;
				let (x, rest) = items.split_at_mut(c * ITEM);
				items = rest;
				let (i, rest) = ids.split_at_mut(c);
				ids = rest;
				let (a, rest) = areas.split_at_mut(c);
				areas = rest;
				parts.push((x, i, a));
			}
			py.detach(|| {
				self.seats
					.par_iter()
					.zip(global.par_chunks_mut(GLOBAL))
					.zip(offered.par_chunks_mut(ACTIONS))
					.zip(places.par_iter_mut())
					.zip(parts)
					.filter(|((((s, _), _), _), _)| !s.idle)
					.for_each(|((((s, global), offered), at), (x, ids, areas))| {
						let view = &s.run.view;
						global.copy_from_slice(&view.global);
						for i in view.offered() {
							offered[i] = true;
						}
						*at = place(&s.run.game) as i64;
						for (k, t) in view.tokens.iter().enumerate() {
							x[k * ITEM..(k + 1) * ITEM].copy_from_slice(&t.x);
							ids[k] = i64::from(t.id);
							areas[k] = i64::from(t.area);
						}
					});
			});
		}
		let d = PyDict::new(py);
		d.set_item("global", global)?;
		d.set_item("offered", offered)?;
		d.set_item("items", items)?;
		d.set_item("ids", ids)?;
		d.set_item("areas", areas)?;
		d.set_item("place", places)?;
		d.set_item("counts", counts.to_pyarray(py))?;
		Ok(d)
	}

	/// Takes each seat's action and plays on to its next decision. A game that ends is reported and the seat starts
	/// the next one.
	fn step<'py>(&mut self, py: Python<'py>, actions: PyReadonlyArray1<'py, i64>) -> PyResult<Bound<'py, PyDict>> {
		let actions = actions.as_slice()?;
		if actions.len() != self.seats.len() {
			return Err(PyValueError::new_err("one action per seat"));
		}
		let mut seats = std::mem::take(&mut self.seats);
		let table = &*self;
		let ends: Result<Vec<End>, usize> = py.detach(|| {
			seats
				.par_iter_mut()
				.zip(actions)
				.enumerate()
				.map_init(Desk::default, |desk, (i, (seat, &action))| {
					if seat.idle {
						return Ok(End::default());
					}
					let run = &mut seat.run;
					if !run.act(action.max(0) as usize, &table.player, desk) {
						return Err(i);
					}
					let Some(won) = run.over else { return Ok(End::default()) };
					let end = End {
						over: true,
						won,
						place: if won { PLACES as i32 } else { place(&run.game) as i32 },
						game: seat.game,
						deck: run.game.setup.back.index() as i32,
						decisions: run.decisions as i32,
					};
					let rounds = std::mem::take(&mut run.rounds);
					*seat = table.deal(desk);
					seat.run.rounds.splice(0..0, rounds);
					Ok(end)
				})
				.collect()
		});
		self.seats = seats;
		let ends =
			ends.map_err(|i| PyValueError::new_err(format!("seat {i}: action {} is not offered", actions[i])))?;
		let d = PyDict::new(py);
		d.set_item("over", ends.iter().map(|e| e.over).collect::<Vec<_>>().to_pyarray(py))?;
		d.set_item("won", ends.iter().map(|e| e.won).collect::<Vec<_>>().to_pyarray(py))?;
		d.set_item("place", ends.iter().map(|e| e.place).collect::<Vec<_>>().to_pyarray(py))?;
		d.set_item("game", ends.iter().map(|e| e.game).collect::<Vec<_>>().to_pyarray(py))?;
		d.set_item("deck", ends.iter().map(|e| e.deck).collect::<Vec<_>>().to_pyarray(py))?;
		d.set_item(
			"decisions",
			ends.iter().map(|e| e.decisions).collect::<Vec<_>>().to_pyarray(py),
		)?;
		d.set_item(
			"idle",
			self.seats.iter().map(|s| s.idle).collect::<Vec<_>>().to_pyarray(py),
		)?;
		Ok(d)
	}

	/// Hands over the kept in-round estimates: their inputs `x`, whether each one's blind was `cleared`, and the
	/// `hands` left over.
	fn rounds<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
		let all: Vec<(Vec<Row>, bool, f32)> = self
			.seats
			.iter_mut()
			.flat_map(|s| std::mem::take(&mut s.run.rounds))
			.collect();
		let total: usize = all.iter().map(|(rows, _, _)| rows.len()).sum();
		let x = PyArray2::<f32>::zeros(py, [total, FEATURES], false);
		{
			let mut x = x.readwrite();
			let x = x.as_slice_mut()?;
			for (to, row) in x.chunks_mut(FEATURES).zip(all.iter().flat_map(|(rows, _, _)| rows)) {
				to.copy_from_slice(row);
			}
		}
		let cleared: Vec<bool> = all
			.iter()
			.flat_map(|(r, c, _)| std::iter::repeat_n(*c, r.len()))
			.collect();
		let hands: Vec<f32> = all
			.iter()
			.flat_map(|(r, c, h)| std::iter::repeat_n(if *c { *h } else { 0.0 }, r.len()))
			.collect();
		let d = PyDict::new(py);
		d.set_item("x", x)?;
		d.set_item("cleared", cleared.to_pyarray(py))?;
		d.set_item("hands", hands.to_pyarray(py))?;
		Ok(d)
	}
}
