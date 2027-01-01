//! Many runs side by side for a policy network: observations out, actions in. Games are training seeds only.
//!
//! Every seat is a task of its own: some take a hundred times as long as others, and a thread that had taken on many at once
//! would leave the rest with nothing to do. And every table has threads of its own: where two share them, one that waits for the
//! last seats of a table takes on some of the other in the meantime, and both are done only when the later one is.

use std::cell::RefCell;
use std::sync::Arc;

use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods, ToPyArray};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use rayon::{ThreadPool, ThreadPoolBuilder};
use sim::balatro::seed_from_index;
use sim::data::Back;
use sim::rng::splitmix64;
use sim::{Game, Stake};

use crate::blinds::estimate;
use crate::odds::{FEATURES, Player, Row};
use crate::strategy::{ACTIONS, Again, Desk, GLOBAL, Glimpse, ITEM, PLACES, Run, TOLD, View, place};

/// In place of an action: the run is left there and then, neither won nor lost, and its seat starts the next game.
pub const LEAVE: i64 = -1;

thread_local! {
	/// Where a thread works, one task after another. A library loaded late has little room of its own in a thread: it lies on the heap.
	static DESK: RefCell<Box<Desk>> = RefCell::default();
}

/// A finished game.
#[derive(Clone, Copy, Default)]
struct End {
	over: bool,
	/// Whether a blind was played since the last decision.
	fought: bool,
	won: bool,
	/// The blind it ended at, [`PLACES`] if it was won.
	place: i32,
	game: u64,
}

struct Seat {
	run: Run,
	game: u64,
	/// No game is left to play here.
	idle: bool,
}

impl Seat {
	/// What the step just taken came to.
	fn end(&self) -> End {
		let run = &self.run;
		let end = End {
			fought: run.fought,
			..End::default()
		};
		let Some(won) = run.over else { return end };
		End {
			over: true,
			won,
			place: if won { PLACES as i32 } else { place(&run.game) as i32 },
			game: self.game,
			..end
		}
	}

	/// Whether nothing is left to play: a copy is done when its round is over (see [`Table::branch`]).
	fn done(&self) -> bool {
		self.idle || self.run.once && self.run.fought
	}
}

#[pyclass]
pub struct Table {
	seats: Vec<Seat>,
	player: Player,
	/// The seed index of game 0.
	first: u64,
	/// Game `k` is played on deck `decks[k % decks.len()]`.
	decks: Vec<Back>,
	/// Games to play in all, if there is an end. These count, and are looked at closely (see [`Run::close`]).
	games: Option<u64>,
	/// The next game to deal.
	next: u64,
	/// The share of the runs whose blinds are kept to learn the in-round estimates from.
	record: f64,
	/// Whether games stop after every blind (see [`Run::pause`]).
	pause: bool,
	/// On how many deals the moves of a round are followed up (see [`Run::deals`]).
	deals: usize,
	threads: Arc<ThreadPool>,
}

impl Table {
	/// Game `k` for a seat, played to its first decision.
	fn deal(&self, k: u64, desk: &mut Desk) -> Seat {
		let idle = self.games.is_some_and(|n| k >= n);
		let back = self.decks[(k % self.decks.len() as u64) as usize];
		let index = self.first + k;
		let game = Game::new_run(&seed_from_index(index), back, Stake::Gold);
		// What the run draws for itself goes by the number of the game, not by its seed: the player never sees that.
		let mut run = Run::new(game, splitmix64(k ^ 0x6f77_6e61_6765_6e74));
		run.record = splitmix64(index) as f64 / (u64::MAX as f64) < self.record;
		run.pause = self.pause;
		run.close = self.games.is_some();
		run.deals = self.deals;
		if idle {
			run.over = Some(false);
		} else {
			run.advance(&self.player, desk);
		}
		Seat { run, game: k, idle }
	}
}

/// A decision as a network is shown it.
#[derive(Clone, Copy)]
struct Sight<'a> {
	view: &'a View,
	/// The blind the run faces.
	place: usize,
	/// The way it came to the decision (see [`Run::came`]).
	came: (usize, u16),
}

impl<'a> Sight<'a> {
	fn of(run: &'a Run) -> Sight<'a> {
		Sight {
			view: &run.view,
			place: place(&run.game),
			came: run.came,
		}
	}

	/// Nothing where the run is over.
	fn from(g: &'a Glimpse) -> Option<Sight<'a>> {
		g.over.is_none().then_some(Sight {
			view: &g.view,
			place: g.place,
			came: g.came,
		})
	}
}

/// The decisions `all` as arrays, written by `threads`. `global` and `offered` have one row for each; their tokens follow each
/// other, `counts` of them for each, with their first `width` inputs. Where there is no decision nothing is offered.
fn show<'py>(py: Python<'py>, threads: &ThreadPool, all: &[Option<Sight>], width: usize) -> PyResult<Bound<'py, PyDict>> {
	let n = all.len();
	let counts: Vec<i32> = all.iter().map(|s| s.map_or(0, |s| s.view.tokens.len() as i32)).collect();
	let total = counts.iter().sum::<i32>() as usize;
	let global = PyArray2::<f32>::zeros(py, [n, GLOBAL], false);
	let offered = PyArray2::<bool>::zeros(py, [n, ACTIONS], false);
	let items = PyArray2::<f32>::zeros(py, [total, width], false);
	let ids = PyArray1::<i64>::zeros(py, total, false);
	let areas = PyArray1::<i64>::zeros(py, total, false);
	let places = PyArray1::<i64>::zeros(py, n, false);
	let came = PyArray2::<i64>::zeros(py, [n, 2], false);
	{
		let (mut global, mut offered, mut items) = (global.readwrite(), offered.readwrite(), items.readwrite());
		let (mut ids, mut areas) = (ids.readwrite(), areas.readwrite());
		let (mut places, mut came) = (places.readwrite(), came.readwrite());
		let (global, offered) = (global.as_slice_mut()?, offered.as_slice_mut()?);
		let (mut items, mut ids, mut areas) = (items.as_slice_mut()?, ids.as_slice_mut()?, areas.as_slice_mut()?);
		let (places, came) = (places.as_slice_mut()?, came.as_slice_mut()?);
		let mut parts = Vec::with_capacity(n);
		for &c in &counts {
			let c = c as usize;
			let (x, rest) = items.split_at_mut(c * width);
			items = rest;
			let (i, rest) = ids.split_at_mut(c);
			ids = rest;
			let (a, rest) = areas.split_at_mut(c);
			areas = rest;
			parts.push((x, i, a));
		}
		let rows = all
			.par_iter()
			.zip(global.par_chunks_mut(GLOBAL))
			.zip(offered.par_chunks_mut(ACTIONS))
			.zip(places.par_iter_mut().zip(came.par_chunks_mut(2)))
			.zip(parts);
		py.detach(|| {
			threads.install(|| {
				rows.for_each(|((((sight, global), offered), (at, came)), (x, ids, areas))| {
					let Some(s) = sight else { return };
					global.copy_from_slice(&s.view.global);
					for i in s.view.offered() {
						offered[i] = true;
					}
					*at = s.place as i64;
					came.copy_from_slice(&[s.came.0 as i64, i64::from(s.came.1)]);
					for (k, t) in s.view.tokens.iter().enumerate() {
						x[k * width..(k + 1) * width].copy_from_slice(&t.x[..width]);
						ids[k] = i64::from(t.id);
						areas[k] = i64::from(t.area);
					}
				});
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
	d.set_item("came", came)?;
	d.set_item("counts", counts.to_pyarray(py))?;
	Ok(d)
}

fn tell<'py>(py: Python<'py>, ends: &[End]) -> PyResult<Bound<'py, PyDict>> {
	let d = PyDict::new(py);
	d.set_item("over", ends.iter().map(|e| e.over).collect::<Vec<_>>().to_pyarray(py))?;
	d.set_item("won", ends.iter().map(|e| e.won).collect::<Vec<_>>().to_pyarray(py))?;
	d.set_item("fought", ends.iter().map(|e| e.fought).collect::<Vec<_>>().to_pyarray(py))?;
	d.set_item("place", ends.iter().map(|e| e.place).collect::<Vec<_>>().to_pyarray(py))?;
	d.set_item("game", ends.iter().map(|e| e.game).collect::<Vec<_>>().to_pyarray(py))?;
	Ok(d)
}

#[pymethods]
impl Table {
	#[new]
	#[pyo3(signature = (seats, weights, first, decks, games=None, dollar=0.004, record=0.0, pause=false, deals=0))]
	#[allow(clippy::too_many_arguments)]
	fn new(
		py: Python<'_>,
		seats: usize,
		weights: PyReadonlyArray1<'_, f32>,
		first: u64,
		decks: Vec<String>,
		games: Option<u64>,
		dollar: f32,
		record: f64,
		pause: bool,
		deals: usize,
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
			dollar,
			effort: None,
		};
		let mut table = Table {
			seats: Vec::new(),
			player,
			first,
			decks,
			games,
			next: seats as u64,
			record,
			pause,
			deals,
			threads: Arc::new(ThreadPoolBuilder::new().build().map_err(|e| PyRuntimeError::new_err(e.to_string()))?),
		};
		table.seats = py.detach(|| {
			let seats = (0..seats).into_par_iter().with_max_len(1);
			let deal = seats.map(|k| DESK.with_borrow_mut(|desk| table.deal(k as u64, desk)));
			table.threads.install(|| deal.collect())
		});
		Ok(table)
	}

	/// One decision on the table `dump`, made of a page by `jimbomind.own.visible_live.restore`, and as JSON the commands of each
	/// action offered, also where there is only one. `previous`: the command that led there, if known. `sample` picks the deals
	/// that a thought is held on.
	#[staticmethod]
	#[pyo3(signature = (dump, weights, threads, previous, sample))]
	fn live(
		py: Python<'_>,
		dump: &str,
		weights: PyReadonlyArray1<'_, f32>,
		threads: i64,
		previous: Option<&str>,
		sample: u64,
	) -> PyResult<(Table, String)> {
		if !(1..=rayon::max_num_threads() as i64).contains(&threads) {
			return Err(PyValueError::new_err("invalid thread count"));
		}
		let player = Player {
			estimate: estimate(&weights)?,
			dollar: 0.004,
			effort: None,
		};
		let pool = ThreadPoolBuilder::new().num_threads(threads as usize).build().map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
		let (run, decision) = py
			.detach(|| pool.install(|| DESK.with_borrow_mut(|desk| Run::live(dump, previous, sample, &player, desk))))
			.map_err(PyValueError::new_err)?;
		let idle = run.view.offered().next().is_none();
		let table = Table {
			decks: vec![run.game.setup.back],
			seats: vec![Seat { run, game: 0, idle }],
			player,
			first: 0,
			games: Some(0),
			next: 0,
			record: 0.0,
			pause: false,
			deals: 0,
			threads: Arc::new(pool),
		};
		Ok((table, decision))
	}

	/// Changes the in-round player's estimate from the next decision on.
	fn set_estimate(&mut self, weights: PyReadonlyArray1<'_, f32>) -> PyResult<()> {
		self.player.estimate = estimate(&weights)?;
		self.seats.iter_mut().for_each(|s| s.run.forget());
		Ok(())
	}

	/// Games dealt so far.
	fn dealt(&self) -> u64 {
		self.next
	}

	/// The decisions at hand, one per seat (see [`show`]).
	fn observe<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
		let all: Vec<Option<Sight>> = self.seats.iter().map(|s| (!s.idle).then(|| Sight::of(&s.run))).collect();
		show(py, &self.threads, &all, ITEM)
	}

	/// The decisions the last step would have led to where what chance brought was dealt again (see [`show`]), told plainly,
	/// each with its `seat`, its `share` in the mean of all deals, and whether the run would be `over`, or `won`.
	fn others<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
		let others = || self.seats.iter().enumerate().flat_map(|(i, s)| s.run.others.iter().map(move |g| (i as i64, g)));
		let all: Vec<Option<Sight>> = others().map(|(_, g)| Sight::from(g)).collect();
		let d = show(py, &self.threads, &all, TOLD)?;
		d.set_item("seat", others().map(|(i, _)| i).collect::<Vec<_>>().to_pyarray(py))?;
		d.set_item("share", others().map(|(_, g)| g.share).collect::<Vec<_>>().to_pyarray(py))?;
		d.set_item("over", others().map(|(_, g)| g.over.is_some()).collect::<Vec<_>>().to_pyarray(py))?;
		d.set_item("won", others().map(|(_, g)| g.over == Some(true)).collect::<Vec<_>>().to_pyarray(py))?;
		// Where a run that is over has got to is told, too.
		d.set_item("place", others().map(|(_, g)| g.place as i64).collect::<Vec<_>>().to_pyarray(py))?;
		Ok(d)
	}

	/// Takes each seat's action and plays on to its next decision. A game that ends, or is left by [`LEAVE`], is reported and the
	/// seat starts the next one. What chance brings is dealt `again`, by seat the cards of a round so often and shops and packs so
	/// often.
	#[pyo3(signature = (actions, again=None))]
	fn step<'py>(
		&mut self,
		py: Python<'py>,
		actions: PyReadonlyArray1<'py, i64>,
		again: Option<PyReadonlyArray2<'py, i64>>,
	) -> PyResult<Bound<'py, PyDict>> {
		let n = self.seats.len();
		// They are read as they lie in memory.
		let fits = again.as_ref().is_none_or(|a| a.shape() == [2, n] && a.is_c_contiguous());
		if actions.shape() != [n] || !actions.is_c_contiguous() || !fits {
			return Err(PyValueError::new_err("one action per seat, and two rows of numbers of deals"));
		}
		let actions = actions.as_slice()?;
		let again = again.as_ref().map(|a| a.as_slice()).transpose()?;
		let again = |i: usize| again.map_or_else(Again::default, |a| Again { cards: a[i] as usize, shops: a[n + i] as usize });
		// A run that ended before its first decision has none to take.
		let takes = |s: &Seat, a: i64| a == LEAVE || s.done() || s.run.over.is_some() || s.run.view.offered().any(|i| i as i64 == a);
		if let Some(i) = (0..actions.len()).find(|&i| !takes(&self.seats[i], actions[i])) {
			return Err(PyValueError::new_err(format!("seat {i}: action {} is not offered", actions[i])));
		}
		let mut seats = std::mem::take(&mut self.seats);
		let table = &*self;
		let ends: Vec<End> = py.detach(|| {
			let ends = seats.par_iter_mut().zip(actions).enumerate().with_max_len(1).map(|(i, (seat, &action))| {
				if seat.done() {
					seat.idle = true;
					seat.run.others.clear();
					return End::default();
				}
				if action == LEAVE {
					seat.run.others.clear();
					return End {
						over: true,
						place: place(&seat.run.game) as i32,
						game: seat.game,
						..End::default()
					};
				}
				DESK.with_borrow_mut(|desk| seat.run.act(action as usize, again(i), &table.player, desk));
				seat.end()
			});
			table.threads.install(|| ends.collect())
		});
		// Free seats take the next games in turn, whichever finished first.
		let first = self.next;
		let free: Vec<(u64, &mut Seat)> = (first..).zip(seats.iter_mut().zip(&ends).filter(|(_, e)| e.over).map(|(s, _)| s)).collect();
		let dealt = free.len() as u64;
		let table = &*self;
		py.detach(|| {
			let next = |(k, seat): (u64, &mut Seat)| {
				if table.games.is_some_and(|n| k >= n) {
					seat.idle = true;
					return;
				}
				let (rounds, others) = (std::mem::take(&mut seat.run.rounds), std::mem::take(&mut seat.run.others));
				*seat = DESK.with_borrow_mut(|desk| table.deal(k, desk));
				seat.run.rounds.splice(0..0, rounds);
				seat.run.others = others;
			};
			table.threads.install(|| free.into_par_iter().with_max_len(1).for_each(next));
		});
		self.next += dealt;
		self.seats = seats;
		tell(py, &ends)
	}

	/// Copies of the runs in `seats`, each after one of the `actions` it offers, with all that is hidden dealt anew before: its
	/// `deals`th other deal, which is the same for all actions of a run. They make a table that only plays out the rounds they are
	/// in, or else the next ones, and what the first step came to, as told by `step`. A copy whose round is over shows what the run
	/// faces then once more, and nothing after that.
	fn branch<'py>(
		&self,
		py: Python<'py>,
		seats: PyReadonlyArray1<'py, i64>,
		actions: PyReadonlyArray1<'py, i64>,
		deals: PyReadonlyArray1<'py, i64>,
	) -> PyResult<(Table, Bound<'py, PyDict>)> {
		let (seats, actions, deals) = (seats.as_slice()?, actions.as_slice()?, deals.as_slice()?);
		if actions.len() != seats.len() || deals.len() != seats.len() {
			return Err(PyValueError::new_err("one action and one deal per copy"));
		}
		let offers = |i: i64, a: i64| {
			let seat = usize::try_from(i).ok().and_then(|i| self.seats.get(i));
			seat.is_some_and(|s| !s.idle && s.run.view.offered().any(|k| k as i64 == a))
		};
		if let Some((i, a)) = seats.iter().zip(actions).find(|&(&i, &a)| !offers(i, a)) {
			return Err(PyValueError::new_err(format!("seat {i}: action {a} is not offered")));
		}
		let copies: Vec<Seat> = py.detach(|| {
			let copies = seats.par_iter().zip(actions).zip(deals).with_max_len(1).map(|((&i, &action), &deal)| {
				let seat = &self.seats[i as usize];
				let run = DESK.with_borrow_mut(|desk| seat.run.branch(action as usize, deal as u64, &self.player, desk));
				Seat {
					idle: run.over.is_some(),
					run,
					game: seat.game,
				}
			});
			self.threads.install(|| copies.collect())
		});
		let ends: Vec<End> = copies.iter().map(Seat::end).collect();
		let table = Table {
			seats: copies,
			player: self.player.clone(),
			first: self.first,
			decks: self.decks.clone(),
			games: Some(0),
			next: 0,
			record: 0.0,
			pause: true,
			deals: 0,
			threads: Arc::clone(&self.threads),
		};
		Ok((table, tell(py, &ends)?))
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

#[cfg(test)]
mod tests {
	use super::*;
	use crate::odds::Estimate;

	/// The player never sees the seed of a game: the deals a choice is tried on are the same whatever it is.
	#[test]
	fn other_deals_do_not_hang_on_the_seed_of_the_game() {
		let player = Player {
			estimate: Estimate::new(&[0.0; Estimate::PARAMETERS]).unwrap(),
			dollar: 0.004,
			effort: None,
		};
		let deal = |first| {
			let table = Table {
				seats: Vec::new(),
				player: player.clone(),
				first,
				decks: vec![Back::Red],
				games: Some(9),
				next: 0,
				record: 0.0,
				pause: true,
				deals: 0,
				threads: Arc::new(ThreadPoolBuilder::new().build().unwrap()),
			};
			table.deal(3, &mut Desk::default()).run
		};
		let (one, twin, mut other) = (deal(100), deal(100), deal(7000));
		(other.game, other.view) = (twin.game, twin.view);
		let hand = |run: &Run, k| -> Vec<u32> {
			let copy = run.branch(run.view.offered().next().unwrap(), k, &player, &mut Desk::default());
			copy.game.areas.hand.cards.iter().map(|c| c.core.id).collect()
		};
		for k in 0..4 {
			assert_eq!(hand(&one, k), hand(&other, k), "deal {k}");
		}
		assert_ne!(hand(&one, 0), hand(&one, 1));
	}
}
