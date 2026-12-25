//! Many runs side by side for a policy network: observations out, actions in. Games are training seeds only.

use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, ToPyArray};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use sim::balatro::seed_from_index;
use sim::data::Back;
use sim::game::{BlindSlot, Phase};
use sim::rng::{Xorshift, splitmix64};
use sim::{Action, Game, Stake};

use crate::blinds::{Blinds, Theme, estimate, make_up};
use crate::odds::{FEATURES, Player, Row};
use crate::search::Effort;
use crate::strategy::{ACTIONS, Desk, GLOBAL, Glimpse, ITEM, PLACES, Run, TOLD, View, place, promise};

/// A finished game.
#[derive(Clone, Copy, Default)]
struct End {
	over: bool,
	/// Whether a blind was played since the last decision.
	fought: bool,
	/// The share of the plays of a blind that cleared it, 1 where none was played and 0 where the run was lost.
	share: f32,
	/// Those plays.
	plays: i32,
	won: bool,
	/// The run's chance to have come this far, by the shares of all its blinds, and the blinds passed counted by it.
	weight: f32,
	passed: f32,
	/// The blind it ended at, [`PLACES`] if it was won.
	place: i32,
	game: u64,
	deck: i32,
	decisions: i32,
	halvings: f32,
	late: bool,
}

struct Seat {
	run: Run,
	game: u64,
	/// How often the chips this game asks for were halved.
	halvings: f64,
	/// Whether it began at a later ante with a made-up build.
	late: bool,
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
	/// The next game to deal.
	next: u64,
	/// The share of the blinds whose estimates are kept for learning.
	record: f64,
	/// Whether games offer to skip blinds.
	skips: bool,
	/// Whether games stop before every blind (see [`Run::pause`]).
	pause: bool,
	/// Plays of each blind at most (see [`Run::tries`]).
	tries: u32,
	/// How often what a step brings is dealt again (see [`Run::redeals`]).
	redeals: usize,
	/// The share of the games that ask for fewer chips, down to this many halvings.
	ease: (f64, f64),
	/// The share of the games that begin at a later ante, and that of them which go on from where a run stood that began at
	/// ante 1; the others have a made-up build that can stand there.
	late: f64,
	relive: f64,
	/// By deck and ante, the last runs that came to its first shop.
	past: Vec<[Vec<Game>; 9]>,
}

/// The antes at which late games begin.
const LATER: std::ops::RangeInclusive<usize> = 3..=8;
/// Runs remembered for each of them on every deck.
const REMEMBERED: usize = 32;

impl Table {
	/// Game `k` for a seat, played to its first decision.
	fn deal(&self, k: u64, desk: &mut Desk) -> Seat {
		let idle = self.games.is_some_and(|n| k >= n);
		let deck = (k % self.decks.len() as u64) as usize;
		let back = self.decks[deck];
		let index = self.first + k;
		let mut game = Game::new_run(&seed_from_index(index), back, Stake::Gold);
		let chance = |salt: u64| splitmix64(index ^ splitmix64(salt)) as f64 / u64::MAX as f64;
		let late = !idle && chance(3) < self.late;
		let halvings = if !late && chance(1) < self.ease.0 { chance(2) * self.ease.1 } else { 0.0 };
		game.setup.starting_params.ante_scaling *= (-halvings).exp2();
		if late {
			let ante = LATER.start() + (splitmix64(index ^ splitmix64(4)) % LATER.count() as u64) as usize;
			let stood = &self.past[deck][ante];
			game = if stood.is_empty() || chance(5) >= self.relive {
				self.begin_late(&game, ante, index, desk)
			} else {
				let mut g = stood[(splitmix64(index ^ splitmix64(6)) % stood.len() as u64) as usize].clone();
				g.resample_hidden(&format!("again{index:x}"));
				g
			};
		}
		let mut run = Run::new(game, splitmix64(index ^ 0x6f77_6e61_6765_6e74));
		run.record = splitmix64(index) as f64 / (u64::MAX as f64) < self.record;
		run.skips = self.skips;
		run.pause = self.pause;
		run.tries = self.tries;
		run.redeals = self.redeals;
		if idle {
			run.over = Some(false);
		} else {
			run.advance(&self.player, desk);
		}
		Seat {
			run,
			game: k,
			halvings,
			late,
			idle,
		}
	}

	/// `new` at the start of ante `ante`, with the most promising of a few made-up builds. That is made stronger, by
	/// levels for its hand and by changed cards, until its chance to get past the ante is what the draw asks for.
	fn begin_late(&self, new: &Game, ante: usize, index: u64, desk: &mut Desk) -> Game {
		let mut r = Xorshift::new(splitmix64(index ^ 0x6c61_7465));
		let asked = 0.15 + 0.8 * r.below(1000) as f32 / 1000.0;
		let mut best: Option<(f32, Game, Theme)> = None;
		for _ in 0..4 {
			let mut g = new.clone();
			let theme = make_up(&mut g, &mut r, ante, BlindSlot::Small);
			let promise = promise(&mut g, &self.player, desk);
			if best.as_ref().is_none_or(|b| promise > b.0) {
				best = Some((promise, g, theme));
			}
		}
		let (mut now, mut g, theme) = best.expect("four builds");
		for _ in 0..40 {
			if now >= asked {
				break;
			}
			let mut stronger = g.clone();
			if r.chance(0.6) {
				stronger.hands.level_up(theme.hand, 1.0 + r.below(3) as f64);
			} else {
				(0..3).for_each(|_| theme.change_card(&mut stronger.areas.deck, &mut r));
			}
			let then = promise(&mut stronger, &self.player, desk);
			if then > now {
				(now, g) = (then, stronger);
			}
		}
		g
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
		(!g.over).then_some(Sight {
			view: &g.view,
			place: g.place,
			came: g.came,
		})
	}
}

/// The decisions `all` as arrays. `global` and `offered` have one row for each; their tokens follow each other, `counts` of
/// them for each, with their first `width` inputs. Where there is no decision nothing is offered.
fn show<'py>(py: Python<'py>, all: &[Option<Sight>], width: usize) -> PyResult<Bound<'py, PyDict>> {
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
		py.detach(|| {
			all.par_iter()
				.zip(global.par_chunks_mut(GLOBAL))
				.zip(offered.par_chunks_mut(ACTIONS))
				.zip(places.par_iter_mut().zip(came.par_chunks_mut(2)))
				.zip(parts)
				.for_each(|((((sight, global), offered), (at, came)), (x, ids, areas))| {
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

#[pymethods]
impl Table {
	#[new]
	#[pyo3(signature = (seats, weights, first, decks, games=None, dollar=0.004, record=0.0, effort=None, skips=true, pause=false, tries=1, redeals=0, ease=(0.0, 0.0), late=0.0, relive=0.0))]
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
		effort: Option<(usize, usize)>,
		skips: bool,
		pause: bool,
		tries: u32,
		redeals: usize,
		ease: (f64, f64),
		late: f64,
		relive: f64,
	) -> PyResult<Table> {
		if tries == 0 {
			return Err(PyValueError::new_err("every blind is played at least once"));
		}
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
			effort: effort.map(Effort::new).transpose()?,
		};
		let mut table = Table {
			seats: Vec::new(),
			player,
			first,
			past: vec![Default::default(); decks.len()],
			decks,
			games,
			next: seats as u64,
			record,
			skips,
			pause,
			tries,
			redeals,
			ease,
			late,
			relive,
		};
		table.seats = py.detach(|| {
			(0..seats)
				.into_par_iter()
				.map_init(Desk::default, |desk, k| table.deal(k as u64, desk))
				.collect()
		});
		Ok(table)
	}

	/// Changes the in-round player's estimate from the next blind on.
	fn set_estimate(&mut self, weights: PyReadonlyArray1<'_, f32>) -> PyResult<()> {
		self.player.estimate = estimate(&weights)?;
		self.seats.iter_mut().for_each(|s| s.run.forget());
		Ok(())
	}

	/// Adds the blinds the runs in `seats` are choosing to `blinds`, begun.
	fn collect(&self, seats: Vec<usize>, blinds: &mut Blinds) -> PyResult<()> {
		for i in seats {
			let seat = self.seats.get(i).ok_or_else(|| PyValueError::new_err("no such seat"))?;
			let mut g = seat.run.game.clone();
			if g.flow.phase != Phase::BlindSelect || g.step(Action::SelectBlind).is_err() {
				return Err(PyValueError::new_err(format!("seat {i} is not choosing a blind")));
			}
			blinds.games.push(g);
		}
		Ok(())
	}

	/// Games dealt so far.
	fn dealt(&self) -> u64 {
		self.next
	}

	/// From now on the share `games` of the games asks for fewer chips, down to `halvings` halvings.
	fn set_ease(&mut self, games: f64, halvings: f64) {
		self.ease = (games, halvings);
	}

	/// Whether games begun from now on offer to skip blinds.
	fn set_skips(&mut self, skips: bool) {
		self.skips = skips;
	}

	/// The decisions at hand, one per seat (see [`show`]).
	fn observe<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
		let all: Vec<Option<Sight>> = self.seats.iter().map(|s| (!s.idle).then(|| Sight::of(&s.run))).collect();
		show(py, &all, ITEM)
	}

	/// Where every action offered in `seats` leads, with all that is hidden dealt anew each time: the decisions after them
	/// (see [`show`]), told plainly (see [`Run::plain`]), each with its `seat`, its `action`, and whether the run is
	/// `over`. An action that puts cards nobody has seen on the table is tried on `deals` deals. The runs themselves stay.
	#[pyo3(signature = (seats, seed, deals=1))]
	fn peek<'py>(&self, py: Python<'py>, seats: Vec<usize>, seed: u64, deals: usize) -> PyResult<Bound<'py, PyDict>> {
		if let Some(i) = seats.iter().find(|&&i| i >= self.seats.len() || self.seats[i].idle) {
			return Err(PyValueError::new_err(format!("seat {i} has no decision at hand")));
		}
		let after: Vec<(i64, i64, Glimpse)> = py.detach(|| {
			seats
				.into_par_iter()
				.map_init(Desk::default, |desk, i| {
					let run = &self.seats[i].run;
					let go = |(a, k): (usize, usize)| {
						let salt = ((i * ACTIONS + a) as u64) << 16 | k as u64;
						let next = run.after(a, splitmix64(seed ^ splitmix64(salt)), true, &self.player, desk);
						(i as i64, a as i64, next.glimpse())
					};
					let deals = |a| if run.chancy(a) { deals } else { 1 };
					let all = run.view.offered().flat_map(|a| (0..deals(a)).map(move |k| (a, k)));
					all.map(go).collect::<Vec<_>>()
				})
				.flatten_iter()
				.collect()
		});
		let all: Vec<Option<Sight>> = after.iter().map(|(_, _, g)| Sight::from(g)).collect();
		let d = show(py, &all, TOLD)?;
		d.set_item("seat", after.iter().map(|l| l.0).collect::<Vec<_>>().to_pyarray(py))?;
		d.set_item("action", after.iter().map(|l| l.1).collect::<Vec<_>>().to_pyarray(py))?;
		d.set_item("over", after.iter().map(|l| l.2.over).collect::<Vec<_>>().to_pyarray(py))?;
		Ok(d)
	}

	/// The decisions the last step would have led to on other deals of the shop, the pack or the hand it brought (see
	/// [`show`]), told plainly, each with its `seat` and whether the run would be `over`. Seats whose step left nothing to
	/// chance have none.
	fn others<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
		let others = || self.seats.iter().enumerate().flat_map(|(i, s)| s.run.others.iter().map(move |g| (i as i64, g)));
		let all: Vec<Option<Sight>> = others().map(|(_, g)| Sight::from(g)).collect();
		let d = show(py, &all, TOLD)?;
		d.set_item("seat", others().map(|(i, _)| i).collect::<Vec<_>>().to_pyarray(py))?;
		d.set_item("over", others().map(|(_, g)| g.over).collect::<Vec<_>>().to_pyarray(py))?;
		Ok(d)
	}

	/// A table where the runs in `seats` go on from the `actions` given for them, one seat for each, with all that is hidden
	/// dealt anew by the `seeds` given for them. No other games are played there.
	fn fork(&self, py: Python<'_>, seats: Vec<usize>, actions: Vec<usize>, seeds: Vec<u64>) -> PyResult<Table> {
		let offers = |i: usize, a: usize| self.seats.get(i).is_some_and(|s| !s.idle && s.run.view.offered().any(|o| o == a));
		if actions.len() != seats.len() || seeds.len() != seats.len() {
			return Err(PyValueError::new_err("one action and one seed per seat"));
		}
		if let Some((i, a)) = seats.iter().zip(&actions).find(|&(&i, &a)| !offers(i, a)) {
			return Err(PyValueError::new_err(format!("seat {i} does not offer action {a}")));
		}
		let n = seats.len() as u64;
		let runs = py.detach(|| {
			(0..seats.len())
				.into_par_iter()
				.map_init(Desk::default, |desk, k| {
					let from = &self.seats[seats[k]];
					Seat {
						run: from.run.after(actions[k], splitmix64(seeds[k]), false, &self.player, desk),
						game: k as u64,
						halvings: from.halvings,
						late: from.late,
						idle: false,
					}
				})
				.collect()
		});
		Ok(Table {
			seats: runs,
			player: self.player.clone(),
			first: 0,
			decks: self.decks.clone(),
			games: Some(n),
			next: n,
			record: 0.0,
			skips: self.skips,
			pause: self.pause,
			tries: self.tries,
			redeals: 0,
			ease: (0.0, 0.0),
			late: 0.0,
			relive: 0.0,
			past: Vec::new(),
		})
	}

	/// Takes each seat's action and plays on to its next decision. A game that ends is reported and the seat starts
	/// the next one.
	fn step<'py>(&mut self, py: Python<'py>, actions: PyReadonlyArray1<'py, i64>) -> PyResult<Bound<'py, PyDict>> {
		let actions = actions.as_slice()?;
		if actions.len() != self.seats.len() {
			return Err(PyValueError::new_err("one action per seat"));
		}
		// A run that ended before its first decision has none to take.
		let takes = |s: &Seat, a: i64| s.idle || s.run.over.is_some() || s.run.view.offered().any(|i| i as i64 == a);
		if let Some(i) = (0..actions.len()).find(|&i| !takes(&self.seats[i], actions[i])) {
			return Err(PyValueError::new_err(format!("seat {i}: action {} is not offered", actions[i])));
		}
		let mut seats = std::mem::take(&mut self.seats);
		let table = &*self;
		let ends: Vec<End> = py.detach(|| {
			seats
				.par_iter_mut()
				.zip(actions)
				.map_init(Desk::default, |desk, (seat, &action)| {
					if seat.idle {
						return End::default();
					}
					let run = &mut seat.run;
					run.act(action as usize, &table.player, desk);
					let share = run.share.unwrap_or(1.0);
					let plays = if run.share.is_some() { run.plays as i32 } else { 0 };
					let Some(won) = run.over else {
						return End {
							fought: run.share.is_some(),
							share,
							plays,
							..End::default()
						};
					};
					End {
						over: true,
						fought: run.share.is_some(),
						share: if won { share } else { 0.0 },
						plays,
						won,
						weight: if won { run.weight } else { 0.0 },
						passed: run.passed,
						place: if won { PLACES as i32 } else { place(&run.game) as i32 },
						game: seat.game,
						deck: run.game.setup.back.index() as i32,
						decisions: run.decisions as i32,
						halvings: seat.halvings as f32,
						late: seat.late,
					}
				})
				.collect()
		});
		if self.relive > 0.0 {
			for (seat, _) in seats.iter().zip(&ends).filter(|(s, e)| e.fought && !e.over && !s.late && s.halvings == 0.0) {
				let (g, ante) = (&seat.run.game, seat.run.game.run.ante as usize);
				if g.flow.phase == Phase::Shop && place(g) % 3 == 0 && LATER.contains(&ante) {
					let past = &mut self.past[(seat.game % self.decks.len() as u64) as usize][ante];
					if past.len() < REMEMBERED {
						past.push(g.clone());
					} else {
						past[(splitmix64(seat.game) % REMEMBERED as u64) as usize] = g.clone();
					}
				}
			}
		}
		// Free seats take the next games in turn, whichever finished first.
		let first = self.next;
		let free: Vec<(u64, &mut Seat)> = (first..).zip(seats.iter_mut().zip(&ends).filter(|(_, e)| e.over).map(|(s, _)| s)).collect();
		let dealt = free.len() as u64;
		let table = &*self;
		py.detach(|| {
			free.into_par_iter().for_each_init(Desk::default, |desk, (k, seat)| {
				let rounds = std::mem::take(&mut seat.run.rounds);
				*seat = table.deal(k, desk);
				seat.run.rounds.splice(0..0, rounds);
			});
		});
		self.next += dealt;
		self.seats = seats;
		let d = PyDict::new(py);
		d.set_item("over", ends.iter().map(|e| e.over).collect::<Vec<_>>().to_pyarray(py))?;
		d.set_item("won", ends.iter().map(|e| e.won).collect::<Vec<_>>().to_pyarray(py))?;
		d.set_item("fought", ends.iter().map(|e| e.fought).collect::<Vec<_>>().to_pyarray(py))?;
		d.set_item("share", ends.iter().map(|e| e.share).collect::<Vec<_>>().to_pyarray(py))?;
		d.set_item("plays", ends.iter().map(|e| e.plays).collect::<Vec<_>>().to_pyarray(py))?;
		d.set_item("weight", ends.iter().map(|e| e.weight).collect::<Vec<_>>().to_pyarray(py))?;
		d.set_item("passed", ends.iter().map(|e| e.passed).collect::<Vec<_>>().to_pyarray(py))?;
		d.set_item("place", ends.iter().map(|e| e.place).collect::<Vec<_>>().to_pyarray(py))?;
		d.set_item("game", ends.iter().map(|e| e.game).collect::<Vec<_>>().to_pyarray(py))?;
		d.set_item("deck", ends.iter().map(|e| e.deck).collect::<Vec<_>>().to_pyarray(py))?;
		d.set_item("late", ends.iter().map(|e| e.late).collect::<Vec<_>>().to_pyarray(py))?;
		d.set_item("halvings", ends.iter().map(|e| e.halvings).collect::<Vec<_>>().to_pyarray(py))?;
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
