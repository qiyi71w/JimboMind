//! JimboMind's own agent core, as a Python module.

mod blinds;
mod odds;
mod round;
mod search;
mod strategy;
mod table;

use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyReadwriteArray2, PyReadwriteArray3, ToPyArray};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use sim::Stake;
use sim::balatro::{
	BalConfig, BalEnv, BalStepInfo, HS_CTX, MAX_PICKS, N_ACTIONS, N_SEL_VERBS, OBS_SIZE, SEL_F, SPEC_WIDTH,
};
use sim::data::Back;
use sim::game::Phase;

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

fn bad(message: impl Into<String>) -> PyErr {
	PyValueError::new_err(message.into())
}

/// Games stepped side by side with a policy network that reads the wrapper environment's observation, where the
/// in-round solver can take over single decisions or whole blinds.
#[pyclass]
struct Arena {
	envs: Vec<BalEnv>,
}

#[pymethods]
impl Arena {
	#[new]
	fn new(n: usize) -> PyResult<Arena> {
		let cfg = BalConfig {
			stake: Stake::try_from(8).expect("Gold Stake"),
			max_steps: 3000,
			endless_ante: 8,
			reorder_mask: true,
			hide_face_down: true,
			..BalConfig::default()
		};
		let envs = (0..n)
			.map(|_| BalEnv::try_new(cfg.clone()).map_err(|e| bad(e.to_string())))
			.collect::<PyResult<_>>()?;
		Ok(Arena { envs })
	}

	/// Starts game `seed` (a training seed index) of `deck` in env `i`.
	fn start(&mut self, i: usize, deck: &str, seed: u64) -> PyResult<()> {
		let back = Back::from_key(deck).ok_or_else(|| bad(format!("unknown deck {deck}")))?;
		let env = self.envs.get_mut(i).ok_or_else(|| bad("no such env"))?;
		env.set_deck(back, Stake::try_from(8).expect("Gold Stake"));
		env.reset_index(seed);
		Ok(())
	}

	/// Makes env `to` a copy of env `from`, hidden state included.
	fn copy(&mut self, from: usize, to: usize) {
		self.envs[to] = self.envs[from].clone();
	}

	/// Writes every env's observation arrays.
	fn observe(
		&mut self,
		py: Python<'_>,
		mut obs: PyReadwriteArray2<'_, f32>,
		mut sel: PyReadwriteArray2<'_, f32>,
		mut masks: PyReadwriteArray2<'_, u8>,
		mut specs: PyReadwriteArray3<'_, i32>,
		mut hctx: PyReadwriteArray2<'_, i32>,
	) -> PyResult<()> {
		let obs = obs.as_slice_mut()?;
		let sel = sel.as_slice_mut()?;
		let masks = masks.as_slice_mut()?;
		let specs = specs.as_slice_mut()?;
		let hctx = hctx.as_slice_mut()?;
		let envs = &mut self.envs;
		if obs.len() != envs.len() * OBS_SIZE {
			return Err(bad("observation arrays of another size"));
		}
		py.detach(|| {
			envs.par_iter_mut()
				.zip(obs.par_chunks_mut(OBS_SIZE))
				.zip(sel.par_chunks_mut(SEL_F))
				.zip(masks.par_chunks_mut(N_ACTIONS))
				.zip(specs.par_chunks_mut(N_SEL_VERBS * SPEC_WIDTH))
				.zip(hctx.par_chunks_mut(HS_CTX))
				.for_each(|(((((env, o), s), m), p), h)| env.write_all_obs(o, s, m, p, h));
		});
		Ok(())
	}

	/// Steps the envs whose action is not negative. Returns, per env, whether the game ended, was won, and its ante.
	fn step<'py>(
		&mut self,
		py: Python<'py>,
		actions: PyReadonlyArray1<'py, i32>,
		picks: PyReadonlyArray2<'py, i32>,
	) -> PyResult<Bound<'py, PyDict>> {
		let actions = actions.as_slice()?;
		let picks = picks.as_slice()?;
		let envs = &mut self.envs;
		let infos: Vec<BalStepInfo> = py.detach(|| {
			envs.par_iter_mut()
				.zip(actions)
				.zip(picks.par_chunks(MAX_PICKS))
				.map(|((env, &a), picks)| {
					if a < 0 {
						return BalStepInfo::default();
					}
					let k = picks.iter().take_while(|&&c| c >= 0).count();
					env.step_select(a, &picks[..k])
				})
				.collect()
		});
		let d = PyDict::new(py);
		let col = |f: &dyn Fn(&BalStepInfo) -> bool| infos.iter().map(f).collect::<Vec<bool>>().to_pyarray(py);
		d.set_item("over", col(&|i| i.terminated || i.truncated))?;
		d.set_item("won", col(&|i| i.won))?;
		d.set_item("illegal", col(&|i| i.illegal))?;
		d.set_item("ante", infos.iter().map(|i| i.ante).collect::<Vec<_>>().to_pyarray(py))?;
		Ok(d)
	}

	/// Per env: phase (0 blind, 1 round, 2 shop, 3 pack, 4 evaluation, 5 over), ante, round, hands left, discards
	/// left, chips still needed, blind size, dollars, hands played and discards used this round.
	fn status<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
		let rows: Vec<Vec<f64>> = self
			.envs
			.iter()
			.map(|e| {
				let g = e.game();
				let phase = match g.flow.phase {
					Phase::BlindSelect => 0.0,
					Phase::Round => 1.0,
					Phase::Shop => 2.0,
					Phase::Pack => 3.0,
					Phase::RoundEval => 4.0,
					Phase::GameOver => 5.0,
				};
				vec![
					phase,
					f64::from(g.run.ante),
					f64::from(g.run.round),
					g.round.hands_left,
					g.round.discards_left,
					g.blind.chips - g.round.chips,
					g.blind.chips,
					g.run.dollars,
					g.round.hands_played,
					g.round.discards_used,
				]
			})
			.collect();
		PyArray2::from_vec2(py, &rows).expect("rows of one length")
	}

	/// The solver's choice for the envs `ids`, all in a round: (is a play, positions as a bit mask, estimated chance to
	/// clear, rollouts). See [`round::Budget::scaled`] for `effort`, `dollar` and `edge`.
	#[allow(clippy::type_complexity)]
	fn solve<'py>(
		&self,
		py: Python<'py>,
		ids: Vec<usize>,
		seed: u64,
		effort: f64,
		dollar: f64,
		edge: f64,
	) -> (
		Bound<'py, PyArray1<bool>>,
		Bound<'py, PyArray1<u32>>,
		Bound<'py, PyArray1<f64>>,
		Bound<'py, PyArray1<f64>>,
	) {
		let b = round::Budget::scaled(effort, dollar, edge);
		let envs = &self.envs;
		let out: Vec<round::Choice> = py.detach(|| {
			ids.par_iter()
				.map(|&i| round::decide(envs[i].game(), seed.wrapping_add(i as u64), &b))
				.collect()
		});
		(
			out.iter().map(|c| c.play).collect::<Vec<_>>().to_pyarray(py),
			out.iter().map(|c| c.mask.bits()).collect::<Vec<_>>().to_pyarray(py),
			out.iter().map(|c| c.clear).collect::<Vec<_>>().to_pyarray(py),
			out.iter().map(|c| c.rollouts as f64).collect::<Vec<_>>().to_pyarray(py),
		)
	}

	/// Plays the current blind of the envs `ids` to its end on copies, by the solver (`effort` > 0) or by its rules
	/// of thumb alone (0). Returns (cleared, dollars after the payout, hands left).
	#[allow(clippy::type_complexity)]
	fn finish_blind<'py>(
		&self,
		py: Python<'py>,
		ids: Vec<usize>,
		seed: u64,
		effort: f64,
		dollar: f64,
		edge: f64,
	) -> (
		Bound<'py, PyArray1<bool>>,
		Bound<'py, PyArray1<f64>>,
		Bound<'py, PyArray1<f64>>,
	) {
		let b = round::Budget::scaled(effort, dollar, edge);
		let envs = &self.envs;
		let out: Vec<(bool, f64, f64)> = py.detach(|| {
			ids.par_iter()
				.map(|&i| {
					let mut g = envs[i].game().clone();
					let mut k = seed.wrapping_add((i as u64) << 20);
					if effort <= 0.0 {
						round::thumb(&mut g, k);
					} else {
						while g.flow.phase == Phase::Round {
							let c = round::decide(&g, k, &b);
							k += 1;
							let act = if c.play {
								sim::Action::Play(c.mask)
							} else {
								sim::Action::Discard(c.mask)
							};
							if g.step(act).is_err() {
								break;
							}
						}
					}
					let ok = !matches!(g.flow.phase, Phase::Round | Phase::GameOver);
					(ok, g.run.dollars + g.round.cash_out, g.round.hands_left)
				})
				.collect()
		});
		(
			out.iter().map(|o| o.0).collect::<Vec<_>>().to_pyarray(py),
			out.iter().map(|o| o.1).collect::<Vec<_>>().to_pyarray(py),
			out.iter().map(|o| o.2).collect::<Vec<_>>().to_pyarray(py),
		)
	}

	/// The in-round player's move for the envs `ids`, all in a round: whether it is a play, and the hand positions
	/// besides the forced ones, as a bit mask; no positions where the wrapper forbids its move (a play of fewer than
	/// five cards against The Psychic). `effort`: see [`search::Effort`].
	#[pyo3(signature = (ids, weights, seed, hand_worth, effort=None))]
	fn advise<'py>(
		&self,
		py: Python<'py>,
		ids: Vec<usize>,
		weights: PyReadonlyArray1<'py, f32>,
		seed: u64,
		hand_worth: f32,
		effort: Option<(usize, usize)>,
	) -> PyResult<(Bound<'py, PyArray1<bool>>, Bound<'py, PyArray1<u32>>)> {
		let effort = effort.map(search::Effort::from);
		let player = odds::Player {
			estimate: blinds::estimate(&weights)?,
			hand_worth,
			effort,
		};
		let envs = &self.envs;
		let moves: Vec<(bool, u32)> = py.detach(|| {
			ids.par_iter()
				.map_init(odds::Work::default, |w, &i| {
					let g = envs[i].game();
					let m = player.decide(g, seed.wrapping_add((i as u64) << 32), 0, w);
					let forced = sim::actions::forced_mask(&g.areas.hand.cards).map_or(0, sim::CardMask::bits);
					let short = m.play && m.mask.count_ones() < 5 && g.blind.active(sim::data::BlindKind::Psychic);
					(m.play, if short { 0 } else { m.mask & !forced })
				})
				.collect()
		});
		Ok((
			moves.iter().map(|m| m.0).collect::<Vec<_>>().to_pyarray(py),
			moves.iter().map(|m| m.1).collect::<Vec<_>>().to_pyarray(py),
		))
	}

	/// Adds copies of the envs `ids`, all in a round, to `blinds`.
	fn collect(&self, ids: Vec<usize>, blinds: &mut blinds::Blinds) {
		blinds
			.games
			.extend(ids.into_iter().map(|i| self.envs[i].game().clone()));
	}
}

#[pymodule]
fn jimbomind_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
	m.add_class::<Arena>()?;
	m.add_class::<blinds::Blinds>()?;
	m.add("OBS_SIZE", OBS_SIZE)?;
	m.add("SEL_F", SEL_F)?;
	m.add("N_ACTIONS", N_ACTIONS)?;
	m.add("FEATURES", odds::FEATURES)?;
	m.add("HIDDEN", odds::HIDDEN)?;
	m.add_class::<table::Table>()?;
	m.add("GLOBAL", strategy::GLOBAL)?;
	m.add("ITEM", strategy::ITEM)?;
	m.add("TOKENS", strategy::TOKENS)?;
	m.add("ACTIONS", strategy::ACTIONS)?;
	m.add("VERBS", strategy::VERBS)?;
	m.add("IDS", strategy::IDS)?;
	m.add("AREAS", strategy::AREAS)?;
	m.add("PLACES", strategy::PLACES)?;
	Ok(())
}
