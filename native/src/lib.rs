//! The core of JimboMind's agent, as a Python module.

mod blinds;
mod odds;
mod scoring;
mod search;
mod spoils;
mod strategy;
mod table;

use numpy::{
	PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyReadwriteArray2, PyReadwriteArray3, PyUntypedArrayMethods, ToPyArray,
};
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
	fn copy(&mut self, from: usize, to: usize) -> PyResult<()> {
		self.known(&[from, to])?;
		self.envs[to] = self.envs[from].clone();
		Ok(())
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
		let n = self.envs.len();
		let shapes = [
			(obs.shape(), &[n, OBS_SIZE][..]),
			(sel.shape(), &[n, SEL_F]),
			(masks.shape(), &[n, N_ACTIONS]),
			(specs.shape(), &[n, N_SEL_VERBS, SPEC_WIDTH]),
			(hctx.shape(), &[n, HS_CTX]),
		];
		if let Some((is, should)) = shapes.iter().find(|(is, should)| is != should) {
			return Err(bad(format!("an observation array of shape {is:?} instead of {should:?}")));
		}
		let flat = [obs.is_c_contiguous(), sel.is_c_contiguous(), masks.is_c_contiguous(), specs.is_c_contiguous(), hctx.is_c_contiguous()];
		if flat.contains(&false) {
			return Err(bad("an observation array that does not lie in memory row by row"));
		}
		let obs = obs.as_slice_mut()?;
		let sel = sel.as_slice_mut()?;
		let masks = masks.as_slice_mut()?;
		let specs = specs.as_slice_mut()?;
		let hctx = hctx.as_slice_mut()?;
		let envs = &mut self.envs;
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
		let n = self.envs.len();
		let flat = actions.is_c_contiguous() && picks.is_c_contiguous();
		if actions.shape() != [n] || picks.shape() != [n, MAX_PICKS] || !flat {
			return Err(bad("one action and one row of picks per env, row by row"));
		}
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

	/// The in-round player's move for the envs `ids`, all in a round: whether it is a play, and the hand positions
	/// besides the forced ones, as a bit mask; no positions where the wrapper forbids its move (a play of fewer than
	/// five cards against The Psychic). `effort`: see [`search::Effort`].
	#[pyo3(signature = (ids, weights, seed, dollar, effort=None))]
	fn advise<'py>(
		&self,
		py: Python<'py>,
		ids: Vec<usize>,
		weights: PyReadonlyArray1<'py, f32>,
		seed: u64,
		dollar: f32,
		effort: Option<(usize, usize)>,
	) -> PyResult<(Bound<'py, PyArray1<bool>>, Bound<'py, PyArray1<u32>>)> {
		self.known(&ids)?;
		let effort = effort.map(search::Effort::new).transpose()?;
		let player = odds::Player {
			estimate: blinds::estimate(&weights)?,
			dollar,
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
	fn collect(&self, ids: Vec<usize>, blinds: &mut blinds::Blinds) -> PyResult<()> {
		self.known(&ids)?;
		blinds
			.games
			.extend(ids.into_iter().map(|i| self.envs[i].game().clone()));
		Ok(())
	}
}

impl Arena {
	fn known(&self, ids: &[usize]) -> PyResult<()> {
		if ids.iter().any(|&i| i >= self.envs.len()) {
			return Err(bad("no such env"));
		}
		Ok(())
	}
}

#[pymodule]
fn jimbomind_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
	m.add_class::<Arena>()?;
	m.add_class::<blinds::Blinds>()?;
	m.add("COMMIT", env!("JIMBOMIND_COMMIT"))?;
	m.add("DIGEST", env!("JIMBOMIND_DIGEST"))?;
	m.add("INPUTS", strategy::INPUTS)?;
	m.add("OBS_SIZE", OBS_SIZE)?;
	m.add("SEL_F", SEL_F)?;
	m.add("N_ACTIONS", N_ACTIONS)?;
	m.add("FEATURES", odds::FEATURES)?;
	m.add("HIDDEN", odds::HIDDEN)?;
	m.add(
		"JOKERS",
		sim::data::ALL_JOKERS.iter().map(|j| j.name()).collect::<Vec<_>>(),
	)?;
	m.add_class::<table::Table>()?;
	m.add("GLOBAL", strategy::GLOBAL)?;
	m.add("ITEM", strategy::ITEM)?;
	m.add("TOKENS", strategy::TOKENS)?;
	m.add("ACTIONS", strategy::ACTIONS)?;
	m.add("VERBS", strategy::VERBS)?;
	m.add("IDS", strategy::IDS)?;
	m.add("AREAS", strategy::AREAS)?;
	m.add("PLACES", strategy::PLACES)?;
	m.add("ROUND", strategy::ROUND)?;
	m.add("WAYS", strategy::WAYS)?;
	m.add("LIKELY", strategy::LIKELY)?;
	m.add("TOLD", strategy::TOLD)?;
	m.add("WEAKEST", strategy::WEAKEST)?;
	m.add("AHEAD", strategy::AHEAD)?;
	m.add("EFFECT", strategy::EFFECT)?;
	m.add("MOVE", strategy::MOVE)?;
	m.add("TAG", strategy::TAG)?;
	m.add("SPARE", strategy::SPARE)?;
	m.add("LEAVE", table::LEAVE)?;
	Ok(())
}
