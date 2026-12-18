//! The hidden-information check of the wrapper's observation: at a decision point, the wrapper (evaluation
//! settings, face-down cards hidden) reads the same observation, selection observation, legal mask, selection specs
//! and hand context before and after `resample_hidden` redraws what a player cannot know (the draw pile's order,
//! face-down cards, future random outcomes, an unseen voucher). Each comparison starts a fresh wrapper from a copy
//! of the game, so the episode being played is untouched; both `reorder_mask` settings are checked at every point.

use std::sync::Arc;

use serde_json::{Value, json};
use sim::balatro::{
	BalConfig, BalEnv, HS_CTX, N_ACTIONS, N_SEL_VERBS, OBS_GROUPS, OBS_SIZE, SEL_F, SPEC_WIDTH, StartPoint,
};
use sim::data::Back;
use sim::game::Game;

use crate::plan::training_seed;

/// Differences kept per game as examples (all are counted).
const EXAMPLES: usize = 5;

/// The evaluation settings of the wrapper (JimboMind's `simenv`): Gold stake, stop at the win, the game's own
/// softlocks, face-down cards hidden.
pub fn eval_config(back: Back, reorder_mask: bool, max_steps: i32, record: bool) -> BalConfig {
	BalConfig {
		back,
		stake: sim::Stake::Gold,
		max_steps,
		endless_ante: 8,
		disable_softlocks: false,
		hide_face_down: true,
		reorder_mask,
		record,
		..BalConfig::default()
	}
}

/// What the wrapper writes for a policy.
#[derive(Clone, PartialEq)]
pub struct Reading {
	pub obs: Vec<f32>,
	pub sel: Vec<f32>,
	pub mask: Vec<u8>,
	pub specs: Vec<i32>,
	pub hctx: Vec<i32>,
}

impl Reading {
	pub fn of(env: &mut BalEnv) -> Reading {
		let mut r = Reading {
			obs: vec![0.0; OBS_SIZE],
			sel: vec![0.0; SEL_F],
			mask: vec![0; N_ACTIONS],
			specs: vec![0; N_SEL_VERBS * SPEC_WIDTH],
			hctx: vec![0; HS_CTX],
		};
		env.write_all_obs(&mut r.obs, &mut r.sel, &mut r.mask, &mut r.specs, &mut r.hctx);
		r
	}

	/// The first place where `other` differs, `None` if nowhere (floats compared bit for bit).
	pub fn first_difference(&self, other: &Reading) -> Option<String> {
		let floats = |a: &[f32], b: &[f32]| a.iter().zip(b).position(|(x, y)| x.to_bits() != y.to_bits());
		if let Some(i) = floats(&self.obs, &other.obs) {
			return Some(format!(
				"obs[{i}] ({}): {} -> {}",
				obs_group(i),
				self.obs[i],
				other.obs[i]
			));
		}
		if let Some(i) = floats(&self.sel, &other.sel) {
			return Some(format!("sel[{i}]: {} -> {}", self.sel[i], other.sel[i]));
		}
		if let Some(i) = self.mask.iter().zip(&other.mask).position(|(x, y)| x != y) {
			return Some(format!("mask[{i}]: {} -> {}", self.mask[i], other.mask[i]));
		}
		if let Some(i) = self.specs.iter().zip(&other.specs).position(|(x, y)| x != y) {
			return Some(format!("specs[{i}]: {} -> {}", self.specs[i], other.specs[i]));
		}
		if let Some(i) = self.hctx.iter().zip(&other.hctx).position(|(x, y)| x != y) {
			return Some(format!("hctx[{i}]: {} -> {}", self.hctx[i], other.hctx[i]));
		}
		None
	}
}

fn obs_group(i: usize) -> String {
	let mut start = 0;
	for g in &OBS_GROUPS {
		let n = g.rows * g.columns;
		if i < start + n {
			return format!(
				"{} row {} col {}",
				g.name,
				(i - start) / g.columns,
				(i - start) % g.columns
			);
		}
		start += n;
	}
	"?".into()
}

/// A wrapper at `game`, under the evaluation settings (with `hide_face_down` as given). It starts a new episode,
/// so it has not reordered the jokers yet: where the episode being played has, its reorder action is simply
/// refused, and the fresh wrapper instead offers or masks it by the game, a reading that resamples can change.
fn wrapper_at(game: &Game, back: Back, reorder_mask: bool, hide_face_down: bool) -> BalEnv {
	let mut cfg = eval_config(back, reorder_mask, i32::MAX, false);
	cfg.hide_face_down = hide_face_down;
	let mut env = BalEnv::try_new(cfg).expect("the evaluation settings are valid");
	let point = StartPoint {
		game: game.clone(),
		script: String::new(),
		id: None,
	};
	env.set_start(Some(Arc::new(point)), false);
	env.reset("");
	env
}

/// The settings checked: `reorder_mask` off and on with face-down cards hidden (the check), and a control with
/// them shown, whose differences show that the comparison sees what a resample changes.
const SETTINGS: [(&str, bool, bool); 3] = [
	("reorder_mask_off", false, true),
	("reorder_mask_on", true, true),
	("control_face_down_shown", false, false),
];

#[derive(Default)]
pub struct HiddenStats {
	/// Per setting of [`SETTINGS`]: decision points checked, resamples compared, and those that differ.
	pub points: [usize; 3],
	pub resamples: [usize; 3],
	pub diffs: [usize; 3],
	/// Differences under the checked settings.
	pub examples: Vec<Value>,
	/// A few of the control's differences, which are expected.
	pub control_examples: Vec<Value>,
}

impl HiddenStats {
	/// Checks the decision point `game` with `resamples` resamples under each setting; `label` names the point
	/// and seeds the resamples.
	pub fn check(&mut self, game: &Game, back: Back, label: &str, resamples: usize, state: &str) {
		for (k, &(name, reorder_mask, hide)) in SETTINGS.iter().enumerate() {
			self.points[k] += 1;
			for r in 0..resamples {
				let mut env = wrapper_at(game, back, reorder_mask, hide);
				let before = Reading::of(&mut env);
				let seed = training_seed(&format!("{label}/resample/{r}"));
				env.resample_hidden(&seed);
				let after = Reading::of(&mut env);
				self.resamples[k] += 1;
				if let Some(d) = before.first_difference(&after) {
					self.diffs[k] += 1;
					let (list, keep) = if hide {
						(&mut self.examples, EXAMPLES)
					} else {
						(&mut self.control_examples, 2)
					};
					if list.len() < keep {
						list.push(json!({
							"point": label, "state": state, "setting": name, "seed": seed, "difference": d,
						}));
					}
				}
			}
		}
	}

	pub fn to_json(&self) -> Value {
		let mut out = serde_json::Map::new();
		for (k, (name, _, _)) in SETTINGS.iter().enumerate() {
			out.insert(
				(*name).into(),
				json!({"points": self.points[k], "resamples": self.resamples[k], "diffs": self.diffs[k]}),
			);
		}
		out.insert("examples".into(), Value::Array(self.examples.clone()));
		out.insert("control_examples".into(), Value::Array(self.control_examples.clone()));
		Value::Object(out)
	}
}
