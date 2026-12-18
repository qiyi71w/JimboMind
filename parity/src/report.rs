//! Reports: the admission parity report over a run directory's game records, and the wrapper diagnostics summary
//! shared with the development-panel proxy.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;

use serde_json::{Value, json};

use crate::plan::{ADMISSION_PER_DECK, DECKS, PLAN_VERSION, PlannedGame};

fn n(v: &Value) -> usize {
	v.as_u64().map_or(0, |x| usize::try_from(x).unwrap_or(usize::MAX))
}

fn f(v: &Value) -> f64 {
	v.as_f64().unwrap_or(0.0)
}

fn share(part: usize, whole: usize) -> f64 {
	if whole == 0 { 0.0 } else { part as f64 / whole as f64 }
}

/// Mean, median, 90th percentile and maximum.
fn spread(mut xs: Vec<f64>) -> Value {
	if xs.is_empty() {
		return Value::Null;
	}
	xs.sort_by(f64::total_cmp);
	let at = |q: f64| xs[((xs.len() - 1) as f64 * q).round() as usize];
	json!({"n": xs.len(), "mean": xs.iter().sum::<f64>() / xs.len() as f64, "median": at(0.5), "p90": at(0.9),
		"max": xs[xs.len() - 1]})
}

/// Examples kept in a diagnostics summary.
const SUMMARY_EXAMPLES: usize = 12;

#[derive(Default)]
struct DiagTally {
	games: usize,
	decisions: usize,
	/// category -> (games with it, decision points with it)
	inexpressible: BTreeMap<String, (usize, usize)>,
	/// deck -> category -> games
	by_deck: BTreeMap<String, BTreeMap<String, usize>>,
	games_by_deck: BTreeMap<String, usize>,
	/// state -> category -> decision points
	by_state: BTreeMap<String, BTreeMap<String, usize>>,
	dead_end_games: usize,
	/// dead ends where the engine still had legal actions, by state, and by deck
	dead_end_with_actions: BTreeMap<String, usize>,
	dead_end_with_actions_by_deck: BTreeMap<String, usize>,
	/// games with an inexpressible action or a dead end with engine actions left
	affected_games: usize,
	reorder: [usize; 3],
	offered_outside: usize,
	unmapped: usize,
	/// A few games' inexpressible actions and dead ends, with the game's id.
	examples: Vec<Value>,
}

impl DiagTally {
	fn add(&mut self, id: &str, deck: &str, d: &Value) {
		self.games += 1;
		*self.games_by_deck.entry(deck.into()).or_default() += 1;
		self.decisions += n(&d["decisions"]);
		for e in d["inexpressible_examples"].as_array().into_iter().flatten().take(2) {
			if self.examples.len() < SUMMARY_EXAMPLES {
				self.examples.push(json!({"game": id, "inexpressible": e}));
			}
		}
		let dead_with_actions = d["dead_end"]["engine_has_actions"] == true;
		if dead_with_actions && self.examples.len() < SUMMARY_EXAMPLES {
			self.examples.push(json!({"game": id, "dead_end": d["dead_end"]}));
		}
		let inexpressible = d["inexpressible"].as_object().is_some_and(|m| !m.is_empty());
		if inexpressible || dead_with_actions {
			self.affected_games += 1;
		}
		if let Some(m) = d["inexpressible"].as_object() {
			for (cat, c) in m {
				let e = self.inexpressible.entry(cat.clone()).or_default();
				e.0 += 1;
				e.1 += n(c);
				*self
					.by_deck
					.entry(deck.into())
					.or_default()
					.entry(cat.clone())
					.or_default() += 1;
			}
		}
		if let Some(m) = d["inexpressible_by_state"].as_object() {
			for (state, cats) in m {
				for (cat, c) in cats.as_object().into_iter().flatten() {
					*self
						.by_state
						.entry(state.clone())
						.or_default()
						.entry(cat.clone())
						.or_default() += n(c);
				}
			}
		}
		if d["dead_end"].is_object() {
			self.dead_end_games += 1;
			if dead_with_actions {
				let state = d["dead_end"]["state"].as_str().unwrap_or("?").to_string();
				*self.dead_end_with_actions.entry(state).or_default() += 1;
				*self.dead_end_with_actions_by_deck.entry(deck.into()).or_default() += 1;
			}
		}
		self.reorder[0] += n(&d["reorder"]["points"]);
		self.reorder[1] += n(&d["reorder"]["offered"]);
		self.reorder[2] += n(&d["reorder"]["masked"]);
		self.offered_outside += n(&d["offered_outside"]);
		self.unmapped += n(&d["unmapped"]);
	}

	fn to_json(&self) -> Value {
		let categories: BTreeMap<&String, Value> = self
			.inexpressible
			.iter()
			.map(|(cat, &(games, points))| {
				let worst = DECKS
					.iter()
					.map(|d| {
						let g = self.by_deck.get(*d).and_then(|m| m.get(cat)).copied().unwrap_or(0);
						(share(g, self.games_by_deck.get(*d).copied().unwrap_or(0)), *d)
					})
					.max_by(|a, b| a.0.total_cmp(&b.0))
					.unwrap_or((0.0, "-"));
				(
					cat,
					json!({"games": games, "game_share": share(games, self.games), "decision_points": points,
					"worst_deck": worst.1, "worst_deck_game_share": worst.0}),
				)
			})
			.collect();
		let dead_with: usize = self.dead_end_with_actions.values().sum();
		json!({
			"games": self.games,
			"decision_points": self.decisions,
			"affected_games": self.affected_games,
			"affected_game_share": share(self.affected_games, self.games),
			"inexpressible": categories,
			"inexpressible_games_by_deck": self.by_deck,
			"inexpressible_points_by_state": self.by_state,
			"dead_end": {"games": self.dead_end_games, "with_engine_actions": dead_with,
				"game_share": share(dead_with, self.games), "by_state": self.dead_end_with_actions,
				"by_deck": self.dead_end_with_actions_by_deck},
			"reorder": {"points": self.reorder[0], "offered": self.reorder[1], "masked": self.reorder[2],
				"masked_share": share(self.reorder[2], self.reorder[0])},
			"offered_outside_reference": self.offered_outside,
			"unmapped_ids": self.unmapped,
			"examples": self.examples,
		})
	}
}

/// The wrapper diagnostics over `(game id, deck, diag)` triples.
pub fn diag_summary<'a>(games: impl IntoIterator<Item = (&'a str, &'a str, &'a Value)>) -> Value {
	let mut t = DiagTally::default();
	for (id, deck, d) in games {
		t.add(id, deck, d);
	}
	t.to_json()
}

pub fn render_diag(d: &Value, out: &mut String) {
	let _ = writeln!(out, "  games {}, decision points {}", d["games"], d["decision_points"]);
	let _ = writeln!(
		out,
		"  games with an inexpressible action or a dead end: {} ({:.2}%)",
		d["affected_games"],
		100.0 * f(&d["affected_game_share"])
	);
	if let Some(m) = d["inexpressible"].as_object() {
		if m.is_empty() {
			let _ = writeln!(out, "  inexpressible: none");
		}
		for (cat, c) in m {
			let _ = writeln!(
				out,
				"  inexpressible {cat}: {} games ({:.2}%), {} decision points; worst deck {} ({:.2}%)",
				c["games"],
				100.0 * f(&c["game_share"]),
				c["decision_points"],
				c["worst_deck"].as_str().unwrap_or("-"),
				100.0 * f(&c["worst_deck_game_share"]),
			);
		}
		if !m.is_empty() {
			let _ = writeln!(out, "  inexpressible by state: {}", d["inexpressible_points_by_state"]);
		}
	}
	let de = &d["dead_end"];
	let _ = writeln!(
		out,
		"  dead ends: {} games, {} with engine actions left ({:.2}%) {}",
		de["games"],
		de["with_engine_actions"],
		100.0 * f(&de["game_share"]),
		de["by_state"]
	);
	let r = &d["reorder"];
	let _ = writeln!(
		out,
		"  joker reorders: {} points allow one, {} offered, {} masked ({:.2}%)",
		r["points"],
		r["offered"],
		r["masked"],
		100.0 * f(&r["masked_share"])
	);
}

/// The hidden-information check's settings in a game record: the two checked, then the control.
const HIDDEN_SETTINGS: [&str; 3] = ["reorder_mask_off", "reorder_mask_on", "control_face_down_shown"];

#[derive(Default)]
struct HalfTally {
	games: usize,
	completed: usize,
	/// stopped at the step limit before the game ended
	truncated: usize,
	diverged: BTreeMap<String, usize>,
	env_fault: usize,
	ends: BTreeMap<String, usize>,
	judges_agree: usize,
	vanilla_wins: usize,
	commands: usize,
	timed: usize,
	frame_offsets: usize,
	untimed_game_over: usize,
	legal_checks: usize,
	legal_mismatches: usize,
	mapping_checked: usize,
	mapping_mismatches: usize,
	hidden: [[usize; 3]; 3],
	retried: usize,
	vanilla_s: Vec<f64>,
	vanilla_s_per_command: Vec<f64>,
	wall_s: Vec<f64>,
	max_ante: BTreeMap<i64, usize>,
}

impl HalfTally {
	fn add(&mut self, r: &Value) {
		self.games += 1;
		// A game that stopped at the step limit without a stop of its own is truncated, also in records written
		// before the outcome said so (they said `completed`).
		let outcome = match r["outcome"].as_str() {
			Some("completed") if r["end"] == "step_limit" => "truncated",
			Some(o) => o,
			None => "?",
		};
		let completed = outcome == "completed";
		match outcome {
			"completed" => self.completed += 1,
			"truncated" => self.truncated += 1,
			"diverged" => {
				let kind = r["divergence"]["kind"].as_str().unwrap_or("?").to_string();
				*self.diverged.entry(kind).or_default() += 1;
			}
			_ => self.env_fault += 1,
		}
		*self
			.ends
			.entry(r["end"].as_str().unwrap_or("?").to_string())
			.or_default() += 1;
		if completed && r["judges"]["agree"] == true {
			self.judges_agree += 1;
		}
		if r["judges"]["vanilla"]["won"] == true {
			self.vanilla_wins += 1;
		}
		self.commands += n(&r["commands"]);
		self.timed += n(&r["timeline"]["timed"]);
		self.frame_offsets += n(&r["timeline"]["frame_offsets"]);
		self.untimed_game_over += n(&r["timeline"]["untimed_game_over"]);
		self.legal_checks += n(&r["legal"]["checks"]);
		self.legal_mismatches += n(&r["legal"]["mismatches"]);
		self.mapping_checked += n(&r["mapping"]["checked"]);
		self.mapping_mismatches += n(&r["mapping"]["mismatches"]);
		for (k, side) in HIDDEN_SETTINGS.into_iter().enumerate() {
			let h = &r["hidden"][side];
			self.hidden[k][0] += n(&h["points"]);
			self.hidden[k][1] += n(&h["resamples"]);
			self.hidden[k][2] += n(&h["diffs"]);
		}
		if n(&r["attempts"]) > 1 {
			self.retried += 1;
		}
		if completed {
			let vs = f(&r["time"]["vanilla_game_s"]);
			self.vanilla_s.push(vs);
			let c = n(&r["commands"]);
			if c > 0 {
				self.vanilla_s_per_command.push(vs / c as f64);
			}
			self.wall_s.push(f(&r["time"]["wall_s"]));
		}
		*self.max_ante.entry(r["max_ante"].as_i64().unwrap_or(0)).or_default() += 1;
	}

	fn to_json(&self) -> Value {
		json!({
			"games": self.games, "completed": self.completed, "truncated": self.truncated, "diverged": self.diverged,
			"env_fault": self.env_fault, "retried": self.retried, "ends": self.ends, "judges_agree": self.judges_agree,
			"vanilla_wins": self.vanilla_wins, "commands": self.commands,
			"timeline": {"timed": self.timed, "frame_offsets": self.frame_offsets,
				"untimed_game_over": self.untimed_game_over},
			"legal": {"checks": self.legal_checks, "mismatches": self.legal_mismatches},
			"mapping": {"checked": self.mapping_checked, "mismatches": self.mapping_mismatches},
			"hidden": HIDDEN_SETTINGS.iter().enumerate().map(|(k, s)| ((*s).to_string(),
				json!({"points": self.hidden[k][0], "resamples": self.hidden[k][1], "diffs": self.hidden[k][2]})))
				.collect::<serde_json::Map<String, Value>>(),
			"time": {"vanilla_game_s_per_game": spread(self.vanilla_s.clone()),
				"vanilla_game_s_per_command": spread(self.vanilla_s_per_command.clone()),
				"wall_s_per_game": spread(self.wall_s.clone())},
			"max_ante": self.max_ante,
		})
	}
}

/// The admission report over the game records of a run of `games` (with the run's `meta.json`). It passes when the
/// run is a full admission plan, every planned game is recorded and ran to its end, the hidden-information check
/// resampled, and nothing differs; a divergence is a rule deviation to classify (`docs/parity.md`).
pub fn admission(records: &[Value], games: &[PlannedGame], meta: &Value, faults: &[Value]) -> Value {
	let mut halves: BTreeMap<&str, HalfTally> = BTreeMap::new();
	let mut by_deck: BTreeMap<(String, String), HalfTally> = BTreeMap::new();
	for r in records {
		let half = r["half"].as_str().unwrap_or("?");
		halves.entry(half).or_default().add(r);
		by_deck
			.entry((r["deck"].as_str().unwrap_or("?").into(), half.into()))
			.or_default()
			.add(r);
	}
	let wrapper_diag = diag_summary(records.iter().filter(|r| r["half"] == "wrapper").map(|r| {
		(
			r["id"].as_str().unwrap_or("?"),
			r["deck"].as_str().unwrap_or("?"),
			&r["diag"],
		)
	}));
	let mut fault_kinds: BTreeMap<String, usize> = BTreeMap::new();
	for fl in faults {
		*fault_kinds
			.entry(fl["kind"].as_str().unwrap_or("?").to_string())
			.or_default() += 1;
	}
	let decks: BTreeMap<String, Value> = by_deck
		.iter()
		.map(|((d, h), t)| (format!("{d}/{h}"), t.to_json()))
		.collect();
	let halves_json: BTreeMap<&str, Value> = halves.iter().map(|(h, t)| (*h, t.to_json())).collect();
	let get = |h: &str| halves.get(h);
	let unresolved_diverged: usize = halves.values().map(|t| t.diverged.values().sum::<usize>()).sum();
	let env_faults: usize = halves.values().map(|t| t.env_fault).sum();
	let truncated: usize = halves.values().map(|t| t.truncated).sum();
	let legal_mismatches: usize = halves.values().map(|t| t.legal_mismatches).sum();
	let judge_disagree: usize = halves.values().map(|t| t.completed - t.judges_agree).sum();
	let offered_outside = n(&wrapper_diag["offered_outside_reference"]);
	let mapping = get("wrapper").map_or(0, |t| t.mapping_mismatches);
	let hidden_diffs = get("wrapper").map_or(0, |t| t.hidden[0][2] + t.hidden[1][2]);
	let hidden_resampled = get("wrapper").is_some_and(|t| t.hidden[0][1] > 0 && t.hidden[1][1] > 0);
	let planned: BTreeSet<&str> = games.iter().map(|g| g.id.as_str()).collect();
	let recorded: BTreeSet<&str> = records.iter().filter_map(|r| r["id"].as_str()).collect();
	let full_plan = meta["plan"] == PLAN_VERSION && meta["per_deck"] == json!(ADMISSION_PER_DECK);
	let checks = json!({
		"full_admission_plan": full_plan,
		"hidden_check_resampled": hidden_resampled,
		"missing_games": planned.difference(&recorded).count(),
		"unplanned_records": recorded.difference(&planned).count(),
		"diverged_games": unresolved_diverged,
		"env_fault_games": env_faults,
		"truncated_games": truncated,
		"legal_set_mismatches": legal_mismatches,
		"judge_disagreements": judge_disagree,
		"wrapper_offers_outside_vanilla": offered_outside,
		"wrapper_mapping_mismatches": mapping,
		"hidden_information_diffs": hidden_diffs,
	});
	let passed = checks
		.as_object()
		.into_iter()
		.flatten()
		.all(|(_, v)| *v == true || v.as_u64() == Some(0));
	json!({
		"planned": planned.len(),
		"recorded": records.len(),
		"passed": passed,
		"checks": checks,
		"halves": halves_json,
		"by_deck": decks,
		"wrapper_diagnostics": wrapper_diag,
		"faults_by_kind": fault_kinds,
	})
}

pub fn render_admission(r: &Value) -> String {
	let mut out = String::new();
	let _ = writeln!(
		out,
		"admission parity: {} of {} planned games recorded",
		r["recorded"], r["planned"]
	);
	let result = if r["passed"] == true {
		"every check passed"
	} else {
		"not every check passed: a run smaller than the admission plan, a missing, faulted or truncated game, or \
		 a deviation to classify as substantive or not"
	};
	let _ = writeln!(out, "result: {result}");
	let _ = writeln!(out, "checks: {}", r["checks"]);
	for (h, t) in r["halves"].as_object().into_iter().flatten() {
		let _ = writeln!(
			out,
			"{h}: {} games, {} completed, {} truncated, diverged {}, env faults {} (retried {}), ends {}",
			t["games"], t["completed"], t["truncated"], t["diverged"], t["env_fault"], t["retried"], t["ends"]
		);
		let _ = writeln!(
			out,
			"  commands {}, timeline {} compared, {} with a frame offset, {} game-ending not compared; legal sets {} \
			 compared, {} differ; judges agree {}; vanilla wins {}",
			t["commands"],
			t["timeline"]["timed"],
			t["timeline"]["frame_offsets"],
			t["timeline"]["untimed_game_over"],
			t["legal"]["checks"],
			t["legal"]["mismatches"],
			t["judges_agree"],
			t["vanilla_wins"]
		);
		if h == "wrapper" {
			let _ = writeln!(out, "  mapping {}; hidden {}", t["mapping"], t["hidden"]);
		}
		let _ = writeln!(
			out,
			"  vanilla seconds per game {}",
			t["time"]["vanilla_game_s_per_game"]
		);
		let _ = writeln!(
			out,
			"  vanilla seconds per command {}",
			t["time"]["vanilla_game_s_per_command"]
		);
		let _ = writeln!(out, "  wall seconds per game {}", t["time"]["wall_s_per_game"]);
		let _ = writeln!(out, "  max ante {}", t["max_ante"]);
	}
	let _ = writeln!(out, "wrapper diagnostics (vanilla reference):");
	render_diag(&r["wrapper_diagnostics"], &mut out);
	let _ = writeln!(out, "faults by kind (every attempt): {}", r["faults_by_kind"]);
	out
}
