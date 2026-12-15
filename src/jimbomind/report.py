"""Reports of evaluation runs: per-deck and all-deck win rates with intervals, fault and action-limit counts, the
computation used against the per-game budget, and the paired difference of two runs on the same openings.

Every registered opening counts: a deck with openings still unplayed gets no win rate, an incomplete run gets no
all-deck estimate, and faults are losses. A run whose evaluation settings are not the standard ones (the game's own
softlocks kept, 3,000-action limit) is marked as not a standard reading.
"""
import json
from collections import Counter
from pathlib import Path

from . import records, stats
from .harness import RUN_FILE
from .panel import DECKS
from .simenv import EvalSettings


def _load(run_dir):
    run = json.loads((Path(run_dir) / RUN_FILE).read_text())
    return run, records.read(run_dir)


def _standard(run) -> bool:
    return run["eval_settings"] == EvalSettings().eval_settings()


def build_report(run_dir) -> dict:
    run, recs = _load(run_dir)
    rs = list(recs.by_id.values())
    expected = run["openings"]["count"]
    complete = len(rs) == expected
    decks = {}
    for d in DECKS:
        mine = [r for r in rs if r["opening"]["deck"] == d]
        n, wins, want = len(mine), sum(r["won"] for r in mine), run["openings"]["by_deck"].get(d, 0)
        whole = n == want > 0
        decks[d] = {"games": n, "expected": want, "wins": wins, "win_rate": wins / n if whole else None,
                    "ci95": list(stats.wilson95(wins, n)) if whole else None}
    faults = Counter(r["fault"]["kind"] for r in rs if r["fault"] and r["fault"]["class"] == "agent")
    env_faults = [{"id": r["opening"]["id"], "messages": [*r["env_fault_messages"], r["fault"]["message"]]}
                  for r in rs if r["ending"] == records.ENV_FAULT]
    interface = [{"id": r["opening"]["id"], "kind": r["fault"]["kind"], "message": r["fault"]["message"]}
                 for r in rs if r["ending"] == records.INTERFACE]
    estimate, why_not = None, None
    if not complete:
        why_not = f"incomplete: {len(rs)} of {expected} openings recorded"
    else:
        try:
            estimate = stats.all_deck_win_rate((r["opening"]["deck"], r["won"]) for r in rs).as_dict()
        except ValueError as e:
            why_not = str(e)
    out = {
        "run": str(run_dir), "panel": run["panel"], "openings_expected": expected, "records": len(rs),
        "complete": complete, "duplicate_records": recs.duplicates, "malformed_lines": recs.malformed,
        "all_deck_win_rate": estimate, "no_estimate_reason": why_not, "standard_settings": _standard(run),
        "decks": decks,
        "action_limit_exceeded": sum(r["action_limit_exceeded"] for r in rs),
        "agent_faults": dict(faults),
        "env_faults": env_faults,
        "interface_deviations": interface,
        "softlocks": sum(r["softlock"] for r in rs),
        "replayed_games": sum(r["replays"] > 0 for r in rs),
        "mean_actions": sum(r["n_actions"] for r in rs) / len(rs) if rs else None,
        "max_actions": max((r["n_actions"] for r in rs), default=None),
        "gpu": sorted({r["gpu"] for r in rs if r["gpu"]}),
        # Runs from before the counting primitives (record-v1) recorded no use of them.
        "compute": _compute(rs) if run["record_format"] == records.RECORD_FORMAT else None,
        "reorder_mask_check": mask_check_summary(rs) if run["action_layer"]["reorder_mask"] else None,
        "agent": run["agent"], "run_version": run["run_version"], "action_layer": run["action_layer"],
        "eval_settings": run["eval_settings"], "judge": run["judge"],
    }
    return out


def mask_check_summary(rs) -> dict:
    """The reorder mask's spot checks over a run's games (`jimbomind.maskcheck`): the share of decisions where the
    joker reorder was masked (all and per deck), the steps the games took by themselves, the checks made, and the
    games with a counterexample or whose checks stopped early."""
    cs = [(r["opening"], r["reorder_mask_check"]) for r in rs if r.get("reorder_mask_check")]
    decisions, masked = sum(c["decisions"] for _, c in cs), sum(c["masked"] for _, c in cs)
    decks = {}
    for d in DECKS:
        mine = [c for o, c in cs if o["deck"] == d]
        n = sum(c["decisions"] for c in mine)
        decks[d] = sum(c["masked"] for c in mine) / n if n else None
    return {"games": len(cs), "decisions": decisions, "masked": masked,
            "masked_share": masked / decisions if decisions else None, "masked_share_by_deck": decks,
            "auto_steps": sum(c.get("auto_steps", 0) for _, c in cs),
            "checked": sum(c["checked"] for _, c in cs), "counterexamples": sum(c["counterexamples"] for _, c in cs),
            "games_with_counterexamples": [{"id": o["id"], "findings": c["findings"]} for o, c in cs
                                           if c["counterexamples"]][:20],
            "games_checks_stopped": [{"id": o["id"], **c["broken"]} for o, c in cs if c["broken"]][:20],
            "games_checks_stopped_count": sum(bool(c["broken"]) for _, c in cs)}


def _all_attempts(c):
    """(decisions, decisions over the outside-primitive limit, longest time outside) of a game over all its attempts,
    those lost to environment faults included. Records written before lost attempts' timing was kept have only their
    decisions; their timing is the recorded attempt's."""
    a = c["all_attempts"]
    return (a["decisions"], a.get("decisions_over_outside_limit", c["decisions_over_outside_limit"]),
            a.get("max_outside_seconds", c["max_outside_seconds"]))


def _compute(rs) -> dict:
    """The computation of a run's games: units used against the budget, refused primitive calls, and the decisions
    whose wall time outside the primitives was over the limit (on the machine and GPU the run names), counted over
    every attempt."""
    cs = [r["compute"] for r in rs]
    units = [c["budgeted"]["units"] for c in cs]
    every = [_all_attempts(c) for c in cs]
    return {
        "budget": cs[0]["budget"] if cs else None,
        "decisions": sum(c["decisions"] for c in cs),
        "first_forwards": sum(c["first_forwards"] for c in cs),
        "mean_units": sum(units) / len(units) if units else None,
        "max_units": max(units, default=None),
        "network_samples": sum(c["budgeted"]["network_samples"] for c in cs),
        "other_network_units": sum(c["budgeted"]["other_network_units"] for c in cs),
        "simulator_calls": sum(c["budgeted"]["simulator_calls"] for c in cs),
        "refused_calls": sum(c["refused_calls"] for c in cs),
        "outside_limit_seconds": cs[0]["outside_limit_seconds"] if cs else None,
        "decisions_all_attempts": sum(e[0] for e in every),
        "decisions_over_outside_limit": sum(e[1] for e in every),
        "games_over_outside_limit": sum(e[1] > 0 for e in every),
        "max_outside_seconds": max((e[2] for e in every), default=None),
    }


def _outcomes(run_dir):
    run, recs = _load(run_dir)
    if len(recs.by_id) != run["openings"]["count"]:
        raise SystemExit(f"{run_dir} is incomplete: {len(recs.by_id)} of {run['openings']['count']} openings recorded")
    return run, {oid: (r["opening"]["deck"], r["won"]) for oid, r in recs.by_id.items()}


def paired_report(run_a, run_b) -> dict:
    ra, a = _outcomes(run_a)
    rb, b = _outcomes(run_b)
    if ra["panel"] != rb["panel"]:
        raise SystemExit("paired runs must come from the same panel")
    diff, per_deck = stats.paired_difference(a, b)
    return {"a": {"run": str(run_a), "agent": ra["agent"]}, "b": {"run": str(run_b), "agent": rb["agent"]},
            "panel": ra["panel"], "openings": len(a), "difference_a_minus_b": diff.as_dict(),
            "decks": {d: {"games": per_deck[d][0], "mean_difference": per_deck[d][1]} for d in DECKS},
            "same_run_version": ra["run_version"] == rb["run_version"],
            "same_eval_settings": ra["eval_settings"] == rb["eval_settings"] and ra["action_layer"] == rb["action_layer"],
            "standard_settings": _standard(ra) and _standard(rb)}


def contrast_report(terms) -> dict:
    """terms: [(weight, run directory)] of runs on the same openings. The paired contrast sum_i w_i x_i of their
    per-opening outcomes (e.g. a difference of differences, or a mean of readings against another run's) with its
    stratified interval and per-deck means."""
    loaded = [(w, run_dir, *_outcomes(run_dir)) for w, run_dir in terms]
    if len({json.dumps(r["panel"], sort_keys=True) for _, _, r, _ in loaded}) != 1:
        raise SystemExit("contrasted runs must come from the same panel")
    est, per_deck = stats.paired_contrast([(float(w), o) for w, _, _, o in loaded])
    runs = [r for _, _, r, _ in loaded]
    first = runs[0]
    return {"terms": [{"weight": str(w), "run": str(d), "agent": r["agent"]} for w, d, r, _ in loaded],
            "panel": first["panel"], "openings": len(loaded[0][3]), "contrast": est.as_dict(),
            "decks": {d: {"games": per_deck[d][0], "mean": per_deck[d][1]} for d in DECKS},
            "same_run_version": all(r["run_version"] == first["run_version"] for r in runs),
            "same_eval_settings": all(r["eval_settings"] == first["eval_settings"]
                                      and r["action_layer"] == first["action_layer"] for r in runs),
            "standard_settings": all(_standard(r) for r in runs)}


NOT_STANDARD = "not a standard reading (standard: the game's own softlocks kept, 3,000-action limit)"


def _pct(x):
    return "-" if x is None else f"{100 * x:.1f}%"


def render(rep: dict) -> str:
    es = rep["eval_settings"]
    lines = [f"run {rep['run']}  panel {rep['panel']['name']}  records {rep['records']}/{rep['openings_expected']}",
             f"settings: disable_softlocks={es['disable_softlocks']} action_limit={es['action_limit']} "
             f"reorder_mask={rep['action_layer']['reorder_mask']}" + ("" if rep["standard_settings"]
                                                                     else f"  -- {NOT_STANDARD}")]
    if rep["all_deck_win_rate"]:
        e = rep["all_deck_win_rate"]
        lines.append(f"all-deck win rate {_pct(e['value'])}  95% CI [{_pct(e['ci95'][0])}, {_pct(e['ci95'][1])}]")
    else:
        lines.append(f"no all-deck estimate: {rep['no_estimate_reason']}")
    lines.append("deck          games  wins  win rate  95% CI")
    for d, v in rep["decks"].items():
        ci = f"[{_pct(v['ci95'][0])}, {_pct(v['ci95'][1])}]" if v["ci95"] else "-"
        lines.append(f"{d:<13} {v['games']:>2}/{v['expected']:<3} {v['wins']:>4}  {_pct(v['win_rate']):>8}  {ci}")
    lines.append(f"action limit exceeded {rep['action_limit_exceeded']}  agent faults {rep['agent_faults'] or 0}  "
                 f"env faults {len(rep['env_faults'])}  softlocks {rep['softlocks']}  "
                 f"replayed {rep['replayed_games']}")
    c = rep["compute"]
    if c and c["decisions"]:
        lines.append(f"budget {c['budget']} units/game  used per game: mean {c['mean_units']:.4g}, max "
                     f"{c['max_units']:.4g}  refused calls {c['refused_calls']}")
        lines.append(f"decisions over the {1000 * c['outside_limit_seconds']:.0f} ms outside-primitive limit: "
                     f"{c['decisions_over_outside_limit']} of {c['decisions_all_attempts']} (in "
                     f"{c['games_over_outside_limit']} games, every attempt; max {1000 * c['max_outside_seconds']:.1f} "
                     "ms)")
    m = rep.get("reorder_mask_check")
    if m:
        lines.append(render_mask_check(m))
    for f in rep["env_faults"]:
        lines.append(f"  env fault {f['id']}: {f['messages'][-1]}")
    if rep["interface_deviations"]:
        lines.append(f"interface deviations (comparison unfinished, no win): {len(rep['interface_deviations'])}")
    for f in rep["interface_deviations"]:
        lines.append(f"  {f['id']}: {f['message'][:300]}")
    return "\n".join(lines)


def render_mask_check(m: dict) -> str:
    return (f"reorder mask: {m['masked']} of {m['decisions']} decisions masked ({_pct(m['masked_share'])}), "
            f"{m['auto_steps']} taken by the game itself; {m['checked']} spot checks, {m['counterexamples']} "
            f"counterexamples, checks stopped early in {m['games_checks_stopped_count']} games")


def render_paired(rep: dict) -> str:
    e = rep["difference_a_minus_b"]
    lines = [f"paired a - b over {rep['openings']} openings: {100 * e['value']:+.1f} pp  95% CI "
             f"[{100 * e['ci95'][0]:+.1f}, {100 * e['ci95'][1]:+.1f}] pp"]
    if not rep["same_run_version"] or not rep["same_eval_settings"]:
        lines.append("warning: the runs differ in simulator version or evaluation settings")
    if not rep["standard_settings"]:
        lines.append(f"warning: {NOT_STANDARD}")
    for d, v in rep["decks"].items():
        lines.append(f"{d:<13} {v['games']:>5}  {100 * v['mean_difference']:+.1f} pp")
    return "\n".join(lines)


def render_contrast(rep: dict) -> str:
    e = rep["contrast"]
    terms = " ".join(f"{'+' if not t['weight'].startswith('-') else ''}{t['weight']}*[{t['run']}]"
                     for t in rep["terms"])
    lines = [f"paired contrast {terms}", f"over {rep['openings']} openings: {100 * e['value']:+.2f} pp  95% CI "
                                         f"[{100 * e['ci95'][0]:+.2f}, {100 * e['ci95'][1]:+.2f}] pp"]
    if not rep["same_run_version"] or not rep["same_eval_settings"]:
        lines.append("warning: the runs differ in simulator version or evaluation settings")
    if not rep["standard_settings"]:
        lines.append(f"warning: {NOT_STANDARD}")
    for d, v in rep["decks"].items():
        lines.append(f"{d:<13} {v['games']:>5}  {100 * v['mean']:+.1f} pp")
    return "\n".join(lines)
