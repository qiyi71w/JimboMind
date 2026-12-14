"""Reports of evaluation runs: per-deck and all-deck win rates with intervals, fault and action-limit counts, and the
paired difference of two runs on the same openings.

Every registered opening counts: an incomplete run gets no all-deck estimate, and faults are losses.
"""
import json
from collections import Counter
from pathlib import Path

from . import records, stats
from .harness import RUN_FILE
from .panel import DECKS


def _load(run_dir):
    run = json.loads((Path(run_dir) / RUN_FILE).read_text())
    return run, records.read(run_dir)


def build_report(run_dir) -> dict:
    run, recs = _load(run_dir)
    rs = list(recs.by_id.values())
    expected = run["openings"]["count"]
    complete = len(rs) == expected
    decks = {}
    for d in DECKS:
        mine = [r for r in rs if r["opening"]["deck"] == d]
        wins = sum(r["won"] for r in mine)
        decks[d] = {"games": len(mine), "wins": wins, "win_rate": wins / len(mine) if mine else None}
    faults = Counter(r["fault"]["kind"] for r in rs if r["fault"] and r["fault"]["class"] == "agent")
    env_faults = [{"id": r["opening"]["id"], "messages": [*r["env_fault_messages"], r["fault"]["message"]]}
                  for r in rs if r["ending"] == records.ENV_FAULT]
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
        "all_deck_win_rate": estimate, "no_estimate_reason": why_not,
        "decks": decks,
        "action_limit_exceeded": sum(r["action_limit_exceeded"] for r in rs),
        "agent_faults": dict(faults),
        "env_faults": env_faults,
        "softlocks": sum(r["softlock"] for r in rs),
        "replayed_games": sum(r["replays"] > 0 for r in rs),
        "mean_actions": sum(r["n_actions"] for r in rs) / len(rs) if rs else None,
        "max_actions": max((r["n_actions"] for r in rs), default=None),
        "gpu": sorted({r["gpu"] for r in rs if r["gpu"]}),
        "agent": run["agent"], "run_version": run["run_version"], "action_layer": run["action_layer"],
        "eval_settings": run["eval_settings"], "judge": run["judge"],
    }
    return out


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
            "same_eval_settings": ra["eval_settings"] == rb["eval_settings"] and ra["action_layer"] == rb["action_layer"]}


def _pct(x):
    return "-" if x is None else f"{100 * x:.1f}%"


def render(rep: dict) -> str:
    lines = [f"run {rep['run']}  panel {rep['panel']['name']}  records {rep['records']}/{rep['openings_expected']}"]
    if rep["all_deck_win_rate"]:
        e = rep["all_deck_win_rate"]
        lines.append(f"all-deck win rate {_pct(e['value'])}  95% CI [{_pct(e['ci95'][0])}, {_pct(e['ci95'][1])}]")
    else:
        lines.append(f"no all-deck estimate: {rep['no_estimate_reason']}")
    lines.append("deck          games  wins  win rate")
    for d, v in rep["decks"].items():
        lines.append(f"{d:<13} {v['games']:>5} {v['wins']:>5}  {_pct(v['win_rate']):>8}")
    lines.append(f"action limit exceeded {rep['action_limit_exceeded']}  agent faults {rep['agent_faults'] or 0}  "
                 f"env faults {len(rep['env_faults'])}  softlocks {rep['softlocks']}  "
                 f"replayed {rep['replayed_games']}")
    for f in rep["env_faults"]:
        lines.append(f"  env fault {f['id']}: {f['messages'][-1]}")
    return "\n".join(lines)


def render_paired(rep: dict) -> str:
    e = rep["difference_a_minus_b"]
    lines = [f"paired a - b over {rep['openings']} openings: {100 * e['value']:+.1f} pp  95% CI "
             f"[{100 * e['ci95'][0]:+.1f}, {100 * e['ci95'][1]:+.1f}] pp"]
    if not rep["same_run_version"] or not rep["same_eval_settings"]:
        lines.append("warning: the runs differ in simulator version or evaluation settings")
    for d, v in rep["decks"].items():
        lines.append(f"{d:<13} {v['games']:>5}  {100 * v['mean_difference']:+.1f} pp")
    return "\n".join(lines)
