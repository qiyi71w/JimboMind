"""Pairing a vanilla run (`jimbomind vanilla`) with a simulator run (`jimbomind eval --per-decision`) of the same frozen
agent on the same openings, game by game.

Both runs give the agent one decision per message, so its network decides alike wherever its inputs are alike. For
each opening the pairing reports:

- the outcome on each side, as the independent judge read it from that side's trajectory, and whether it flips;
- the first divergence of the two trajectories: the first decision point where the agent's inputs differ (the digest
  of its visible state and arrays; the simulator side's are recomputed by replaying its record, one that ended in an
  environment fault only as far as the replay gets), where it chose another action, or where one game ended before
  the other;
- the game's class, after the evaluation's fault table:
  - `interface`: an interface deviation stopped the vanilla game (the bridge read the state wrong, the action layer
    offered or the agent chose something vanilla does not allow, vanilla did not perform the chosen action), or the
    inputs diverged although the bridge saw the same state and rules on both sides (an encoding difference: the
    read-back does not give the simulator's inputs), or the games ended apart with no deviation seen;
  - `environment`: an environment fault ended the game on either side after its replays;
  - `rule`: the bridge saw a rule deviation (the engine's legal set, its result of a command, or the art variant of a
    pack it deals differs from vanilla's) at or before the first divergence;
  - `unattributed`: the inputs were the same but the agent chose differently (the agent is not deterministic);
  - `none`: the same trajectory and outcome.

  `interface`, `environment` and `unattributed` games count as unfinished comparisons.

The report also counts the vanilla decision points by kind (blind selection, hand play, shop, pack, rounds under a
boss that turned cards face down) and the vanilla engine's time per game, without inference.
"""
import json
import statistics
from collections import Counter
from pathlib import Path

import numpy as np

from . import gate, records, visible
from .agent import PURE_MODEL
from .harness import PER_DECISION, RUN_FILE
from .invariance import CATEGORIES
from .simenv import EvalSettings, SimEnv
from .vanilla import input_digest

UNFINISHED_CLASSES = ("interface", "unattributed", "environment")


def _run(run_dir) -> dict:
    return json.loads((Path(run_dir) / RUN_FILE).read_text())


def check_runs(sim_run: dict, van_run: dict, simulator_version: dict):
    """Raises ValueError unless the two runs can be paired with the installed simulator, of version
    `simulator_version` (C3, `versions.simulator_version`): the simulator side's records are replayed on it."""
    problems = []
    if "vanilla" not in van_run["run_version"]:
        problems.append("the vanilla run is not a vanilla run")
    elif "vanilla" in sim_run["run_version"]:
        problems.append("the simulator run is a vanilla run")
    else:
        if sim_run["run_version"] != simulator_version:
            problems.append(f"the simulator run was played on simulator {sim_run['run_version']}, the installed one "
                            f"is {simulator_version}: its records replay only on their own simulator")
        if sim_run["run_version"].get("commit") != van_run["run_version"]["simulator"]["commit"]:
            problems.append("the runs read and encode states with different simulator commits")
    if sim_run["agent"] != van_run["agent"]:
        problems.append("the runs have different agents (C4 identity)")
    elif sim_run["agent"].get("inference", {}).get("policy") != PURE_MODEL and sim_run["salt"] != van_run["salt"]:
        # An agent other than the pure model draws random numbers seeded from the salt and the opening.
        problems.append("the agent draws random numbers seeded from the evaluation salt: the runs must have the "
                        "same salt (--salt)")
    if sim_run["agent"].get("inference", {}).get("aids") and van_run.get("search_version") != simulator_version:
        problems.append("the vanilla agent's search wheel does not match the simulator")
    if sim_run.get("agent_calls") != PER_DECISION or van_run.get("agent_calls") != PER_DECISION:
        problems.append("both runs must give the agent one decision per message (--per-decision)")
    for k in ("eval_settings", "action_layer", "visible_state", "judge", "panel"):
        if sim_run[k] != van_run[k]:
            problems.append(f"the runs differ in {k}")
    # The simulator side is re-encoded here, while vanilla's digests were frozen at play time.
    if sim_run["visible_state"] != visible.FORMAT:
        problems.append(f"cannot replay projection {sim_run['visible_state']} with {visible.FORMAT}")
    if problems:
        raise ValueError("; ".join(problems))


def sim_digests(rec) -> list:
    """The agent's input digests at the decision points of a simulator record, replayed from its opening. A record that
    ended in an environment fault is replayed only as far as the simulator gets: where it fails again (at the start,
    for one that failed there), the digests stop."""
    d = SimEnv.dims()
    rows = (np.zeros(d[0], np.float32), np.zeros(d[1], np.float32), np.zeros(d[2], np.uint8),
            np.zeros((d[3], 3), np.int32), np.zeros(d[4], np.int32))
    out = []
    try:
        env = SimEnv(EvalSettings.from_record(rec))
        env.reset(rec["opening"]["deck"], rec["opening"]["seed"], rows)
        for a, *picks in rec["actions"]:
            out.append(input_digest(env.visible(), rows))
            info = env.step(a, picks, rows)
            if info["illegal"] or info["terminated"] or info["truncated"]:
                break
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException:   # noqa: BLE001 -- Rust panics arrive as PyO3's PanicException
        if rec["ending"] != records.ENV_FAULT:
            raise
    return out


def first_divergence(sim_d, sim_actions, van_d, van_actions):
    """The first decision point where the trajectories part: {"decision", "kind"} with kind `inputs` (the agent's
    inputs differ), `action` (the same inputs, another action) or `length` (one game ended there); None if they do
    not. Decision point i is the one before action i; a side's digests past its actions are not compared."""
    for i in range(min(len(sim_actions), len(van_actions))):
        if i < len(sim_d) and i < len(van_d) and sim_d[i] != van_d[i]:
            return {"decision": i, "kind": "inputs"}
        if sim_actions[i] != van_actions[i]:
            return {"decision": i, "kind": "action", "sim": sim_actions[i], "vanilla": van_actions[i]}
    if len(sim_actions) != len(van_actions):
        return {"decision": min(len(sim_actions), len(van_actions)), "kind": "length",
                "sim_decisions": len(sim_actions), "vanilla_decisions": len(van_actions)}
    return None


def classify(sim, van, divergence) -> tuple:
    """(class, reason) of a paired game."""
    v = van["vanilla"]
    if van["ending"] == records.INTERFACE:
        return "interface", van["fault"]["kind"]
    if van["ending"] == records.ENV_FAULT or sim["ending"] == records.ENV_FAULT:
        return "environment", "vanilla" if van["ending"] == records.ENV_FAULT else "simulator"
    rules = v["rule_deviations"]
    # A rule deviation explains a divergence at or after the decision point it was seen at (that step's commands make
    # the next decision point's state); a divergence before it has another cause.
    if rules and (divergence is None or rules[0]["decision"] <= divergence["decision"]):
        return "rule", rules[0]["kind"]
    if divergence is None:
        return ("none", None) if sim["won"] == van["won"] else ("interface", "outcome")
    if divergence["kind"] == "action":
        return "unattributed", "same inputs, another action"
    if divergence["kind"] == "inputs":
        return "interface", "encoding"
    return "interface", "ending"


def _game(sim, van) -> dict:
    v = van["vanilla"]
    sd = sim_digests(sim)
    # A simulator game that ended in an environment fault is compared only as far as its replay got: the decision
    # points after that have no known inputs.
    sim_actions = sim["actions"][:len(sd)] if sim["ending"] == records.ENV_FAULT else sim["actions"]
    div = first_divergence(sd, sim_actions, v["input_digests"], van["actions"])
    cls, reason = classify(sim, van, div)
    return {
        "id": van["opening"]["id"], "deck": van["opening"]["deck"], "class": cls, "reason": reason,
        "unfinished": cls in UNFINISHED_CLASSES, "environment": cls == "environment",
        "sim_won": sim["won"], "vanilla_won": van["won"],
        "sim": {"ending": sim["ending"], "final_ante": sim["final_ante"], "actions": sim["n_actions"]},
        "vanilla": {"ending": van["ending"], "final_ante": van["final_ante"], "actions": van["n_actions"],
                    "fault": van["fault"], "replays": van["replays"]},
        "flip": None if cls in UNFINISHED_CLASSES else sim["won"] != van["won"],
        "first_divergence": div,
        "rule_deviations": v["rule_deviations"],
        "interface_deviation": v["interface_deviation"],
        "engine_seconds": v["engine_seconds"], "legal_seconds": v["legal_seconds"],
        "bridge_seconds": v["bridge_seconds"], "commands": v["commands"], "decisions": v["decisions"],
        "decision_categories": v["decision_categories"],
    }


def _spread(xs) -> dict:
    xs = sorted(xs)
    return {"games": len(xs), "total": round(sum(xs), 3), "mean": round(statistics.fmean(xs), 3),
            "median": round(statistics.median(xs), 3), "p90": round(xs[int(0.9 * (len(xs) - 1))], 3),
            "max": round(xs[-1], 3)}


def pair(sim_dir, van_dir, simulator_version) -> dict:
    """The pairing report of two runs; `simulator_version` is the installed simulator's (`check_runs`)."""
    sim_run, van_run = _run(sim_dir), _run(van_dir)
    check_runs(sim_run, van_run, simulator_version)
    sims, vans = records.read(sim_dir).by_id, records.read(van_dir).by_id
    if len(vans) != van_run["openings"]["count"]:
        raise ValueError(f"the vanilla run has {len(vans)} of its {van_run['openings']['count']} games")
    missing = sorted(set(vans) - set(sims))
    if missing:
        raise ValueError(f"the simulator run has no record of {len(missing)} vanilla openings: {missing[:5]}")
    games = [_game(sims[oid], vans[oid]) for oid in sorted(vans)]
    coverage = {c: {"decisions": 0, "games": 0} for c in (*CATEGORIES, "other")}
    for g in games:
        for c, n in g["decision_categories"].items():
            coverage[c]["decisions"] += n
            coverage[c]["games"] += 1
    return {
        "simulator_run": str(sim_dir), "vanilla_run": str(van_dir), "agent": van_run["agent"],
        "vanilla_version": van_run["run_version"], "simulator_version": sim_run["run_version"],
        "visible_state": visible.FORMAT,
        "classes": dict(Counter(g["class"] for g in games)),
        "unfinished_comparisons": [{"id": g["id"], "class": g["class"], "reason": g["reason"],
                                    "interface_deviation": g["interface_deviation"]}
                                   for g in games if g["unfinished"]],
        "rule_deviation_games": [g["id"] for g in games if g["rule_deviations"]],
        "coverage": coverage,
        "vanilla_engine_seconds": _spread([g["engine_seconds"] for g in games]),
        "vanilla_engine_seconds_per_command": round(sum(g["engine_seconds"] for g in games)
                                                    / max(1, sum(g["commands"] for g in games)), 6),
        "gate": gate.decide(games),
        "games": games,
    }


def render(rep) -> str:
    g = rep["gate"]
    b = g["simulator_bias"]
    w = g["vanilla_win_rate"]
    lines = [
        f"pairing: {rep['vanilla_run']} (vanilla) with {rep['simulator_run']} (simulator), {g['games']} games",
        f"classes: {rep['classes']}",
        f"unfinished comparisons: {len(g['unfinished'])} ({g['unfinished_share']:.1%}; the gate allows "
        f"{g['unfinished_limit']:.0%}) -> {'PASSED' if g['passed'] else 'NOT PASSED'}",
    ]
    for u in rep["unfinished_comparisons"]:
        lines.append(f"  {u['id']}: {u['class']} ({u['reason']})")
    lines.append(f"environment faults: {g['environment_faults'] or 'none'}")
    lines.append(f"rule deviation games: {rep['rule_deviation_games'] or 'none'}")
    if "upper_bound_95" in b:
        lines.append(f"win/loss flips: 0 of {b['compared']} compared; simulator bias on the win rate <= "
                     f"{b['upper_bound_95']:.4f} (95%, about 3/N)")
    else:
        lines.append(f"win/loss flips: {b['flips']} of {b['compared']} compared: {b['flipped']}; "
                     f"simulator - vanilla {b.get('sim_minus_vanilla')}")
    ad = w["all_deck"]
    lines.append(f"vanilla win rate: {w['wins']}/{w['games']} = {w['pooled']:.1%} (Wilson 95% "
                 f"[{w['pooled_wilson95'][0]:.1%}, {w['pooled_wilson95'][1]:.1%}])"
                 + (f"; all-deck {ad['value']:.1%} [{ad['ci95'][0]:.1%}, {ad['ci95'][1]:.1%}]" if ad else ""))
    lines.append("decision points on vanilla: " + ", ".join(
        f"{c} {v['decisions']} in {v['games']} games" for c, v in rep["coverage"].items()))
    e = rep["vanilla_engine_seconds"]
    lines.append(f"vanilla engine time per game (no inference): mean {e['mean']} s, median {e['median']} s, "
                 f"p90 {e['p90']} s, max {e['max']} s; {rep['vanilla_engine_seconds_per_command']} s per command")
    for gm in rep["games"]:
        d = gm["first_divergence"]
        lines.append(f"  {gm['id']}: {gm['class']}{' (' + str(gm['reason']) + ')' if gm['reason'] else ''}; "
                     f"sim {gm['sim']['ending']} ante {gm['sim']['final_ante']}, vanilla {gm['vanilla']['ending']} "
                     f"ante {gm['vanilla']['final_ante']}; diverge "
                     f"{'never' if d is None else str(d['decision']) + ' ' + d['kind']}; "
                     f"engine {gm['engine_seconds']:.2f} s, {gm['decisions']} decisions")
    return "\n".join(lines) + "\n"
