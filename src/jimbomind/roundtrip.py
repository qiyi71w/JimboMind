"""The decode round-trip check: decoding a decision into a skeleton game, filling its hidden parts and encoding it
again must give the agent exactly the inputs of the real decision.

The decision points are those of the hidden-information check (`jimbomind invariance-points`: per deck a fixed number,
spread over blind selection, hand play, the shop, open packs and face-down bosses). For each point the check plays the
recorded actions as an agent would see them, keeping the agent's `skeleton.History` from the visible states and its
own actions, then takes the two agent inputs at the point, the visible state and the network observation, and:

1. decodes them (`skeleton.skeleton`) and fills the hidden parts from the agent's random numbers (`skeleton.fill`,
   seeded from the check salt and the point's number, never from the game);
2. starts a wrapper environment in the filled skeleton (`SimEnv.reset_game`) and requires its observation, selection
   observation, legal actions, card-pick specs, hand context and visible state to equal the real decision's.

The real game only supplies the comparison; nothing of it reaches the decoder but the agent's inputs.

With an agent (`agent_cmd`), each filled skeleton is also played on, in a copy of its environment (`SimEnv.clone`), by
the agent's own network until the round in progress ends (a blind is beaten, or the game ends): the rollout a search
makes from a skeleton. Its endings are reported, not compared; one that ends in an action the rules refuse ends
`illegal`.
"""
import hashlib
import hmac
import json
import secrets

import numpy as np

from . import invariance, skeleton, visible
from .harness import AgentProcess, agent_budget
from .simenv import SimEnv

RESULT_FORMAT = "roundtrip-v1"
ROWS = ("observation", "selection", "legal_actions", "pick_specs", "hand_context")
ROLLOUT_LIMIT = 500


def _rng(salt, index):
    seed = hmac.new(bytes.fromhex(salt), f"roundtrip/{index}".encode(), hashlib.sha256).digest()[:8]
    return np.random.default_rng(int.from_bytes(seed, "little"))


def _agent_view(point, settings, rows):
    """Replays `point` into `rows`; returns the environment and the agent's history of the game up to the point."""
    env = SimEnv(settings)
    env.reset(point["deck"], point["seed"], rows)
    history = skeleton.History()
    for a, *picks in point["actions"]:
        history.saw(visible.decode(env.visible()))
        history.acted(a)
        info = env.step(a, picks, rows)
        if info["illegal"] or info["terminated"] or info["truncated"]:
            raise RuntimeError(f"{point['opening']}: the recorded actions do not replay on this simulator")
    return env, history


def decode_point(point, settings, rng):
    """(the real decision's rows and encoded visible state, the filled skeleton's environment, its rows)."""
    rows = invariance._rows(SimEnv.dims())
    env, history = _agent_view(point, settings, rows)
    seen = env.visible()
    state = visible.decode(seen)
    history.saw(state)
    game = skeleton.skeleton(state, rows[0], rng=rng, face_down_jokers=history.face_down_jokers(state),
                             sold=history.sold)
    filled = skeleton.fill(game, state["available"], rng)
    twin = SimEnv(settings)
    twin_rows = invariance._rows(SimEnv.dims())
    twin.reset_game(filled, twin_rows, jokers_reordered=history.jokers_reordered)
    return rows, seen, twin, twin_rows


def rollout(env, rows, agent, seed, units, limit=ROLLOUT_LIMIT):
    """Plays `env` (rows `rows`) on with the agent until a blind is beaten or the game ends: (actions, how it
    ended)."""
    agent.begin(0, seed, units)
    for n in range(limit):
        actions, _ = agent.act(np.zeros(1, np.uint32), *(r[None] for r in rows), [env.visible()])
        a, *picks = (int(x) for x in actions[0])
        info = env.step(a, [p for p in picks if p >= 0], rows)
        if info["illegal"]:
            return n + 1, "illegal"
        if info["blinds"] > 0:
            return n + 1, "round_won"
        if info["terminated"] or info["truncated"]:
            return n + 1, "game_over"
    return limit, "unfinished"


def check(points_doc, settings, run_version, *, agent_cmd=None, salt=None, log=lambda m: None):
    """Runs the check on every point of `points_doc`, with rollouts when `agent_cmd` is given; returns the result
    document."""
    if points_doc["run_version"] != run_version:
        raise SystemExit(f"the points were drawn on simulator {points_doc['run_version']}, this one is {run_version}")
    if points_doc["eval_settings"] != settings.eval_settings() or points_doc["action_layer"] != settings.action_layer():
        raise SystemExit("the points were drawn under other evaluation settings")
    salt = salt or secrets.token_hex(16)
    agent = hello = None
    if agent_cmd is not None:
        agent = AgentProcess(agent_cmd)
        hello = agent.start()
    counts = {c: 0 for c in invariance.CATEGORIES}
    failures, rollouts = [], {"actions": 0, "endings": {}}
    try:
        for i, point in enumerate(points_doc["points"]):
            rng = _rng(salt, i)
            what = []
            try:
                rows, seen, twin, twin_rows = decode_point(point, settings, rng)
            except skeleton.DecodeError as e:
                what = [f"decode: {e}"]
            else:
                what = [name for name, a, b in zip(ROWS, rows, twin_rows) if not np.array_equal(a, b)]
                if twin.visible() != seen:
                    what.append("visible_state")
            counts[point["category"]] += 1
            if what:
                failures.append({"point": i, "opening": point["opening"], "category": point["category"],
                                 "differs": what})
            elif agent is not None:
                n, ending = rollout(twin.clone(), [r.copy() for r in twin_rows], agent,
                                    int(rng.integers(1 << 63)), agent_budget(hello["agent"]))
                rollouts["actions"] += n
                rollouts["endings"][ending] = rollouts["endings"].get(ending, 0) + 1
            if (i + 1) % 50 == 0:
                log(f"{i + 1} of {len(points_doc['points'])} points, {len(failures)} differences")
    finally:
        if agent is not None:
            agent.close()
    n = len(points_doc["points"])
    uncovered = [c for c, k in counts.items() if not k]
    doc = {"format": RESULT_FORMAT, "passed": not uncovered and not failures, "points": n,
           "differences": len(failures), "uncovered_categories": uncovered, "categories": counts,
           "failures": failures, "compared": [*ROWS, "visible_state"], "salt": salt, "run_version": run_version,
           "visible_state": visible.FORMAT, "decoder": skeleton.FORMAT, "action_layer": settings.action_layer(),
           "eval_settings": settings.eval_settings(),
           "points_sha256": hashlib.sha256(json.dumps(points_doc, sort_keys=True).encode()).hexdigest(),
           "shortfall": points_doc["shortfall"]}
    if hello is not None:
        doc.update({"agent": hello["agent"], "device": hello["device"], "rollouts": rollouts})
    return doc
