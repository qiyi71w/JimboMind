"""The hidden-information invariance check: change only what the player cannot know and require the agent's
inputs and its chosen action to stay exactly the same.

Decision points come from development-panel games (`collect_points`): per deck a fixed number, spread over blind
selection, hand play (play or discard), the shop, open packs and rounds under a boss that turned cards face down. A
privileged driver plays those games: it looks ahead on copies of the full game to play hands well enough to reach
shops, packs and later bosses, and only chooses where the points are. A point is its opening and the actions that lead
to it, so it replays on the same simulator version.

`check` replays each point, takes the agent's inputs, then perturbs it `perturbations` times with
`resample_hidden` (the draw pile's order, face-down cards, future random outcomes, an unseen voucher). A perturbation
that changes the legal actions or the operations the game allows is discarded and drawn again. The agent, a separate
process as in an evaluation, decides the original and its perturbations in one request, each game begun with the same
agent seed and budget. The observation, the visible state and the chosen action (with its card picks) must be
identical; any difference fails the check.
"""
import hashlib
import hmac
import itertools
import json
import secrets
from pathlib import Path

import numpy as np

from . import budget, visible
from .harness import AgentProcess, agent_budget
from .simenv import SimEnv

POINTS_FORMAT = "invariance-points-v1"
RESULT_FORMAT = "invariance-v1"
CATEGORIES = ("blind_select", "hand", "shop", "pack", "face_down_boss")
MAX_REDRAWS = 50
# The selection verbs of the wrapper's actions, in verb order (play, discard, ten uses, eight pack picks, the joker
# reorder, eleven declared hands): the rows of the card-pick specs.
VERB_ACTIONS = (0, 1, *range(71, 81), *range(32, 40), 140, *range(141, 152))
PLAY, SELECT_BLIND, LEAVE_SHOP, SKIP_PACK = 0, 2, 6, 40
BUY, OPEN_BOOSTER, TAKE = range(8, 16), range(28, 32), range(32, 40)


def category(dump):
    """The kind of decision a state dump is at, or None for one the check does not sample."""
    state = dump["state"]
    if state == "BLIND_SELECT":
        return "blind_select"
    if state == "SELECTING_HAND":
        face_down = any(c.get("facing") == "back" for c in [*dump["hand"], *dump["jokers"]])
        return "face_down_boss" if face_down else "hand"
    if state == "SHOP":
        return "shop"
    if state.endswith("_PACK"):
        return "pack"
    return None


def _rows(dims):
    return (np.zeros(dims[0], np.float32), np.zeros(dims[1], np.float32), np.zeros(dims[2], np.uint8),
            np.zeros((dims[3], 3), np.int32), np.zeros(dims[4], np.int32))


def _best_play(game, dump):
    """The hand positions (without the cards the boss forces) of the play that scores most now, beating the blind
    first: looked ahead on copies of the full game."""
    hand = dump["hand"]
    forced = [i for i, c in enumerate(hand) if c["ability"].get("forced_selection")]
    free = [i for i in range(len(hand)) if i not in forced]
    best = None
    for k in range(1, 6 - len(forced)):
        for picked in itertools.combinations(free, k):
            ahead = game.clone()
            try:
                ahead.step(f"play {sum(1 << c for c in (*picked, *forced))}")
            except (ValueError, RuntimeError):
                continue
            score = (ahead.blinds_cleared, ahead.chips)
            if best is None or score > best[0]:
                best = (score, list(picked))
    return None if best is None else best[1]


def _drive(rows, game, dump, rng):
    """The privileged driver's action: select blinds, play the best-scoring hand, buy what it can in the shop and
    open boosters, take pack cards that need no target; otherwise a random legal action with its fewest cards."""
    mask, specs = rows[2], rows[3]
    legal = set(np.flatnonzero(mask).tolist())
    state, choice = dump["state"], None
    if state == "BLIND_SELECT" and SELECT_BLIND in legal:
        choice = (SELECT_BLIND, [])
    elif state == "SELECTING_HAND":
        picks = _best_play(game, dump)
        if picks is not None and PLAY in legal:
            choice = (PLAY, picks)
    elif state == "SHOP":
        buy = [a for a in BUY if a in legal and rng.random() < 0.7]
        boost = [a for a in OPEN_BOOSTER if a in legal and rng.random() < 0.5]
        a = (buy or boost or [LEAVE_SHOP if LEAVE_SHOP in legal else None])[0]
        choice = None if a is None else (a, [])
    elif state.endswith("_PACK"):
        take = [a for a in TAKE if a in legal and specs[VERB_ACTIONS.index(a)][1] < 1]
        a = (take or [SKIP_PACK if SKIP_PACK in legal else None])[0]
        choice = None if a is None else (a, [])
    if choice is None:
        a = int(rng.choice(sorted(legal)))
        picks = []
        if a in VERB_ACTIONS:
            lo, _, first = (int(x) for x in specs[VERB_ACTIONS.index(a)])
            picks = [c for c in range(32) if first >> c & 1][:max(lo, 0)]
        choice = (a, picks)
    return choice


def probe_game(opening, settings, rng, on_decision, max_actions=600, max_refused=50):
    """Plays `opening` with the privileged driver, calling `on_decision(actions so far, dump)` at each decision."""
    env = SimEnv(settings)
    rows = _rows(SimEnv.dims())
    env.reset(opening.deck, opening.seed, rows)
    actions, refused = [], 0
    while len(actions) < max_actions and refused <= max_refused:
        if not rows[2].any():
            break
        game = env.game()
        dump = json.loads(game.state_json())
        on_decision(list(actions), dump)
        a, picks = _drive(rows, game, dump, rng)
        info = env.step(a, picks, rows)
        if info["illegal"]:
            refused += 1
            continue
        actions.append([a, *picks])
        if info["terminated"] or info["truncated"]:
            break
    return actions


def collect_points(panel, settings, run_version, per_deck=20, seed=0, log=lambda m: None):
    """`per_deck` decision points for each deck of the panel from its games, an equal share for each category; a
    category a deck's games never reach leaves its share to the others (`shortfall`)."""
    rng = np.random.default_rng(seed)
    if per_deck < 1:
        raise ValueError(f"per_deck must be at least 1, not {per_deck}")
    quota = -(-per_deck // len(CATEGORIES))
    points, shortfall = [], {}
    for deck in dict.fromkeys(o.deck for o in panel.openings):
        chosen = {c: [] for c in CATEGORIES}
        spare = []
        for opening in (o for o in panel.openings if o.deck == deck):
            if all(len(v) >= quota for v in chosen.values()):
                break
            seen = {c: [] for c in CATEGORIES}

            def on_decision(actions, dump, seen=seen):
                c = category(dump)
                if c:
                    seen[c].append(actions)

            probe_game(opening, settings, rng, on_decision)
            for c, prefixes in seen.items():
                if not prefixes:
                    continue
                prefix = prefixes[rng.integers(len(prefixes))]
                point = {"opening": opening.id, "deck": opening.deck, "seed": opening.seed, "index": opening.index,
                         "category": c, "actions": prefix}
                (chosen[c] if len(chosen[c]) < quota else spare).append(point)
        mine = [*(p for c in CATEGORIES for p in chosen[c]), *spare][:per_deck]
        missing = {c: quota - len(v) for c, v in chosen.items() if len(v) < quota}
        if missing:
            shortfall[deck] = missing
        if len(mine) < per_deck:
            raise RuntimeError(f"{deck}: only {len(mine)} decision points in the panel's games, {per_deck} wanted")
        log(f"{deck}: {per_deck} points" + (f" (short of {missing})" if missing else ""))
        points += mine
    return {"format": POINTS_FORMAT, "panel": {"name": panel.name, "sha256": panel.sha256}, "per_deck": per_deck,
            "driver_seed": seed, "run_version": run_version, "action_layer": settings.action_layer(),
            "eval_settings": settings.eval_settings(), "shortfall": shortfall, "points": points}


def _replay(point, settings, rows):
    env = SimEnv(settings)
    env.reset(point["deck"], point["seed"], rows)
    for a, *picks in point["actions"]:
        info = env.step(a, picks, rows)
        if info["illegal"] or info["terminated"] or info["truncated"]:
            raise RuntimeError(f"{point['opening']}: the recorded actions do not replay on this simulator")
    return env


def _legal(rows):
    return tuple(r.tobytes() for r in rows[2:])


def _diff_keys(a: bytes, b: bytes):
    da, db = visible.decode(a), visible.decode(b)
    return sorted(k for k in da.keys() | db.keys() if da.get(k) != db.get(k))


def perturb(point, settings, index, j):
    """The `j`-th kept perturbation of point `index`: (rows, visible state, seeds discarded before it)."""
    for attempt in range(MAX_REDRAWS + 1):
        rows = _rows(SimEnv.dims())
        env = _replay(point, settings, rows)
        before, seen_before = _legal(rows), visible.decode(env.visible())["available"]
        env.resample_hidden(f"V{index:03X}{j:X}{attempt:03X}", rows)
        seen = env.visible()
        if _legal(rows) == before and visible.decode(seen)["available"] == seen_before:
            return rows, seen, attempt
    raise RuntimeError(f"{point['opening']}: no perturbation in {MAX_REDRAWS + 1} kept the legal actions")


def check(points_doc, agent_cmd, settings, run_version, *, perturbations=4, salt=None, hello_timeout=600.0,
          act_timeout=300.0, log=lambda m: None):
    """Runs the check on every point of `points_doc` with the agent `agent_cmd`; returns the result document."""
    if points_doc["run_version"] != run_version:
        raise SystemExit(f"the points were drawn on simulator {points_doc['run_version']}, this one is {run_version}")
    if points_doc["eval_settings"] != settings.eval_settings() or points_doc["action_layer"] != settings.action_layer():
        raise SystemExit("the points were drawn under other evaluation settings")
    salt = salt or secrets.token_hex(16)
    agent = AgentProcess(agent_cmd, hello_timeout, act_timeout)
    hello = agent.start()
    units = agent_budget(hello["agent"])
    counts = {c: {"points": 0, "perturbations": 0} for c in CATEGORIES}
    failures, discarded = [], 0
    try:
        for i, point in enumerate(points_doc["points"]):
            rows = _rows(SimEnv.dims())
            seen = _replay(point, settings, rows).visible()
            variants = [(rows, seen)]
            for j in range(perturbations):
                p_rows, p_seen, dropped = perturb(point, settings, i, j)
                discarded += dropped
                variants.append((p_rows, p_seen))
            seed = int.from_bytes(hmac.new(bytes.fromhex(salt), f"invariance/{i}".encode(),
                                           hashlib.sha256).digest()[:8], "little")
            for s in range(len(variants)):
                agent.begin(s, seed, units)
            stacked = [np.stack([v[0][k] for v in variants]) for k in range(5)]
            actions, _ = agent.act(np.arange(len(variants)), *stacked, [v[1] for v in variants])
            c = point["category"]
            counts[c]["points"] += 1
            counts[c]["perturbations"] += perturbations
            for j in range(1, len(variants)):
                what = []
                if not (np.array_equal(stacked[0][0], stacked[0][j]) and np.array_equal(stacked[1][0], stacked[1][j])):
                    what.append("observation")
                if variants[j][1] != variants[0][1]:
                    what.append("visible_state")
                if not np.array_equal(actions[0], actions[j]):
                    what.append("action")
                if what:
                    failures.append({"point": i, "opening": point["opening"], "category": c, "perturbation": j,
                                     "differs": what, "visible_keys": _diff_keys(variants[0][1], variants[j][1])
                                     if "visible_state" in what else [],
                                     "actions": [actions[0].tolist(), actions[j].tolist()]})
            if (i + 1) % 50 == 0:
                log(f"{i + 1} of {len(points_doc['points'])} points, {len(failures)} differences")
    finally:
        agent.close()
    n = len(points_doc["points"])
    # Passing needs the check to have covered every kind of decision point, not only to have found no difference.
    uncovered = [c for c in CATEGORIES if not counts[c]["points"]]
    return {"format": RESULT_FORMAT, "passed": not uncovered and not failures, "points": n,
            "perturbations": n * perturbations, "uncovered_categories": uncovered,
            "discarded_perturbations": discarded, "differences": len(failures), "categories": counts,
            "failures": failures, "agent": hello["agent"], "device": hello["device"], "budget": units,
            "conversion_factor": budget.CONVERSION, "salt": salt, "run_version": run_version,
            "visible_state": visible.FORMAT, "action_layer": settings.action_layer(),
            "eval_settings": settings.eval_settings(),
            "points_sha256": hashlib.sha256(json.dumps(points_doc, sort_keys=True).encode()).hexdigest(),
            "shortfall": points_doc["shortfall"]}


def load_points(path):
    return json.loads(Path(path).read_text())
