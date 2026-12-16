"""The inference configuration of an agent with inference aids, and how it spreads its per-game budget over the
game's decisions.

An aided agent (`python -m jimbomind.agent --inference CONFIG`) is the pure model plus one or both aids
(`jimbomind.search`), each switched on by naming it in `aids`:

- `lookahead`: in-round determinized lookahead. The network's most likely actions are compared by playing each on in
  worlds the agent samples itself (the decoder plus `resample_hidden`, from its own random numbers) with the shared
  network until the round ends.
- `joker_order`: the joker-order solver. Where the network plays a hand, or reorders its jokers, and reordering is
  legal, every joker order (at most 720 scorings of the play) is scored and the best one taken if it beats the
  network's own choice.

and one allocation of the budget between decisions (`allocation.kind`), each giving a decision an allowance it may
spend:

- `equal`: what is left of the game's budget split evenly over the decisions expected to remain;
- `quota`: that share times the weight of the decision's kind (`weights`: shop, pack and boss-blind hands more);
- `uncertainty`: only decisions where the network's two most likely actions are within `gap` in probability get an
  allowance, `boost` times the even share, and a `reserve` share of the budget is kept for antes `late_ante` and
  up.

How many decisions a game is expected to have may depend on the deck (`expected_decisions_by_deck`). `budget` is the
per-game budget in units (`jimbomind.budget`). `reorder_mask` is the action layer's setting, which the agent's own
search environments copy; `jimbomind eval`, `invariance` and `roundtrip` set it from the run.

`normalize` checks a configuration and fills in every default; the result is part of the agent's identity (C4), in
HELLO and every record.
"""
import json
import math
from pathlib import Path

from .panel import DECKS

AIDS = ("lookahead", "joker_order")
ALLOCATIONS = ("equal", "quota", "uncertainty")
# The kinds of decision an allocation tells apart, from the visible state.
KINDS = ("blind_select", "hand", "boss_hand", "shop", "pack", "other")

LOOKAHEAD = {
    "candidates": 3,         # the network's most likely legal actions compared, the greedy one first
    "worlds": 4,             # sampled worlds at most, the same for every candidate
    "min_worlds": 1,         # fewest worlds worth a lookahead: a decision that cannot pay for them keeps greedy
    "rollout_actions": 40,   # network actions at most in a rollout after the candidate
    "rollout_units": 4,      # the units a rollout is planned to cost, to size the worlds to the allowance
    "margin": 0.0,           # how much better than the greedy action's value a candidate's must be
}
JOKER_ORDER = {"max_scorings": 720, "worlds": 1}
ALLOCATION = {
    "expected_decisions": 255,
    "expected_decisions_by_deck": {},
    "weights": {"blind_select": 1.0, "hand": 1.0, "boss_hand": 2.0, "shop": 2.0, "pack": 2.0, "other": 1.0},
    "gap": 0.2,
    "late_ante": 7,
    "reserve": 0.25,
    "boost": 4.0,
}
# The allocation parameters each kind uses.
ALLOCATION_PARAMS = {
    "equal": ("expected_decisions", "expected_decisions_by_deck"),
    "quota": ("expected_decisions", "expected_decisions_by_deck", "weights"),
    "uncertainty": ("expected_decisions", "expected_decisions_by_deck", "gap", "late_ante", "reserve", "boost"),
}


class ConfigError(ValueError):
    """An inference configuration that is not one."""


def _params(given, defaults, what):
    given = dict(given or {})
    unknown = sorted(set(given) - set(defaults))
    if unknown:
        raise ConfigError(f"{what}: unknown parameter(s) {', '.join(unknown)}")
    return {k: given.get(k, v) for k, v in defaults.items()}


def _number(x):
    return not isinstance(x, bool) and isinstance(x, (int, float)) and math.isfinite(x)


def _positive(x, what, integer=False):
    if not _number(x) or not x > 0 or (integer and x != int(x)):
        raise ConfigError(f"{what} must be a finite positive {'integer' if integer else 'number'}, not {x!r}")
    return int(x) if integer else float(x)


def _nonnegative(x, what):
    if not _number(x) or not x >= 0:
        raise ConfigError(f"{what} must be a finite number >= 0, not {x!r}")
    return float(x)


def _fraction(x, what):
    if _nonnegative(x, what) > 1:
        raise ConfigError(f"{what} must be between 0 and 1, not {x!r}")
    return float(x)


def normalize(cfg: dict) -> dict:
    """The configuration `cfg` checked, with every default filled in (the agent identity's `inference` part, with the
    budget). Raises ConfigError."""
    unknown = sorted(set(cfg) - {"budget", "aids", "allocation", "reorder_mask", *AIDS})
    if unknown:
        raise ConfigError(f"unknown key(s) {', '.join(unknown)}")
    budget = _nonnegative(cfg.get("budget"), "budget")
    aids = cfg.get("aids") or []
    if not aids or len(set(aids)) != len(aids) or not set(aids) <= set(AIDS):
        raise ConfigError(f"aids must name one or more of {', '.join(AIDS)} once each, not {aids!r} (the pure model "
                          "takes no --inference)")
    for aid in AIDS:
        if aid in cfg and aid not in aids:
            raise ConfigError(f"parameters for {aid}, which is not among the aids")
    if not isinstance(cfg.get("reorder_mask", False), bool):
        raise ConfigError("reorder_mask must be true or false")
    out = {"budget": budget, "aids": [a for a in AIDS if a in aids],
           "reorder_mask": cfg.get("reorder_mask", False)}
    if "lookahead" in aids:
        la = _params(cfg.get("lookahead"), LOOKAHEAD, "lookahead")
        for k in ("candidates", "worlds", "min_worlds", "rollout_actions"):
            la[k] = _positive(la[k], f"lookahead.{k}", integer=True)
        if la["candidates"] < 2:
            raise ConfigError("lookahead.candidates must be at least 2")
        if la["min_worlds"] > la["worlds"]:
            raise ConfigError("lookahead.min_worlds must not exceed lookahead.worlds")
        la["rollout_units"] = _positive(la["rollout_units"], "lookahead.rollout_units")
        la["margin"] = _nonnegative(la["margin"], "lookahead.margin")
        out["lookahead"] = la
    if "joker_order" in aids:
        jo = _params(cfg.get("joker_order"), JOKER_ORDER, "joker_order")
        jo["max_scorings"] = _positive(jo["max_scorings"], "joker_order.max_scorings", integer=True)
        if not 2 <= jo["max_scorings"] <= 720:
            raise ConfigError("joker_order.max_scorings must be between 2 and 720")
        jo["worlds"] = _positive(jo["worlds"], "joker_order.worlds", integer=True)
        out["joker_order"] = jo
    alloc = dict(cfg.get("allocation") or {"kind": "equal"})
    kind = alloc.pop("kind", None)
    if kind not in ALLOCATIONS:
        raise ConfigError(f"allocation.kind must be one of {', '.join(ALLOCATIONS)}, not {kind!r}")
    al = _params(alloc, {k: ALLOCATION[k] for k in ALLOCATION_PARAMS[kind]}, f"allocation {kind}")
    al["expected_decisions"] = _positive(al["expected_decisions"], "allocation.expected_decisions")
    by_deck = dict(al["expected_decisions_by_deck"])
    if not set(by_deck) <= set(DECKS):
        raise ConfigError(f"allocation.expected_decisions_by_deck: not decks: {sorted(set(by_deck) - set(DECKS))}")
    al["expected_decisions_by_deck"] = {d: _positive(x, f"allocation.expected_decisions_by_deck.{d}")
                                        for d, x in sorted(by_deck.items())}
    if "weights" in al:
        w = _params(al["weights"], ALLOCATION["weights"], "allocation.weights")
        al["weights"] = {k: _nonnegative(x, f"allocation.weights.{k}") for k, x in w.items()}
    if kind == "uncertainty":
        al["gap"] = _fraction(al["gap"], "allocation.gap")
        al["reserve"] = _fraction(al["reserve"], "allocation.reserve")
        al["late_ante"] = _positive(al["late_ante"], "allocation.late_ante", integer=True)
        al["boost"] = _positive(al["boost"], "allocation.boost")
    out["allocation"] = {"kind": kind, **al}
    return out


def load(path, *, reorder_mask: bool) -> dict:
    """The configuration in the JSON file `path`, for an action layer with `reorder_mask`, normalized."""
    cfg = json.loads(Path(path).read_text())
    if cfg.get("reorder_mask", reorder_mask) != reorder_mask:
        raise ConfigError(f"{path} sets reorder_mask {cfg['reorder_mask']}, the action layer has {reorder_mask}")
    return normalize({**cfg, "reorder_mask": reorder_mask})


def kind(state: dict) -> str:
    """The kind of decision the visible state `state` is at (`KINDS`)."""
    s = state["state"]
    if s == "BLIND_SELECT":
        return "blind_select"
    if s == "SELECTING_HAND":
        return "boss_hand" if state["blind_on_deck"] == "Boss" else "hand"
    if s == "SHOP":
        return "shop"
    if s.endswith("_PACK"):
        return "pack"
    return "other"


def allowance(alloc: dict, *, budget: float, remaining: float, decision: int, state: dict, gap: float) -> float:
    """The units decision number `decision` (from 0) of a game may spend under the allocation `alloc`: `remaining`
    of the game's `budget` are left, `state` is the decision's visible state and `gap` the difference between the
    probabilities of the network's two most likely legal actions (1 with one legal action)."""
    expected = alloc["expected_decisions_by_deck"].get(state["back"], alloc["expected_decisions"])
    share = 1.0 / max(expected - decision, 1.0)
    k = alloc["kind"]
    if k == "equal":
        return remaining * share
    if k == "quota":
        return min(remaining, remaining * share * alloc["weights"][kind(state)])
    if gap >= alloc["gap"]:
        return 0.0
    free = remaining if state["ante"] >= alloc["late_ante"] else max(remaining - alloc["reserve"] * budget, 0.0)
    return min(free, free * share * alloc["boost"])
