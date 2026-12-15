"""Spot checks of AnteZero's mask of joker reorders (`reorder_mask`) during an evaluation with the mask on.

A twin of the evaluation's environment, with the mask off and recording its script, takes the same actions as the
game. The mask only hides the joker reorder (action 140), so both play the same game, with one difference in steps:
where the mask leaves a single plain action, the game's environment takes it by itself (AnteZero's `auto_advance`),
while the twin, still offered the reorder, stops at a decision; the twin then takes that action too (an `auto_steps`
step). A decision of the twin is masked where it offers the reorder and the game does not, which gives the masked
share of the decisions (those of the game played with the mask off) exactly.

At the first masked decision of a game and every `CHECK_EVERY`-th after it, the twin's script is replayed into copies
of the game (`StartPool`), each copy reorders its jokers (the identity order, and `ORDERS` random ones) and takes the
action the agent chose there, and the outcomes must be the same: the game state with its jokers in card-id order
(`sort_id`), random streams included, and the step's info. A joker sale sells the same joker wherever the reorder put
it. This is the property AnteZero's own test walks at random (`sim/tests/reorder_mask.rs`), checked on the states the
network reaches. The orders are drawn from a generator keyed by the opening and the decision, so a check repeats.

Anything the check finds is recorded on the game; nothing it does changes the game played. A failure of the check
itself (the replay not reproducing the twin, an exception) is recorded as such and ends the checks of that game.
"""
import json
import random

import numpy as np

REORDER = 140                   # the joker reorder (`ACT_REORDER_JOKERS`)
SELL_JOKER = range(41, 61)      # sell joker i
MAX_PICKS = 5                   # the most jokers one reorder places
CHECK_EVERY = 40
ORDERS = 4
MAX_FINDINGS = 10               # findings kept per game (all are counted)
MAX_AUTO_STEPS = 64             # AnteZero's bound on the steps `auto_advance` takes at once


def _canonical(game) -> dict:
    st = json.loads(game.state_json())
    if isinstance(st.get("jokers"), list):
        st["jokers"] = sorted(st["jokers"], key=lambda j: j["sort_id"])
    return st


def _joker_ids(game) -> list:
    return [j["sort_id"] for j in json.loads(game.state_json()).get("jokers") or []]


def _info_key(info) -> str:
    return json.dumps(info, sort_keys=True, default=str)


class MaskCheck:
    """The checks of one game at a time: `reset` at its start, `decide` before each action, `summary` at its end."""

    def __init__(self, options: dict, dims, stake: int):
        import antezero_sim

        self._az = antezero_sim
        self._options = {**options, "reorder_mask": False}
        self._dims, self._stake = dims, stake
        self.twin = antezero_sim.BalatroCoreEnv(**self._options, record=True)
        self.rows = self._buffers()

    def _buffers(self):
        o, s, m, v, h = self._dims
        return (np.zeros(o, np.float32), np.zeros(s, np.float32), np.zeros(m, np.uint8), np.zeros((v, 3), np.int32),
                np.zeros(h, np.int32))

    def reset(self, deck: str, seed: str, key: str):
        """A new game: the opening (deck, seed); `key` (the opening id) keys the random joker orders."""
        self.key = key
        self.decisions = self.masked = self.checked = self.auto_steps = 0
        self.findings, self.found, self.broken = [], 0, None
        try:
            self.twin.set_deck(deck, self._stake)
            self.twin.reset_into(None, seed, *self.rows)
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException as e:   # noqa: BLE001 -- Rust panics arrive as PyO3's PanicException
            self._break(f"{type(e).__name__}: {e}")

    def decide(self, mask, action: int, picks: list):
        """The game is at a decision with legal actions `mask` and takes `action` with `picks` next."""
        if self.broken:
            return
        try:
            for _ in range(MAX_AUTO_STEPS):
                if self._same_off_reorder(mask):
                    break
                forced = self._forced()
                if forced is None:
                    self._break("the twin's legal actions differ from the game's off the reorder")
                    return
                self.auto_steps += 1
                if not self._decide(forced, [], masked=True, auto=True):
                    return
            else:
                self._break(f"the twin did not reach the game's decision in {MAX_AUTO_STEPS} steps")
                return
            self._decide(int(action), list(picks), masked=bool(self.rows[2][REORDER] and not mask[REORDER]),
                         auto=False)
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException as e:   # noqa: BLE001 -- Rust panics arrive as PyO3's PanicException
            self._break(f"{type(e).__name__}: {e}")

    def _same_off_reorder(self, mask) -> bool:
        twin_mask = self.rows[2]
        return (np.array_equal(mask[:REORDER], twin_mask[:REORDER])
                and np.array_equal(mask[REORDER + 1:], twin_mask[REORDER + 1:]))

    def _forced(self):
        """The action the game's environment may have taken by itself at the twin's decision: the one action the twin
        offers besides the reorder, which the mask hid there; None where the twin offers anything else."""
        legal = np.flatnonzero(self.rows[2])
        if len(legal) == 2 and legal[1] == REORDER:
            return int(legal[0])
        return None

    def _decide(self, action: int, picks: list, masked: bool, auto: bool) -> bool:
        """The twin takes `action` with `picks` at its decision (`auto`: a step the game took by itself), after the
        spot check where the decision is masked and due; False where the checks of the game stopped. An action the
        game refuses (`illegal`) the twin refuses too: it changes neither, and a divergence shows at the next decision.
        A step the game took by itself the twin must take."""
        if masked:
            self.masked += 1
            if (self.masked - 1) % CHECK_EVERY == 0:
                self._check(action, picks, auto)
                if self.broken:
                    return False
        self.decisions += 1
        if self.twin.step_into(action, picks, *self.rows)["illegal"] and auto:
            self._break(f"the twin cannot take the step {action} the game took by itself")
            return False
        return True

    def _break(self, why: str):
        self.broken = {"decision": self.decisions, "message": why}

    def _copy(self, pool, point):
        env = self._az.BalatroCoreEnv(**self._options)
        rows = self._buffers()
        env.set_start(pool, point, False)
        env.reset_into(None, "CHECK", *rows)
        return env, rows

    def _check(self, action: int, picks: list, auto: bool):
        lines = [ln for ln in self.twin.script().splitlines() if ln.split("#", 1)[0].strip()]
        pool = self._az.StartPool()
        [point] = pool.add(self.twin.script(), [len(lines) - 1])
        twin_game = self.twin.game()
        ids = _joker_ids(twin_game)
        rng = random.Random(f"{self.key}/{self.decisions}")
        n = len(ids)
        orders = [list(range(n))] + [rng.sample(range(n), n) for _ in range(ORDERS)]
        # At a step the game took by itself (`auto`) the action is the one other action offered and needs no picks, so
        # the reorder's own step takes it too (`auto_advance`): the reorder's step info is the action's.
        outcomes = []
        for i, order in enumerate(orders):
            env, rows = self._copy(pool, point)
            if i == 0 and not (np.array_equal(rows[0], self.rows[0]) and np.array_equal(rows[2], self.rows[2])
                               and _canonical(env.game()) == _canonical(twin_game)):
                self._break("the replayed script does not reproduce the twin")
                return
            info = env.step_into(REORDER, order, *rows)
            if info["illegal"]:
                self._find(action, picks, order, "the reorder is not legal", [])
                return
            if not auto:
                a = action
                if action in SELL_JOKER:
                    a = SELL_JOKER[0] + _joker_ids(env.game()).index(ids[action - SELL_JOKER[0]])
                info = env.step_into(a, picks, *rows)
            outcomes.append((_info_key(info), _canonical(env.game())))
        self.checked += 1
        want_info, want = outcomes[0]
        for order, (info, got) in zip(orders[1:], outcomes[1:]):
            if info != want_info or got != want:
                keys = sorted(k for k in set(got) | set(want) if got.get(k) != want.get(k))
                self._find(action, picks, order, "the order changes the next step" + ("" if info == want_info else
                                                                                      " (its info too)"), keys)
                return

    def _find(self, action, picks, order, what, keys):
        self.found += 1
        if len(self.findings) < MAX_FINDINGS:
            self.findings.append({"decision": self.decisions, "action": [int(action), *map(int, picks)],
                                  "order": order, "what": what, "differing_keys": keys[:8]})

    def summary(self) -> dict:
        """The record's `reorder_mask_check`: the twin's decisions, masked ones, the steps the game took by itself
        (`auto_steps`, each a masked decision), checks made, counterexamples found (the first few in full) and why
        the checks of the game stopped early, if they did."""
        return {"decisions": self.decisions, "masked": self.masked, "auto_steps": self.auto_steps,
                "checked": self.checked, "counterexamples": self.found, "findings": self.findings,
                "broken": self.broken}


def recheck(rec, env_factory=None) -> dict:
    """The record's `reorder_mask_check` redone from its opening and actions under its settings, as this version of
    the checks gives it. The checks see only the actions, so an evaluation's games can be checked again without its
    network. A game that ended in an environment fault is reported as stopped: its record lacks the action of the
    failed step, which the evaluation's checks saw."""
    from . import records
    from .simenv import EvalSettings, SimEnv

    env_factory = env_factory or SimEnv
    settings = EvalSettings.from_record(rec)
    check = env_factory.mask_check(settings)
    if check is None:
        raise ValueError(f"{rec['opening']['id']} was played without the reorder mask")
    o = rec["opening"]
    rows = check._buffers()
    check.reset(o["deck"], o["seed"], o["id"])
    try:
        env = env_factory(settings)
        env.reset(o["deck"], o["seed"], rows)
        for a, *picks in rec["actions"]:
            check.decide(rows[2], a, picks)
            info = env.step(a, picks, rows)
            if info["illegal"] or info["terminated"]:
                break
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException as e:   # noqa: BLE001 -- Rust panics arrive as PyO3's PanicException
        if not check.broken:
            check._break(f"the game's environment failed: {type(e).__name__}: {e}")
    if rec.get("ending") == records.ENV_FAULT and not check.broken:
        check._break("the game ended in an environment fault; the record lacks the failed step's action")
    return check.summary()
