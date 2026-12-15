"""Spot checks of AnteZero's mask of joker reorders (`reorder_mask`) during an evaluation with the mask on.

A twin of the evaluation's environment, with the mask off and recording its script, takes the same actions as the
game. The mask only hides the joker reorder (action 140), so both play the same game; a decision is masked where the
twin offers the reorder and the game does not, which gives the masked share of the decisions exactly.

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
        self.decisions = self.masked = self.checked = 0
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
            twin_mask = self.rows[2]
            if not (np.array_equal(mask[:REORDER], twin_mask[:REORDER])
                    and np.array_equal(mask[REORDER + 1:], twin_mask[REORDER + 1:])):
                self._break("the twin's legal actions differ from the game's off the reorder")
                return
            if twin_mask[REORDER] and not mask[REORDER]:
                self.masked += 1
                if (self.masked - 1) % CHECK_EVERY == 0:
                    self._check(action, list(picks))
            self.decisions += 1
            self.twin.step_into(int(action), list(picks), *self.rows)
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException as e:   # noqa: BLE001 -- Rust panics arrive as PyO3's PanicException
            self._break(f"{type(e).__name__}: {e}")

    def _break(self, why: str):
        self.broken = {"decision": self.decisions, "message": why}

    def _copy(self, pool, point):
        env = self._az.BalatroCoreEnv(**self._options)
        rows = self._buffers()
        env.set_start(pool, point, False)
        env.reset_into(None, "CHECK", *rows)
        return env, rows

    def _check(self, action: int, picks: list):
        lines = [ln for ln in self.twin.script().splitlines() if ln.split("#", 1)[0].strip()]
        pool = self._az.StartPool()
        [point] = pool.add(self.twin.script(), [len(lines) - 1])
        twin_game = self.twin.game()
        ids = _joker_ids(twin_game)
        rng = random.Random(f"{self.key}/{self.decisions}")
        n = len(ids)
        orders = [list(range(n))] + [rng.sample(range(n), n) for _ in range(ORDERS)]
        outcomes = []
        for i, order in enumerate(orders):
            env, rows = self._copy(pool, point)
            if i == 0 and not (np.array_equal(rows[0], self.rows[0]) and np.array_equal(rows[2], self.rows[2])
                               and _canonical(env.game()) == _canonical(twin_game)):
                self._break("the replayed script does not reproduce the twin")
                return
            if env.step_into(REORDER, order, *rows)["illegal"]:
                self._find(action, picks, order, "the reorder is not legal", [])
                return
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
        """The record's `reorder_mask_check`: decisions followed, masked ones, checks made, counterexamples found
        (the first few in full) and why the checks of the game stopped early, if they did."""
        return {"decisions": self.decisions, "masked": self.masked, "checked": self.checked,
                "counterexamples": self.found, "findings": self.findings, "broken": self.broken}
