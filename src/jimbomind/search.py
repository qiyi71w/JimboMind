"""The inference aids, on positions the agent samples itself (`jimbomind.inference` configures them).

Everything here runs in the agent process, for one decision of one game, from that decision's inputs alone: the
visible state, the network observation and legal actions, the network's first forward, and the agent's own state of
the game (`GameState`: its `skeleton.History` and its random numbers, both new at the game's BEGIN). A world is the
decision's skeleton (`skeleton.skeleton`) with its hidden parts drawn from the agent's random numbers
(`skeleton.fill`), started in a wrapper environment of the agent's own and kept only if it shows exactly the
decision's observation and legal actions. The environment's game is never copied.

- `lookahead` (in-round determinized lookahead): the network's most likely legal actions, the greedy one first, are
  each taken in the same sampled worlds and played on greedily by the shared network until the round ends (a blind
  is beaten or the game is over) or `rollout_actions` run out; a line is worth the rewards it collected plus the
  network's value of where it stopped. The candidate with the best mean beats the greedy action only by more than
  `margin`.
- `joker_order` (the joker-order solver): where the network plays a hand, or reorders its jokers, and a reorder is
  legal, the play the network makes (or, after its reorder, the play it ranks first) is scored in a sampled world
  under the current joker order, the network's own order and every order a reorder can make, `max_scorings` scorings
  at most (orders drawn from the agent's random numbers when there are more). The best order is taken only if it
  scores more than the network's own choice.
Every computation of an aid goes through the counting primitives of the request (`budget.Primitives`), charged to
the game: shared-network forwards at 1 unit a sample (`forward`; card picks for a candidate action included), and
simulator calls (`simulate`), each paid before it runs: decoding the decision into its skeleton (1), each draw of a
world's hidden parts, the world started in the draw that keeps what the game allows (1 a draw, a draw made again
included), each action taken in a world (1), and in the solver, for each joker order, the reorder action (1) and the
play scored after it (1). An aid spends at most the allowance its decision got (`Decision.allow`); once the game's
budget cannot pay a call, the primitive refuses it and the decision keeps the greedy action
(`budget.with_fallback`).

Both aids are generators that yield their shared-network forwards as requests (`Forward`) instead of running them:
the aids of all the decisions in one request advance together, and `serve` runs what they ask in one round as one
forward over all their samples, each charged to its own game. The work of a decision and the order of its calls are
the same as one at a time; what the batch changes is only the floating-point rounding of each forward, which can
depend on the other samples beside it (as the pure model's first forward of a request already does). With one
decision per request (`--per-decision`), every forward holds that decision's samples alone.
"""
import itertools
import math
from dataclasses import dataclass

import numpy as np

from . import budget, protocol, skeleton

REORDER = skeleton.REORDER_JOKERS
# Plays: any cards, or one of the eleven declared hands.
PLAYS = (0, *range(141, 152))
# The wrapper's actions that take cards, in verb order (the rows of the card-pick specs).
VERB_ACTIONS = (0, 1, *range(71, 81), *range(32, 40), REORDER, *range(141, 152))
_EPS = 1e-9
_REDRAW = object()   # a world's draw changed what the game allows: draw again


def search_env(reorder_mask: bool):
    """The agent's own wrapper environment that worlds start in: the evaluation's settings (face-down cards hidden,
    the game's own softlocks kept, stop at the win) and action layer, with AnteZero's training rewards (blinds beaten,
    the win's log10 chips, skipped blinds paid when the next is beaten), which the network's values estimate."""
    import antezero_sim

    return antezero_sim.BalatroCoreEnv(max_steps=1_000_000, endless_ante=8, disable_softlocks=False,
                                       obs_hide_face_down=True, reorder_mask=reorder_mask, reward_win_log=True,
                                       reward_skip_deferred=True)


class GameState:
    """The agent's own state of one game: its History, its random numbers (seeded from the BEGIN's agent seed) and
    how many decisions it has made. Made anew at every BEGIN."""

    def __init__(self, agent_seed: int):
        self.history = skeleton.History()
        self.rng = np.random.default_rng(agent_seed)
        self.decisions = 0


@dataclass
class World:
    env: object    # the world's wrapper environment, at the decision
    rows: list     # its observation, selection observation, mask, card-pick specs and hand context


def _row(action, picks=()):
    out = np.full(1 + protocol.MAX_PICKS, -1, np.int32)
    out[0] = action
    out[1:1 + len(picks)] = picks
    return out


def _picks(row):
    out = []
    for p in row[1:]:
        if p < 0:
            break
        out.append(int(p))
    return out


def _forward(net, rows, actions=None):
    """The network on the decisions `rows` (each a tuple of the five arrays), stacked."""
    return net(*(np.stack([r[k] for r in rows]) for k in range(5)), actions=actions)


class Forward:
    """An aid's request: a forward of the shared network over `rows` (each a tuple of the five arrays) for the game
    in `slot`, taking `actions[k]` for row k, or each row's most likely legal action when `actions` is None."""

    __slots__ = ("slot", "rows", "actions")

    def __init__(self, slot, rows, actions=None):
        self.slot, self.rows, self.actions = slot, rows, actions


def serve(prims, net):
    """How the aids of one request get their forwards (`budget.with_fallback`'s `run`): the `Forward`s pending in a
    round, all in one forward of the shared network `net` through `prims`, each sample charged to its game; the
    results, one (action rows, log-probabilities, values) per request. A game that cannot pay for its samples is
    refused before anything runs (`budget.BudgetExhausted`)."""
    def run(requests):
        rows = [r for q in requests for r in q.rows]
        actions = None
        if any(q.actions is not None for q in requests):
            # -1: the row's most likely legal action, as with no actions given.
            actions = np.concatenate([np.full(len(q.rows), -1, np.int64) if q.actions is None
                                      else np.asarray(q.actions, np.int64) for q in requests])
        out = prims.forward([q.slot for q in requests for _ in q.rows], _forward, net, rows, actions)
        results, k = [], 0
        for q in requests:
            n = len(q.rows)
            results.append(tuple(x[k:k + n] for x in out))
            k += n
        return results

    return run


class Decision:
    """One decision of one game as the aids see it. `rows`: its five input arrays; `greedy`, `logp`: the pure model's
    action row and the log-probabilities of the legal actions from the decision's first forward; `game`: the agent's
    `GameState`; `prims`, `slot`: the request's counting primitives and the game's slot; `env`: the agent's search
    environment; `allow`: the units the decision may spend."""

    def __init__(self, slot, state, rows, greedy, logp, game, prims, env, allow):
        self.slot, self.state, self.rows = slot, state, rows
        self.greedy, self.logp, self.game = greedy, logp, game
        self.prims, self.env, self.allow = prims, env, allow
        self._start = prims.remaining(slot)
        self._skeleton = None

    def left(self) -> float:
        """What the decision may still spend of its allowance."""
        return self.allow - (self._start - self.prims.remaining(self.slot))

    def affords(self, units) -> bool:
        """Whether `units` more stay within the decision's allowance."""
        return units <= self.left() + _EPS

    def forward(self, rows, actions=None):
        """A forward of the shared network over `rows`, each sample charged to the game: yields the request (`serve`
        runs it) and returns its result; use as `yield from d.forward(...)`."""
        return (yield Forward(self.slot, rows, actions))

    def simulate(self, fn, *args, calls, **kwargs):
        """`calls` simulator calls for the game, running `fn(*args, **kwargs)`."""
        return self.prims.simulate(self.slot, fn, *args, calls=calls, **kwargs)

    def world(self):
        """A world drawn for the decision, or None if the drawn one does not show the decision's inputs or the
        allowance cannot pay another draw. Decoding the decision (once) and each draw count a simulator call; a draw
        that changes what the game allows is drawn again (`skeleton.fill`), DecodeError after `MAX_REDRAWS` more."""
        if self._skeleton is None:
            h = self.game.history
            self._skeleton = self.simulate(skeleton.skeleton, self.state, self.rows[0], rng=self.game.rng,
                                           face_down_jokers=h.face_down_jokers(self.state), sold=h.sold, calls=1)
        for _ in range(skeleton.MAX_REDRAWS + 1):
            if not self.affords(budget.SIMULATOR_CALL_UNITS):
                return None
            w = self.simulate(self._draw_world, calls=1)
            if w is not _REDRAW:
                return w
        raise skeleton.DecodeError(f"no draw in {skeleton.MAX_REDRAWS + 1} kept the operations the game allows")

    def _draw_world(self):
        filled = skeleton.draw(self._skeleton, self.state["available"], self.game.rng)
        if filled is None:
            return _REDRAW
        rows = [np.zeros_like(r) for r in self.rows]
        self.env.reset_game_into(filled, *rows, jokers_reordered=self.game.history.jokers_reordered)
        if not all(np.array_equal(a, b) for a, b in zip(rows, self.rows)):
            return None
        return World(self.env.clone(), rows)


class _Line:
    """A candidate action taken in one world, then played on: the return so far, the value of the line once the
    network has looked at where it is, and whether it goes on."""

    __slots__ = ("world", "env", "rows", "next", "ret", "value", "open", "round_over")

    def __init__(self, world, row):
        self.world, self.next = world, row
        self.env = self.rows = None
        self.ret, self.value, self.open, self.round_over = 0.0, math.nan, True, False


def _first_steps(lines):
    for x in lines:
        x.env, x.rows = x.world.env.clone(), [r.copy() for r in x.world.rows]
        if not _step(x):
            x.value = -math.inf


def _steps(lines):
    for x in lines:
        _step(x)


def _step(x) -> bool:
    """Takes the line's next action; False if the rules refuse it (the line stops where it was)."""
    info = x.env.step_into(int(x.next[0]), _picks(x.next), *x.rows)
    if info["illegal"]:
        x.open = False
        return False
    x.ret += float(info["reward"])
    if info["terminated"] or info["truncated"]:
        x.open, x.value = False, x.ret
    elif info["blinds"] > 0:
        x.round_over = True
    return True


def lookahead(d: Decision, cfg: dict):
    """In-round determinized lookahead, a generator of the decision's forwards (`Forward`): returns another action row
    for the decision, or None to keep the greedy one."""
    legal = np.flatnonzero(d.rows[2])
    greedy = int(d.greedy[0])
    ranked = legal[np.argsort(-d.logp[legal], kind="stable")]
    acts = [greedy, *[int(a) for a in ranked if a != greedy][:cfg["candidates"] - 1]]
    if len(acts) < 2:
        return None
    picked = [a for a in acts[1:] if a in VERB_ACTIONS]
    n_worlds = min(cfg["worlds"], int((d.left() - len(picked)) // (len(acts) * cfg["rollout_units"])))
    if n_worlds < cfg["min_worlds"] or not d.affords(len(picked) + (2 + n_worlds) * budget.SIMULATOR_CALL_UNITS):
        return None
    rows = {greedy: d.greedy}
    if picked:
        rows.update(zip(picked, (yield from d.forward([d.rows] * len(picked), np.array(picked)))[0]))
    worlds = [w for w in (d.world() for _ in range(n_worlds)) if w is not None]
    if not worlds:
        return None
    lines = [_Line(w, rows.get(a, _row(a))) for w in worlds for a in acts]
    if not d.affords(len(lines) * budget.SIMULATOR_CALL_UNITS):
        return None
    d.simulate(_first_steps, lines, calls=len(lines))
    for t in range(cfg["rollout_actions"] + 1):
        live = [x for x in lines if x.open]
        if not live or not d.affords(len(live)):
            break
        nxt, _, values = yield from d.forward([tuple(x.rows) for x in live])
        for x, row, v in zip(live, nxt, values):
            x.value = x.ret + float(v)
            x.next = row
            x.open = not x.round_over and t < cfg["rollout_actions"]
        going = [x for x in live if x.open]
        if going:
            if not d.affords(len(going) * budget.SIMULATOR_CALL_UNITS):
                break
            d.simulate(_steps, going, calls=len(going))
    values = np.array([x.value for x in lines]).reshape(len(worlds), len(acts))
    valued = ~np.isnan(values).any(1)    # worlds in which every candidate's line was valued
    if not valued.any():
        return None
    mean = values[valued].mean(0)
    best = int(np.argmax(mean))
    if best and mean[best] > mean[0] + cfg["margin"]:
        return rows.get(acts[best], _row(acts[best]))
    return None


class _Orders:
    """The reorders (picks: jokers moved to the front, in order) of `n` jokers with `m` picks that the solver scores:
    all of them if there are at most `room`, else `room` distinct ones drawn from the agent's random numbers. Made on
    first use, inside the first scoring call."""

    def __init__(self, n, m, room, rng):
        self.n, self.m, self.rng = n, m, rng
        self.count = min(math.perm(n, m), room)
        self.orders = None

    def make(self):
        if self.orders is None:
            total = math.perm(self.n, self.m)
            if total <= self.count:
                self.orders = list(itertools.permutations(range(self.n), self.m))
            else:
                # Distinct draws, as many as needed: a draw of `count` among all orders, or of whole permutations.
                if total <= 50_000:
                    every = list(itertools.permutations(range(self.n), self.m))
                    self.orders = [every[i] for i in sorted(self.rng.choice(total, self.count, replace=False))]
                else:
                    seen = {}
                    while len(seen) < self.count:
                        draws = self.rng.permuted(np.tile(np.arange(self.n), (self.count, 1)), axis=1)[:, :self.m]
                        for d in map(tuple, draws.tolist()):
                            if len(seen) < self.count:
                                seen.setdefault(d, None)
                    self.orders = list(seen)
        return self.orders


def _score(world, play, ref, orders: _Orders):
    """The score of `play` (an action row) in `world` under the current joker order (None), the orders of `ref` and
    each of `orders`; -inf where the rules refuse it."""
    a, picks = int(play[0]), _picks(play)
    scratch = [r.copy() for r in world.rows]
    out = []
    for order in (*ref, *orders.make()):
        env = world.env.clone()
        if order is not None and env.step_into(REORDER, list(order), *scratch)["illegal"]:
            out.append(-math.inf)
            continue
        info = env.step_into(a, picks, *scratch)
        out.append(-math.inf if info["illegal"] else float(info["hand_score"]))
    return np.array(out)


def joker_order(d: Decision, cfg: dict):
    """The joker-order solver, a generator of the decision's forwards (`Forward`): returns a reorder row for the
    decision, or None to keep the network's choice."""
    s, mask = d.state, d.rows[2]
    jokers = s["jokers"]
    if (s["state"] != "SELECTING_HAND" or not mask[REORDER] or len(jokers) < 2
            or any(c.get("facing") == "back" for c in jokers)):
        return None
    greedy = int(d.greedy[0])
    own = None
    if greedy == REORDER:
        own = tuple(_picks(d.greedy))
        plays = [a for a in PLAYS if mask[a]]
        if not plays or not d.affords(1):
            return None
        play = (yield from d.forward([d.rows], np.array([max(plays, key=lambda a: d.logp[a])])))[0][0]
    elif greedy in PLAYS:
        play = d.greedy
    else:
        return None
    lo, hi, _ = (int(x) for x in d.rows[3][VERB_ACTIONS.index(REORDER)])
    m = min(hi, len(jokers))
    if m < max(lo, 1):
        return None
    ref = [None] if own is None else [None, own]
    orders = _Orders(len(jokers), m, cfg["max_scorings"] - len(ref), d.game.rng)
    scorings = len(ref) + orders.count
    calls = 2 * scorings - 1    # a play scored under each order, after a reorder under all but the current one
    n_worlds = max(1, min(cfg["worlds"], cfg["max_scorings"] // scorings))
    if not orders.count or not d.affords((2 + n_worlds * (1 + calls)) * budget.SIMULATOR_CALL_UNITS):
        return None
    scores = np.zeros(scorings)
    for _ in range(n_worlds):
        w = d.world()
        if w is None:
            return None
        scores += d.simulate(_score, w, play, ref, orders, calls=calls)
    k = int(np.argmax(scores[len(ref):]))
    if scores[len(ref) + k] > scores[len(ref) - 1]:
        return _row(REORDER, orders.orders[k])
    return None
