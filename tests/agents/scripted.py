"""Test agents served over the real protocol, as separate processes.

    python scripted.py first-legal          # the first legal action, no card picks
    python scripted.py illegal              # an action the mask forbids
    python scripted.py exit-after-one       # answers one ACT, then exits
    python scripted.py spend-then-exit MS   # first legal, 1 metered unit and MS ms outside the primitives, then exits
    python scripted.py random-legal         # uniform over playable legal actions, seeded per game (real simulator)
    python scripted.py visible-hash         # a playable legal action chosen by a hash of the visible state
    python scripted.py budgeted UNITS COST  # first legal as its pure model; its aid spends COST samples on the second
    python scripted.py slow MS              # first legal; slow outside the primitives on decision 2, inside on 3
    python scripted.py spy LOG random-legal # random-legal, logging argv, environment, cwd and every byte received
    python scripted.py stall                # says HELLO, then stops reading its input
    python scripted.py raw MODE             # answers every ACT with a broken reply: odd, short or overspend
    python scripted.py aided CONFIG_JSON    # the aided agent (jimbomind.agent) on a stand-in network (FakeNet)
"""
import hashlib
import json
import os
import sys
import time

import numpy as np

from jimbomind import budget, inference, protocol, search
from jimbomind.agent import AidedPolicy

MAX_PICKS = protocol.MAX_PICKS
# The selection verbs of AnteZero's lean actions, in verb order: play, discard, ten uses, eight pack picks, the joker
# reorder and eleven declared hands.
VERB_ACTIONS = [0, 1, *range(71, 81), *range(32, 40), 140, *range(141, 152)]
VERB_OF = {a: v for v, a in enumerate(VERB_ACTIONS)}


def first_legal(mask):
    out = np.full((len(mask), 1 + MAX_PICKS), -1, np.int32)
    out[:, 0] = mask.argmax(1)
    return out


class FirstLegal:
    def identity(self):
        return {"agent": {"kind": "test-first-legal"}, "device": "cpu"}

    def begin(self, slot, agent_seed):
        pass

    def act(self, slots, obs, sel, mask, specs, hctx, visible, prims):
        return first_legal(mask)


class Illegal(FirstLegal):
    def act(self, slots, obs, sel, mask, specs, hctx, visible, prims):
        out = first_legal(mask)
        out[:, 0] = mask.argmin(1)
        return out


class ExitAfterOne(FirstLegal):
    def __init__(self):
        self.n = 0

    def act(self, slots, obs, sel, mask, specs, hctx, visible, prims):
        self.n += 1
        if self.n > 1:
            os._exit(3)
        return first_legal(mask)


class SpendThenExit(FirstLegal):
    """Answers its first ACT with the first legal action, one metered network sample (1 unit) and `ms` milliseconds
    outside the primitives for each decision; exits on the next ACT."""

    def __init__(self, ms):
        self.seconds, self.n = float(ms) / 1000, 0

    def identity(self):
        return {"agent": {"kind": "test-spend-then-exit", "budget": 10}, "device": "cpu"}

    def act(self, slots, obs, sel, mask, specs, hctx, visible, prims):
        self.n += 1
        if self.n > 1:
            os._exit(3)
        out = prims.forward(slots, first_legal, mask)
        for s in slots.tolist():
            prims.forward([s], lambda: None)
            with prims.decision(s):
                time.sleep(self.seconds)
        return out


class Budgeted(FirstLegal):
    """Its pure model takes the first legal action (one forward per decision, the free one); its aid spends `cost`
    more shared-network samples per decision to take the second legal action instead. `units` per game."""

    def __init__(self, units, cost):
        self.units, self.cost = float(units), int(cost)

    def identity(self):
        return {"agent": {"kind": "test-budgeted", "budget": self.units}, "device": "cpu"}

    def act(self, slots, obs, sel, mask, specs, hctx, visible, prims):
        greedy = prims.forward(slots, first_legal, mask)

        def aid(i, s):
            prims.forward([s] * self.cost, lambda: None)
            row = greedy[i].copy()
            row[0] = np.flatnonzero(mask[i])[1]
            return row

        return budget.with_fallback(greedy, slots, prims, aid)


class Slow(FirstLegal):
    """First legal. In games of even slots, the game's second decision spends `ms` milliseconds outside the
    primitives (in its decision block), the third the same time inside a primitive."""

    def __init__(self, ms):
        self.seconds, self.n = float(ms) / 1000, {}

    def identity(self):
        return {"agent": {"kind": "test-slow", "budget": 10}, "device": "cpu"}

    def begin(self, slot, agent_seed):
        self.n[slot] = 0

    def act(self, slots, obs, sel, mask, specs, hctx, visible, prims):
        out = prims.forward(slots, first_legal, mask)
        for s in slots.tolist():
            self.n[s] += 1
            if s % 2:
                continue
            with prims.decision(s):
                if self.n[s] == 2:
                    time.sleep(self.seconds)
                elif self.n[s] == 3:
                    prims.forward([s], time.sleep, self.seconds)
        return out


class RandomLegal:
    """Uniform over the legal actions, each with its fewest cards (taken from the cards that can be picked first);
    declared hands and the joker reorder, whose cards must fit together, only when nothing else is legal. An
    action can still be refused (a boss rule), which ends that game as an agent fault."""

    def __init__(self):
        self.rng = {}

    def identity(self):
        return {"agent": {"kind": "test-random-legal"}, "device": "cpu"}

    def begin(self, slot, agent_seed):
        self.rng[slot] = np.random.default_rng(agent_seed)

    def act(self, slots, obs, sel, mask, specs, hctx, visible, prims):
        out = np.full((len(slots), 1 + MAX_PICKS), -1, np.int32)
        for i, s in enumerate(slots):
            choices = playable(mask[i], specs[i])
            a, picks = choices[self.rng[int(s)].integers(len(choices))]
            out[i, 0] = a
            out[i, 1:1 + len(picks)] = picks
        return out


def playable(mask, specs):
    """The legal actions with their fewest cards; declared hands and the reorder only when nothing else is legal."""
    choices = []
    for a in np.flatnonzero(mask):
        v = VERB_OF.get(int(a))
        if v is None:
            choices.append((int(a), []))
            continue
        lo, hi, first = (int(x) for x in specs[v])
        cards = [c for c in range(32) if first >> c & 1][:lo]
        if a < 140 and len(cards) == lo and hi >= lo:
            choices.append((int(a), cards))
    return choices or [(int(np.flatnonzero(mask)[0]), [])]


class VisibleHash(RandomLegal):
    """A playable legal action chosen by the SHA-256 of the decision's visible state."""

    def act(self, slots, obs, sel, mask, specs, hctx, visible, prims):
        out = np.full((len(slots), 1 + MAX_PICKS), -1, np.int32)
        for i in range(len(slots)):
            choices = playable(mask[i], specs[i])
            a, picks = choices[int(hashlib.sha256(visible[i]).hexdigest(), 16) % len(choices)]
            out[i, 0] = a
            out[i, 1:1 + len(picks)] = picks
        return out


def fewest_cards(a, specs):
    """The fewest cards action `a` takes, from those that can be picked first."""
    v = VERB_OF.get(int(a))
    if v is None:
        return []
    lo, _, first = (int(x) for x in specs[v])
    return [c for c in range(32) if first >> c & 1][:max(lo, 0)]


class FakeNet:
    """A stand-in for the shared network with its interface (`jimbomind.agent.GreedyPolicy.forward`), a fixed
    function of each decision's rows: the playable actions ranked by the observation, their fewest cards, and a
    value read off the observation."""

    def __call__(self, obs, sel, mask, specs, hctx, actions=None):
        n = len(obs)
        rows = np.full((n, 1 + MAX_PICKS), -1, np.int32)
        logp = np.full(mask.shape, -1e9, np.float32)
        values = np.zeros(n, np.float32)
        for i in range(n):
            acts = np.array(sorted(a for a, _ in playable(mask[i], specs[i])))
            score = 3 * np.cos(acts * 0.7 + float(obs[i, :64].sum()) * 0.01)
            logp[i, acts] = score - np.log(np.exp(score).sum())
            a = int(acts[np.argmax(score)]) if actions is None or actions[i] < 0 else int(actions[i])
            picks = fewest_cards(a, specs[i])
            rows[i, 0] = a
            rows[i, 1:1 + len(picks)] = picks
            values[i] = float(obs[i, :256].sum()) * 1e-3
        return rows, logp, values


class FakeAided(AidedPolicy):
    """The aided agent with its inference configuration, on `FakeNet`."""

    def __init__(self, config):
        self.cfg = inference.normalize(json.loads(config) if isinstance(config, str) else config)
        self._identity = {"agent": {"kind": "test-aided", "budget": self.cfg["budget"], "inference": self.cfg},
                          "device": "cpu"}
        self.forward = FakeNet()
        self.env = search.search_env(self.cfg["reorder_mask"])
        self.games = {}


def raw(mode):
    """Says HELLO, then answers every ACT with a broken REPLY: `odd` (7 bytes), `short` (the actions without the
    usage, 4-byte aligned) or `overspend` (a well-formed reply claiming each decision's first forward and 99 units)."""
    ch = protocol.Channel(0, 1)
    protocol.send_hello(ch, {"agent": {"kind": f"test-raw-{mode}"}, "device": "cpu"})
    while True:
        try:
            kind, body = ch.recv()
        except protocol.ProtocolError:
            return
        if kind == protocol.QUIT:
            return
        if kind != protocol.ACT:
            continue
        mask = protocol.decode_act(body)[3]
        actions, usage = first_legal(mask), np.zeros((len(mask), len(budget.USAGE)))
        if mode == "odd":
            ch.send(protocol.REPLY, b"\0" * 7)
        elif mode == "short":
            ch.send(protocol.REPLY, actions)
        else:
            usage[:, budget.USAGE.index("first_forward")] = 1
            usage[:, budget.USAGE.index("units")] = 99
            protocol.send_reply(ch, actions, usage)


def spy(log):
    """Logs what the process was started with, then every frame it receives, byte for byte."""
    with open(log, "w") as f:
        f.write(json.dumps({"argv": sys.argv, "env": dict(os.environ), "cwd": os.getcwd()}) + "\n")
    recv = protocol.Channel.recv

    def logged(self, timeout=None):
        kind, body = recv(self, timeout)
        with open(log, "a") as f:
            f.write(json.dumps({"kind": kind.decode(), "body": bytes(body).hex()}) + "\n")
        return kind, body

    protocol.Channel.recv = logged


POLICIES = {"first-legal": FirstLegal, "illegal": Illegal, "exit-after-one": ExitAfterOne,
            "spend-then-exit": SpendThenExit, "random-legal": RandomLegal, "visible-hash": VisibleHash,
            "budgeted": Budgeted, "slow": Slow, "aided": FakeAided}

if __name__ == "__main__":
    args = sys.argv[1:]
    if args[0] == "stall":
        protocol.send_hello(protocol.Channel(0, 1), {"agent": {"kind": "test-stall"}, "device": "cpu"})
        time.sleep(3600)
    if args[0] == "raw":
        raw(args[1])
        sys.exit(0)
    if args[0] == "spy":
        spy(args[1])
        args = args[2:]
    protocol.serve(POLICIES[args[0]](*args[1:]))
