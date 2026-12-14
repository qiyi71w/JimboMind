"""Test agents served over the real protocol, as separate processes.

    python scripted.py first-legal          # the first legal action, no card picks
    python scripted.py illegal              # an action the mask forbids
    python scripted.py exit-after-one       # answers one ACT, then exits
    python scripted.py random-legal         # uniform over playable legal actions, seeded per game (real simulator)
    python scripted.py spy LOG random-legal # random-legal, logging argv, environment, cwd and every byte received
    python scripted.py stall                # says HELLO, then stops reading its input
"""
import json
import os
import sys
import time

import numpy as np

from jimbomind import protocol

MAX_PICKS = protocol.MAX_PICKS
# The selection verbs of AnteZero's lean actions, in verb order: play, discard, ten uses, eight pack picks, the joker
# reorder and eleven declared hands.
VERB_ACTIONS = [0, 1, *range(71, 81), *range(32, 40), 140, *range(141, 152)]
VERB_OF = {a: v for v, a in enumerate(VERB_ACTIONS)}


class FirstLegal:
    def identity(self):
        return {"agent": {"kind": "test-first-legal"}, "device": "cpu"}

    def begin(self, slot, agent_seed):
        pass

    def act(self, slots, obs, sel, mask, specs, hctx):
        out = np.full((len(slots), 1 + MAX_PICKS), -1, np.int32)
        out[:, 0] = mask.argmax(1)
        return out


class Illegal(FirstLegal):
    def act(self, slots, obs, sel, mask, specs, hctx):
        out = super().act(slots, obs, sel, mask, specs, hctx)
        out[:, 0] = mask.argmin(1)
        return out


class ExitAfterOne(FirstLegal):
    def __init__(self):
        self.n = 0

    def act(self, slots, obs, sel, mask, specs, hctx):
        self.n += 1
        if self.n > 1:
            os._exit(3)
        return super().act(slots, obs, sel, mask, specs, hctx)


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

    def act(self, slots, obs, sel, mask, specs, hctx):
        out = np.full((len(slots), 1 + MAX_PICKS), -1, np.int32)
        for i, s in enumerate(slots):
            choices = []
            for a in np.flatnonzero(mask[i]):
                v = VERB_OF.get(int(a))
                if v is None:
                    choices.append((int(a), []))
                    continue
                lo, hi, first = (int(x) for x in specs[i, v])
                cards = [c for c in range(32) if first >> c & 1][:lo]
                if a < 140 and len(cards) == lo and hi >= lo:
                    choices.append((int(a), cards))
            if not choices:
                choices = [(int(np.flatnonzero(mask[i])[0]), [])]
            a, picks = choices[self.rng[int(s)].integers(len(choices))]
            out[i, 0] = a
            out[i, 1:1 + len(picks)] = picks
        return out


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
            "random-legal": RandomLegal}

if __name__ == "__main__":
    args = sys.argv[1:]
    if args[0] == "stall":
        protocol.send_hello(protocol.Channel(0, 1), {"agent": {"kind": "test-stall"}, "device": "cpu"})
        time.sleep(3600)
    if args[0] == "spy":
        spy(args[1])
        args = args[2:]
    protocol.serve(POLICIES[args[0]]())
