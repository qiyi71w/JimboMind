"""A game client whose game is the simulator: it sends the page of every step, and tests compare what became of it with the truth."""

from collections import Counter
import json

import numpy as np
import pytest

sim = pytest.importorskip("antezero_sim")
J = pytest.importorskip("jimbomind_native")

from jimbomind.own import visible_live as vl  # noqa: E402
from jimbomind.own.pages import Page, register  # noqa: E402
from jimbomind.own.public_counts import acted_on  # noqa: E402

LAYERS = [J.FEATURES, *J.HIDDEN, 2]
WEIGHTS = np.random.default_rng(0).normal(0, 0.03, sum((a + 1) * b for a, b in zip(LAYERS, LAYERS[1:]))).astype(np.float32)
JOKERS = [key for key, *_ in sim.centers() if key.startswith("j_")]


def opening(index, deck="b_red", stake=8):
    return sim.Game(sim.balatro_seed_from_index(index), deck, stake)


def text(value):
    return json.dumps(value, allow_nan=False)


class Client:
    """Goes on from the counts as they were handed out after every single page, next to one that never stops, and checks that
    nothing tells the two apart."""

    def __init__(self, g):
        self.g, self.n, self.previous, self.page, self.whole = g, 0, None, None, None
        self.read()

    @property
    def counts(self):
        return self.page.counts

    def message(self, command=None, turned=(), counts=None):
        return json.loads(text(dict(v=1, op="page", game="game", n=self.n, command=command, turned=list(turned),
                                    visible=vl.project(self.raw), counts=counts)))

    def read(self):
        """The page again, after a change that was no action of the player."""
        self.raw = json.loads(self.g.state_json())
        kept = self.page and self.page.counts.kept()
        self.page = register(None, self.message(counts=kept))
        self.whole = Page("game", self.n, vl.accept(self.message()["visible"]), self.whole.counts) if self.whole else self.page
        self.check()

    def turned(self, code):
        view = self.page.view
        return [dict(slot=i, card=vl.turned_over(self.raw["hand"][i])) for i in acted_on(view, code) if view["hand"][i].get("unknown")]

    def step(self, code):
        turned = self.turned(code)
        self.g.step(code)
        self.previous = code
        if self.g.is_terminal():
            return False
        self.raw = json.loads(self.g.state_json())
        self.n += 1
        self.page = register(self.page, self.message(code, turned))
        self.whole = register(self.whole, self.message(code, turned))
        self.check()
        return True

    def check(self):
        again = register(None, self.message(counts=json.loads(text(self.page.counts.kept()))))
        for page in (again, self.whole):
            assert text(page.counts.kept()) == text(self.page.counts.kept()) and page.view == self.page.view and page.table == self.page.table
        self.page = again


def table(index, cards, jokers=(), boss=None):
    """In a round, with `cards` (suit, rank, enhancement) first in hand and the `jokers` held."""
    g = opening(index)
    if boss:
        s = json.loads(g.state_json())
        s["blind_choices"]["Boss"] = "bl_" + boss
        s.update(blind_states=dict(Small="Skipped", Big="Skipped", Boss="Select"), blind_on_deck="Boss")
        g.load_state(json.dumps(s))
    for j in jokers:
        g.inject(f"inject_joker {JOKERS.index('j_' + j)} 0 0")
    for c in cards:
        g.inject("inject_card {} {} {} 0 0".format(*c))
    g.step("select")
    s = json.loads(g.state_json())
    ids = sorted(c["sort_id"] for a in ("deck", "hand") for c in s[a])[-len(cards):] if cards else []
    where = {c["sort_id"]: (a, i) for a in ("deck", "hand") for i, c in enumerate(s[a])}
    for slot, n in enumerate(ids):
        (a, i), old = where[n], s["hand"][slot]
        s["hand"][slot], s[a][i] = s[a][i], old
        where[n], where[old["sort_id"]] = ("hand", slot), (a, i)
    for c in s["hand"]:
        c["facing"] = "back" if boss == "house" else "front"
        c["ability"]["wheel_flipped"] = boss == "house"
    for c in s["deck"]:
        c.update(facing="back")
        c["ability"]["wheel_flipped"] = False
    s["blind"]["chips"] = 10**9
    g.load_state(json.dumps(s))
    client = Client(g)
    client.previous = "select"
    return client


def true_marks(client):
    """How many cards of each look were played this ante."""
    marks = Counter()
    for area in ("deck", "hand", "discard"):
        for c in client.raw[area]:
            marks[look(c)] += c["ability"]["played_this_ante"]
    return marks


def look(card):
    return vl.face(vl.turned_over(card))


def bounded(client):
    """The truth lies within what the counts leave open."""
    true, played = true_marks(client), client.counts.played
    wrong = [(k, n, played.get(k)) for k, n in true.items() if not played.get(k, (0, 0, 0))[1] <= n <= played.get(k, (0, 0, 0))[2]]
    assert not wrong


def exact(client):
    """Every count is the truth, and known to be."""
    bounded(client)
    assert {k: x[:3] for k, x in client.counts.played.items() if x[2]} == {k: [n] * 3 for k, n in true_marks(client).items() if n}


def decision(state, previous):
    decision, info = J.Table.live(state, WEIGHTS, 2, previous, 42)
    return decision.observe(), json.loads(info)


def same(client):
    """What the engine tells of the page, and offers there, is what it does of the true table."""
    (ours, info), (theirs, other) = (decision(s, client.previous) for s in (client.page.table, json.dumps(client.raw)))
    assert info == other and all(np.array_equal(ours[k], theirs[k]) for k in theirs)
