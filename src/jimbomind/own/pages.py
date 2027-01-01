"""A game as its client tells it, one settled page after the other. Standard library only."""

from collections import Counter
import json

from jimbomind.own.public_counts import Counts, acted_on, check_action
from jimbomind.own.visible_live import accept, face, restore, turned_over

STAKES = range(1, 9)
ANTES = 8
FIELDS = {"v", "op", "game", "n", "command", "turned", "visible", "counts"}


class Refused(Exception):
    """A page that is not taken; its code says what is wrong with it."""

    def __init__(self, code):
        super().__init__(code)
        self.code = code


def _demand(condition, code):
    if not condition:
        raise Refused(code)


def _try(code, act, *args):
    # What a client sends can be wrong in more ways than are worth telling apart.
    try:
        return act(*args)
    except (KeyError, IndexError, TypeError, ValueError, ArithmeticError, AttributeError, StopIteration, RecursionError) as e:
        raise Refused(code) from e


def _supported(visible):
    page = accept(visible)
    if page["stake"] not in STAKES or page["win_ante"] != ANTES or page["ante"] > ANTES:
        raise ValueError("unsupported: rules or ante")
    return page


class Page:
    """A page taken: `view` with the public counts on it, and `table`, what Table.live reads."""

    def __init__(self, game, n, sent, counts):
        self.game, self.n, self.counts = game, n, counts
        self.view = counts.see(sent)
        self.table = json.dumps(restore(self.view), allow_nan=False)


def register(last, m):
    """The page the message `m` tells of. `last` is the one before it, and is not to be used again: its counts go on from there.
    Raises Refused."""
    _demand(m.keys() == FIELDS, "invalid")
    command, turned, kept = m["command"], m["turned"], m["counts"]
    _demand(command is None or type(command) is str and kept is None, "invalid")
    _demand(type(turned) is list and all(type(t) is dict and t.keys() == {"slot", "card"} and type(t["slot"]) is int for t in turned), "invalid")
    if command is None:
        _demand(not turned, "turned")
        sent = _try("page", _supported, m["visible"])
        counts = Counts() if kept is None else _try("counts", Counts.resume, kept, sent)
    else:
        _demand(last and last.game == m["game"] and m["n"] == last.n + 1, "order")
        _try("invalid", check_action, last.view, command)
        shown = _shown(last.view, command, turned)
        sent = _try("page", _supported, m["visible"])
        counts = last.counts
        # Two pages that cannot follow each other by this action.
        _try("order", counts.act, last.view, command, shown, sent)
    return _try("page", Page, m["game"], m["n"], sent, counts)


def _shown(page, command, turned):
    """The cards of the hand the action showed, those that lay face down as they were turned over."""
    slots = acted_on(page, command)
    faces = {t["slot"]: _try("turned", turned_over, t["card"]) for t in turned}
    _demand(len(faces) == len(turned) and faces.keys() == {i for i in slots if page["hand"][i].get("unknown")}, "turned")
    _demand(Counter(map(face, faces.values())) <= Counter(map(face, page["unseen"]["cards"])), "turned")
    return [faces.get(i, page["hand"][i]) for i in slots]
