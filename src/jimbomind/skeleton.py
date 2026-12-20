"""Search positions on the agent's side: a decision decoded into a skeleton game that holds only what the player can
see, its hidden parts drawn from the agent's own random numbers. The environment's game is never copied.

`decode(state, obs)` takes two inputs the agent receives at a decision, the visible state (`jimbomind.visible`, as a
dict) and the network observation, and returns the skeleton as a state dump (`Game.state_json` shape). Everything in
it comes from those two:

- the visible state gives the game, the cards the player sees, and the unseen cards as a multiset;
- the observation gives what it shows beyond the visible state: how many times each playing card has been played,
  the last hand's score, chips and mult, and how many cards were discarded face down.

What neither shows is a placeholder that carries no information: the random streams, the draw order, which unseen
card lies where (draw pile, face down in the hand, discarded face down), the ante's voucher before a shop shows it, a
round target of a joker nobody sees, the rank and suit of a Stone card, internal counters. `skeleton` loads the dump
into an `antezero_sim.Game`; `fill` then draws the hidden parts anew with `Game.resample_hidden` from seeds drawn from
the agent's own random numbers, so the placeholders of the draw order, the face-down cards, the random streams and the
voucher never reach a rollout. `SimEnv.reset_game` puts the result in a wrapper environment (`BalatroCoreEnv`) the
shared network plays from, and `SimEnv.clone` copies that environment for each line a search follows.

Two things the agent knows from its own game, kept in its `History` (one per game, made anew at BEGIN): the jokers
lying face down (The Amber Acorn turns them face down; the visible state shows only their backs), as it saw them
before they turned, with the dollars each face-down joker it sold since brought in, and whether its last action was a
joker reorder, which leaves no second reorder legal. Which of the remembered jokers the face-down slots still hold,
where the visible evidence leaves that open, is drawn from the agent's random numbers.
"""
import json
import string

import numpy as np

from . import visible

FORMAT = "skeleton-v2"
SEED_CHARS = string.ascii_uppercase + string.digits
# The observation's columns the decoder reads (`sim/src/balatro/obs.rs` of the fork): a card row's times played, the
# scalar of the draw pile's size, the count of discarded cards.
CARD_TIMES_PLAYED = 19
SCALAR_DECK = 28
COUNT_DISCARD = 9
# Times played that mark each unseen card while matching it to its row (exact as float32).
MARK = 1 << 20
# Placeholders the visible state does not fill: a voucher that `resample_hidden` rolls anew, and the pips of a Stone
# card, which nobody sees.
PLACEHOLDER_VOUCHER = "v_overstock_norm"
PLACEHOLDER_PIPS = {"card": "S_A", "rank": 14, "suit": "Spades"}
SUIT_NOMINAL = {"Diamonds": 0.001, "Clubs": 0.002, "Hearts": 0.003, "Spades": 0.004}
# Draws of the hidden parts `fill` makes before giving up, as the invariance check.
MAX_REDRAWS = 50
REORDER_JOKERS = 140


class DecodeError(ValueError):
    """The agent's inputs disagree or cannot establish a required counter."""


def _layout():
    import antezero_sim

    groups, size = antezero_sim.balatro_obs_layout()
    return {name: (off, rows, cols) for name, off, rows, cols in groups}, size


def _group(obs, layout, name):
    off, rows, cols = layout[name]
    return obs[off:off + rows * cols].reshape(rows, cols)


def _costs(c):
    return {k: c[k] for k in ("edition", "debuff", "base_cost", "extra_cost", "cost", "sell_cost")}


def _playing(c, sort_id, *, times_played=0, face_down=False, wheel_flipped=False, highlighted=False):
    key = c["key"]
    pips = {k: c[k] for k in visible.PIPS} if "rank" in c else dict(PLACEHOLDER_PIPS)
    return {
        "key": key, "sort_id": sort_id, **_costs(c), "facing": "back" if face_down else "front",
        "added_to_deck": False, **pips, "highlighted": highlighted, "seal": c["seal"],
        "perma_bonus": c["perma_bonus"], "times_played": times_played,
        "suit_nominal_original": SUIT_NOMINAL[pips["suit"]],
        "ability": {"set": "Default" if key == "c_base" else "Enhanced", "couponed": c["couponed"],
                    "hands_played_at_create": 0, "perma_bonus": c["perma_bonus"],
                    "forced_selection": c["forced_selection"], "played_this_ante": c["played_this_ante"],
                    "wheel_flipped": wheel_flipped},
    }


def _other(c, sort_id, *, held, hands_played, face_down=False):
    """A joker, consumable, voucher or booster."""
    key = c["key"]
    fields = visible.JOKER_ABILITY if key.startswith("j_") else visible.OTHER_ABILITY
    ability = {"couponed": c["couponed"], "hands_played_at_create": 0, "queue_negative_removal": False,
               **{k: c[k] for k in fields if k in c}}
    if key == "j_loyalty_card":
        # Scoring refreshes the display before hands_played advances. A debuff can skip
        # the refresh entirely. History does not track when a held joker was created.
        if held and hands_played:
            raise DecodeError("Loyalty Card creation hand unknown")
        # No hand has been played since creation for a shop or pack offer.
        ability["hands_played_at_create"] = hands_played
    return {"key": key, "sort_id": sort_id, **_costs(c), "facing": "back" if face_down else "front",
            "added_to_deck": held, "ability": ability}


class _Decision:
    """The two inputs of one decision, checked against each other, and the dumps built from them."""

    def __init__(self, state, obs, face_down_jokers, sold, rng):
        import antezero_sim

        if state.get("format") != visible.FORMAT:
            raise DecodeError(f"not a {visible.FORMAT} state: {state.get('format')!r}")
        self.layout, size = _layout()
        self.obs = np.asarray(obs, dtype=np.float32).reshape(-1)
        if self.obs.shape[0] != size:
            raise DecodeError(f"an observation has {size} floats, not {self.obs.shape[0]}")
        self.state = state
        n_down = sum(1 for c in state["hand"] if c.get("facing") == "back")
        n_deck = int(_group(self.obs, self.layout, "scalars")[0, SCALAR_DECK])
        self.n_discarded_down = int(_group(self.obs, self.layout, "counts")[0, COUNT_DISCARD]) - len(state["discard"])
        if n_deck < 0 or self.n_discarded_down < 0 or n_deck + n_down + self.n_discarded_down != len(state["unseen"]):
            raise DecodeError(f"{len(state['unseen'])} unseen cards are not a draw pile of {n_deck}, {n_down} "
                              f"face-down hand cards and {self.n_discarded_down} cards discarded face down")
        self.face_down_jokers = list(face_down_jokers or ())
        self.sold = list(sold)
        self.rng = rng
        self._down = None
        self.template = json.loads(antezero_sim.Game("SKELETON", state["back"], state["stake"]).state_json())

    @staticmethod
    def plain_joker():
        """A plain Joker as the visible state shows one: the stand-in for a face-down joker the agent cannot name."""
        import antezero_sim

        g = antezero_sim.Game("SKELETON")
        g.inject("inject_joker 0 0 0")
        return visible._card(json.loads(g.state_json())["jokers"][0])

    def times_played(self, name):
        """The times played of the card rows of the group `name`."""
        return [int(x) for x in _group(self.obs, self.layout, name)[:, CARD_TIMES_PLAYED]]

    def last_hand(self):
        """(score, chips, mult, blind chips) of the last hand as the observation's round context shows them: the
        logarithms it shows, inverted so that they show the same again."""
        s = self.state
        if s["last_hand_played"] is None:
            return 0.0, 0.0, 0.0, 0.0
        p = _group(self.obs, self.layout, "round_ctx")[0].astype(np.float64)
        score = float(np.rint(np.expm1(p[0])))
        chips, mult = float(np.expm1(p[1])), float(np.expm1(p[2]))
        # The share of the blind is against the blind being played, or the last hand's blind once none is.
        blind = 0.0 if s["blind"]["chips"] > 0 else float(np.exp(np.log1p(score) - p[3]))
        return score, chips, mult, blind

    def face_down_slots(self):
        """The joker each face-down slot holds in the skeleton, by slot, drawn once from the agent's random numbers
        among the remembered jokers (`face_down_jokers`) the visible evidence allows:

        - a face-down joker sold since the jokers turned is one whose sell value is the dollars the sale brought, or
          any one the player can sell if none is; an eternal joker cannot be sold;
        - selling shows which slots hold an eternal joker (the game does not let the player sell one, face down or
          not): the eternal jokers left go there, the others elsewhere. Where no joker can be sold (every joker is
          eternal, or the game lets none be sold now) the remembered jokers fill the slots, eternal ones first.

        A slot left over holds a plain Joker, eternal unless the slot can be sold. `fill` shuffles the face-down
        jokers among the slots that fit them."""
        if self._down is not None:
            return self._down
        s = self.state
        slots = [i for i, c in enumerate(s["jokers"]) if c.get("facing") == "back"]
        left = list(self.face_down_jokers)
        if slots and self.sold and s["hands_played"]:
            # A random sale assignment cannot establish that Loyalty is gone. All
            # sellable jokers at its price must have been sold to rule it out.
            for card in left:
                if card["key"] == "j_loyalty_card":
                    price = card["sell_cost"]
                    matches = sum(not c.get("eternal") and c["sell_cost"] == price for c in left)
                    if card.get("eternal") or self.sold.count(price) < matches:
                        raise DecodeError("Loyalty Card may remain after a face-down sale")
        if slots and len(left) > 1:
            left = [left[k] for k in self.rng.permutation(len(left))]
        for dollars in self.sold:
            sellable = [c for c in left if not c.get("eternal")]
            sold = [c for c in sellable if c.get("sell_cost") == dollars] or sellable
            if sold:
                left.remove(sold[0])
        selling = any(a.startswith("sell_joker ") for a in s["available"])
        eternal = [c for c in left if c.get("eternal")]
        other = [c for c in left if not c.get("eternal")]
        self._down = {}
        for i in slots:
            locked = not selling or f"sell_joker {i}" not in s["available"]
            remembered = (eternal if locked else other) if selling else (eternal or other)
            self._down[i] = remembered.pop(0) if remembered else dict(self.plain_joker(), eternal=locked)
        return self._down

    def dump(self, unseen_played) -> dict:
        """The skeleton's state dump, the unseen cards having been played `unseen_played` times."""
        s, hp = self.state, self.state["hands_played"]
        dump = dict(self.template)
        dump.update({k: s[k] for k in visible.GAME_FIELDS})
        ids = iter(range(1, 1 << 30))
        pool = iter(zip(s["unseen"], unseen_played))
        hand_played = self.times_played("hand")
        hand = []
        for i, c in enumerate(s["hand"]):
            if c.get("facing") == "back":
                u, tp = next(pool)
                hand.append(_playing(u, next(ids), times_played=tp, face_down=True, wheel_flipped=True,
                                     highlighted=c["highlighted"]))
            else:
                hand.append(_playing(c, next(ids), times_played=hand_played[i] if i < len(hand_played) else 0,
                                     highlighted=c["highlighted"]))
        discard = [_playing(c, next(ids), face_down=True) for c in s["discard"]]
        discard += [_playing(u, next(ids), times_played=tp, face_down=True, wheel_flipped=True)
                    for u, tp in (next(pool) for _ in range(self.n_discarded_down))]
        deck = [_playing(u, next(ids), times_played=tp, face_down=True) for u, tp in pool]
        down = self.face_down_slots()
        jokers = [_other(down[i], next(ids), held=True, hands_played=hp, face_down=True) if i in down
                  else _other(c, next(ids), held=True, hands_played=hp) for i, c in enumerate(s["jokers"])]

        def area(cards, group):
            played = self.times_played(group)
            return [_playing(c, next(ids), times_played=played[i] if i < len(played) else 0) if "perma_bonus" in c
                    else _other(c, next(ids), held=False, hands_played=hp) for i, c in enumerate(cards)]

        dump.update({
            "deck": deck, "hand": hand, "discard": discard, "jokers": jokers,
            "consumables": [_other(c, next(ids), held=True, hands_played=hp) for c in s["consumables"]],
            "shop_jokers": area(s["shop_jokers"] or (), "shop"),
            "shop_vouchers": [_other(c, next(ids), held=False, hands_played=hp) for c in s["shop_vouchers"] or ()],
            "shop_booster": [_other(c, next(ids), held=False, hands_played=hp) for c in s["shop_booster"] or ()],
            "pack_cards": None if s["pack_cards"] is None else area(s["pack_cards"], "pack"),
            "used_packs": s["used_packs"] or [],
            "voucher": s["voucher"] or PLACEHOLDER_VOUCHER,
            "tag_info": s["tags"],
            "orbital_choices": [{"ante": s["ante"], "Small": s["orbital"].get("Small"),
                                 "Big": s["orbital"].get("Big"), "Boss": None}] if s["orbital"] else [],
            "joker_buffer": 0, "consumeable_buffer": 0, "dollar_buffer": None, "sort_id": next(ids) - 1,
            "won": s["ante"] > s["win_ante"], "win_notified": s["ante"] > s["win_ante"],
            # The cards of the run's pools the player has seen: those in sight now.
            "used_jokers": sorted({c["key"] for c in [*s["jokers"], *s["consumables"], *(s["shop_jokers"] or ()),
                                                       *(s["pack_cards"] or ())]
                                   if "key" in c and "perma_bonus" not in c}),
        })
        for k in ("idol", "idol_card", "mail", "mail_card", "ancient", "castle"):
            if s[k] is not None:
                dump[k] = s[k]
        return dump

    def unseen_played(self):
        """The times played of each unseen card. The observation shows the unseen cards as deck rows sorted by what
        they show; the skeleton is encoded once with each unseen card marked by its times played, which pairs every
        card with the look of its row. Cards that look alike take the times played of their rows in any order, which
        shows the same. With more unseen cards than the observation has deck rows, a card past them counts as never
        played."""
        n = len(self.state["unseen"])
        if not n:
            return []
        marked = _encode(self._game([MARK + i for i in range(n)]))
        looks, shown = _looks(marked, self.layout), _looks(self.obs, self.layout)
        counts = ({k: len(v) for k, v in looks.items()}, {k: len(v) for k, v in shown.items()})
        if n <= self.layout["deck"][1] and counts[0] != counts[1]:
            raise DecodeError("the unseen cards do not look like the observation's deck rows")
        played = [0] * n
        for look, marks in looks.items():
            for mark, tp in zip(sorted(marks), sorted(shown.get(look, ()))):
                played[mark - MARK] = tp
        return played

    def _game(self, unseen_played):
        import antezero_sim

        game = antezero_sim.Game("SKELETON", self.state["back"], self.state["stake"])
        game.load_state(json.dumps(self.dump(unseen_played)))
        game.last_hand = self.last_hand()
        return game


def _looks(obs, layout):
    """The times played of the observation's deck rows, by the rest of the row."""
    out = {}
    for row in _group(obs, layout, "deck"):
        if row[0]:
            look = row.copy()
            look[CARD_TIMES_PLAYED] = 0
            out.setdefault(look.tobytes(), []).append(int(row[CARD_TIMES_PLAYED]))
    return out


_ENCODER = {}


def _encode(game):
    """The observation of a wrapper environment started in `game`, face-down cards hidden."""
    import antezero_sim

    if not _ENCODER:
        groups, size = antezero_sim.balatro_obs_layout()
        _ENCODER["env"] = antezero_sim.BalatroCoreEnv(obs_hide_face_down=True)
        _ENCODER["rows"] = (np.zeros(size, np.float32), np.zeros(44, np.float32), np.zeros(152, np.uint8),
                            np.zeros((32, 3), np.int32), np.zeros(32, np.int32))
    _ENCODER["env"].reset_game_into(game, *_ENCODER["rows"])
    return _ENCODER["rows"][0].copy()


def decode(state: dict, obs, *, rng: np.random.Generator, face_down_jokers=None, sold=()) -> dict:
    """The skeleton of the decision whose visible state is `state` and network observation `obs`, as a state dump.
    `face_down_jokers`: the jokers lying face down as the agent saw them before they turned (visible cards, a
    multiset; `History.face_down_jokers`); `sold`: the dollars each face-down joker sold since brought in
    (`History.sold`); `rng`: the agent's random numbers, which draw what the face-down slots hold where the evidence
    leaves it open. Raises DecodeError on inconsistent inputs or an unknown Loyalty Card creation hand."""
    d = _Decision(state, obs, face_down_jokers, sold, rng)
    return d.dump(d.unseen_played())


def skeleton(state: dict, obs, *, rng: np.random.Generator, face_down_jokers=None, sold=()):
    """The skeleton game (`antezero_sim.Game`) of a decision, hidden parts still placeholders; see `decode`."""
    d = _Decision(state, obs, face_down_jokers, sold, rng)
    return d._game(d.unseen_played())


def draw_seed(rng: np.random.Generator) -> str:
    """A seed for `fill`, drawn from the agent's own random numbers."""
    return "".join(SEED_CHARS[i] for i in rng.integers(len(SEED_CHARS), size=8))


def draw(game, available, rng: np.random.Generator):
    """One draw of `fill`: a copy of the skeleton `game` with its hidden parts drawn anew from a seed drawn from
    `rng`, or None if the draw changes what the game allows (`available` of the visible state)."""
    filled = game.clone()
    filled.resample_hidden(draw_seed(rng))
    return filled if visible.available(filled.legal_codes()) == available else None


def fill(game, available, rng: np.random.Generator):
    """A copy of the skeleton `game` with its hidden parts drawn anew (`Game.resample_hidden`: the random streams,
    the draw order, which unseen cards lie face down or were discarded face down, the order of the face-down jokers,
    an unseen voucher) from seeds drawn from the agent's random numbers `rng`. A draw that changes what the game
    allows (`available` of the visible state, e.g. an eternal joker moved to a slot the player can sell) is drawn
    again (`draw`), as the invariance check does; DecodeError after `MAX_REDRAWS` more."""
    for _ in range(MAX_REDRAWS + 1):
        filled = draw(game, available, rng)
        if filled is not None:
            return filled
    raise DecodeError(f"no draw in {MAX_REDRAWS + 1} kept the operations the game allows")


def _sold_face_down(last: dict, state: dict) -> bool:
    """Whether the step from the visible state `last` to `state` sold one face-down joker: one face-down joker fewer,
    the face-up ones the same, and dollars gained."""
    def down(s):
        return sum(1 for c in s["jokers"] if c.get("facing") == "back")

    def up(s):
        return sorted(json.dumps(c, sort_keys=True) for c in s["jokers"] if c.get("facing") != "back")

    return (down(last) - down(state) == 1 and len(last["jokers"]) - len(state["jokers"]) == 1
            and up(last) == up(state) and state["dollars"] > last["dollars"])


class History:
    """What an agent knows of its own game beyond the current decision: the jokers it saw face up before they turned
    face down, the dollars each face-down joker it sold since brought in, and whether its last action was a joker
    reorder. It lives in the agent process, one per game, made anew at the game's BEGIN; it holds only the visible
    states the agent received and the actions it chose."""

    def __init__(self):
        self.jokers = []          # the jokers of the last visible state that showed them all face up
        self.sold = []            # since then, the dollars each sale of a face-down joker brought in
        self.jokers_reordered = False
        self._last = None

    def saw(self, state: dict):
        """Records the visible state of a decision, before acting on it."""
        last, self._last = self._last, state
        if all(c.get("facing") != "back" for c in state["jokers"]):
            self.jokers = list(state["jokers"])
            self.sold = []
        elif last is not None and _sold_face_down(last, state):
            self.sold.append(state["dollars"] - last["dollars"])

    def acted(self, action: int):
        """Records the action chosen at the last decision."""
        self.jokers_reordered = action == REORDER_JOKERS

    def face_down_jokers(self, state: dict):
        """The remembered jokers that are not face up in `state`: what its face-down slots hold, as a multiset."""
        left = list(self.jokers)
        for c in state["jokers"]:
            if c.get("facing") != "back":
                same = next((r for r in left if r["key"] == c["key"]), None)
                if same is not None:
                    left.remove(same)
        return left
