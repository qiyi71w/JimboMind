"""The public counts, what a player knows of a game beyond the page at hand: the choices the last pack opened with, how many
cards of every look were played this ante, and the hands Loyalty Card has not counted. All of it follows from the pages and the
actions between them. Standard library only."""

from collections import Counter
from itertools import combinations_with_replacement

from jimbomind.own.visible_live import (
    _CENTERS, _JOKERS, _PACKS, _SUITS, _flag, _integer, _joker_key, _number, _one, _optional, by_face, face, part, pillar,
)

VERSION = 1  # of what Counts.kept() tells and of what it means

_ENHANCE = {"c_magician", "c_empress", "c_heirophant", "c_lovers", "c_chariot", "c_justice", "c_devil", "c_tower"}
_SUIT = {"c_star": "Diamonds", "c_moon": "Clubs", "c_sun": "Hearts", "c_world": "Spades"}
_SEAL = {"c_talisman": "Gold", "c_deja_vu": "Red", "c_trance": "Blue", "c_medium": "Purple"}
_SOURCE = {"use": "consumables", "buy_use": "shop_jokers", "pick": "pack_cards"}
# The areas in which the numbers of an action are slots. Those of _SOURCE, a play and a discard have a mask of the hand besides.
_SLOTS = {**_SOURCE, "play": None, "discard": None, "move_hand": "hand", "move_joker": "jokers", "sell_joker": "jokers",
          "sell_consumable": "consumables", "buy": "shop_jokers", "redeem": "shop_vouchers", "open": "shop_booster"}
_PLAIN = ("select", "skip", "reroll_boss", "reroll", "end_shop", "cash_out", "skip_pack")
# What leaves a card that lies face down as it lies.
_QUIET = {*_SEAL, "c_aura", "c_cryptid", "c_hanged_man"}
# How many enhanced cards they make, of which ranks, for one of the hand destroyed.
_MADE = {"c_familiar": (3, (11, 12, 13)), "c_grim": (2, (14,)), "c_incantation": (4, range(2, 11))}


def _over(page):
    """The boss was just defeated, and with that the ante is over."""
    return page["state"] == "ROUND_EVAL" and page["blind_states"]["Boss"] == "Defeated"


def _deck(page):
    return Counter({look: sum(map(len, cards)) for look, cards in by_face(page).items()})


def _based(look, rank=None, suit=None):
    # The rank and suit of a stone do not show, before or after.
    return look if look[0] == "m_stone" else (look[0], rank or look[1], suit or look[2], *look[3:])


def check_action(page, code):
    """Raises ValueError unless `code` is an action of the engine on something that is on the page."""
    op, *args = code.split()
    n = [int(a) for a in args if a.isascii() and a.isdecimal()]
    masked = op in _SOURCE or op in ("play", "discard")
    slots = {"play": 0, "discard": 0, "move_hand": 2, "move_joker": 2}.get(op, 1)
    if op in _PLAIN:
        fits = not args
    elif op == "sort":
        fits = n in ([0], [1])
    else:
        area = _SLOTS[_one(op, _SLOTS, "action")]
        fits = len(n) == slots + masked and all(i < len(page[area]) for i in n[:slots])
        fits = fits and not (masked and n[-1] >> len(page["hand"])) and (slots or 1 <= n[-1].bit_count() <= 5)
    if len(n) != len(args) or not fits:
        raise ValueError("invalid: action")


def acted_on(page, code):
    """The slots of the hand whose cards the action shows: those played, or changed by a consumable. Without those face down that
    it does not turn over."""
    op, *args = code.split()
    n = [int(a) for a in args]
    key = page[_SOURCE[op]][n[0]]["key"] if op in _SOURCE else None
    if key in ("c_sigil", "c_ouija"):
        return list(range(len(page["hand"])))
    mask = n[-1] if op == "play" or op in _SOURCE and len(n) > 1 else 0
    return [i for i, c in enumerate(page["hand"]) if mask >> i & 1 and not (key in _QUIET and c.get("unknown"))]


_EXTRA = dict(foil=2, holo=3, polychrome=5, negative=5)
_COPYING = ("j_blueprint", "j_brainstorm")
# Hiker, and what has a card score again.
_GROWING = ("j_hiker", "j_hanging_chad", "j_hack", "j_selzer", "j_dusk", "j_sock_and_buskin")


def _edition(card, edition, extra, discount):
    """The joker with that edition, and priced for it."""
    ability = card["ability"]
    extra += card["extra_cost"]
    cost = 1 if ability["rental"] else max(1, int((card["base_cost"] + extra + .5) * (100 - discount) // 100))
    return dict(card, edition=edition, extra_cost=extra, cost=cost, sell_cost=max(1, cost // 2) + ability["extra_value"])


def _loyalty(page):
    """What Loyalty Card shows; it moves on with every hand that counts for it."""
    return next((c["ability"]["loyalty_remaining"] for c in (*page["jokers"], *page["hidden_jokers"]) if c.get("key") == "j_loyalty_card"), None)


def _debuffed(page):
    return Counter({look: sum(c["debuff"] for cards in groups for c in cards) for look, groups in by_face(page).items()})


def _scoring(page, cards, name, jokers):
    """Which of the `cards` played score, for the hand the game says it was."""
    ranks = [0 if c["key"] == "m_stone" else c["rank"] for c in cards]
    need = 4 if "j_four_fingers" in jokers else 5
    out = {i for i, r in enumerate(ranks) if not r or "j_splash" in jokers}
    if name == "High Card":
        out.add(max(range(len(ranks)), key=lambda i: ranks[i]))
    if "Flush" in name and name not in ("Flush House", "Flush Five"):
        for group in (("Spades",), ("Hearts",), ("Clubs",), ("Diamonds",)):
            if "j_smeared" in jokers:
                group = ("Hearts", "Diamonds") if group[0] in ("Hearts", "Diamonds") else ("Spades", "Clubs")
            suited = {i for i, c in enumerate(cards) if ranks[i] and (c["suit"] in group or c["key"] == "m_wild" and not c["debuff"])}
            if len(suited) >= need:
                out |= suited
                break
    if "Straight" in name:
        run, skipped, best = [], False, []
        for r in range(1, 15):
            if (14 if r == 1 else r) in ranks:
                run, skipped = [*run, 14 if r == 1 else r], False
                best = run if len(run) >= need else best
            elif "j_shortcut" in jokers and not skipped and r != 14:
                skipped = True
            else:
                run, skipped = [], False
        out |= {i for i, r in enumerate(ranks) if r in best}
    least = {"Pair": 2, "Two Pair": 2, "Full House": 2, "Flush House": 2, "Three of a Kind": 3, "Four of a Kind": 4,
             "Five of a Kind": 5, "Flush Five": 5}.get(name)
    if least:
        out |= {i for i, r in enumerate(ranks) if r and ranks.count(r) >= least}
    return out


def _acting(jokers):
    """The jokers in their order, each as what it acts as; and whether it is that joker itself."""
    out = []
    for i, c in enumerate(jokers):
        at, seen = i, set()
        while at is not None and at not in seen:
            seen.add(at)
            c = jokers[at]
            if c["debuff"]:
                at = None
            elif c["key"] == "j_blueprint":
                at = at + 1 if at + 1 < len(jokers) else None
            elif c["key"] == "j_brainstorm":
                at = 0
            else:
                break
        if at is not None and jokers[at]["key"] not in _COPYING:
            out.append((jokers[at]["key"], at == i))
    return out


def _rows(counts):
    return [[*look, *(x if isinstance(x, list) else [x])] for look, x in sorted(counts.items())]


def _looks(rows, size):
    """What `_rows` told of playing cards, each with `size` counts."""
    out = {}
    for key, rank, suit, seal, edition, bonus, *counts in rows:
        stone = _one(key, _CENTERS["Default"] | _CENTERS["Enhanced"], "counts") == "m_stone"
        look = (key, _integer(rank, "counts", 0 if stone else 2, 0 if stone else 14), _one(suit, ("",) if stone else _SUITS, "counts"),
                _one(seal, ("", *_SEAL.values()), "counts"), _one(edition, ("", *_EXTRA), "counts"), _number(bonus, "counts"))
        if len(counts) != size:
            raise ValueError("invalid: counts")
        out[look] = [_integer(x, "counts") for x in counts]
    return out


def _changes(page, cards, name):
    """Midas Mask and Vampire give scoring cards a new enhancement or none, and with it a new ability: the mark is gone, even
    where the card ends as it was. Returns the enhancements so given, by card, how often DNA copied a card before that, None if
    the jokers lie in an order that nobody knows and it matters, and what tells how much Hiker added to a card, by its rank: one
    for every way it can be, where nobody knows what Blueprint and Brainstorm copy."""
    # Turned over, jokers act all the same, in an order nobody knows.
    jokers = [*(c for c in page["jokers"] if not c.get("unknown")), *page["hidden_jokers"]]
    acts = _acting(jokers)
    held = {key for key, _ in acts}
    blind = page["blind"]
    if not held & {"j_midas_mask", "j_vampire", "j_dna"} or not blind["disabled"] and (
            blind["name"] == "The Psychic" and len(cards) < 5 or name in blind["hands"] or blind["only_hand"] not in (None, name)):
        return {}, 0, [lambda i, rank: 0]
    given, copies = {}, 0
    scoring = _scoring(page, cards, name, held)

    def grow(acting):
        def added(i, rank):
            # Debuffed, the first card scores not even once, and no other takes its turn.
            if i not in scoring or cards[i]["debuff"]:
                return 0
            times = 1 + (cards[i]["seal"] == "Red") + acting["j_selzer"] + acting["j_dusk"] * (page["hands_left"] == 1)
            times += acting["j_hack"] * (rank in range(2, 6)) + 2 * acting["j_hanging_chad"] * (i == min(scoring))
            times += acting["j_sock_and_buskin"] * ("j_pareidolia" in held or rank in (11, 12, 13))
            return 5 * acting["j_hiker"] * times
        return added

    grown = [grow(Counter(key for key, _ in acts))]
    blueprints, brainstorms = (sum(c["key"] == key and not c["debuff"] for c in page["hidden_jokers"]) for key in _COPYING)
    if blueprints or brainstorms:
        own = Counter(key for key, own in acts if own)
        may = ("", *(k for k in _GROWING if own[k]))
        # Every Brainstorm copies the same one, that on the left.
        grown += [grow(own + Counter([left] * brainstorms) + Counter(copied))
                  for left in (may if brainstorms else ("",)) for copied in combinations_with_replacement(may, blueprints)]
    for i, c in enumerate(cards):
        key, drained = c["key"], False
        for joker, own in acts:
            if joker == "j_dna" and len(cards) == 1 and not page["hands_played_round"] and not given:
                copies += 1
            if not own or i not in scoring or c["debuff"]:
                continue
            if joker == "j_midas_mask" and ("j_pareidolia" in held or c.get("rank") in (11, 12, 13)):
                key = given[i] = "m_gold"
            elif joker == "j_vampire" and key != "c_base" and not drained:
                key, drained = "c_base", True
                given[i] = key
    if "j_dna" in held and len(cards) == 1 and not page["hands_played_round"] and page["hidden_jokers"] and (given or blueprints or brainstorms):
        copies = None
    return given, copies, grown


def _pair(looks, given, added, became):
    """Every card played, in order, and which of `became` it is now; and of how many that shows no card that grew by just so much."""
    left, out, off = list(became), [], 0
    bare = {i for i, look in enumerate(looks) if look[0] == "m_stone" and given.get(i, "m_stone") != "m_stone"}
    # A stone laid bare shows a rank and suit nobody knew: it is what the others leave.
    for i in sorted(range(len(looks)), key=lambda i: (i in bare, -looks[i][5])):
        key, shows = given.get(i, looks[i][0]), slice(3, 5) if i in bare else slice(1, 5)
        fits = [x for x in left if x[0] == key and x[shows] == looks[i][shows] and x[5] >= looks[i][5]]
        new = next((x for x in fits if x[5] == looks[i][5] + added(i, x[1])), None)
        off += new is None
        if new := new or next(iter(fits), None):
            left.remove(new)
        out.append((i, new))
    return off, out


class Counts:
    """A game marks the cards of a hand as it is played, before they score: what Midas Mask and Vampire then give a new
    enhancement or take one from has lost its mark, and what DNA copies has it."""

    def __init__(self):
        self.choices = None
        self.missed = 0  # hands since Loyalty Card last counted one: it was debuffed, or the hand was not allowed
        self.played = {}  # look: [estimate, least, most, of these played this round]
        self.loose = {}  # look: [estimate, least, most] of the copies DNA made of a card just marked, which The Pillar has not debuffed
        self.debuffed = Counter()  # how many of a look The Pillar showed at the last reading
        self.op = None  # the last action
        self.fresh = Counter()  # of these played this round before The Pillar, those that showed no debuff then nor since
        self.had = None  # (joker, edition) of those that lie face down, as they were turned over
        self.grew = []  # of every Negative given to one face down: did it bring a place with it?
        self.limit = None  # the joker limit at the last reading with one that lies face down

    def kept(self):
        """All that later readings depend on, as JSON values: resume() goes on from it as if nothing had come between. The same
        state always gives the same. There is no null and no empty list in it, which not every client keeps apart."""
        told = dict(v=VERSION, choices=self.choices, missed=self.missed, op=self.op, played=_rows(self.played), loose=_rows(self.loose),
                    debuffed=_rows(+self.debuffed), fresh=_rows(+self.fresh), had=_rows(self.had or {}), grew=self.grew, limit=self.limit)
        return {k: x for k, x in told.items() if x is not None and x != []}

    @classmethod
    def resume(cls, kept, page):
        """The counts that kept() told of. ValueError if it cannot have told that, or not of this page."""
        out = cls()
        try:
            _integer(kept["v"], "counts", VERSION, VERSION)
            out.choices = None if "choices" not in kept else _integer(kept["choices"], "counts", 1, 2)
            out.missed = _integer(kept["missed"], "counts")
            out.op = _optional(kept.get("op"), (*_PLAIN, *_SLOTS, "sort"), "counts")
            out.played, out.loose = _looks(kept.get("played", ()), 4), _looks(kept.get("loose", ()), 3)
            out.debuffed, out.fresh = (Counter({look: n for look, [n] in _looks(kept.get(k, ()), 1).items()}) for k in ("debuffed", "fresh"))
            if "limit" in kept:
                out.limit = _number(kept["limit"], "counts")
                out.had = Counter({(_one(key, _JOKERS, "counts"), _one(edition, _EXTRA, "counts")): _integer(n, "counts", 1)
                                   for key, edition, n in kept.get("had", ())})
                out.grew = [_flag(x, "counts") for x in kept.get("grew", ())]
        except (KeyError, TypeError, AttributeError):
            raise ValueError("invalid: counts") from None
        # Fields nobody knows, rows twice or out of order.
        if out.kept() != kept:
            raise ValueError("invalid: counts")
        groups = by_face(page)
        for look, (estimate, least, most, now) in out.played.items():
            unseen, gone, held = groups.get(look, ((), (), ()))
            if not least <= estimate <= most <= len(unseen) + len(gone) + len(held) or now > min(estimate, len(gone)):
                raise ValueError("invalid: counts")
        if out.played and _over(page):
            raise ValueError("invalid: counts")
        return out

    def see(self, page):
        """The page of a new reading with the counts on it. Another look at the same page changes nothing."""
        if page["state"] in _PACKS:
            self.choices = page["pack_choices"]
        page["pack_choices"] = self.choices
        if not any(c.get("key") == "j_loyalty_card" for c in (*page["jokers"], *page["hidden_jokers"])):
            self.missed = 0
        page["loyalty_missed"] = self.missed
        self._cover(page)
        kept = {}
        groups = by_face(page)
        debuffed = _debuffed(page) if pillar(page) else None
        # A consumable that goes has the debuffs gone over again, and so has whatever else shows more of them.
        again = debuffed is not None and (self.op in ("use", "sell_consumable") or bool(debuffed - self.debuffed))
        if debuffed is None or again:
            self.loose.clear()
        # Every card played shows one now; but a hand may have marked its cards after that.
        exact = again and self.op != "play"
        if exact or page["state"] != "SELECTING_HAND":
            self.fresh.clear()
        self.debuffed = debuffed or Counter()
        if pillar(page):
            for look, (unseen, gone, held) in groups.items():
                # Before the first hand the debuff tells them all. After that some are marked and not debuffed yet.
                marks = sum(c["debuff"] for c in (*unseen, *gone, *held))
                most = len(unseen) + len(gone) + len(held) if page["hands_played_round"] or page["discards_used"] else marks
                row = self.played.get(look, [0, 0, 0, 0])
                if exact:
                    self.played[look] = [marks] * 3 + [min(row[3], marks)]
                    continue
                # Those of this round all are, debuffed or not.
                marks = max(marks, min(row[3], len(gone)) + sum(c["debuff"] for c in (*unseen, *held)))
                self.played[look] = [*(min(max(x, marks), most) for x in row[:3]), row[3]]
        for look, (estimate, least, most, now) in self.played.items():
            if look not in groups:
                continue
            n = sum(map(len, groups[look]))
            now = min(now, len(groups[look][1])) if page["state"] == "SELECTING_HAND" else 0
            if most > 0:
                kept[look] = [min(estimate, n), min(least, n), min(most, n), now]
        self.played = kept
        # Before The Pillar the debuff shows the others of this round.
        page["played"] = [self._row(look, (*x[:3], self.fresh[look]) if pillar(page) else x) for look, x in sorted(kept.items()) if x[0]]
        return page

    def _cover(self, page):
        """An edition given to a joker that lies face down shows on its place, and nobody knows which joker lies there. Those
        still there that could have got it are told in order: first what a place in the row settles, then the rest."""
        down = page["hidden_jokers"]
        if not down:
            self.had, self.grew, self.limit = None, [], None
            return
        if self.had is None:
            self.had = Counter((c["key"], c["edition"]) for c in down if c["edition"])
        had, kept, plain, given = self.had.copy(), [], [], []
        for c in down:
            if not c["edition"]:
                plain.append(c)
            elif had[c["key"], c["edition"]] > 0:
                had[c["key"], c["edition"]] -= 1
                kept.append(c)
            else:
                given.append(c["edition"])
                plain.append(_edition(c, None, -_EXTRA[c["edition"]], page["discount_percent"]))
        negative = given.count("negative")
        while negative > len(self.grew):
            self.grew.append(page["joker_limit"] > self.limit)
        self.grew = self.grew[len(self.grew) - negative:]
        self.limit = page["joker_limit"]
        if not given:
            return
        plain.sort(key=_joker_key)
        # Only one that was not debuffed brings a place with it.
        for edition, grew in (*(("negative", g) for g in self.grew), *((e, None) for e in sorted(given) if e != "negative")):
            i = next((i for i, c in enumerate(plain) if grew is None or c["debuff"] != grew), 0)
            kept.append(_edition(plain.pop(i), edition, _EXTRA[edition], page["discount_percent"]))
        page["hidden_jokers"] = sorted((*kept, *plain), key=_joker_key)

    @staticmethod
    def _row(look, counts):
        key, rank, suit, seal, edition, bonus = look
        row = dict(key=key, edition=edition or None, seal=seal or None, perma_bonus=bonus, ante=counts[0], round=min(counts[3], counts[0]))
        if key != "m_stone":
            row.update(rank=rank, suit=suit)
        return row

    def act(self, page, code, shown, after):
        """What the action `code`, taken on `page`, did to the counts. `shown` gives the cards of `acted_on` in order, those
        that lay face down as they were turned over. `after` is the next reading."""
        op, *args = code.split()
        self.op = op
        if op == "play":
            stood = _loyalty(page)
            self.missed = self.missed + 1 if stood is not None and stood == _loyalty(after) else 0
        if _over(after):
            self.played = {}
            return
        before, now = _deck(page), _deck(after)
        gone, new = before - now, now - before
        if op == "play":
            self._play(page, shown, before, now, after["last_hand_played"])
        else:
            self._use(op, args, page, shown, after, before, now, gone, new)

    def _use(self, op, args, page, shown, after, before, now, gone, new):
        key = page[_SOURCE[op]][int(args[0])]["key"] if op in _SOURCE else None
        looks = [face(c) for c in shown]
        moved = Counter(looks)
        # Before The Pillar the debuff tells whether the very card was played.
        marked = Counter(face(c) for c in shown if c["debuff"]) if pillar(page) and not self.loose else None
        if key in _ENHANCE:
            # A new enhancement is a new ability: the mark is gone, even if the card looks as before.
            self._move(before, moved, lambda look: None, marked=marked)
        elif key in _SUIT:
            self._move(before, moved, lambda look: _based(look, suit=_SUIT[key]), marked=marked)
        elif key == "c_strength":
            self._move(before, moved, lambda look: _based(look, rank=2 if look[1] == 14 else look[1] + 1), marked=marked)
        elif key in _SEAL:
            # If it lay face down, what is there now and was not tells its look; if nothing does, nothing changed.
            self._move(before, moved or gone, lambda look: (*look[:3], _SEAL[key], *look[4:]), marked=marked if looks else None)
        elif key == "c_aura":
            self._move(before, moved or gone, lambda look: next(iter(new), look), marked=marked if looks else None)
        elif key == "c_death":
            left, right = looks
            if marked is not None:
                marked, source = Counter([left] * shown[0]["debuff"]), shown[1]["debuff"]
            else:
                source = None
            self._move(before, Counter([left]), lambda look: None, copies={right: 1}, marked=marked, source=source)
        elif key == "c_cryptid":
            source = shown[0]["debuff"] if looks and marked is not None else None
            self._move(before, {}, None, copies={look: 2 for look in looks or new}, source=source)
        elif key in ("c_sigil", "c_ouija"):
            options = [dict(suit=s) for s in _SUITS] if key == "c_sigil" else [dict(rank=r) for r in range(2, 15)]
            for change in options:
                if before - moved + Counter(_based(look, **change) for look in looks) == now:
                    self._move(before, moved, lambda look: _based(look, **change))
                    break
        elif key in _MADE and not gone and sum(new.values()) < _MADE[key][0]:
            self._remade(page, after, before, now, *_MADE[key])
        else:
            if marked is not None and op == "discard":
                marked = Counter(face(c) for i, c in enumerate(page["hand"]) if int(args[0]) >> i & 1 and c["debuff"])
            self._move(before, gone, lambda look: None, marked=marked)

    def _remade(self, page, after, before, now, made, ranks):
        """The card destroyed looked just like one of those made for it: the mark went with it, and no count of cards shows that."""
        def could(look):
            return look[0] not in ("c_base", "m_stone") and look[1] in ranks and look[3:] == ("", "", 0)
        hand, left = ([None if c.get("unknown") else face(c) for c in p["hand"]] for p in (page, after))
        kept = len(hand) - 1
        if len(left) == kept + made and None not in left[kept:] and any(left[:kept] == hand[:i] + hand[i + 1:] for i in range(len(hand))):
            # The others keep their order and the new ones come after them: what is missing beside those is the one destroyed.
            lost = before + Counter(left[kept:]) - now
            if sum(lost.values()) == 1:
                return self._move(before, lost, lambda look: None)
        held = Counter(look for look in hand if look)
        if None in hand:
            held.update(face(c) for c in page["unseen"]["cards"])
        may = sorted((look for look in held if could(look)), key=lambda look: (-held[look], look))
        for look in may[1:]:
            if look in self.played:
                self.played[look][1] = max(self.played[look][1] - 1, 0)
        if may and may[0] in self.played:
            most = self.played[may[0]][2]
            self._move(before, Counter(may[:1]), lambda look: None)
            if len(may) > 1:
                self.played[may[0]][2] = most

    def _play(self, page, shown, before, now, name):
        looks = [face(c) for c in shown]
        known = pillar(page)
        if page["blind"]["name"] == "The Hook" and not page["blind"]["disabled"] and not page["discards_used"] and (
                len(page["hand"]) == len(shown) + 1 and any(key == "j_trading" for key, _ in _acting(page["jokers"]))):
            # The Hook discards the one card left, alone and first, and Trading Card destroys it.
            lost = Counter(face(c) for c in page["hand"]) - Counter(looks)
            self._move(before, lost, lambda look: None)
            before = before - lost
        for look, k in Counter(looks).items():
            row = self.played.setdefault(look, [0, 0, 0, 0])
            if known:
                # The debuff tells which of them were played before.
                fresh = sum(face(c) == look and not c["debuff"] for c in shown)
                if look in self.loose and fresh:
                    unseen, gone, held = by_face(page)[look]
                    free = sum(not c["debuff"] for c in (*unseen, *held))
                    # A copy may have been discarded, too.
                    away = max(sum(not c["debuff"] for c in gone) - self.fresh[look], 0)
                    e, least, most = self.loose[look]
                    fewest, highest = max(fresh - (free - max(least - away, 0)), 0), min(fresh, most)
                    again = min(max(part(e, fresh, free + away), fewest), highest)
                    self.loose[look] = [e - again, max(least - highest, 0), min(most - fewest, free + away - fresh)]
                    row[:3] = [row[0] + fresh - again, row[1] + fresh - highest, row[2] + fresh - fewest]
                else:
                    row[:3] = [x + fresh for x in row[:3]]
            else:
                # As many of them were played before as is likeliest, in doubt none. Those of this round are not in hand.
                n = before[look] - row[3]
                again = (2 * k * (row[0] - row[3]) + n - 1) // (2 * n)
                row[:3] = [min(before[look], row[0] + k - again), max(row[1], row[3] + k), min(before[look], row[2] + k)]
            row[3] += k
        given, copies, grown = _changes(page, shown, name)
        marked, broken = [copies] * 3, False
        if copies is None:
            # A copy made before the card changed is one more that looks as the card did. DNA itself makes one of a card that
            # nothing changes.
            look = looks[0]
            turned = given.get(0, look[0]) != look[0]
            least = 0 if given else sum(c["key"] == "j_dna" and not c["debuff"] for c in page["hidden_jokers"])
            copies = max(now[look] - before[look] + (turned or grown[0](0, look[1]) > 0), least)
            # If the card only got again what it had, one made after that looks the same, without the mark; and a Glass Card may
            # have broken, and a copy lie in its place.
            broken = not given and look[0] == "m_glass" and now[look] == before[look] + copies
            marked = [copies, 0 if given and not turned else copies, copies + broken]
        if marked[2]:
            look = looks[0]
            now = now - Counter({look: copies})
            self._add(look, [*marked, 0])
            if known and not shown[0]["debuff"]:
                self.loose[look] = [x + copies for x in self.loose.get(look, (0, 0, 0))]
        # What the cards played are now; the others are as they were. Hiker adds to those that score.
        became = sorted((now - (before - Counter(looks))).elements(), key=lambda look: -look[5])
        ways = [_pair(looks, given, added, became) for added in grown]
        ways = [paired for off, paired in ways if off == min(ways, key=lambda way: way[0])[0]]
        for i, new in ways[0]:
            self._add(looks[i], [-1] * 4)
            if new and i not in given:
                self._add(new, [1, 1, 1, not broken])
                self.fresh[new] += known and not shown[i]["debuff"]
        # Where several ways fit, the truth may be any of them, and only what all of them have was surely played this round.
        kept = [Counter(new for i, new in way if new and i not in given) for way in ways]
        for look in {look for way in kept for look in way} if len(kept) > 1 else ():
            those = [way[look] - kept[0][look] for way in kept]
            self._add(look, [0, min(those), max(those), min(those)])

    def _add(self, look, counts):
        row = self.played.setdefault(look, [0, 0, 0, 0])
        row[:] = [max(x + y, 0) for x, y in zip(row, counts)]

    def _move(self, before, moved, to, copies=(), marked=None, source=None):
        """Cards of the hand change, go or are copied; which of those that look the same it was does not show, so that they take
        their share. Those played this round are not in the hand. `marked`: how many of them were played, and `source`: whether
        the card copied was, where that shows."""
        taken = []

        def others(look):
            e, least, most, now = self.played.get(look, (0, 0, 0, 0))
            return *(max(x - now, 0) for x in (e, least, most)), before[look] - now, now

        for look, k in dict(copies).items():
            e, least, most, n, _ = others(look)
            # Copies are all of one card.
            one = [part(e, 1, n), least == n, most > 0] if source is None else [source] * 3
            taken.append((look, [k * x for x in one]))
        for look, k in moved.items():
            if look not in self.played:
                continue
            row = self.played[look]
            e, least, most, n, now = others(look)
            if marked is None:
                share = [part(e, k, n), max(0, k - (n - least)), min(k, most)]
                row[:3] = [row[0] - share[0], now + max(0, least - k), now + min(most, n - k)]
            else:
                share = [min(marked[look], k)] * 3
                row[:3] = [max(x - share[0], 0) for x in row[:3]]
            if target := to(look):
                taken.append((target, share))
        for look, share in taken:
            row = self.played.setdefault(look, [0, 0, 0, 0])
            row[:3] = [x + y for x, y in zip(row, share)]
