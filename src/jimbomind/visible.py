"""The visible state: the simulator-side projection of a game onto what the player can see.

`project(dump, legal_codes)` takes the simulator's state dump (`Game.state_json()`, the shape of the real game's
`az_state`) and the base engine's legal action codes, and keeps only allow-listed fields and features determined by
what the player can see. Everything else is dropped: the seed and random streams, the order of the draw pile, what
face-down cards are, the rank and suit a Stone card was dealt, the ante's voucher before a shop shows it, shop contents
outside the shop, round targets of jokers nobody can see, and internal counters. docs/visible-state.md lists every
field against the glossary's "player-visible information".

- Face-down cards (hand cards a boss turned, jokers Amber Acorn turned) keep their place as `{"facing": "back"}`.
- The cards the player cannot tell apart, the draw pile and the face-down cards of the hand and the discard pile, are
  one multiset, `unseen`, in a canonical order. The discard pile is a multiset too: the game never shows its order.
- `available` is what the game lets the player do now (the operation availability the vanilla interface shows): the
  base engine's legal actions without their card selections. The engine allows rearranging (moving jokers or hand
  cards, sorting the hand) without listing it, so those are not among them.

`encode` writes a state as compact, key-sorted JSON, the bytes the agent receives and the invariance check compares.
"""
import json

FORMAT = "visible-v2"

# Top-level dump fields shared with the decoder. The blind warning is normalized in project().
GAME_FIELDS = (
    # the run: deck, stake and their rules
    "back", "stake", "win_ante", "modifiers", "starting_params", "starting_deck_size",
    # where the game is and the money
    "state", "ante", "round", "dollars", "interest_cap", "interest_amount", "bankrupt_at", "rental_rate",
    "perishable_rounds", "ecto_minus", "probabilities", "skips", "hands_played", "unused_discards",
    # the blind being played and the blind selection
    "blind", "blind_states", "blind_choices", "blind_tags", "boss_rerolled", "blind_selected", "blind_on_deck",
    "bosses_used", "facing_blind", "last_blind_boss",
    # the round
    "chips", "hands_left", "discards_left", "hands_played_round", "discards_used", "round_dollars", "rr_hands",
    "rr_discards", "temp_handsize", "round_bonus", "most_played",
    # poker hands, history the player has seen
    "hands", "used_vouchers", "planets_used", "consumeable_usage_total", "gros_michel_extinct", "last_tarot_planet",
    "last_hand_played", "locked", "tags_locked",
    # limits and the hand's sort
    "hand_limit", "hand_real_limit", "joker_limit", "joker_real_limit", "consumable_limit", "consumable_real_limit",
    "sort_mode",
    # the open pack
    "pack_interrupt", "pack_size", "pack_choices",
    # shop prices and rates (the vouchers and the deck set them)
    "shop_open", "shop_free", "shop_d6ed", "reroll_cost", "reroll_cost_increase", "free_rerolls", "rr_reroll_cost",
    "temp_reroll_cost", "shop_joker_max", "discount_percent", "edition_rate", "joker_rate", "tarot_rate",
    "planet_rate", "spectral_rate", "playing_card_rate", "first_shop_buffoon",
)
# Shown only while the shop is (the shop, or a pack opened from it).
SHOP_FIELDS = ("shop_jokers", "shop_vouchers", "shop_booster", "used_packs")
# Rolled each round for one joker; shown only by that joker, in any area the player sees.
JOKER_ROUND_FIELDS = {"j_idol": ("idol", "idol_card"), "j_mail": ("mail", "mail_card"), "j_ancient": ("ancient",),
                      "j_castle": ("castle",)}

# Fields of every face-up card.
CARD_FIELDS = ("key", "edition", "debuff", "base_cost", "extra_cost", "cost", "sell_cost")
CARD_ABILITY = ("couponed",)
# Fields of a playing card on top of those; a Stone card shows no rank or suit (`PIPS`): Marble Joker deals it a
# random one the player never sees.
PLAYING_FIELDS = ("seal", "perma_bonus")
PIPS = ("card", "rank", "suit")
STONE = "m_stone"
PLAYING_ABILITY = ("forced_selection", "played_this_ante")
# The ability fields of jokers (the simulator's JokerField paths), consumables and boosters.
JOKER_ABILITY = ("mult", "x_mult", "extra_value", "eternal", "rental", "extra", "invis_rounds", "yorick_discards",
                 "caino_xmult", "loyalty_remaining", "to_do_poker_hand", "steel_tally", "stone_tally",
                 "driver_tally", "nine_tally", "perishable", "perish_tally")
OTHER_ABILITY = ("extra_value", "booster_pos")
FACE_DOWN = {"facing": "back"}

# Action verbs whose first operand is a slot (or the sort order) the interface offers separately.
_SLOT_VERBS = {"use", "sell_joker", "sell_consumable", "buy", "buy_use", "redeem", "open", "pick", "sort"}


def _pick(d, keys):
    return {k: d[k] for k in keys if k in d}


def _card(c, *, in_hand=False):
    out = _pick(c, CARD_FIELDS)
    ability = c.get("ability") or {}
    if "card" in c:   # a playing card
        out.update(_pick(c, PLAYING_FIELDS if c.get("key") == STONE else PIPS + PLAYING_FIELDS))
        out.update(_pick(ability, CARD_ABILITY + PLAYING_ABILITY))
        if in_hand:
            out["highlighted"] = c.get("highlighted", False)
    else:
        out.update(_pick(ability, CARD_ABILITY + (JOKER_ABILITY if ability.get("set") == "Joker" else OTHER_ABILITY)))
    return out


def _face_down(c) -> bool:
    return c.get("facing") == "back"


def _unseen_discard(c) -> bool:
    """A card of the discard pile that went there face down: the player never saw it."""
    return bool((c.get("ability") or {}).get("wheel_flipped"))


def _canonical(cards):
    return sorted(cards, key=lambda c: json.dumps(c, sort_keys=True))


def voucher_seen(dump) -> bool:
    """Whether a shop has shown the ante's voucher: from the first shop of the run until the boss is beaten and the next
    ante's voucher rolled (the simulator's rule for dumps, `sim/src/dump/read.rs`)."""
    state, rnd = dump["state"], dump["round"]
    rolled_now = state == "ROUND_EVAL" and dump["blind_states"].get("Boss") == "Defeated"
    shop_shown = rnd >= 2 or (rnd == 1 and state not in ("SELECTING_HAND", "ROUND_EVAL", "GAME_OVER"))
    return shop_shown and not rolled_now


def available(legal_codes) -> list:
    """The operations the game allows now: each legal action's verb, with its slot for the verbs that name one."""
    out = set()
    for code in legal_codes:
        verb, *operands = code.split()
        out.add(f"{verb} {operands[0]}" if verb in _SLOT_VERBS and operands else verb)
    return sorted(out)


def project(dump: dict, legal_codes) -> dict:
    """The visible state of the game `dump` (a parsed state dump) whose legal action codes are `legal_codes`."""
    v = {"format": FORMAT, **_pick(dump, GAME_FIELDS)}
    # At a decision this is a stale highlight warning, reset before the next play. Keep the decoder's boolean
    # without changing the engine's flag, which matters during scoring (Matador).
    v["blind"] = dict(v["blind"], triggered=False)
    v["hand"] = [dict(FACE_DOWN, highlighted=c.get("highlighted", False)) if _face_down(c) else _card(c, in_hand=True)
                 for c in dump["hand"]]
    v["discard"] = _canonical(_card(c) for c in dump["discard"] if not _unseen_discard(c))
    unseen = [*dump["deck"], *(c for c in dump["hand"] if _face_down(c)),
              *(c for c in dump["discard"] if _unseen_discard(c))]
    v["unseen"] = _canonical(_card(c) for c in unseen)
    v["jokers"] = [dict(FACE_DOWN) if _face_down(c) else _card(c) for c in dump["jokers"]]
    v["consumables"] = [_card(c) for c in dump["consumables"]]
    v["pack_cards"] = None if dump["pack_cards"] is None else [_card(c) for c in dump["pack_cards"]]
    in_shop = dump["state"] == "SHOP" or dump.get("pack_interrupt") == "SHOP"
    for k in SHOP_FIELDS:
        if in_shop:
            v[k] = dump[k] if k == "used_packs" else [_card(c) for c in dump[k]]
        else:
            v[k] = None
    v["voucher"] = dump["voucher"] if voucher_seen(dump) else None
    v["tags"] = [_pick(t, ("key", "orbital", "triggered")) for t in dump["tag_info"]]
    v["orbital"] = _orbital(dump)
    shown = {c.get("key") for area in (dump["jokers"], v["shop_jokers"] or (), v["pack_cards"] or ())
             for c in area if not _face_down(c)}
    for joker, fields in JOKER_ROUND_FIELDS.items():
        for k in fields:
            v[k] = dump[k] if joker in shown else None
    v["available"] = available(legal_codes)
    return v


def _orbital(dump):
    """The poker hand of each Orbital tag the blind selection shows this ante."""
    slots = [s for s, tag in dump["blind_tags"].items() if tag == "tag_orbital"]
    for choice in dump["orbital_choices"]:
        if choice.get("ante") == dump["ante"]:
            return {s: choice.get(s) for s in slots}
    return {}


def encode(state: dict) -> bytes:
    return json.dumps(state, sort_keys=True, separators=(",", ":")).encode()


def decode(raw) -> dict:
    return json.loads(bytes(raw))
