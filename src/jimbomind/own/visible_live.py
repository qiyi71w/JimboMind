"""The page: all that a player sees of a game at one decision, and the table the engine plays on made from nothing else.

project() makes the page of a full export; a game client makes the same page itself. accept() checks a page that was sent, by
the same recursive allowlist. Counts.see() in public_counts adds what the player has seen before, and restore() makes a table
of the result. No card is told by a number of its own: what the player cannot tell apart is one sorted inventory, and which of
the cards that look the same were played this ante is estimated from the public counts.
"""

import json
import math


def _keys(prefix, words):
    return frozenset(prefix + word for word in words.split())


_BACKS = _keys("b_", "red blue yellow green black magic nebula ghost abandoned checkered zodiac painted anaglyph plasma erratic")
_JOKERS = _keys("j_", """
    joker greedy_joker lusty_joker wrathful_joker gluttenous_joker jolly zany mad crazy droll sly wily clever
    devious crafty half stencil four_fingers mime credit_card ceremonial banner mystic_summit marble loyalty_card
    8_ball misprint dusk raised_fist chaos fibonacci steel_joker scary_face abstract delayed_grat hack pareidolia
    gros_michel even_steven odd_todd scholar business supernova ride_the_bus space egg burglar blackboard runner
    ice_cream dna splash blue_joker sixth_sense constellation hiker faceless green_joker superposition todo_list
    cavendish card_sharp red_card madness square seance riff_raff vampire shortcut hologram vagabond baron
    cloud_9 rocket obelisk midas_mask luchador photograph gift turtle_bean erosion reserved_parking mail
    to_the_moon hallucination fortune_teller juggler drunkard stone golden lucky_cat baseball bull diet_cola
    trading flash popcorn trousers ancient ramen walkie_talkie selzer castle smiley campfire ticket mr_bones
    acrobat sock_and_buskin swashbuckler troubadour certificate smeared throwback hanging_chad rough_gem
    bloodstone arrowhead onyx_agate glass ring_master flower_pot blueprint wee merry_andy oops idol seeing_double
    matador hit_the_road duo trio family order tribe stuntman invisible brainstorm satellite shoot_the_moon
    drivers_license cartomancer astronomer burnt bootstraps caino triboulet yorick chicot perkeo
""")
_TAROT = _keys("c_", """
    fool magician high_priestess empress emperor heirophant lovers chariot justice hermit wheel_of_fortune
    strength hanged_man death temperance devil tower star moon sun judgement world
""")
_PLANETS = _keys("c_", "mercury venus earth mars jupiter saturn uranus neptune pluto planet_x ceres eris")
_SPECTRAL = _keys("c_", """
    familiar grim incantation talisman aura wraith sigil ouija ectoplasm immolate ankh deja_vu hex trance
    medium cryptid soul black_hole
""")
_VOUCHERS = _keys("v_", """
    overstock_norm overstock_plus clearance_sale liquidation hone glow_up reroll_surplus reroll_glut
    crystal_ball omen_globe telescope observatory grabber nacho_tong wasteful recyclomancy tarot_merchant
    tarot_tycoon planet_merchant planet_tycoon seed_money money_tree blank antimatter magic_trick illusion
    hieroglyph petroglyph directors_cut retcon paint_brush palette
""")
_BOOSTERS = frozenset(
    f"p_{kind}_{size}_{i + 1}"
    for kind in ("arcana", "celestial", "standard", "buffoon", "spectral")
    for size in ("normal", "jumbo", "mega")
    for i in range((2 if size == "normal" else 1) * (1 if kind in ("buffoon", "spectral") else 2))
)
_TAGS = _keys("tag_", """
    uncommon rare negative foil holo polychrome investment voucher boss standard charm meteor buffoon handy
    garbage ethereal coupon double juggle d_six top_up skip orbital economy
""")
_BOSSES = _keys("bl_", """
    arm club eye fish flint goad head hook house manacle mark mouth needle ox pillar plant psychic serpent
    tooth wall water wheel window final_acorn final_bell final_heart final_leaf final_vessel
""")
_BLINDS = {"The " + key[3:].title() for key in _BOSSES if not key.startswith("bl_final_")} | {
    "Small Blind", "Big Blind", "Amber Acorn", "Cerulean Bell", "Crimson Heart", "Verdant Leaf", "Violet Vessel",
}
_HANDS = ("High Card", "Pair", "Two Pair", "Three of a Kind", "Straight", "Flush", "Full House",
          "Four of a Kind", "Straight Flush", "Five of a Kind", "Flush House", "Flush Five")
_SUITS = {"Diamonds": 0.001, "Clubs": 0.002, "Hearts": 0.003, "Spades": 0.004}
_RANKS = ("2", "3", "4", "5", "6", "7", "8", "9", "10", "Jack", "Queen", "King", "Ace")
_SLOTS = ("Small", "Big", "Boss")
_PLAYING = ("Default", "Enhanced")
_CONSUMABLE = ("Tarot", "Planet", "Spectral")
_CENTERS = {
    "Default": {"c_base"}, "Enhanced": _keys("m_", "bonus mult wild glass steel stone gold lucky"),
    "Joker": _JOKERS, "Tarot": _TAROT, "Planet": _PLANETS, "Spectral": _SPECTRAL,
    "Voucher": _VOUCHERS, "Booster": _BOOSTERS,
}
_PACKS = {
    "TAROT_PACK": ("Tarot", "Spectral"), "PLANET_PACK": ("Planet", "Spectral"), "SPECTRAL_PACK": ("Spectral",),
    "STANDARD_PACK": _PLAYING, "BUFFOON_PACK": ("Joker",),
}
_SHOP = ("shop_jokers", "shop_vouchers", "shop_booster")
_AREAS = {
    "discard": _PLAYING, "hand": _PLAYING, "jokers": ("Joker",), "consumables": _CONSUMABLE,
    "shop_jokers": _PLAYING + _CONSUMABLE + ("Joker",), "shop_vouchers": ("Voucher",), "shop_booster": ("Booster",),
}
_TALLIES = {
    "j_invisible": "invis_rounds", "j_yorick": "yorick_discards", "j_caino": "caino_xmult",
    "j_loyalty_card": "loyalty_remaining", "j_steel_joker": "steel_tally", "j_stone": "stone_tally",
    "j_drivers_license": "driver_tally", "j_cloud_9": "nine_tally", "j_selzer": "extra",
}
_EXTRA = {"j_runner": "chips", "j_ice_cream": "chips", "j_square": "chips", "j_castle": "chips",
          "j_wee": "chips", "j_rocket": "dollars", "j_turtle_bean": "h_size"}
_NUMBERS = """
    starting_deck_size dollars interest_cap interest_amount bankrupt_at rental_rate perishable_rounds ecto_minus
    probabilities skips hands_played unused_discards chips hands_left discards_left hands_played_round discards_used
    round_dollars rr_hands rr_discards hand_limit joker_limit consumable_limit reroll_cost reroll_cost_increase
    free_rerolls rr_reroll_cost shop_joker_max discount_percent edition_rate joker_rate tarot_rate planet_rate
    spectral_rate playing_card_rate
""".split()
_FLAGS = """
    boss_rerolled facing_blind last_blind_boss gros_michel_extinct shop_open shop_free shop_d6ed first_shop_buffoon
""".split()


def _object(value, field):
    if type(value) is not dict:
        raise ValueError(f"invalid: {field} must be an object")
    return value


def _array(source, field):
    items = source[field]
    if type(items) is not list:
        raise ValueError(f"invalid: {field} must be an array")
    return items


def _one(value, choices, field):
    if type(value) is not str or value not in choices:
        raise ValueError(f"unsupported: {field}")
    return value


def _optional(value, choices, field):
    return None if value is None else _one(value, choices, field)


def _number(value, field):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"invalid: {field} must be a finite number")
    # Equal inventory entries must serialize identically even for -0.0 or integral floats.
    return int(value) if type(value) is float and abs(value) < 1e17 and value.is_integer() else value


def _integer(value, field, low=0, high=2**31 - 1):
    if not low <= _number(value, field) <= high or int(value) != value:
        raise ValueError(f"invalid: {field} out of range")
    return int(value)


def _flag(value, field):
    if type(value) is not bool:
        raise ValueError(f"invalid: {field} must be boolean")
    return value


def _numbers(source, fields):
    return {k: _number(source[k], k) for k in fields}


def _rules(s, v):
    params = _object(s["starting_params"], "starting_params")
    expected = {"ante_scaling": 2 if v["back"] == "b_plasma" else 1, "no_faces": v["back"] == "b_abandoned",
                "erratic_suits_and_ranks": v["back"] == "b_erratic"}
    for key, value in expected.items():
        check = _flag if type(value) is bool else _number
        if check(params[key], key) != value:
            raise ValueError("unsupported: starting rules")
    for key in ("play_limit", "discard_limit"):
        if params[key] is not None and _number(params[key], key) != 5:
            raise ValueError("unsupported: selection limits")
    v["starting_params"] = dict(expected, play_limit=None, discard_limit=None)
    # Lua can encode an empty table as an empty list.
    rules = {} if s["modifiers"] == [] else _object(s["modifiers"], "modifiers")
    numeric = ("scaling", "money_per_hand", "money_per_discard")
    flags = ("no_blind_reward.Small", "enable_eternals_in_shop", "enable_perishables_in_shop",
             "enable_rentals_in_shop", "no_interest")
    if any(k not in numeric and k not in flags for k in rules):
        raise ValueError("unsupported: modified rules")
    v["modifiers"] = {k: (_number if k in numeric else _flag)(rules[k], k) for k in numeric + flags if k in rules}


def _history(s, v):
    levels = _object(s["hands"], "hands")
    v["hands"] = {}
    for name in _HANDS:
        hand = _object(levels[name], "hand level")
        row = _numbers(hand, ("level", "chips", "mult", "played", "played_this_round"))
        row["visible"] = _flag(hand["visible"], "visible")
        v["hands"][name] = row
    for field, choices in (("used_vouchers", _VOUCHERS), ("planets_used", _PLANETS), ("tags_locked", _TAGS),
                           ("locked", _LOCKABLE)):
        v[field] = sorted({_one(k, choices, field) for k in _array(s, field)})
    usage = s["consumeable_usage_total"]
    usage = {} if usage is None else _object(usage, "consumeable_usage_total")
    v["consumeable_usage_total"] = {k: _number(usage.get(k, 0), k) for k in ("tarot", "planet", "spectral")}
    v["last_tarot_planet"] = _optional(s["last_tarot_planet"], _TAROT_PLANET, "last_tarot_planet")
    v["last_hand_played"] = _optional(s["last_hand_played"], _HANDS, "last_hand_played")
    v["most_played"] = _one(s["most_played"], _HANDS, "most_played")
    v["round_bonus"] = _numbers(_object(s["round_bonus"], "round_bonus"), ("next_hands", "discards"))


_TAROT_PLANET = _TAROT | _PLANETS
_LOCKABLE = _TAROT_PLANET | _SPECTRAL | _JOKERS | _VOUCHERS


def _blind(s, v):
    b = _object(s["blind"], "blind")
    name = "" if b["name"] in (None, "") else _one(b["name"], _BLINDS, "blind.name")
    blind = _numbers(b, ("chips", "dollars", "mult"))
    blind.update(name=name, disabled=False if b["disabled"] is None else _flag(b["disabled"], "disabled"),
                 prepped=_flag(b["prepped"], "prepped"), hands=[], only_hand=None, discards_sub=None, hands_sub=None)
    if name == "The Eye":
        blind["hands"] = sorted({_one(h, _HANDS, "blind.hands") for h in _array(b, "hands")})
    if name == "The Mouth":
        blind["only_hand"] = _optional(b["only_hand"], _HANDS, "only_hand")
    if name in ("The Water", "The Needle"):
        key = "discards_sub" if name == "The Water" else "hands_sub"
        blind[key] = _number(b[key], key)
    v["blind"] = blind
    v["blind_selected"] = _optional(s["blind_selected"], _BLINDS, "blind_selected")
    v["blind_on_deck"] = _optional(s["blind_on_deck"], _SLOTS, "blind_on_deck")
    states = _object(s["blind_states"], "blind_states")
    statuses = ("Upcoming", "Select", "Current", "Defeated", "Skipped")
    v["blind_states"] = {k: _one(states[k], statuses, "blind_states") for k in _SLOTS}
    choices = _object(s["blind_choices"], "blind_choices")
    v["blind_choices"] = {"Small": "bl_small", "Big": "bl_big", "Boss": _one(choices["Boss"], _BOSSES, "boss")}
    used = _object(s["bosses_used"], "bosses_used")
    v["bosses_used"] = {k: _integer(used[k], "bosses_used") for k in sorted(_BOSSES)}
    tags = _object(s["blind_tags"], "blind_tags")
    v["blind_tags"] = {k: _optional(tags.get(k), _TAGS, "blind_tags") for k in ("Small", "Big")}
    v["tag_info"] = []
    for item in _array(s, "tag_info"):
        item = _object(item, "tag")
        key = _one(item["key"], _TAGS, "tag")
        hand = _optional(item["orbital"], _HANDS, "orbital") if key == "tag_orbital" else None
        v["tag_info"].append(dict(key=key, triggered=_flag(item["triggered"], "triggered"), orbital=hand))
    v["orbital_choices"] = []
    shown = [k for k, tag in v["blind_tags"].items() if tag == "tag_orbital"]
    if shown:
        for entry in _array(s, "orbital_choices"):
            if _object(entry, "orbital choice").get("ante") == v["ante"]:
                visible = {k: _optional(entry[k], _HANDS, "orbital") for k in shown}
                v["orbital_choices"].append(dict(visible, ante=v["ante"]))
                break
    if v["state"] == "BLIND_SELECT" and (not v["blind_on_deck"] or states[v["blind_on_deck"]] != "Select"):
        raise ValueError("not_ready: no selectable blind")
    if v["state"] == "SELECTING_HAND" and (not name or not v["blind_on_deck"] or states[v["blind_on_deck"]] != "Current"):
        raise ValueError("not_ready: no current blind")


def _joker(c, a, ability):
    key = c["key"]
    ability.update(_numbers(a, ("mult", "x_mult", "extra_value")))
    for field in ("eternal", "rental", "perishable"):
        ability[field] = _flag(a.get(field, False), field)
    if ability["perishable"]:
        if ability["eternal"]:
            raise ValueError("invalid: conflicting stickers")
        ability["perish_tally"] = _number(a["perish_tally"], "perish_tally")
    if key in _EXTRA:
        ability["extra"] = _numbers(_object(a["extra"], "extra"), (_EXTRA[key],))
    if key in _TALLIES:
        field = _TALLIES[key]
        ability[field] = _number(a[field], field)
    if key == "j_todo_list":
        ability["to_do_poker_hand"] = _optional(a["to_do_poker_hand"], _HANDS, "to_do_poker_hand")


_OWNED = ("deck", "discard", "hand")


def _card(c, area, allowed):
    c = _object(c, "card")
    a = _object(c["ability"], "ability")
    kind = _one(a["set"], allowed, "card set")
    key = _one(c["key"], _CENTERS[kind], "card key")
    ability = {"set": kind}
    card = dict(key=key, edition=_optional(c["edition"], ("foil", "holo", "polychrome", "negative"), "edition"),
                debuff=_flag(c["debuff"], "debuff"), ability=ability)
    # What an owned playing card once cost does not show, but would tell it from another that looks the same.
    if area not in _OWNED:
        card.update(_numbers(c, ("base_cost", "extra_cost", "cost", "sell_cost")))
        ability["couponed"] = _flag(a.get("couponed", False), "couponed")
    if kind in _PLAYING:
        if key != "m_stone":
            card.update(rank=_integer(c["rank"], "rank", 2, 14), suit=_one(c["suit"], _SUITS, "suit"))
        card["seal"] = _optional(c["seal"], ("Blue", "Red", "Gold", "Purple"), "seal")
        card["perma_bonus"] = _number(c["perma_bonus"], "perma_bonus")
        if area == "hand":
            place = c["highlighted"]
            card["highlighted"] = False if place is False else _integer(place, "highlighted", 1, 5)
            ability["forced_selection"] = _flag(a.get("forced_selection", False), "forced_selection")
    elif kind == "Joker":
        _joker(card, a, ability)
    elif kind in _CONSUMABLE:
        ability["extra_value"] = _number(a["extra_value"], "extra_value")
    elif kind == "Booster":
        ability["booster_pos"] = _integer(a["booster_pos"], "booster_pos", 1, 2)
    return card


def face(c):
    """All that tells a playing card from another, but for the debuff, which goes with the blind."""
    return (c["key"], c.get("rank", 0), c.get("suit", ""), c["seal"] or "", c["edition"] or "", c["perma_bonus"])


def _inventory_key(c):
    return *face(c), c["debuff"]


def _joker_key(c):
    return json.dumps(c, sort_keys=True)


def _voucher_seen(s):
    # Same boundary as sim::dump::read: beating the boss rolls the next, still unseen voucher.
    state, rnd = s["state"], s["round"]
    if state == "ROUND_EVAL" and s["blind_states"]["Boss"] == "Defeated":
        return False
    return rnd >= 2 or (rnd == 1 and state not in ("SELECTING_HAND", "ROUND_EVAL", "GAME_OVER"))


def _areas(s, v, wire, counted):
    pack = v["state"] in _PACKS
    interrupt = _one(s["pack_interrupt"], ("SHOP", "BLIND_SELECT"), "pack_interrupt") if pack else None
    shop = v["state"] == "SHOP" or interrupt == "SHOP"
    if v["shop_open"] != shop:
        raise ValueError("not_ready: inconsistent shop phase")
    v.update(pack_interrupt=interrupt, pack_cards=[], pack_choices=None, pack_size=0)
    # Outside a pack this is the count last seen in one.
    if pack or counted and s["pack_choices"] is not None:
        v["pack_choices"] = _integer(s["pack_choices"], "pack_choices", 1, 2)
    if pack:
        v["pack_size"] = _integer(s["pack_size"], "pack_size", 1, 5)
        v["pack_cards"] = [_card(c, "pack_cards", _PACKS[v["state"]]) for c in _array(s, "pack_cards")]
        if not v["pack_choices"] <= len(v["pack_cards"]) <= v["pack_size"]:
            raise ValueError("not_ready: inconsistent pack contents")
    for area, allowed in _AREAS.items():
        items = _array(s, area) if shop or area not in _SHOP else ()
        if not wire and area == "discard":
            items = [c for c in items if not c["ability"].get("wheel_flipped")]
        cards = [_slot(c, area, wire) if area in ("hand", "jokers") and _back(c, wire) else _card(c, area, allowed) for c in items]
        if area == "discard":
            cards.sort(key=_inventory_key)
        v[area] = cards
    _unseen(s, v, wire, counted)
    if v["state"] == "SELECTING_HAND" and (not v["hand"] or v["hands_left"] <= 0):
        raise ValueError("not_ready: no playable hand")
    selected = [c["highlighted"] for c in v["hand"] if c["highlighted"]]
    if len(selected) != len(set(selected)):
        raise ValueError("invalid: duplicate highlight position")
    if v["hand"] and v["state"] not in ("SELECTING_HAND", "GAME_OVER", "TAROT_PACK", "SPECTRAL_PACK"):
        raise ValueError("not_ready: hand outside decision phase")
    v["voucher"] = _optional(s["voucher"], _VOUCHERS, "voucher") if _voucher_seen(v) else None
    if shop and v["voucher"] and not any(c["key"] == v["voucher"] for c in v["shop_vouchers"]):
        raise ValueError("invalid: voucher not offered")
    v["used_packs"] = []
    if shop:
        # Never trust the export's list of rolled packs. Only show boosters still on the shelf.
        v["used_packs"] = ["USED", "USED"]
        for card in v["shop_booster"]:
            pos = card["ability"]["booster_pos"] - 1
            if v["used_packs"][pos] != "USED":
                raise ValueError("invalid: duplicate booster slot")
            v["used_packs"][pos] = card["key"]


def _targets(s, v):
    areas = ("jokers", "hidden_jokers", "shop_jokers", "pack_cards")
    shown = {c["key"] for area in areas for c in v[area] if not c.get("unknown")}
    for key in ("ancient", "castle"):
        if "j_" + key in shown:
            v[key] = _one(s[key], _SUITS, key)
    for key in ("idol", "mail"):
        if "j_" + key in shown:
            field = key + "_card"
            source = _object(s[field], field)
            v[field] = {"rank": _one(source["rank"], _RANKS, field)}
            if key == "idol":
                v[field]["suit"] = _one(source["suit"], _SUITS, field)


def _visible(s, *, wire, counted):
    s = _object(s, "state")
    state = s["state"]
    if not wire:
        if "az" in s:
            az = _object(s["az"], "az")
            if not _flag(az["settled"], "settled") or (_flag(az["paused"], "paused") and state != "GAME_OVER"):
                raise ValueError("not_ready: unsettled or paused client")
        if s["challenge"] is not None or s["vouchers_in_shop"] not in (None, 1) or s["boosters_in_shop"] not in (None, 2):
            raise ValueError("unsupported: challenge or nonstandard shop")
        if s["joker_buffer"] or s["consumeable_buffer"] or s["dollar_buffer"]:
            raise ValueError("not_ready: pending settlement")
    if type(state) is not str:
        raise ValueError("invalid: phase")
    if state not in _PACKS and state not in ("SELECTING_HAND", "BLIND_SELECT", "SHOP", "ROUND_EVAL", "GAME_OVER"):
        raise ValueError("not_ready: not a decision point")
    v = dict(state=state, back=_one(s["back"], _BACKS, "back"), stake=_integer(s["stake"], "stake", 1, 8),
             sort_mode=_one(s["sort_mode"], ("desc", "suit desc"), "sort_mode"))
    v["ante"] = _integer(s["ante"], "ante", -99)
    for field in ("win_ante", "round"):
        v[field] = _integer(s[field], field)
    v.update(_numbers(s, _NUMBERS))
    v.update({k: _flag(s[k], k) for k in _FLAGS})
    for k in ("hand_real_limit", "joker_real_limit", "consumable_real_limit", "temp_handsize", "temp_reroll_cost"):
        v[k] = None if s[k] is None else _number(s[k], k)
    _rules(s, v)
    _history(s, v)
    _blind(s, v)
    _areas(s, v, wire, counted)
    _targets(s, v)
    return v


def _checked(source, *, wire=True, counted=False):
    try:
        return _visible(source, wire=wire, counted=counted)
    except KeyError as exc:
        raise ValueError(f"missing: {exc.args[0]}") from None
    except OverflowError:
        raise ValueError("invalid: number outside supported range") from None


def project(raw: dict) -> dict:
    """The page of a full export. It shares no objects with it."""
    return _checked(raw, wire=False)


def accept(visible: dict) -> dict:
    """The page as it was sent, with its inventories in order. ValueError if it is not what project() gives but for that order."""
    page = _checked(visible)
    unseen = visible["unseen"]
    sent = dict(visible, discard=sorted(visible["discard"], key=_inventory_key),
                unseen=dict(unseen, cards=sorted(unseen["cards"], key=_inventory_key)),
                hidden_jokers=sorted(visible["hidden_jokers"], key=lambda c: _joker_key(_card(c, "jokers", ("Joker",)))))
    if page != sent:
        raise ValueError("invalid: extra or noncanonical visible fields")
    return page


def turned_over(card: dict) -> dict:
    """A playing card that lay face down, as the page tells one that is not seen."""
    try:
        return _card(card, "deck", _PLAYING)
    except KeyError as exc:
        raise ValueError(f"missing: {exc.args[0]}") from None


def _back(c, wire):
    return _object(c, "slot").get("unknown") is True if wire else c["facing"] == "back"


def _slot(c, area, wire):
    if area == "jokers":
        return dict(unknown=True)
    selected = c["highlighted"]
    forced = c["forced_selection"] if wire else c["ability"].get("forced_selection", False)
    return dict(unknown=True, highlighted=False if selected is False else _integer(selected, "highlighted", 1, 5),
                forced_selection=_flag(forced, "forced_selection"))


def _unseen(s, v, wire, counted):
    """What the deck view lists as not played: the draw pile with every card that lies face down, as one inventory.
    Jokers turned over keep what was known of them, but not their places."""
    if wire:
        src = _object(s["unseen"], "unseen")
        cards, jokers = _array(src, "cards"), _array(s, "hidden_jokers")
        draw, discarded = (_integer(src[k], k) for k in ("draw", "discarded"))
    else:
        gone = [c for c in s["discard"] if c["ability"].get("wheel_flipped")]
        cards = [*s["deck"], *(c for c in s["hand"] if _back(c, wire)), *gone]
        jokers = [c for c in s["jokers"] if _back(c, wire)]
        draw, discarded = len(s["deck"]), len(gone)
    v["unseen"] = dict(cards=sorted((_card(c, "deck", _PLAYING) for c in cards), key=_inventory_key), draw=draw, discarded=discarded)
    v["hidden_jokers"] = sorted((_card(c, "jokers", ("Joker",)) for c in jokers), key=_joker_key)
    down = {area: sum(c.get("unknown", False) for c in v[area]) for area in ("hand", "jokers")}
    if len(cards) != draw + discarded + down["hand"] or len(jokers) != down["jokers"]:
        raise ValueError("invalid: inventory balance")
    if not counted:
        return
    v["loyalty_missed"] = _integer(s["loyalty_missed"], "loyalty_missed")
    v["played"] = []
    for row in _array(s, "played"):
        card = _card(dict(_object(row, "played"), debuff=False, ability={"set": "Default" if row["key"] == "c_base" else "Enhanced"}),
                     "deck", _PLAYING)
        del card["debuff"], card["ability"]
        v["played"].append(dict(card, ante=_integer(row["ante"], "played.ante", 1), round=_integer(row["round"], "played.round")))
    v["played"].sort(key=face)


def by_face(v):
    """The playing cards of the page by what they look like: those unseen, those known to be discarded, those held."""
    groups = {}
    for i, cards in enumerate((v["unseen"]["cards"], v["discard"], v["hand"])):
        for c in cards:
            if not c.get("unknown"):
                groups.setdefault(face(c), ([], [], []))[i].append(c)
    return groups


def pillar(v):
    return v["blind"]["name"] == "The Pillar" and not v["blind"]["disabled"] and v["state"] == "SELECTING_HAND"


def part(marks, k, n):
    """How many of the `marks` on `n` cards go with `k` of them, to the nearest whole."""
    return (2 * marks * k + n) // (2 * n)


def _mark(d):
    """Spreads the cards played this ante over those that look the same. Those of this round lie among the discards; the
    others are anywhere, so the unseen cards have their share. The Pillar shows it by the debuff."""
    counts = {face(row): row for row in d.pop("played")}
    shown = pillar(d)
    for look, (unseen, gone, held) in by_face(d).items():
        for c in (*unseen, *gone, *held):
            c["ability"]["played_this_ante"] = shown and c["debuff"]
        row = counts.get(look)
        if row is None:
            continue
        known = min(row["round"], row["ante"], len(gone))
        n = len(unseen) + len(gone) + len(held)
        if shown:
            # Those just played lie among the discards, marked and not debuffed yet; a copy of one went to the hand.
            told = [[c for c in cards if not c["debuff"]] for cards in (gone, held, unseen)]
            marks = max(min(row["ante"], n) - (n - sum(map(len, told))), 0)
            away = min(marks, row["round"], len(told[0]))
            marked = [*told[0][:away], *[*told[1], *told[2], *told[0][away:]][:marks - away]]
        else:
            marks, others = min(row["ante"], n) - known, n - known
            away = part(marks, len(unseen), others) if others else 0
            away = min(max(away, marks - (others - len(unseen))), len(unseen), marks)
            marked = (*unseen[:away], *[*gone, *held][:known + marks - away])
        for c in marked:
            c["ability"]["played_this_ante"] = True


def _allocate(d):
    """A private, reproducible completion, never a statement about actual faces: before it looks, the engine deals the
    unseen cards and turned jokers anew."""
    pool = d.pop("unseen")
    cards, jokers = pool["cards"], d.pop("hidden_jokers")
    for i, slot in enumerate(d["jokers"]):
        if slot.get("unknown"):
            d["jokers"][i] = dict(jokers.pop(0), facing="back")
    for i, slot in enumerate(d["hand"]):
        if slot.get("unknown"):
            c = cards.pop()
            c.update(highlighted=slot["highlighted"], facing="back")
            c["ability"].update(forced_selection=slot["forced_selection"], wheel_flipped=True)
            d["hand"][i] = c
    for _ in range(pool["discarded"]):
        c = cards.pop()
        c["ability"]["wheel_flipped"] = True
        d["discard"].append(c)
    d["deck"] = cards


def _restore_card(c, area, ordinal, hp, missed):
    a = c["ability"]
    held = area in ("jokers", "consumables")
    hidden = area in ("deck", "discard")
    # A debuffed joker has given back what it added, so that its sale takes nothing more.
    c.update(sort_id=ordinal, added_to_deck=held and not c["debuff"])
    c["facing"] = "back" if hidden else c.get("facing", "front")
    a.update(hands_played_at_create=0, queue_negative_removal=False)
    if c["key"] == "j_loyalty_card":
        # The hand it was made at counts modulo 6, which is what the card itself showed at the last hand it counted.
        a["hands_played_at_create"] = hp - (missed if area == "jokers" else 0) + a["loyalty_remaining"] - 5
    if a["set"] in _PLAYING:
        if c["key"] == "m_stone":
            c.update(rank=14, suit="Spades")
        c["card"] = c["suit"][0] + "_" + "23456789TJQKA"[c["rank"] - 2]
        c.update(times_played=0, suit_nominal_original=_SUITS[c["suit"]])
        c.setdefault("highlighted", False)
        a.setdefault("played_this_ante", False)
        a.update(perma_bonus=c["perma_bonus"], wheel_flipped=a.get("wheel_flipped", False))
        if area in _OWNED:
            c.update(base_cost=1, extra_cost=0, cost=1, sell_cost=1)
            a["couponed"] = False


def restore(page: dict) -> dict:
    """The table of a page with the public counts on it, for Table.live. What does not show is made up; the engine deals it
    anew before it plays on."""
    d = _checked(page, counted=True)
    if d != page:
        raise ValueError("invalid: extra or noncanonical visible fields")
    _mark(d)
    _allocate(d)
    # The empty synthetic seed hashes to 1 (no iterations of pseudohash). Never copy a stream.
    won = d["ante"] > d["win_ante"]
    d.update(challenge=None, vouchers_in_shop=None, boosters_in_shop=None, rng={"seed": "", "hashed_seed": 1},
             joker_buffer=0, consumeable_buffer=0, dollar_buffer=None, won=won, win_notified=won)
    d["blind"]["triggered"] = False
    for entry in d["orbital_choices"]:
        for slot in _SLOTS:
            entry.setdefault(slot, None)
    ordinal = 0
    missed = d.pop("loyalty_missed")
    used = set()
    for area in ("deck", *_AREAS, "pack_cards"):
        for card in d[area]:
            ordinal += 1
            _restore_card(card, area, ordinal, d["hands_played"], missed)
            if card["ability"]["set"] in _CONSUMABLE or card["ability"]["set"] == "Joker":
                used.add(card["key"])
    # A Negative joker debuffed while held keeps its slot until it goes. One that was debuffed before it turned Negative never got
    # a slot: the limit on show tells how many did.
    slots = d["joker_limit"] - {"b_black": 6, "b_painted": 4}.get(d["back"], 5) - ("v_antimatter" in d["used_vouchers"])
    negative = [c for c in d["jokers"] if c["edition"] == "negative"]
    slots -= sum(not c["debuff"] for c in negative)
    for c in [c for c in negative if c["debuff"]][:max(slots, 0)]:
        c["ability"]["queue_negative_removal"] = True
    d["sort_id"] = ordinal
    d["used_jokers"] = sorted(used)
    if d["state"] not in _PACKS:
        d["pack_cards"] = None
    if not _voucher_seen(d):
        d["voucher"] = "v_overstock_norm"
    for key in ("castle", "ancient"):
        d.setdefault(key, "Spades")
    for key in ("idol_card", "mail_card"):
        target = d.setdefault(key, {"rank": "Ace"})
        target["id"] = _RANKS.index(target["rank"]) + 2
    idol = d["idol_card"]
    d["idol"] = {"rank": idol["id"], "suit": idol.setdefault("suit", "Spades")}
    d["mail"] = d["mail_card"]["id"]
    return d
