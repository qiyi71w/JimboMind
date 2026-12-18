"""The simulator-side projection onto the visible state, on real simulator games."""
import copy
import json

import numpy as np
import pytest

pytest.importorskip("antezero_sim")

from jimbomind import visible   # noqa: E402
from jimbomind.invariance import probe_game   # noqa: E402
from jimbomind.panel import load_panel   # noqa: E402
from jimbomind.simenv import EvalSettings   # noqa: E402


def driven_states(want_face_down=3, want_shop=3, max_games=200):
    """(opening seed, state dump) at every decision of driver-played panel games, until enough face-down and shop
    states were seen."""
    out, counts = [], {"face_down": 0, "shop": 0}
    rng = np.random.default_rng(0)
    for opening in load_panel().openings[:max_games]:
        def on_decision(actions, dump, seed=opening.seed):
            out.append((seed, dump))
            counts["face_down"] += any(c["facing"] == "back" for c in dump["hand"] + dump["jokers"])
            counts["shop"] += dump["state"] == "SHOP"

        probe_game(opening, EvalSettings(), rng, on_decision)
        if counts["face_down"] >= want_face_down and counts["shop"] >= want_shop:
            return out
    pytest.fail(f"the driver's games reached too few states: {counts}")


def test_blind_warning_is_transient_but_blind_effects_are_visible():
    _, dump = driven_states(want_face_down=0, want_shop=0)[0]
    blind = dump["blind"]
    blind["triggered"] = False
    assert visible.project(dump, [])["blind"]["triggered"] is False
    baseline = visible.encode(visible.project(dump, []))
    blind["triggered"] = True
    assert visible.project(dump, [])["blind"]["triggered"] is False
    assert visible.encode(visible.project(dump, [])) == baseline
    assert blind["triggered"] is True
    blind["disabled"] = not blind["disabled"]
    assert visible.encode(visible.project(dump, [])) != baseline


def test_the_visible_state_keeps_out_what_the_player_cannot_see():
    states = driven_states()
    face_down_seen = vouchers_hidden = vouchers_shown = 0
    for seed, dump in states:
        v = visible.project(dump, [])
        raw = visible.encode(v)
        assert seed.encode() not in raw and "rng" not in v and "deck" not in v and "sort_id" not in raw.decode()

        # Face-down cards keep their place and show nothing else.
        for area in ("hand", "jokers"):
            assert len(v[area]) == len(dump[area])
            for shown, card in zip(v[area], dump[area]):
                if card["facing"] == "back":
                    face_down_seen += 1
                    assert set(shown) <= {"facing", "highlighted"} and shown["facing"] == "back"
        # The draw pile and the face-down cards are one multiset, in an order that does not follow the draw pile.
        hidden_in_hand = sum(c["facing"] == "back" for c in dump["hand"])
        flipped = sum(bool(c["ability"].get("wheel_flipped")) for c in dump["discard"])
        assert len(v["unseen"]) == len(dump["deck"]) + hidden_in_hand + flipped
        assert v["unseen"] == sorted(v["unseen"], key=lambda c: json.dumps(c, sort_keys=True))

        # The ante's voucher only once a shop showed it; shop contents only in the shop.
        if dump["state"] == "SHOP":
            assert v["voucher"] == dump["voucher"] and v["shop_jokers"] is not None
            vouchers_shown += dump["voucher"] is not None
        else:
            # Before the run's first shop: the first blind selection (round 0) and the first round.
            if dump["round"] == 0 or (dump["round"] == 1 and dump["state"] == "SELECTING_HAND"):
                assert v["voucher"] is None
                vouchers_hidden += dump["voucher"] is not None
            if dump.get("pack_interrupt") != "SHOP":
                assert v["shop_jokers"] is v["shop_vouchers"] is v["shop_booster"] is v["used_packs"] is None

        # Round targets of a joker only while someone can see that joker.
        keys = {c["key"] for c in dump["jokers"] + (v["shop_jokers"] or []) + (v["pack_cards"] or [])
                if c.get("facing") != "back"}
        assert (v["idol_card"] is None) == ("j_idol" not in keys)
        assert (v["ancient"] is None) == ("j_ancient" not in keys)
    assert face_down_seen and vouchers_hidden and vouchers_shown


def test_the_visible_state_shows_neither_the_rank_a_stone_card_was_dealt_nor_the_order_of_the_discard_pile():
    """Marble Joker deals a Stone card a random rank and suit the player never sees. The game never shows the order of
    the discard pile, which would also tell which card went there when once a face-down boss is disabled."""
    def seen_discards(dump):
        return [c for c in dump["discard"] if not c["ability"].get("wheel_flipped")]

    dump = next(d for _, d in driven_states() if len({c["card"] for c in seen_discards(d)}) >= 2
                and any(c["facing"] != "back" for c in d["hand"]))

    def shown(rank, suit, reverse):
        d = copy.deepcopy(dump)
        card = next(c for c in d["hand"] if c["facing"] != "back")
        card.update(key="m_stone", card=f"{suit[0]}_{rank}", rank=rank, suit=suit)
        if reverse:
            d["discard"].reverse()
        return visible.encode(visible.project(d, []))

    assert shown(14, "Spades", False) == shown(2, "Hearts", True)


def test_available_names_each_verb_once_with_the_slot_of_slot_verbs():
    codes = ["play 1", "play 3", "discard 1", "use 0 4", "use 1 0", "sell_joker 2", "move_joker 0 1", "sort 1",
             "select", "buy 0", "buy_use 1 0"]
    assert visible.available(codes) == ["buy 0", "buy_use 1", "discard", "move_joker", "play", "select",
                                        "sell_joker 2", "sort 1", "use 0", "use 1"]
