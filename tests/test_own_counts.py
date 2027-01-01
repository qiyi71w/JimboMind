"""The public counts on small tables whose answer is certain, for what games hardly ever show."""

import json

import pytest

from own_client import bounded, decision, exact, look, same, table, true_marks, vl

from jimbomind.own.pages import Refused, register
from jimbomind.own.public_counts import _EXTRA, _edition

SETS = dict(deja_vu=(2, 11), cryptid=(2, 15), hanged_man=(0, 12), strength=(0, 11), death=(0, 13), hermit=(0, 9), wheel=(0, 10),
            familiar=(2, 0), ectoplasm=(2, 8))
KING, QUEEN = ("m_glass", 13, "Spades", "", "", 0), ("m_steel", 12, "Hearts", "", "", 0)
SEVEN = (1, 7, 2)


def hold(client, name):
    client.g.inject("inject_cons {} {} 0".format(*SETS[name]))
    client.read()


def give(client, name, slots):
    hold(client, name)
    client.step(f"use {len(client.raw['consumables']) - 1} {sum(1 << i for i in slots)}")


def sevens(client):
    return [i for i, c in enumerate(client.raw["hand"]) if c["rank"] == 7 and c["key"] == "m_mult"]


def play(client, slot):
    client.step(f"play {1 << slot}")


def mark(client, slots):
    """Played before this round, and shown by The Pillar."""
    s = client.raw
    for i in slots:
        s["hand"][i]["ability"]["played_this_ante"] = True
        s["hand"][i]["debuff"] = s["blind"]["name"] == "The Pillar"
    client.g.load_state(json.dumps(s))
    client.read()


def marks_fit(client):
    """The very cards in hand that were played have the mark, not only as many of their look."""
    ours = json.loads(client.page.table)["hand"]
    assert [c["ability"]["played_this_ante"] for c in ours] == [c["ability"]["played_this_ante"] for c in client.raw["hand"]]


@pytest.mark.parametrize("name", ["hanged_man", "cryptid", "strength", "death", "deja_vu"])
def test_the_twin_in_hand_of_a_card_played_is_not_marked(name):
    c = table(7640000080000, [SEVEN, SEVEN, (2, 9, 0)])
    play(c, 0)
    k = sevens(c)[0]
    give(c, name, [k] if name != "death" else sorted([k, next(i for i in range(8) if i != k)]))
    exact(c)
    same(c)


@pytest.mark.parametrize("boss", ["psychic", "eye", "mouth", "final_heart"])
def test_loyalty_card_does_not_count_a_hand_that_is_not_allowed(boss):
    c = table(7640000080001, [(0, 5, 0)], jokers=("loyalty_card",), boss=boss)
    refused = 0
    for code in ("play 1", "play 31", "play 3", "play 31"):
        chips, stood = c.raw["chips"], c.raw["jokers"][0]["ability"]["loyalty_remaining"]
        c.step(code)
        refused += c.raw["chips"] == chips and c.raw["jokers"][0]["ability"]["loyalty_remaining"] == stood
        ours, true = (s["jokers"][0]["ability"]["hands_played_at_create"] for s in (json.loads(c.page.table), c.raw))
        assert (ours - true) % 6 == 0
        same(c)
    assert refused or boss == "final_heart"


def test_a_copy_by_dna_is_marked_before_the_pillar_and_not_debuffed():
    c = table(7640000080002, [SEVEN, SEVEN], jokers=("dna",), boss="pillar")
    play(c, 0)
    bounded(c)
    for nth in (-1, 0):  # the copy, then the other
        play(c, sevens(c)[nth])
        bounded(c)
    exact(c)


def test_a_copy_by_dna_is_marked_beside_a_twin_that_was_played_before():
    c = table(7640000080002, [SEVEN, SEVEN], jokers=("dna",), boss="pillar")
    mark(c, [1])
    play(c, 0)
    exact(c)
    assert true_marks(c)[look(c.raw["hand"][sevens(c)[0]])] == 3


@pytest.mark.parametrize("more", [(), ("hack",), ("selzer", "blueprint")])
def test_a_stone_laid_bare_does_not_take_the_place_of_its_twin(more):
    # Vampire takes its mark and shows it to be a five of clubs as well; Hanging Chad and Hiker leave it with the larger bonus.
    c = table(7640000080020, [(2, 5, 6), (2, 5, 0)], jokers=("hanging_chad", "hiker", "vampire", *more))
    for i in range(2):
        c.raw["hand"][i]["ability"]["perma_bonus"] = 5
    c.g.load_state(json.dumps(c.raw))
    c.read()
    c.step("play 3")
    fives = [look(x) for x in c.raw["discard"]]
    assert fives[0][:3] == fives[1][:3] and fives[0][5] > fives[1][5]
    exact(c)


@pytest.mark.parametrize("order", [(0, 1, 2, 3), (3, 0, 1, 2), (0, 3, 1, 2), (1, 0, 2, 3)])
def test_which_bonus_is_whose_shows_though_the_jokers_lie_face_down(order):
    # Nobody knows what Blueprint copies, if anything; but only one way fits all the cards.
    c = table(7640000080022, [(2, 5, 0), (2, 5, 6)], jokers=("hanging_chad", "hiker", "vampire", "blueprint"), boss="final_acorn")
    names = ["j_hanging_chad", "j_hiker", "j_vampire", "j_blueprint"]
    c.raw["jokers"].sort(key=lambda j: order.index(names.index(j["key"])))
    c.raw["hand"][1]["ability"]["perma_bonus"] = 15
    c.g.load_state(json.dumps(c.raw))
    c.read()
    assert all(j.get("unknown") for j in c.page.view["jokers"])
    c.step("play 3")
    exact(c)


@pytest.mark.parametrize("first", ["j_dna", "j_vampire"])
def test_whether_dna_copied_the_card_before_vampire_changed_it_shows(first):
    c = table(7640000080025, [SEVEN], jokers=("dna", "vampire"), boss="final_acorn")
    c.raw["jokers"].sort(key=lambda j: j["key"] != first)
    c.g.load_state(json.dumps(c.raw))
    c.read()
    play(c, 0)
    assert sum(true_marks(c).values()) == (first == "j_dna")
    exact(c)


def turned_over(client, *names):
    """The jokers face down, in that order."""
    order = [f"j_{name}" for name in names]
    client.raw["jokers"].sort(key=lambda j: order.index(j["key"]))
    client.g.load_state(json.dumps(client.raw))
    client.read()
    assert all(j.get("unknown") for j in client.page.view["jokers"])


def test_every_brainstorm_copies_the_same_joker():
    c = table(7640000080026, [(2, 5, 6), (2, 5, 0)], jokers=("hack", "hiker", "hanging_chad", "vampire", "brainstorm", "brainstorm"), boss="final_acorn")
    c.raw["hand"][1]["ability"]["perma_bonus"] = 15
    turned_over(c, "hack", "hiker", "hanging_chad", "vampire", "brainstorm")
    c.step("play 3")
    bounded(c)
    assert c.counts.played[("c_base", 5, "Clubs", "", "", 35)][0] == 1


@pytest.mark.parametrize("names", [("dna", "midas_mask"), ("midas_mask", "dna")])
def test_gold_made_gold_again_leaves_open_whether_the_copy_is_marked(names):
    c = table(7640000080027, [(2, 12, 7)], jokers=names, boss="final_acorn")
    turned_over(c, *names)
    c.step("play 1")
    assert sum(true_marks(c).values()) == (names[0] == "dna")
    bounded(c)


@pytest.mark.parametrize("more", [(), ("blueprint",)])
def test_a_copy_in_the_place_of_a_glass_card_that_broke(more):
    broke = 0
    for index in range(7640000080100, 7640000080124):
        c = table(index, [(2, 9, 4), (2, 9, 4)], jokers=("dna", *more), boss="final_acorn")
        c.step("discard 1")
        slot = next(i for i, x in enumerate(c.raw["hand"]) if (x["key"], x["rank"], x["suit"]) == ("m_glass", 9, "Clubs"))
        before = sum(len(c.raw[a]) for a in ("deck", "hand", "discard"))
        copies = 2 if more and [j["key"] for j in c.raw["jokers"]] == ["j_blueprint", "j_dna"] else 1
        play(c, slot)
        gone = sum(len(c.raw[a]) for a in ("deck", "hand", "discard")) == before + copies - 1
        broke += gone
        bounded(c)
        [row] = [x for k, x in c.counts.played.items() if k[:2] == ("m_glass", 9)]
        assert row[3] <= (not gone)
        if not more or gone and copies == 1:
            exact(c)
    assert 0 < broke < 24


def test_which_of_two_was_played_this_round_stays_open_for_the_next_hand():
    fives = [(2, 5, 6), (2, 5, 0), (2, 5, 0), (2, 5, 0)]
    for names in (("hanging_chad", "hiker", "vampire", "hack", "blueprint"), ("vampire", "hiker", "blueprint", "hanging_chad", "hack"),
                  ("vampire", "hiker", "hanging_chad", "blueprint", "hack")):
        for bonus in (25, 30):
            c = table(7640000080028, fives, jokers=names, boss="final_acorn")
            for i, x in enumerate((0, 15, 25, 30)):
                c.raw["hand"][i]["ability"]["perma_bonus"] = x
            turned_over(c, *names)
            c.step("play 3")
            bounded(c)
            slot = next(i for i, x in enumerate(c.raw["hand"]) if x["rank"] == 5 and x["ability"]["perma_bonus"] == bonus)
            play(c, slot)
            bounded(c)


def test_counts_of_a_boss_defeated_are_gone():
    c = table(7640000080023, [SEVEN], boss="hook")
    play(c, 0)
    kept = c.counts.kept()
    s = c.raw
    s["blind"]["chips"] = 1
    c.g.load_state(json.dumps(s))
    c.read()
    c.step("play 1")
    assert c.raw["state"] == "ROUND_EVAL" and "played" not in c.counts.kept()
    for row in kept["played"]:
        row[9] = 0
    with pytest.raises(Refused, match="counts"):
        register(None, c.message(counts=dict(c.counts.kept(), played=kept["played"])))


def test_what_is_made_of_wrong_counts_before_the_pillar_can_be_resumed():
    c = table(7640000080024, [SEVEN, SEVEN], boss="pillar")
    play(c, 0)
    c.step(f"discard {1 << sevens(c)[0]}")
    give(c, "hermit", [])
    kept = c.counts.kept()
    assert register(None, c.message(counts=kept)).counts.kept() == kept
    [row] = [r for r in kept["played"] if r[0] == "m_mult" and r[1] == 7]
    assert row[6:] == [1, 1, 1, 1]
    row[6:] = [2, 2, 2, 2]
    told = register(None, c.message(counts=kept)).counts.kept()
    assert register(None, c.message(counts=told)).counts.kept() == told == c.counts.kept()


@pytest.mark.parametrize("numbers", [[1, 1, 1, 2], [2, 2, 2, 2], [0, 0, 1, 1], [2, 1, 1, 1], [1, 2, 2, 1], [1, 1, 60, 1], [1, 1, 1, 0], None])
def test_counts_that_cannot_be_those_of_the_page_are_not_taken(numbers):
    c = table(7640000080021, [SEVEN, SEVEN])
    play(c, 0)
    kept = c.counts.kept()
    [row] = [r for r in kept["played"] if r[0] == "m_mult" and r[1] == 7]
    assert row[6:] == [1, 1, 1, 1]
    if numbers == [1, 1, 1, 0]:
        # Possible: it was played in an earlier round.
        row[6:] = numbers
        assert register(None, c.message(counts=kept)).counts.kept() == kept
        return
    if numbers:
        row[6:] = numbers
    else:
        # Of cards that are nowhere.
        row[5] = 995
    with pytest.raises(Refused, match="counts"):
        register(None, c.message(counts=kept))


@pytest.mark.parametrize("played", [0, 1])
@pytest.mark.parametrize("name", ["death", "cryptid", "hanged_man", "strength"])
def test_the_debuff_of_the_pillar_tells_which_of_two_alike_was_played(name, played):
    c = table(7640000080005, [SEVEN, SEVEN], boss="pillar")
    mark(c, [played])
    give(c, name, [0, 1] if name == "death" else [0])
    exact(c)
    same(c)


def test_a_card_played_gets_its_debuff_as_the_one_that_had_it_goes():
    c = table(7640000080006, [SEVEN] * 3, boss="pillar")
    mark(c, [0])
    hold(c, "hanged_man")
    play(c, 1)
    c.step(f"use 0 {1 << next(i for i in sevens(c) if c.raw['hand'][i]['debuff'])}")
    exact(c)
    same(c)


def test_which_of_three_alike_was_the_copy_shows_once_the_debuffs_are_gone_over():
    c = table(7640000080007, [SEVEN] * 3, jokers=("dna",), boss="pillar")
    hold(c, "hermit")
    play(c, 0)
    play(c, sevens(c)[-1])
    bounded(c)
    c.step("use 0 0")
    exact(c)
    same(c)


def test_the_copy_and_not_the_twin_discarded_is_marked():
    c = table(7640000080008, [SEVEN] * 2, jokers=("dna",), boss="pillar")
    c.step("discard 1")
    play(c, sevens(c)[0])
    exact(c)
    marks_fit(c)
    same(c)


def test_the_copy_stays_marked_when_one_debuffed_is_played_later():
    c = table(7640000080011, [SEVEN] * 3, jokers=("dna",), boss="pillar")
    mark(c, [0])

    def at(debuffed):
        return next(i for i in sevens(c) if c.raw["hand"][i]["debuff"] == debuffed)

    c.step(f"discard {1 << at(False)}")
    play(c, at(False))
    play(c, at(True))
    exact(c)
    marks_fit(c)
    same(c)


def test_no_more_copies_were_played_than_there_are():
    c = table(7640000080012, [SEVEN], jokers=("dna", "blueprint"), boss="pillar")
    c.step("move_joker 1 0")
    play(c, sevens(c)[0])
    c.step(f"discard {1 << sevens(c)[0]}")
    play(c, sevens(c)[0])
    exact(c)
    same(c)


def test_one_that_was_marked_and_discarded_leaves_the_one_in_the_deck_alone():
    c = table(7640000080010, [SEVEN] * 3, boss="pillar")
    mark(c, [0])
    s = c.raw
    at = next(i for i in sevens(c) if i and not s["hand"][i]["debuff"])
    s["hand"][at], s["deck"][0] = s["deck"][0], s["hand"][at]  # the far end of the deck
    for x in s["hand"]:
        x["facing"] = "front"
    s["deck"][0]["facing"] = "back"
    c.g.load_state(json.dumps(s))
    c.read()
    c.step(f"discard {1 << next(i for i in sevens(c) if c.raw['hand'][i]['debuff'])}")
    play(c, sevens(c)[0])
    exact(c)
    assert not any(x["ability"]["played_this_ante"] for x in json.loads(c.page.table)["deck"] if x["key"] == "m_mult")
    same(c)


@pytest.mark.parametrize("boss", [None, "house"])
def test_familiar_makes_again_the_very_card_it_destroyed(boss):
    """The Queen went and came; the King that was played stays."""
    for index in range(7640000081000, 7640000091000):
        c = table(index, [(0, 13, 4), (1, 12, 5)], boss=boss)
        looks = [look(x) for x in c.raw["hand"]]
        for page in (c.page, c.whole):
            page.counts.played = {KING: [1, 1, 1, 0]}
        mark(c, [looks.index(KING)])
        queen = c.raw["hand"][looks.index(QUEEN)]["sort_id"]
        give(c, "familiar", [])
        if queen not in {x["sort_id"] for x in c.raw["hand"]} and QUEEN in map(look, c.raw["hand"]):
            return exact(c)
    raise AssertionError("never happened")


def test_the_card_the_hook_leaves_to_trading_card_is_the_twin_of_one_played():
    c = table(7640000080009, [SEVEN] * 2, jokers=("trading",), boss="hook")
    s = c.raw
    s["deck"] += s["hand"][6:]
    s["hand"] = s["hand"][:6]
    s["hand"][1], s["hand"][5] = s["hand"][5], s["hand"][1]
    c.g.load_state(json.dumps(s))
    c.read()
    c.step("play 31")
    exact(c)


def test_a_seal_does_not_turn_over_a_card_that_lies_face_down():
    c = table(7640000080004, [SEVEN], boss="house")
    for _ in range(2):
        hold(c, "deja_vu")
        code = f"use {len(c.raw['consumables']) - 1} 1"
        assert c.turned(code) == []
        c.step(code)
        exact(c)
        same(c)


def told(client):
    return client.page.view["hidden_jokers"]


def kept(client):
    """No joker and no edition is lost or made up."""
    for k in ("key", "edition"):
        assert sorted(str(j[k]) for j in told(client)) == sorted(str(j[k]) for j in vl.project(client.raw)["hidden_jokers"])


def test_the_page_does_not_tell_which_joker_face_down_got_an_edition():
    pages, got = {}, set()
    for index in range(7640000092000, 7640000092400):
        c = table(index, [], jokers=("joker", "mime", "egg"), boss="final_acorn")
        give(c, "wheel", [])
        for j in c.raw["jokers"]:
            if j["edition"]:
                got.add(j["key"])
                pages.setdefault(j["edition"], set()).add(json.dumps(told(c), sort_keys=True))
                card = next(x for x in vl.project(c.raw)["hidden_jokers"] if x["edition"])
                extra, discount = _EXTRA[j["edition"]], c.page.view["discount_percent"]
                assert _edition(_edition(card, None, -extra, discount), j["edition"], extra, discount) == card
                decision(c.page.table, c.previous)
    assert len(got) == 3 and all(len(p) == 1 for p in pages.values())


@pytest.mark.parametrize("jokers, ways", [(("joker", "mime", "egg"), 6), (("joker", "joker", "mime"), 3)])
def test_nor_do_two_such_editions_one_after_the_other(jokers, ways):
    pages, got = {}, set()
    for index in range(7640000093000, 7640000093600):
        c = table(index, [], jokers=jokers, boss="final_acorn")
        order = []
        for _ in range(2):
            had = {j["sort_id"] for j in c.raw["jokers"] if j["edition"]}
            give(c, "wheel", [])
            kept(c)
            order += [(j["key"], j["edition"]) for j in c.raw["jokers"] if j["edition"] and j["sort_id"] not in had]
        if len(order) == 2:
            got.add(tuple(k for k, _ in order))
            pages.setdefault(tuple(sorted(e for _, e in order)), set()).add(json.dumps(told(c), sort_keys=True))
            decision(c.page.table, c.previous)
    assert len(got) == ways and all(len(p) == 1 for p in pages.values())


def test_a_joker_that_goes_takes_its_own_edition_with_it():
    seen = set()
    for index in range(7640000097000, 7640000097400):
        c = table(index, [], jokers=("selzer", "stuntman", "joker"), boss="final_acorn")
        s = c.raw
        next(j for j in s["jokers"] if j["key"] == "j_selzer")["ability"]["extra"] = 1
        c.g.load_state(json.dumps(s))
        c.read()
        give(c, "wheel", [])
        seen.update(j["key"] for j in c.raw["jokers"] if j["edition"])
        c.step("play 1")
        assert len(c.raw["jokers"]) == 2
        kept(c)
        decision(c.page.table, c.previous)
    assert len(seen) == 3


def expire(client, key):
    """The perishable joker has perished, and is debuffed."""
    s = client.raw
    j = next(j for j in s["jokers"] if j["key"] == key)
    j["ability"].update(perishable=True, perish_tally=0)
    j.update(debuff=True, added_to_deck=False)
    client.g.load_state(json.dumps(s))
    client.read()


def test_foil_on_one_debuffed_and_then_negative_with_a_place_more_settle_both():
    seen = 0
    for index in range(7640000098000, 7640000098400):
        c = table(index, [], jokers=("joker", "mime"), boss="final_acorn")
        expire(c, "j_mime")
        give(c, "wheel", [])
        if any(j["key"] == "j_mime" and j["edition"] for j in c.raw["jokers"]):
            give(c, "ectoplasm", [])
            assert told(c) == vl.project(c.raw)["hidden_jokers"]
            seen += 1
            same(c)
    assert seen > 5


def test_a_place_more_tells_that_the_joker_not_debuffed_turned_negative():
    seen = set()
    for index in range(7640000096000, 7640000096040):
        c = table(index, [], jokers=("mime", "joker"), boss="final_acorn")
        expire(c, "j_joker")
        give(c, "ectoplasm", [])
        true = next(j["key"] for j in c.raw["jokers"] if j["edition"])
        assert next(j["key"] for j in told(c) if j["edition"]) == true
        seen.add(true)
        same(c)
    assert len(seen) == 2
