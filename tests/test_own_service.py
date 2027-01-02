"""Pages registered one after the other, and the local process that takes them and gives advice."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys

import numpy as np
import pytest

from own_client import WEIGHTS, Client, J, opening, table, text, vl

torch = pytest.importorskip("torch")

from jimbomind.own import net, pages, service, thought  # noqa: E402

BOTH = {"v": 1, "missed": 0}


def refused(last, m):
    with pytest.raises(pages.Refused) as e:
        pages.register(last, m)
    return e.value.code


def first(client):
    return pages.register(None, client.message())


def with_page(m, **fields):
    return dict(m, visible=dict(m["visible"], **fields))


@pytest.mark.parametrize("change", [
    dict(command="select", counts=BOTH), dict(command=7), dict(turned={}), dict(turned=[{"slot": 0}]), dict(turned=[{"slot": "0", "card": {}}]), dict(more=1),
])
def test_a_message_that_is_none_is_invalid(change):
    c = Client(opening(7740000000000))
    assert refused(first(c), dict(c.message(), **change)) == "invalid"


@pytest.mark.parametrize("command", ["", "jump", "play", "play 0", "play 63", "play 256", "play 1 1", "play -1", "use 0 0", "buy 0", "move_hand 0 8", "sort 2", "select 1"])
def test_a_command_for_nothing_on_the_page_is_invalid(command):
    c = table(7740000000001, [])
    assert refused(first(c), dict(c.message(), n=c.n + 1, command=command)) == "invalid"


def test_a_page_follows_only_the_one_before_it_in_its_game():
    c = Client(opening(7740000000002))
    m = dict(c.message(), command="select")
    assert refused(None, dict(m, n=1)) == "order"
    for wrong in (dict(n=0), dict(n=2), dict(n=1, game="other")):
        assert refused(first(c), dict(m, **wrong)) == "order"
    # A play after which no hand was ever played.
    c = table(7740000000002, [], jokers=("midas_mask",))
    assert refused(first(c), with_page(dict(c.message(), n=c.n + 1, command="play 1"), last_hand_played=None)) == "order"


def test_cards_turned_over_are_told_all_and_no_others():
    c = table(7740000000003, [], boss="house")
    turned, before = c.turned("play 3"), c.message()
    c.g.step("play 3")
    c.raw = json.loads(c.g.state_json())
    m = dict(c.message(), n=c.n + 1, command="play 3")
    other = dict(turned[0], slot=2)
    strange = dict(turned[0], card=dict(turned[0]["card"], perma_bonus=5))
    for wrong in ([], turned[:1], [*turned, other], [turned[0], turned[0]], [strange, turned[1]], [dict(slot=0, card={}), turned[1]]):
        assert refused(pages.register(None, before), dict(m, turned=wrong)) == "turned"
    assert pages.register(pages.register(None, before), dict(m, turned=turned[::-1])).counts.played
    assert refused(None, dict(c.message(), turned=turned)) == "turned"


def test_a_page_tells_no_more_than_the_player_sees_and_only_what_is_supported():
    c = table(7740000000004, [])
    m = c.message()
    assert set(m["visible"]).isdisjoint({"played", "loyalty_missed", "deck", "rng"}) and m["visible"]["pack_choices"] is None
    for fields in (dict(played=[]), dict(loyalty_missed=0), dict(pack_choices=1), dict(seed="A"), dict(ante=9), dict(win_ante=9), dict(stake=9), dict(hand=None)):
        assert refused(None, with_page(m, **fields)) == "page"
    m["visible"]["unseen"]["cards"][0]["sort_id"] = 1
    assert refused(None, m) == "page"


def test_the_order_of_an_inventory_says_nothing():
    c = table(7740000000005, [], jokers=("joker", "mime", "egg"), boss="final_acorn")
    c.step("discard 31")
    m, dice = c.message(), random.Random(0)
    mixed = deepcopy(m)
    for cards in (mixed["visible"]["unseen"]["cards"], mixed["visible"]["discard"], mixed["visible"]["hidden_jokers"]):
        while len(cards) > 1 and cards == sorted(cards, key=text):
            dice.shuffle(cards)
        dice.shuffle(cards)
    assert mixed != m and pages.register(None, mixed).table == pages.register(None, m).table


def test_counts_that_were_never_handed_out_are_refused():
    c = table(7740000000006, [(1, 7, 2)], jokers=("dna",), boss="pillar")
    c.step("play 1")
    kept = c.counts.kept()
    assert {"played", "loose", "op"} <= kept.keys() and pages.register(None, c.message(counts=kept)).counts.kept() == kept
    row = kept["played"][0]
    for wrong in ({}, [], "", 1, dict(kept, v=2), dict(kept, v=True), dict(kept, more=1), dict(kept, played=[]), dict(kept, played=[row, row]), dict(kept, played=[row[:-1]]),
                  dict(kept, played=[["c_none", *row[1:]]]), dict(kept, played=[[*row[:-1], -1]]), dict(kept, missed=None), dict(kept, op="jump"),
                  dict(kept, grew=[True]), dict(kept, choices=3)):
        assert refused(None, c.message(counts=wrong)) == "counts", wrong


@pytest.mark.parametrize("stake", range(1, 9))
def test_pages_of_every_stake_follow_a_game_and_lead_to_offers(stake):
    c, dice = Client(opening(7740000000100 + stake, "b_blue", stake)), random.Random(stake)
    for _ in range(100):
        if c.raw["state"] == "SELECTING_HAND" and c.raw["blind"]["chips"] > 1:
            c.raw["blind"]["chips"] = 1  # any hand will do
            c.g.load_state(json.dumps(c.raw))
            c.read()
        _, info = J.Table.live(c.page.table, WEIGHTS, 1, c.previous, 42)
        steps = dice.choice(json.loads(info)["candidates"])["steps"]
        if not all(c.step(code) for code in steps):
            break
    assert c.page.view["ante"] > 2 and c.page.view["stake"] == stake


class Process:
    def __init__(self, root):
        self.child = subprocess.Popen([sys.executable, "-B", str(root / "service.py"), "--threads", "2"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.id = 0

    def send(self, m):
        self.child.stdin.write(m if type(m) is bytes else (json.dumps(m) + "\n").encode())
        self.child.stdin.flush()

    def read(self):
        return json.loads(self.child.stdout.readline())

    def call(self, m):
        self.send(m)
        return self.read()

    def ask(self, client, **more):
        self.id += 1
        targets = {zone: [f"{zone}:{i}" for i in range(len(client.page.view[zone]))] for zone in service.ZONES}
        self.send(dict(dict(v=1, op="ask", game="game", point="p", id=self.id, page=client.n, targets=targets, previous=client.previous, ready=True, think=False), **more))

    def quit(self):
        assert self.call(dict(v=1, op="quit"))["event"] == "bye"
        assert self.child.wait(20) == 0


@pytest.fixture(scope="module")
def package(tmp_path_factory):
    """What a package has at its root, with weights nobody trained."""
    root = tmp_path_factory.mktemp("package")
    shutil.copy(Path(service.__file__), root)
    shape = net.Shape(layers=1, width=32, heads=2)
    net.save(root / "w.pt", shape, None, dict(net_average=net.Net(shape).state_dict(), estimate=torch.from_numpy(WEIGHTS)))
    digest = hashlib.sha256((root / "w.pt").read_bytes()).hexdigest()
    (root / "manifest.json").write_text(json.dumps(dict(package="test", weights="w.pt", sha256=digest, engine=J.DIGEST, inputs=J.INPUTS, torch=torch.__version__)))
    return root


@pytest.fixture
def process(package):
    p = Process(package)
    ready = p.call(dict(v=1, op="hello", need=["visible-v2", "counts-v1", "targets", "immediate", "rollout", "cancel", "chances-v1"]))
    assert ready["event"] == "ready" and ready["package"] == "test"
    yield p
    p.child.kill()
    p.child.wait()


@pytest.mark.parametrize("p, stake, told", [
    (0.5, 1, 0.949310), (0.5, 3, 0.949310), (0.5, 4, 0.800592), (0.5, 5, 0.800592), (0.873, 2, 0.994539),
    (0.0, 1, 0.000357), (1.0, 1, 0.999999), (0.0, 5, 0.000101), (0.0, 6, 0.0), (0.5, 7, 0.5), (1.0, 8, 1.0),
])
def test_the_chance_to_win_is_fitted_on_the_lower_stakes(p, stake, told):
    assert service.fitted(p, stake) == pytest.approx(told, abs=1e-6)


@pytest.mark.parametrize("stake", (1, 8))
def test_what_the_network_says_comes_with_the_immediate_advice_alone(process, package, stake):
    c = Client(opening(7740000000011, stake=stake))
    c.step("select")
    assert process.call(c.message())["event"] == "page"
    process.ask(c, think=True)
    now = process.read()
    assert now["event"] == "immediate", now
    rest = [process.read()]
    while rest[-1]["event"] in ("thinking", "update"):
        rest.append(process.read())
    assert {m["event"] for m in rest} == {"thinking", "update", "end"} and not any({"win", "likes"} & m.keys() for m in rest), rest
    # The same from the network itself.
    kept = net.load(package / "w.pt", torch.device("cpu"))
    model = net.Net(net.Shape(**kept["shape"])).eval()
    model.load_state_dict(kept["net_average"])
    state, info = J.Table.live(c.page.table, WEIGHTS, 2, c.previous, service.SAMPLE)
    logits, reached = (x[0] for x in thought.ask(model, state.observe(), np.array([0])))
    names = {zone: [f"{zone}:{i}" for i in range(len(c.page.view[zone]))] for zone in service.ZONES}
    steps = {x["index"]: service.plan(x, names)["steps"] for x in json.loads(info)["candidates"]}
    odds = {text(steps[i]): float(p) for i, p in enumerate(logits.softmax(-1)) if p >= 0.001}
    assert now["win"] == pytest.approx(service.fitted(float(reached[-1]), stake), abs=1e-5)
    assert len(now["likes"]) == len(odds) > 1 and now["likes"][0]["steps"] == now["action"]["steps"]
    assert {text(x["steps"]): x["p"] for x in now["likes"]} == pytest.approx(odds, abs=1e-5)
    assert [x["p"] for x in now["likes"]] == sorted((x["p"] for x in now["likes"]), reverse=True)
    process.quit()


def test_of_the_only_option_nothing_is_said(process):
    c = table(7740000000012, [])
    c.raw["blind"]["chips"] = 1
    c.g.load_state(json.dumps(c.raw))
    c.read()
    c.step("play 1")
    assert c.raw["state"] == "ROUND_EVAL" and process.call(c.message())["event"] == "page"
    process.ask(c, think=True)
    now, end = process.read(), process.read()
    assert now["event"] == "immediate" and not {"win", "likes"} & now.keys()
    assert end["reason"] == "forced" and not {"win", "likes"} & end.keys()
    process.quit()


def test_the_process_goes_on_from_the_counts_another_one_gave(process, package):
    c, kept, turns = table(7740000000007, [(1, 7, 2)] * 2, jokers=("dna",), boss="pillar"), None, ("play 1", "discard 3", "play 5")
    assert process.call(c.message())["counts"] == c.counts.kept()
    for i, code in enumerate(turns):
        turned = c.turned(code)
        c.step(code)
        if i == 1:
            process.quit()
            process.__init__(package)
            assert process.call(dict(v=1, op="hello", need=["counts-v1"]))["event"] == "ready"
            assert process.call(before) == dict(told, n=before["n"])
        told = process.call(c.message(code, turned))
        assert told == dict(v=1, event="page", game="game", n=c.n, counts=c.counts.kept())
        before = c.message(counts=told["counts"])
        process.ask(c)
        now, end = process.read(), process.read()
        assert now["event"] == "immediate" and end["reason"] in ("off", "forced") and end["action"] == now["action"]
    process.quit()


def test_a_page_that_is_refused_leaves_none_to_ask_about(process):
    c = Client(opening(7740000000008))
    process.ask(c)
    assert process.read()["code"] == "stale"
    assert process.call(c.message())["event"] == "page"
    for page, game in ((c.n + 1, "game"), (c.n, "other"), (None, "game")):
        process.ask(c, page=page, game=game)
        m = process.read()
        assert (m["event"], m["code"], m["id"]) == ("reject", "stale", process.id)
    assert process.call(dict(c.message(), n=5, command="select")) == dict(v=1, event="page-error", game="game", n=5, code="order")
    process.ask(c)
    assert process.read()["code"] == "stale"
    # What cannot be answered by its number leaves none either.
    assert process.call(c.message())["event"] == "page"
    assert process.call(dict(c.message(), n=-1)) == dict(v=1, event="reject", code="invalid")
    process.ask(c)
    assert process.read()["code"] == "stale"
    assert process.call(c.message())["event"] == "page"
    process.ask(c, visible=c.message()["visible"])
    m = process.read()
    assert (m["event"], m["code"]) == ("error", "invalid")
    for unnamed in (dict(id=1e400), dict(point="\ud800")):
        process.ask(c, **unnamed)
        assert process.read() == dict(v=1, event="reject", code="invalid")
    process.quit()


@pytest.mark.parametrize("change, answer", [
    (dict(v=None), dict(event="page-error", game="game", n=1, code="invalid")), (dict(v=2), dict(event="reject", game="game", n=1, code="protocol")),
    (dict(n=1e400), dict(event="reject", code="invalid")), (dict(game="\ud800"), dict(event="reject", code="invalid")),
])
def test_a_page_sent_amiss_ends_the_one_before_it_all_the_same(process, change, answer):
    c = table(7740000000010, [])
    assert process.call(c.message())["event"] == "page"
    process.ask(c, think=True)
    assert [process.read()["event"] for _ in range(2)] == ["immediate", "thinking"]
    m = dict(c.message(), n=1, command="discard 1") | change
    process.send({k: x for k, x in m.items() if x is not None or k != "v"})
    told = process.read()
    while told["event"] == "update":
        told = process.read()
    assert (told["event"], told["reason"], told["action"]) == ("end", "superseded", None)
    assert process.read() == dict(answer, v=1)
    process.ask(c)
    assert process.read()["code"] == "stale"
    process.quit()


def test_a_new_page_ends_the_thought_on_the_one_before(process):
    c = table(7740000000009, [])
    assert process.call(c.message())["event"] == "page"
    process.ask(c, think=True)
    assert [process.read()["event"] for _ in range(2)] == ["immediate", "thinking"]
    c.step("discard 1")
    process.send(c.message("discard 1"))
    told = process.read()
    while told["event"] == "update":
        told = process.read()
    assert (told["event"], told["reason"], told["action"]) == ("end", "superseded", None)
    assert process.read() == dict(v=1, event="page", game="game", n=c.n, counts=c.counts.kept())
    process.ask(c, think=True, budget_ms=0)
    now, told = process.read(), process.read()
    while told["event"] == "thinking":
        told = process.read()
    assert (told["reason"], told["stage"], told["action"]) == ("deadline", 0, now["action"])
    process.quit()
