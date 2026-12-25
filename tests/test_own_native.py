"""The batch interfaces of the native module."""

import numpy as np
import pytest

J = pytest.importorskip("jimbomind_native")

DECKS = ["b_red", "b_plasma"]


@pytest.fixture
def weights():
    layers = [J.FEATURES, *J.HIDDEN, 2]
    n = sum((a + 1) * b for a, b in zip(layers, layers[1:]))
    return np.random.default_rng(0).normal(0, 0.03, n).astype(np.float32)


def same(a, b):
    return all(np.array_equal(a[k], b[k]) for k in a)


def test_a_batch_with_an_action_nobody_offers_changes_nothing(weights):
    table = J.Table(4, weights, 1000, DECKS)
    twin = J.Table(4, weights, 1000, DECKS)
    before = table.observe()
    good = before["offered"].argmax(1)
    for wrong in (-1, int((~before["offered"][3]).argmax()), J.ACTIONS + 5):
        with pytest.raises(ValueError, match="seat 3"):
            table.step(np.array([*good[:3], wrong]))
        assert same(table.observe(), before) and table.dealt() == twin.dealt()
    table.step(good)
    twin.step(good)
    assert same(table.observe(), twin.observe())


def play(weights, games, **how):
    """Leaves every shop at once. Returns by game where it ended and what its blinds count for, and the shares of all
    blinds played."""
    table = J.Table(min(games, 256), weights, 2000, DECKS, games=games, skips=False, **how)
    ends, shares = {}, []
    while len(ends) < games:
        v = table.observe()
        live = v["offered"].any(1)
        r = table.step(np.where(live, v["offered"].argmax(1), 0))
        assert (r["share"][live & ~r["fought"] & ~r["over"]] == 1).all()
        shares += r["share"][r["fought"]].tolist()
        ends |= {int(r["game"][i]): (int(r["place"][i]), float(r["passed"][i])) for i in np.flatnonzero(r["over"])}
    return ends, shares


def test_a_table_can_stop_before_every_blind(weights):
    plain, _ = play(weights, 40)
    paused, shares = play(weights, 40, pause=True)
    assert paused == plain
    assert set(shares) <= {0.0, 1.0} and len(shares) == sum(place + 1 for place, _ in paused.values())
    assert all(place == passed for place, passed in paused.values())


def test_playing_blinds_several_times_leaves_the_chances_as_they_are(weights):
    """Blinds passed on average, played once and up to six times."""
    once = np.array([passed for _, passed in play(weights, 4000, pause=True)[0].values()])
    ends, shares = play(weights, 4000, pause=True, tries=6)
    split = np.array([passed for _, passed in ends.values()])
    assert len(set(np.round(shares, 4))) > 5
    error = np.hypot(once.std(), split.std()) / 4000**0.5
    assert abs(once.mean() - split.mean()) < 3 * error
    assert np.mean([place for place, _ in ends.values()]) > once.mean() + 10 * error


def test_some_games_begin_at_a_later_ante(weights):
    # As the deal has it: `late` of the games, on the same decks, never with fewer chips asked for.
    table = J.Table(256, weights, 2000, DECKS, skips=False, pause=True, late=0.5, ease=(1.0, 2.0))
    begun, seen, late = table.observe()["place"], [], []
    for _ in range(120):
        r = table.step(table.observe()["offered"].argmax(1))
        first = r["over"] & (r["game"] < 256)
        for i in np.flatnonzero(first):
            assert (begun[i] >= 3) == r["late"][i] and begun[i] % 3 == 0 and r["place"][i] >= begun[i]
            assert (r["halvings"][i] == 0) == r["late"][i]
        seen += r["game"][first].tolist()
        late += r["late"][r["over"]].tolist()
    assert len(seen) == 256 and {int(b) // 3 for b in begun} == {0, *range(2, 8)}
    assert np.mean(late) == pytest.approx(0.5, abs=0.06)


def test_late_games_go_on_from_where_earlier_runs_stood(weights):
    """Buys whatever it can, which takes one run in ten to ante 3. Every game is played on the deck its number says."""
    seats = 256
    table = J.Table(seats, weights, 5000, DECKS, skips=False, pause=True, late=0.5, relive=1.0)
    stood, again, late, backs = {}, 0, np.zeros(seats, bool), {}
    begun = np.ones(seats, bool)
    for _ in range(100):
        view = table.observe()
        last = np.cumsum(view["counts"])
        seat = np.repeat(np.arange(seats), view["counts"])
        use = 2 + 2 * (np.arange(len(seat)) - (last - view["counts"])[seat])
        buys = np.full(seats, J.ACTIONS)
        can = np.isin(view["areas"], (2, 5)) & view["offered"][seat, use]
        np.minimum.at(buys, seat[can], use[can])
        late = np.where(begun, view["place"] >= 6, late)
        # Ante, blind, money and every card on the table, by deck and blind.
        told = {
            i: (view["global"][i, 20:37].tobytes(), view["ids"][last[i] - view["counts"][i] : last[i]].tobytes())
            for i in np.flatnonzero((view["global"][:, 1] == 1) & (view["place"] >= 6) & (view["place"] % 3 == 0))
        }
        where = {i: (int(view["global"][i, 4:20].argmax()), int(view["place"][i])) for i in told}
        for i in told:
            if not late[i]:
                stood.setdefault(where[i], set()).add(told[i])
        for i in told:
            if begun[i] and late[i] and where[i] in stood:
                assert told[i] in stood[where[i]]
                again += 1
        r = table.step(np.where(buys < J.ACTIONS, buys, view["offered"].argmax(1)))
        begun = r["over"]
        for k, back in zip(r["game"][begun] % len(DECKS), r["deck"][begun]):
            backs.setdefault(int(k), set()).add(int(back))
    assert again > 100
    assert sorted(map(len, backs.values())) == [1, 1] and backs[0] != backs[1]


def test_a_run_taken_up_where_it_is_lost_says_so(weights):
    table = J.Table(64, weights, 6000, DECKS, skips=False, pause=True)
    for _ in range(12):
        table.step(table.observe()["offered"].argmax(1))
    seats = np.flatnonzero(table.observe()["global"][:, 0] == 1).tolist()
    on = table.fork(seats, [0] * len(seats), list(range(len(seats))))
    lost = on.observe()["counts"] == 0
    assert 0 < lost.sum() < len(seats)
    r = on.step(on.observe()["offered"].argmax(1))
    assert r["over"][lost].all() and not r["won"][lost].any() and (r["share"][lost] == 0).all()


def test_ranges_of_made_up_builds_share_none_unless_they_meet(weights):
    def builds(first):
        blinds = J.Blinds()
        blinds.synthesize(3000, first)
        return {tuple(row) for row in blinds.table().tolist()}

    a, b, c = builds(7), builds(3007), builds(1507)
    assert len(a) > 2500 and len(a & b) < 5 and 1200 < len(a & c) < 1505
    assert a == builds(7)


def test_a_look_tries_unseen_cards_on_several_deals(weights):
    table = J.Table(64, weights, 3000, DECKS, skips=False, pause=True)
    for _ in range(40):
        view = table.observe()
        table.step((view["offered"] * np.arange(1, J.ACTIONS + 1) % 7).argmax(1))
    view = table.observe()
    seats = np.flatnonzero(view["offered"][:, 1])[:12].tolist()
    assert len(seats) > 4
    r = table.peek(seats, 5, 3)
    came = r["came"][:, 0] * 1000 + r["came"][:, 1]
    for i in seats:
        mine = r["seat"] == i
        times = np.bincount(r["action"][mine], minlength=J.ACTIONS)
        assert ((times > 0) == view["offered"][i]).all() and times[1] == 3 and set(times) <= {0, 1, 3}
        rerolled = r["global"][mine & (r["action"] == 1)]
        assert len(came[mine]) == times.sum() and len(rerolled) == 3
    assert (table.observe()["global"] == view["global"]).all()


def test_other_deals_change_what_chance_brought_and_nothing_else(weights):
    table, twin = (J.Table(64, weights, 4000, DECKS, skips=False, pause=True, tries=2, redeals=r) for r in (3, 0))
    tokens = lambda v, i: v["ids"][v["counts"][:i].sum() :][: v["counts"][i]].tolist()
    alike, compared = 0, 0
    for _ in range(120):
        view = table.observe()
        assert same(view, twin.observe())
        # Now and then the first thing on offer, else on to the next blind.
        actions = np.where(view["offered"][:, 1], 1, np.where(np.arange(64) % 3 == 0, view["offered"].argmax(1), J.ACTIONS - 1 - view["offered"][:, ::-1].argmax(1)))
        ends = table.step(actions)
        twin.step(actions)
        others, after = table.others(), table.observe()
        assert len(twin.others()["seat"]) == 0
        times = np.bincount(others["seat"], minlength=64)
        assert set(times) <= {0, 3}
        assert (times[(ends["fought"] | (actions == 1)) & ~ends["over"]] == 3).all()
        for k, i in enumerate(others["seat"]):
            assert others["place"][k] == after["place"][i] and (others["came"][k] == after["came"][i]).all()
            # Deck, ante, blind and money are what they are. (Shops and packs that leave no choice are passed over.)
            assert (others["global"][k, 4:37] == after["global"][i, 4:37]).all()
            alike += tokens(others, k) == tokens(after, i)
            compared += 1
    assert compared > 500 and alike < 0.2 * compared
    # The deals differ from each other as well.
    shops = [tokens(others, k) for k in range(len(others["seat"]))]
    assert sum(a == b for a, b in zip(shops, shops[1:])) < 0.2 * len(shops)


def test_chances_are_told_from_the_table_alone(weights):
    torch = pytest.importorskip("torch")
    from jimbomind.own.net import Batch, Net, Shape

    torch.manual_seed(0)
    if not torch.cuda.is_available():
        pytest.skip("states go to the GPU")
    device = torch.device("cuda")
    net = Net(Shape(32, 1, 2)).to(device)
    for p in net.parameters():
        torch.nn.init.normal_(p, std=0.1)
    table = J.Table(2400, weights, 5000, DECKS, skips=False, pause=True)
    for _ in range(6):
        view = table.observe()
        table.step((view["offered"] * np.arange(1, J.ACTIONS + 1) % 7).argmax(1))
    batch = Batch.of(table.observe(), device)
    assert (batch.items[:, J.WEAKEST] > 0).any() and (batch.items[:, J.TOLD :] != 0).any()
    with torch.no_grad():
        logits, chances, _ = net(batch)
        assert torch.isfinite(logits).equal(batch.offered)
        # A decision looks the same among others, however long those are, as alone.
        for i in (3, 1000, 2399):
            one, told, _ = net(batch.take(torch.tensor([i])))
            assert torch.allclose(one[batch.offered[i : i + 1]], logits[i][batch.offered[i]], atol=1e-4)
            assert torch.allclose(told[0], chances[i], atol=1e-4)
        # What acting would change moves the actions' scores; the chances are the same without it.
        batch.items[:, J.TOLD :] += 1.0
        batch.items[:, J.WEAKEST] += 1.0
        moved, told, _ = net(batch)
        assert not torch.allclose(moved[batch.offered], logits[batch.offered], atol=1e-2) and torch.equal(told, chances)
        batch.items = batch.items[:, : J.TOLD]
        assert torch.allclose(net.foretell(batch), chances, atol=1e-4)


def test_arena_takes_arrays_of_the_right_shape_only():
    arena = J.Arena(2)
    for i in range(2):
        arena.start(i, "b_red", 8_000_000_000_000 + i)
    before = arena.status().tolist()
    actions = np.zeros(2, np.int32)
    with pytest.raises(ValueError):
        arena.step(actions, np.full((5, 2), -1, np.int32))
    assert arena.status().tolist() == before
    assert len(arena.step(actions, np.full((2, 5), -1, np.int32))["over"]) == 2
