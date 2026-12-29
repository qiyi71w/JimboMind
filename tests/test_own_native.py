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
    for wrong in (J.LEAVE - 1, int((~before["offered"][3]).argmax()), J.ACTIONS + 5):
        with pytest.raises(ValueError, match="seat 3"):
            table.step(np.array([*good[:3], wrong]))
        assert same(table.observe(), before) and table.dealt() == twin.dealt()
    table.step(good)
    twin.step(good)
    assert same(table.observe(), twin.observe())


def test_a_step_takes_arrays_that_lie_row_by_row_only(weights):
    table = J.Table(4, weights, 1000, DECKS)
    before = table.observe()
    good = before["offered"].argmax(1)
    deals = np.array([[0] * 4, [3] * 4])
    for wrong in ((np.repeat(good, 2)[::2], deals), *((good, a) for a in (np.asfortranarray(deals), deals.T.copy(), deals.ravel()[None]))):
        with pytest.raises(ValueError, match="rows"):
            table.step(*wrong)
        assert same(table.observe(), before)
    table.step(good, deals)


def play(weights, games, **how):
    """Leaves every shop at once and makes the moves rated best. Returns by game where it ended, and how many blinds were
    played in all."""
    table = J.Table(min(games, 256), weights, 2000, DECKS, games=games, **how)
    ends, fought = {}, 0
    while len(ends) < games:
        v = table.observe()
        live = v["offered"].any(1)
        r = table.step(np.where(live, v["offered"].argmax(1), 0))
        fought += int(r["fought"].sum())
        ends |= {int(r["game"][i]): int(r["place"][i]) for i in np.flatnonzero(r["over"])}
    return ends, fought


def test_a_table_can_stop_after_every_blind(weights):
    plain, _ = play(weights, 40)
    paused, fought = play(weights, 40, pause=True)
    assert paused == plain
    assert fought == sum(place + 1 for place in paused.values())


def test_ranges_of_made_up_builds_share_none_unless_they_meet(weights):
    def builds(first):
        blinds = J.Blinds()
        blinds.synthesize(3000, first)
        return {tuple(row) for row in blinds.table().tolist()}

    a, b, c = builds(7), builds(3007), builds(1507)
    assert len(a) > 2500 and len(a & b) < 5 and 1200 < len(a & c) < 1505
    assert a == builds(7)


def test_other_deals_change_what_chance_brought_and_nothing_else(weights):
    table, twin = (J.Table(64, weights, 4000, DECKS, pause=True) for _ in range(2))
    again = np.repeat([[0], [3]], 64, axis=1)
    tokens = lambda v, i: v["ids"][v["counts"][:i].sum() :][: v["counts"][i]].tolist()
    alike, compared = 0, 0
    for _ in range(120):
        view = table.observe()
        assert same(view, twin.observe())
        # Now and then the first thing on offer, else on to the next blind.
        actions = np.where(view["offered"][:, 1], 1, np.where(np.arange(64) % 3 == 0, view["offered"].argmax(1), J.ACTIONS - 1 - view["offered"][:, ::-1].argmax(1)))
        ends = table.step(actions, again)
        twin.step(actions)
        others, after = table.others(), table.observe()
        assert len(twin.others()["seat"]) == 0
        times = np.bincount(others["seat"], minlength=64)
        assert set(times) <= {0, 3}
        assert (times[(ends["fought"] | (actions == 1)) & ~ends["over"]] == 3).all() and (others["share"] == 0.25).all()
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


def test_a_run_that_ends_is_told_of_with_what_other_deals_would_have_led_to(weights):
    """Without them its loss would count in full, while the luck of those that go on is taken out."""
    table, again = J.Table(64, weights, 5000, DECKS, pause=True), np.repeat([[3], [0]], 64, axis=1)
    lost = lived = 0
    for _ in range(60):
        ends = table.step(table.observe()["offered"].argmax(1), again)
        others, over = table.others(), ends["over"] & ~ends["won"]
        # More where the last hand was the only move left.
        assert (np.bincount(others["seat"], minlength=64)[over] >= 3).all()
        lost += over.sum()
        lived += (~others["over"][over[others["seat"]]]).sum()
    assert lost > 50 and lived > 0


def test_an_empty_seat_has_nothing_more_to_tell(weights):
    """Other deals belong to the step they were dealt in."""
    table, again = J.Table(16, weights, 5000, DECKS, games=16, pause=True), np.repeat([[3], [0]], 16, axis=1)
    idle = np.zeros(16, bool)
    while not idle.all():
        view = table.observe()
        over = table.step(view["offered"].argmax(1), again)["over"]
        times = np.bincount(table.others()["seat"], minlength=16)
        assert not times[idle].any() and (times[over] >= 3).all()
        idle |= over


def test_dealing_again_leaves_the_real_games_as_they_are(weights):
    table, twin = (J.Table(64, weights, 6000, DECKS, pause=True) for _ in range(2))
    r, told = np.random.default_rng(0), 0
    for _ in range(200):
        view = table.observe()
        assert same(view, twin.observe())
        actions = np.array([r.choice(np.flatnonzero(o)) for o in view["offered"]])
        assert same(table.step(actions, r.integers(0, 4, (2, 64))), twin.step(actions))
        told += len(table.others()["seat"])
    assert told > 5000 and table.dealt() == twin.dealt() > 100


def test_copies_are_played_to_the_end_of_a_round(weights):
    table, twin = (J.Table(64, weights, 7000, DECKS) for _ in range(2))
    r, ended, unlike = np.random.default_rng(0), 0, 0
    for _ in range(12):
        view = table.observe()
        actions = np.array([r.choice(np.flatnonzero(o)) for o in view["offered"]])
        at = np.repeat(np.arange(64), 2)
        deals = np.tile([0, 1], 64)
        (copies, ends), (again, _) = (table.branch(at, actions[at], deals) for _ in range(2))
        shown, before = copies.observe(), view["place"][at]
        inside = view["global"][at, J.SPARE] > 0
        assert same(shown, again.observe())
        unlike += (shown["global"][::2] != shown["global"][1::2]).any(1).sum()
        over, left = ends["over"].copy(), ends["fought"] & ~ends["over"]
        while not over.all():
            shown = copies.observe()
            # What is over shows nothing any more; what has fought its round shows what it faces then, once.
            assert ((shown["counts"] > 0) == ~over).all()
            assert (shown["place"][left] - before[left] >= 1).all() and (shown["place"][left & inside] - before[left & inside] == 1).all()
            playing = shown["global"][:, J.SPARE] > 0
            assert not playing[left].any() and (playing == ~over & ~left)[inside].all()
            ends = copies.step(np.where(over | left, 0, shown["offered"].argmax(1)))
            ended += left.sum()
            over |= left | ends["over"]
            left = ends["fought"] & ~ends["over"]
        with pytest.raises(ValueError, match="not offered"):
            table.branch(np.zeros(1, np.int64), np.full(1, view["offered"].shape[1]), np.zeros(1, np.int64))
        # The runs themselves know nothing of it.
        assert same(table.step(actions), twin.step(actions))
    assert ended > 500 and unlike > 500 and same(table.observe(), twin.observe())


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
    table = J.Table(2400, weights, 5000, DECKS, pause=True)
    for _ in range(6):
        view = table.observe()
        table.step((view["offered"] * np.arange(1, J.ACTIONS + 1) % 7).argmax(1))
    batch = Batch.of(table.observe(), device)
    # Moves of a round say there, too, how much worse than the best they are rated.
    assert (batch.items[:, J.WEAKEST] != 0).any() and (batch.items[:, J.TOLD :] != 0).any()
    with torch.no_grad():
        logits, chances = net(batch)
        assert torch.isfinite(logits).equal(batch.offered)
        # A decision looks the same among others, however long those are, as alone.
        for i in (3, 1000, 2399):
            one, told = net(batch.take(torch.tensor([i])))
            assert torch.allclose(one[batch.offered[i : i + 1]], logits[i][batch.offered[i]], atol=1e-4)
            assert torch.allclose(told[0], chances[i], atol=1e-4)
        # What acting would change moves the actions' scores; the chances are the same without it.
        batch.items[:, J.TOLD :] += 1.0
        batch.items[:, J.WEAKEST] += 1.0
        moved, told = net(batch)
        assert not torch.allclose(moved[batch.offered], logits[batch.offered], atol=1e-2) and torch.equal(told, chances)
        batch.items = batch.items[:, : J.TOLD]
        assert torch.allclose(net.foretell(batch), chances, atol=1e-4)


def test_a_blind_is_skipped_as_often_as_the_gate_says_and_the_rest_is_shared_as_before(weights):
    torch = pytest.importorskip("torch")
    from jimbomind.own.net import Batch, Net, Shape

    torch.manual_seed(0)
    if not torch.cuda.is_available():
        pytest.skip("states go to the GPU")
    device = torch.device("cuda")
    net = Net(Shape(32, 1, 2)).to(device)
    for p in net.parameters():
        torch.nn.init.normal_(p, std=0.1)
    batch = Batch.of(J.Table(500, weights, 6000, DECKS).observe(), device)
    whose = torch.repeat_interleave(torch.arange(500), batch.counts).to(device)
    tags = batch.offered.new_zeros(500, J.ACTIONS)
    which = torch.cat([torch.arange(int(n)) for n in batch.counts]).to(device)
    tags[whose, J.VERBS + 2 * which] = batch.areas == J.TAG
    skips = batch.offered & tags
    assert skips.any(-1).all()  # the first blind of any game can be skipped
    batch.offered[:, 1] = True  # as if there were more to do than to play or to skip
    net.skip.weight.data.zero_()
    shares = []
    for bias in (-2.0, 1.0):
        net.skip.bias.data.fill_(bias)
        with torch.no_grad():
            chances = net(batch)[0].softmax(-1)
        assert torch.allclose(chances[skips], torch.full_like(chances[skips], bias).sigmoid(), atol=1e-4)
        rest = chances.masked_fill(skips, 0.0)
        shares.append(rest / rest.sum(-1, keepdim=True))
    assert torch.allclose(*shares, atol=1e-4) and (shares[0].max(-1).values < 0.99).any()
    # What comes of skipping teaches the gate, and the layers what to tell it, but none of the other scores.
    torch.nn.init.normal_(net.skip.weight, std=0.1)
    net(batch)[0].log_softmax(-1)[skips].sum().backward()
    moved = {k: float(p.grad.abs().max()) for k, p in net.named_parameters() if p.grad is not None}
    assert moved["skip.weight"] > 1 and max(v for k, v in moved.items() if k.startswith("blocks.")) > 1e-2
    assert max(v for k, v in moved.items() if k.startswith(("verbs.", "acts.", "rate.", "weigh."))) < 1e-3


def test_arena_takes_arrays_of_the_right_shape_and_layout_only():
    arena = J.Arena(2)
    for i in range(2):
        arena.start(i, "b_red", 8_000_000_000_000 + i)
    before = arena.status().tolist()
    actions, picks = np.zeros(2, np.int32), np.full((2, 5), -1, np.int32)
    for wrong in ((actions, np.full((5, 2), -1, np.int32)), (actions, np.asfortranarray(picks)), (np.zeros(4, np.int32)[::2], picks)):
        with pytest.raises(ValueError):
            arena.step(*wrong)
        assert arena.status().tolist() == before
    sizes = [((2, J.OBS_SIZE), "f4"), ((2, J.SEL_F), "f4"), ((2, J.N_ACTIONS), "u1"), ((2, 32, 3), "i4"), ((2, 32), "i4")]
    seen = [np.zeros(*s) for s in sizes]
    for i, a in enumerate(seen):
        wrong = [*seen[:i], np.asfortranarray(a), *seen[i + 1 :]]
        with pytest.raises(ValueError, match="row by row"):
            arena.observe(*wrong)
        assert not any(w.any() for w in wrong)
    arena.observe(*seen)
    assert seen[0].any(1).all() and seen[2].any(1).all()
    assert len(arena.step(actions, picks)["over"]) == 2
