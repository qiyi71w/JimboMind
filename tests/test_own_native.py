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


def test_made_up_builds_of_two_seeds_differ(weights):
    def builds(seed):
        blinds = J.Blinds()
        blinds.synthesize(3000, seed)
        return {tuple(row) for row in np.round(blinds.table(), 3).tolist()}

    # Neighbouring seeds, and seeds closer than the number of builds.
    a, b, c = builds(7), builds(8), builds(1000)
    assert len(a) > 2500 and len(a & b) < 30 and len(a & c) < 30
    assert a == builds(7)
