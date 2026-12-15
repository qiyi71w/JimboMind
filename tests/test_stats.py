import math

import pytest

from jimbomind import stats
from jimbomind.panel import DECKS


def test_all_deck_win_rate_is_the_mean_of_deck_rates_with_stratified_variance():
    # Deck i has 10 games and i wins (i = 0..9, then 0..4): rates i/10.
    wins = [i % 10 for i in range(15)]
    outcomes = [(d, g < w) for d, w in zip(DECKS, wins) for g in range(10)]
    e = stats.all_deck_win_rate(outcomes)
    rates = [w / 10 for w in wins]
    assert e.value == pytest.approx(sum(rates) / 15)
    var = sum(p * (1 - p) * 10 / 9 / 10 for p in rates) / 15 ** 2
    assert e.se == pytest.approx(math.sqrt(var))
    assert e.ci95 == pytest.approx((e.value - 1.959963984540054 * e.se, e.value + 1.959963984540054 * e.se))


def test_known_example_numbers():
    # 15 decks x 200 games at 50%: the panel's worst case, half-width ~1.79 pp.
    outcomes = [(d, g % 2 == 0) for d in DECKS for g in range(200)]
    e = stats.all_deck_win_rate(outcomes)
    assert e.value == pytest.approx(0.5)
    assert 1.959963984540054 * e.se == pytest.approx(0.0179, abs=1e-4)


def test_win_rate_weights_decks_equally_not_games():
    outcomes = [(DECKS[0], True)] * 100 + [(DECKS[0], False)] * 100
    outcomes += [(d, g == 0) for d in DECKS[1:] for g in range(10)]
    assert stats.all_deck_win_rate(outcomes).value == pytest.approx((0.5 + 14 * 0.1) / 15)


def test_missing_deck_is_refused():
    with pytest.raises(ValueError):
        stats.all_deck_win_rate([(d, True) for d in DECKS[:14] for _ in range(3)])


def test_paired_difference_known_example():
    a, b = {}, {}
    for i, d in enumerate(DECKS):
        for g in range(4):
            oid = f"{d}/{g}"
            a[oid] = (d, g < 2)            # a wins games 0, 1
            b[oid] = (d, g in (1, 2))      # b wins games 1, 2  -> differences 1, 0, -1, 0 on every deck
    e, per_deck = stats.paired_difference(a, b)
    assert e.value == pytest.approx(0.0)
    # Per deck: sample variance of (1, 0, -1, 0) = 2/3, over n = 4.
    assert e.se == pytest.approx(math.sqrt(15 * (2 / 3) / 4) / 15)
    assert per_deck[DECKS[0]] == (4, 0.0)


def test_paired_difference_detects_a_better_agent():
    a = {f"{d}/{g}": (d, g < 3) for d in DECKS for g in range(10)}
    b = {f"{d}/{g}": (d, g < 1) for d in DECKS for g in range(10)}
    e, _ = stats.paired_difference(a, b)
    assert e.value == pytest.approx(0.2)
    # differences: two 1s and eight 0s per deck -> s^2 = (2 * 0.8^2 + 8 * 0.2^2) / 9
    s2 = (2 * 0.8 ** 2 + 8 * 0.2 ** 2) / 9
    assert e.se == pytest.approx(math.sqrt(15 * s2 / 10) / 15)
    # se = sqrt(4/15) / 15 = 0.0344265; 95% CI = 0.2 -/+ 1.95996 * se
    assert e.ci95 == pytest.approx((0.132526, 0.267474), abs=1e-6)


def test_paired_runs_must_share_openings():
    with pytest.raises(ValueError):
        stats.paired_difference({"x": (DECKS[0], True)}, {"y": (DECKS[0], True)})


def test_a_difference_of_differences_pairs_each_opening_across_four_runs():
    wins = {"a": (1, 1, 0, 0), "b": (1, 0, 0, 0), "c": (0, 1, 1, 0), "d": (0, 1, 0, 0)}
    runs = {k: {f"{d}/{g}": (d, bool(w[g])) for d in DECKS for g in range(4)} for k, w in wins.items()}
    e, per_deck = stats.paired_contrast([(1, runs["a"]), (-1, runs["b"]), (-1, runs["c"]), (1, runs["d"])])
    # Per opening (a - b) - (c - d) = (0, 1, 0, 0) - (0, 0, 1, 0) = (0, 1, -1, 0) on every deck: mean 0, s^2 2/3.
    assert e.value == pytest.approx(0.0) and per_deck[DECKS[0]] == (4, 0.0)
    assert e.se == pytest.approx(math.sqrt(15 * (2 / 3) / 4) / 15)
