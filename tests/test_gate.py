"""The vanilla gate decision on known examples: the unfinished-comparison share and its 5% rule, the 3/N bound on the
simulator's bias when no win/loss flips, and the vanilla win rate reported on its own."""
import pytest

from jimbomind import gate
from jimbomind.panel import DECKS


def games(n, *, unfinished=0, environment=0, flips=0, vanilla_wins=0, per_deck=None):
    """n games over the 15 decks in turn; the first `unfinished` are unfinished comparisons, the next `environment`
    environment faults, the next `flips` won on the simulator only; the first `vanilla_wins` of the rest won on both."""
    out = []
    for i in range(n):
        deck = DECKS[i % len(DECKS)] if per_deck is None else per_deck
        g = {"id": f"{deck}/{i}", "deck": deck, "unfinished": False, "environment": False,
             "sim_won": False, "vanilla_won": False}
        rest = i - unfinished - environment - flips
        if i < unfinished:
            g["unfinished"] = True
        elif i < unfinished + environment:
            g["environment"] = True
        elif i < unfinished + environment + flips:
            g["sim_won"] = True
        elif rest < vanilla_wins:
            g["sim_won"] = g["vanilla_won"] = True
        out.append(g)
    return out


@pytest.mark.parametrize("n, unfinished, passed", [
    (20, 0, True), (20, 1, True), (20, 2, False),      # 5% of 20 is one game
    (60, 3, True), (60, 4, False),                     # exactly 5% passes, more does not
    (600, 30, True), (600, 31, False),
    (30, 1, True), (30, 2, False),                     # 30 games allow 1.5
])
def test_more_than_5_percent_unfinished_does_not_pass(n, unfinished, passed):
    d = gate.decide(games(n, unfinished=unfinished))
    assert d["passed"] is passed
    assert d["unfinished_share"] == pytest.approx(unfinished / n)
    assert len(d["unfinished"]) == unfinished


@pytest.mark.parametrize("faults, passed", [(1, True), (2, False), (20, False)])
def test_exhausted_environment_replays_count_as_unfinished(faults, passed):
    result = gate.decide(games(20, environment=faults))
    assert result["passed"] is passed
    assert result["unfinished"] == result["environment_faults"]


def test_no_flips_bounds_the_bias_by_3_over_the_compared_games():
    d = gate.decide(games(30))
    assert d["simulator_bias"]["flips"] == 0
    assert d["simulator_bias"]["upper_bound_95"] == pytest.approx(0.1)
    d = gate.decide(games(600))
    assert d["simulator_bias"]["upper_bound_95"] == pytest.approx(0.005)
    # Unfinished comparisons and environment faults are not compared games.
    d = gate.decide(games(32, unfinished=1, environment=1))
    assert d["simulator_bias"]["compared"] == 30
    assert d["simulator_bias"]["upper_bound_95"] == pytest.approx(0.1)
    assert d["environment_faults"] == [games(32, unfinished=1, environment=1)[1]["id"]]


def test_flips_report_the_paired_difference_instead_of_the_bound():
    d = gate.decide(games(30, flips=3))
    b = d["simulator_bias"]
    assert b["flips"] == 3 and "upper_bound_95" not in b
    assert b["mean_sim_minus_vanilla"] == pytest.approx(0.1)
    # Three decks with one flip each among 2 games per deck: per-deck means 0.5 on 3 of 15 decks.
    assert b["sim_minus_vanilla"]["value"] == pytest.approx(3 * 0.5 / 15)


def test_the_vanilla_win_rate_counts_every_game_and_unfinished_ones_win_nothing():
    d = gate.decide(games(30, unfinished=2, vanilla_wins=6))
    w = d["vanilla_win_rate"]
    assert (w["games"], w["wins"]) == (30, 6)
    assert w["pooled"] == pytest.approx(0.2)
    lo, hi = w["pooled_wilson95"]
    assert lo == pytest.approx(0.0951, abs=1e-4) and hi == pytest.approx(0.3731, abs=1e-4)
    assert w["all_deck"]["value"] == pytest.approx(0.2)
    # One deck only: no all-deck estimate, the pooled rate still.
    w = gate.decide(games(4, vanilla_wins=1, per_deck="b_red"))["vanilla_win_rate"]
    assert w["all_deck"] is None and w["pooled"] == pytest.approx(0.25)
