"""The decision of a vanilla gate: a frozen agent's games on the vanilla game paired, opening by opening, with its games
on the simulator (`jimbomind.pairing`).

- Unfinished comparisons (interface deviations, unattributed divergences and exhausted environment retries) are listed
  apart. When they are more than 5% of the sampled games, the gate does not pass; exactly 5% passes.
- Win/loss flips are counted over the completed comparisons (neither unfinished nor ended by an environment fault on
  either side). With no flip among N of them, the simulator's bias on the win rate is bounded by the flip rate's 95%
  upper bound, about 3/N (the rule of three; at most 1). With flips, the paired difference simulator - vanilla is
  reported with its interval instead.
- The vanilla win rate is reported on its own with its interval; it has no threshold. Every sampled game counts with
  its vanilla outcome: a vanilla game ended by an interface deviation or an environment fault is no win; a game whose
  comparison is unfinished for another reason (an unattributed divergence), or whose simulator side faulted, counts
  the vanilla result as it is.
"""
from fractions import Fraction

from . import stats

UNFINISHED_LIMIT = Fraction(5, 100)


def _win_rate(games) -> dict:
    """The all-deck win rate (stratified by deck) when every deck has 2 games or more; the pooled rate with its Wilson
    interval in any case."""
    n, wins = len(games), sum(g["vanilla_won"] for g in games)
    out = {"games": n, "wins": wins, "pooled": wins / n, "pooled_wilson95": list(stats.wilson95(wins, n))}
    try:
        out["all_deck"] = stats.all_deck_win_rate((g["deck"], g["vanilla_won"]) for g in games).as_dict()
    except ValueError as e:
        out["all_deck"], out["no_all_deck_reason"] = None, str(e)
    return out


def decide(games) -> dict:
    """games: one mapping per sampled game with `id`, `deck`, `unfinished`, `environment` (an environment fault ended
    it on either side), `sim_won` and `vanilla_won`."""
    n = len(games)
    if n == 0:
        raise ValueError("a gate needs at least one game")
    unfinished = [g["id"] for g in games if g["unfinished"] or g["environment"]]
    environment = [g["id"] for g in games if g["environment"]]
    compared = [g for g in games if not g["unfinished"] and not g["environment"]]
    flips = [g["id"] for g in compared if g["sim_won"] != g["vanilla_won"]]
    share = len(unfinished) / n
    bias = {"compared": len(compared), "flips": len(flips), "flipped": flips}
    if compared and not flips:
        bias["upper_bound_95"] = min(1.0, 3 / len(compared))
    elif flips:
        a = {g["id"]: (g["deck"], g["sim_won"]) for g in compared}
        b = {g["id"]: (g["deck"], g["vanilla_won"]) for g in compared}
        try:
            diff, per_deck = stats.paired_difference(a, b)
            bias["sim_minus_vanilla"] = diff.as_dict()
        except ValueError as e:
            bias["sim_minus_vanilla"] = None
            bias["no_difference_reason"] = str(e)
        bias["mean_sim_minus_vanilla"] = sum(float(g["sim_won"]) - float(g["vanilla_won"]) for g in compared) / len(
            compared)
    return {
        "games": n,
        "unfinished": unfinished,
        "unfinished_share": share,
        "unfinished_limit": float(UNFINISHED_LIMIT),
        "passed": Fraction(len(unfinished), n) <= UNFINISHED_LIMIT,
        "environment_faults": environment,
        "simulator_bias": bias,
        "vanilla_win_rate": _win_rate(games),
    }
