"""Win rates and paired differences over openings.

The unit is the opening. The all-deck Gold-stake win rate is the mean of the 15 per-deck win rates; its variance is
estimated by stratifying on the deck: Var = sum_d s_d^2 / n_d / 15^2, with s_d^2 the sample variance (n_d - 1 in
the denominator) of the 0/1 outcomes of deck d, which is p_d (1 - p_d) n_d / (n_d - 1). Two agents on the same
openings are compared by the per-opening difference of their outcomes (-1, 0 or 1), stratified the same way. These
intervals are normal-approximation 95% intervals. A single deck's win rate gets the Wilson score 95% interval, which
stays inside [0, 1] and keeps its width at 0 or n wins. All intervals cover opening sampling error only.
"""
import math
from dataclasses import dataclass

from .panel import DECKS

Z95 = 1.959963984540054


@dataclass(frozen=True)
class Estimate:
    value: float
    se: float

    @property
    def ci95(self):
        return (self.value - Z95 * self.se, self.value + Z95 * self.se)

    def as_dict(self):
        lo, hi = self.ci95
        return {"value": self.value, "se": self.se, "ci95": [lo, hi]}


def wilson95(wins: int, n: int):
    """The Wilson score 95% interval of `wins` successes in `n` trials (n >= 1)."""
    p, z2 = wins / n, Z95 * Z95
    centre = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = Z95 / (1 + z2 / n) * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n))
    return (centre - half, centre + half)


def _stratified(groups):
    """groups: deck -> list of per-opening values; every deck needs at least 2 openings."""
    missing = [d for d in DECKS if d not in groups]
    extra = sorted(set(groups) - set(DECKS))
    if missing or extra:
        raise ValueError(f"the all-deck estimate needs exactly the 15 decks (missing {missing}, unknown {extra})")
    means, var = [], 0.0
    for d in DECKS:
        xs = groups[d]
        n = len(xs)
        if n < 2:
            raise ValueError(f"{d} has {n} openings; the stratified variance needs at least 2 per deck")
        m = sum(xs) / n
        means.append(m)
        var += sum((x - m) ** 2 for x in xs) / (n - 1) / n
    return Estimate(sum(means) / len(DECKS), math.sqrt(var) / len(DECKS))


def all_deck_win_rate(outcomes):
    """outcomes: iterable of (deck, won). The all-deck win rate with its stratified standard error."""
    groups = {}
    for deck, won in outcomes:
        groups.setdefault(deck, []).append(1.0 if won else 0.0)
    return _stratified(groups)


def paired_contrast(terms):
    """terms: [(weight, {opening id: (deck, won)})] for the same openings. The all-deck estimate of the contrast
    sum_i w_i x_i (x_i: 1 for a win of run i) with its stratified standard error from the per-opening contrasts, and
    per deck (n, mean contrast). A difference a - b is the weights (1, -1)."""
    first = terms[0][1]
    for _, other in terms[1:]:
        if set(other) != set(first):
            raise ValueError(f"paired runs must cover the same openings ({len(set(first) ^ set(other))} differ)")
    groups = {}
    for oid, (deck, _) in first.items():
        value = 0.0
        for w, outcomes in terms:
            d, won = outcomes[oid]
            if d != deck:
                raise ValueError(f"{oid} has deck {deck} in one run and {d} in another")
            value += w * float(won)
        groups.setdefault(deck, []).append(value)
    per_deck = {d: (len(xs), sum(xs) / len(xs)) for d, xs in groups.items()}
    return _stratified(groups), per_deck


def paired_difference(a: dict, b: dict):
    """a, b: opening id -> (deck, won) for the same openings. The all-deck win-rate difference a - b, its stratified
    standard error from the per-opening differences, and per deck (n, mean difference)."""
    return paired_contrast([(1.0, a), (-1.0, b)])
