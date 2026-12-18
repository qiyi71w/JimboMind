"""Score completed runs on one formal batch and apply the claim thresholds."""
from collections import Counter

from . import stats
from .heldout import CLAIMS, EVALUATED, PREVIOUS, PURE_MODEL
from .panel import DECKS

_PUBLIC_BEST = "高于公开报告的最好成绩 35.3%（同口径数值参照，未同场复测）"
_PAIRED_CLAIM = "better-than-previous"


def _score(run):
    overall = stats.all_deck_win_rate(run.values()).as_dict()
    totals = Counter()
    wins = Counter()
    for deck, won in run.values():
        totals[deck] += 1
        wins[deck] += won
    return {
        "overall": overall,
        "per_deck": {
            deck: {
                "n": totals[deck],
                "wins": wins[deck],
                "value": wins[deck] / totals[deck],
                "ci95": list(stats.wilson95(wins[deck], totals[deck])),
            }
            for deck in DECKS
        },
    }


def _threshold(claim, value, lower):
    if claim == _PAIRED_CLAIM:
        return (True, "比上一版更好") if lower > 0 else (False, "未确认比上一版更好")
    if claim == "reach-50":
        if lower >= 0.50:
            return True, "达到 50%"
        if value >= 0.50:
            return False, "点估计达到、区间未确认"
        return False, "未确认达到 50%"
    passed = lower > 0.353
    subject = "纯模型胜率" if claim == "pure-model-above-best-public" else ""
    wording = _PUBLIC_BEST if passed else "未确认" + _PUBLIC_BEST
    return passed, subject + wording


def decide(claims, outcomes):
    """Return per-role scores and decisions for the requested claims.

    Outcomes map each role to opening ID -> (deck, won). The evaluated and pure
    model runs must cover the same batch, along with the previous run if paired.
    """
    required = {EVALUATED, PURE_MODEL}
    if _PAIRED_CLAIM in claims:
        required.add(PREVIOUS)
    missing = required - outcomes.keys()
    if missing:
        raise ValueError(f"missing outcomes for: {', '.join(sorted(missing))}")

    evaluated = outcomes[EVALUATED]
    paired = None
    for role, run in outcomes.items():
        if role == EVALUATED:
            continue
        if role == PREVIOUS and _PAIRED_CLAIM in claims:
            paired = stats.paired_difference(evaluated, run)[0].as_dict()
            continue
        if run.keys() != evaluated.keys():
            raise ValueError(f"{role} must cover the same openings as {EVALUATED}")
        for opening, (deck, _) in run.items():
            if deck != evaluated[opening][0]:
                raise ValueError(f"{role} has a different deck for opening {opening}")

    scores = {role: _score(run) for role, run in outcomes.items()}
    decisions = {}
    for claim in claims:
        role = CLAIMS[claim]
        estimate = paired if claim == _PAIRED_CLAIM else scores[role]["overall"]
        passed, wording = _threshold(claim, estimate["value"], estimate["ci95"][0])
        decision = {"passed": passed, "wording": wording}
        if claim == _PAIRED_CLAIM:
            decision["paired_difference"] = estimate
        decisions[claim] = decision
    return {"scores": scores, "claims": decisions}
