import json
import math

import pytest

from jimbomind.claims import _threshold, decide
from jimbomind.heldout import EVALUATED, PREVIOUS, PURE_MODEL
from jimbomind.panel import DECKS


def _run(wins, n=100):
    return {f"{deck}/{game}": (deck, game in wins) for deck in DECKS for game in range(n)}


@pytest.mark.parametrize(
    ("claim", "boundary", "passes_at_boundary"),
    [
        ("above-best-public", 0.353, False),
        ("pure-model-above-best-public", 0.353, False),
        ("reach-50", 0.50, True),
        ("better-than-previous", 0.0, False),
    ],
)
def test_claim_lower_bound_is_compared_without_rounding(claim, boundary, passes_at_boundary):
    assert not _threshold(claim, boundary, math.nextafter(boundary, -math.inf))[0]
    assert _threshold(claim, boundary, boundary)[0] is passes_at_boundary
    assert _threshold(claim, boundary, math.nextafter(boundary, math.inf))[0]


@pytest.mark.parametrize(("wins", "passed", "wording"), [
    (49, False, "未确认达到 50%"),
    (50, False, "点估计达到、区间未确认"),
    (52, False, "点估计达到、区间未确认"),
    (53, True, "达到 50%"),
])
def test_reach_50_uses_the_interval_and_reports_the_point_estimate(wins, passed, wording):
    result = decide(["reach-50"], {EVALUATED: _run(range(wins)), PURE_MODEL: _run(range(20))})
    assert result["claims"]["reach-50"] == {"passed": passed, "wording": wording}


@pytest.mark.parametrize(("main_wins", "pure_wins", "main_passes"), [(38, 37, True), (37, 38, False)])
def test_pure_model_and_main_claims_are_independent(main_wins, pure_wins, main_passes):
    result = decide(
        ["above-best-public", "pure-model-above-best-public"],
        {EVALUATED: _run(range(main_wins)), PURE_MODEL: _run(range(pure_wins))},
    )["claims"]
    public = "高于公开报告的最好成绩 35.3%（同口径数值参照，未同场复测）"
    assert result["above-best-public"] == {
        "passed": main_passes,
        "wording": public if main_passes else "未确认" + public,
    }
    assert result["pure-model-above-best-public"] == {
        "passed": not main_passes,
        "wording": "纯模型胜率" + ("未确认" if main_passes else "") + public,
    }


def test_scores_stratify_across_decks_and_report_wilson_intervals():
    deck = DECKS[0]
    run = _run((), n=2)
    run.update({f"{deck}/{g}": (deck, True) for g in range(4)})
    result = decide(["reach-50"], {EVALUATED: run, PURE_MODEL: _run((), n=2) | {
        f"{deck}/{g}": (deck, False) for g in range(2, 4)
    }})
    scores = json.loads(json.dumps(result))["scores"]
    assert scores[EVALUATED]["overall"]["value"] == pytest.approx(1 / len(DECKS))
    assert scores[EVALUATED]["overall"]["ci95"] == pytest.approx([1 / len(DECKS)] * 2)
    perfect = scores[EVALUATED]["per_deck"][deck]
    assert (perfect["wins"], perfect["n"]) == (4, 4)
    assert perfect["ci95"] == pytest.approx([0.510109, 1.0], abs=1e-6)
    assert scores[PURE_MODEL]["per_deck"][deck]["ci95"] == pytest.approx([0.0, 0.489891], abs=1e-6)


@pytest.mark.parametrize(("previous_wins", "passes"), [(45, True), (50, False)])
def test_better_than_previous_uses_the_per_opening_difference(previous_wins, passes):
    run = _run(range(50))
    previous = _run(range(previous_wins))
    result = decide(["better-than-previous"], {EVALUATED: run, PURE_MODEL: run, PREVIOUS: previous})
    decision = result["claims"]["better-than-previous"]
    assert decision["passed"] is passes
    delta = (50 - previous_wins) / 100
    half = 1.959963984540054 * math.sqrt(delta * (1 - delta) / (99 * len(DECKS)))
    assert decision["paired_difference"]["ci95"] == pytest.approx([delta - half, delta + half])
    assert result["scores"][PREVIOUS]["overall"]["value"] == pytest.approx(previous_wins / 100)


@pytest.mark.parametrize(("role", "claim"), [(PURE_MODEL, "reach-50"), (PREVIOUS, "better-than-previous")])
@pytest.mark.parametrize("mismatch", ["opening", "deck"])
def test_roles_must_use_the_same_openings_and_deck_assignments(role, claim, mismatch):
    run = _run(range(1), n=2)
    other = run.copy()
    first, second = (f"{deck}/0" for deck in DECKS[:2])
    if mismatch == "opening":
        other["different-opening"] = other.pop(first)
    else:
        other[first], other[second] = other[second], other[first]
    with pytest.raises(ValueError, match="same openings" if mismatch == "opening" else "deck"):
        decide([claim], {EVALUATED: run, PURE_MODEL: run} | {role: other})
