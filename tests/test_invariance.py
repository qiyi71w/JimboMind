"""The hidden-information invariance check on the real simulator, with test agents in separate processes."""
import pytest

pytest.importorskip("antezero_sim")

from conftest import agent_cmd   # noqa: E402
from jimbomind import invariance, visible   # noqa: E402
from jimbomind.panel import Panel, load_panel   # noqa: E402
from jimbomind.simenv import EvalSettings   # noqa: E402

VERSION = {"simulator": "installed antezero_sim"}


@pytest.fixture(scope="module")
def points():
    """Five points for each of two decks, from their first 40 panel openings."""
    p = load_panel()
    two = [o for o in p.openings if o.deck in ("b_red", "b_plasma")]
    small = Panel(p.name, p.sha256, tuple([o for o in two if o.deck == "b_red"][:40]
                                         + [o for o in two if o.deck == "b_plasma"][:40]))
    return invariance.collect_points(small, EvalSettings(), VERSION, per_deck=5)


def test_points_cover_the_decision_kinds_and_replay(points):
    pts = points["points"]
    assert len(pts) == 10 and [p["deck"] for p in pts].count("b_red") == 5
    assert {p["category"] for p in pts} >= {"blind_select", "hand", "shop", "pack"}
    for p in pts:
        assert p["actions"] or p["category"] == "blind_select"


@pytest.mark.parametrize("agent", ["random-legal", "visible-hash"])
def test_an_agent_that_sees_only_visible_information_passes(points, agent):
    res = invariance.check(points, agent_cmd(agent), EvalSettings(), VERSION)
    assert res["passed"] and res["differences"] == 0, res["failures"][:3]
    assert res["points"] == 10 and res["perturbations"] == 40
    assert sum(c["perturbations"] for c in res["categories"].values()) == 40


def test_a_check_that_covered_no_decision_point_does_not_pass(points):
    with pytest.raises(ValueError):
        invariance.collect_points(load_panel(), EvalSettings(), VERSION, per_deck=0)
    res = invariance.check({**points, "points": []}, agent_cmd("random-legal"), EvalSettings(), VERSION)
    assert not res["passed"] and res["uncovered_categories"] == list(invariance.CATEGORIES)


def test_a_projection_that_leaks_the_draw_order_fails(points, monkeypatch):
    project = visible.project

    def leaky(dump, legal_codes):
        return {**project(dump, legal_codes), "draw_order": [c["card"] for c in dump["deck"]]}

    monkeypatch.setattr(visible, "project", leaky)
    res = invariance.check(points, agent_cmd("visible-hash"), EvalSettings(), VERSION)
    assert not res["passed"]
    assert all(f["visible_keys"] == ["draw_order"] for f in res["failures"])
    # The agent acts on what it is shown: the leak reaches its choices too.
    assert any("action" in f["differs"] for f in res["failures"])
