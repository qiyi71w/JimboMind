"""The visible-state decoder on the real simulator: decode, fill and re-encode give the agent the real decision's
inputs, and a filled skeleton plays on in a copy of its environment."""
import json

import numpy as np
import pytest

pytest.importorskip("antezero_sim")

import antezero_sim   # noqa: E402
from conftest import agent_cmd   # noqa: E402
from jimbomind import invariance, roundtrip, skeleton, visible   # noqa: E402
from jimbomind.panel import Panel, load_panel   # noqa: E402
from jimbomind.simenv import EvalSettings, SimEnv   # noqa: E402

VERSION = {"simulator": "installed antezero_sim"}
REORDER = 140


@pytest.fixture(scope="module")
def points():
    """Five points for each of two decks, from their first 40 panel openings."""
    p = load_panel()
    pick = [o for d in ("b_red", "b_plasma") for o in [o for o in p.openings if o.deck == d][:40]]
    return invariance.collect_points(Panel(p.name, p.sha256, tuple(pick)), EvalSettings(), VERSION, per_deck=5)


def test_every_point_decodes_fills_and_encodes_to_the_real_inputs_and_plays_on_to_the_round_end(points):
    res = roundtrip.check(points, EvalSettings(), VERSION, agent_cmd=agent_cmd("random-legal"))
    assert res["passed"] and res["differences"] == 0, res["failures"][:3]
    assert sum(res["rollouts"]["endings"].values()) == res["points"] == 10
    # The test agent's card picks are not always ones the rules take; every rollout still ends.
    assert "unfinished" not in res["rollouts"]["endings"]


def _rows():
    return invariance._rows(SimEnv.dims())


def _hand_point(points):
    """A real game at a hand decision (an `antezero_sim.Game`) with two jokers, one of them eternal."""
    point = next(p for p in points["points"] if p["category"] == "hand")
    env = invariance._replay(point, EvalSettings(), _rows())
    dump = json.loads(env.game().state_json())
    joker = antezero_sim.Game("JOKERS")
    for code in ("inject_joker 0 0 1", "inject_joker 5 0 0"):
        joker.inject(code)
    dump["jokers"] = json.loads(joker.state_json())["jokers"]
    game = antezero_sim.Game("REAL", dump["back"], dump["stake"])
    game.load_state(json.dumps(dump))
    return game, dump


def _start(game, **kw):
    env, rows = SimEnv(EvalSettings()), _rows()
    env.reset_game(game, rows, **kw)
    return env, rows


def _same(a, b):
    return all(np.array_equal(x, y) for x, y in zip(a, b))


def test_face_down_jokers_come_back_as_the_agent_saw_them_before_they_turned(points):
    game, dump = _hand_point(points)
    history = skeleton.History()
    history.saw(visible.decode(_start(game)[0].visible()))
    for c in dump["jokers"]:
        c["facing"] = "back"     # The Amber Acorn turns them
    turned = antezero_sim.Game("REAL", dump["back"], dump["stake"])
    turned.load_state(json.dumps(dump))
    real, rows = _start(turned)
    state = visible.decode(real.visible())
    assert all(c == visible.FACE_DOWN for c in state["jokers"])

    remembered = history.face_down_jokers(state)
    assert sorted(c["key"] for c in remembered) == sorted(c["key"] for c in dump["jokers"])
    for face_down_jokers in (remembered, None):
        rng = np.random.default_rng(0)
        for _ in range(5):
            filled = skeleton.fill(skeleton.skeleton(state, rows[0], face_down_jokers=face_down_jokers),
                                   state["available"], rng)
            twin, twin_rows = _start(filled)
            assert _same(rows, twin_rows) and twin.visible() == real.visible()
            jokers = json.loads(filled.state_json())["jokers"]
            # The eternal joker stays where selling shows it is, remembered or not.
            assert [j["ability"]["eternal"] for j in jokers] == [j["ability"]["eternal"] for j in dump["jokers"]]
            if face_down_jokers:
                assert sorted(j["key"] for j in jokers) == sorted(j["key"] for j in dump["jokers"])


def test_a_reorder_the_agent_just_made_leaves_none_legal_in_the_skeleton(points):
    game, _ = _hand_point(points)
    real, rows = _start(game)
    assert rows[2][REORDER]
    history = skeleton.History()
    history.saw(visible.decode(real.visible()))
    history.acted(REORDER)
    assert not real.step(REORDER, [1, 0], rows)["illegal"] and not rows[2][REORDER]
    state = visible.decode(real.visible())
    history.saw(state)
    filled = skeleton.fill(skeleton.skeleton(state, rows[0]), state["available"], np.random.default_rng(1))
    assert _same(rows, _start(filled, jokers_reordered=history.jokers_reordered)[1])
    assert _start(filled)[1][2][REORDER], "without the agent's history the reorder would be legal again"


def test_a_skeleton_environment_copy_plays_on_without_moving_the_original(points):
    point = next(p for p in points["points"] if p["category"] == "hand")
    rows = _rows()
    state_bytes = invariance._replay(point, EvalSettings(), rows).visible()
    state = visible.decode(state_bytes)
    filled = skeleton.fill(skeleton.skeleton(state, rows[0]), state["available"], np.random.default_rng(2))
    env, env_rows = _start(filled)
    shown = [r.copy() for r in env_rows]
    twin, twin_rows = env.clone(), [r.copy() for r in env_rows]
    free = [i for i, c in enumerate(state["hand"]) if not c.get("forced_selection")]
    assert not twin.step(0, free[:5 - (len(state["hand"]) - len(free))], twin_rows)["illegal"]
    assert not _same(shown, twin_rows), "the copy played a hand"
    assert env.visible() == state_bytes and env.game().state_json() == filled.state_json(), "the original did not"


def test_inputs_of_two_decisions_do_not_decode_together(points):
    a, b = [p for p in points["points"] if p["category"] in ("hand", "shop")][:2]
    rows_a, rows_b = _rows(), _rows()
    state_a = visible.decode(invariance._replay(a, EvalSettings(), rows_a).visible())
    invariance._replay(b, EvalSettings(), rows_b)
    with pytest.raises(skeleton.DecodeError):
        skeleton.decode(state_a, rows_b[0])
