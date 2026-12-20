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
    # The test agent's card picks are not always ones the rules take; every rollout still ends, and some play on to
    # the end of the round or the game.
    endings = res["rollouts"]["endings"]
    assert "unfinished" not in endings and endings.get("round_won", 0) + endings.get("game_over", 0) >= 1


def _rows():
    return invariance._rows(SimEnv.dims())


def _hand_point(points, jokers=("inject_joker 0 0 1", "inject_joker 5 0 0")):
    """A real game at a hand decision (an `antezero_sim.Game`) with the `jokers` injected: by default two, one of
    them eternal."""
    point = next(p for p in points["points"] if p["category"] == "hand")
    env = invariance._replay(point, EvalSettings(), _rows())
    dump = json.loads(env.game().state_json())
    joker = antezero_sim.Game("JOKERS")
    for code in jokers:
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


@pytest.mark.parametrize("hands, remaining, debuff", [
    (5, 0, False),   # about to pay
    (6, 5, False),   # just paid
    (6, 0, True),    # missed the refresh
    (7, 0, False),   # active again, display still stale
])
def test_loyalty_countdown_does_not_establish_the_next_payout(points, hands, remaining, debuff):
    game, dump = _hand_point(points, ("inject_joker 24 0 0",))
    dump["hands_played"] = hands
    joker, = dump["jokers"]
    joker["ability"]["loyalty_remaining"] = remaining
    joker["debuff"] = debuff
    history = skeleton.History()
    for facing in ("front", "back"):
        joker["facing"] = facing
        game.load_state(json.dumps(dump))
        real, rows = _start(game)
        state = visible.decode(real.visible())
        history.saw(state)
        with pytest.raises(skeleton.DecodeError, match="Loyalty Card"):
            skeleton.skeleton(state, rows[0], rng=np.random.default_rng(0),
                              face_down_jokers=history.face_down_jokers(state))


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
            filled = skeleton.fill(skeleton.skeleton(state, rows[0], rng=rng, face_down_jokers=face_down_jokers),
                                   state["available"], rng)
            twin, twin_rows = _start(filled)
            assert _same(rows, twin_rows) and twin.visible() == real.visible()
            jokers = json.loads(filled.state_json())["jokers"]
            # The eternal joker stays where selling shows it is, remembered or not.
            assert [j["ability"]["eternal"] for j in jokers] == [j["ability"]["eternal"] for j in dump["jokers"]]
            if face_down_jokers:
                assert sorted(j["key"] for j in jokers) == sorted(j["key"] for j in dump["jokers"])


SELL_JOKER_0 = 41


def _one_sold(points, jokers):
    """Two jokers the agent saw face up, then face down (The Amber Acorn), then it sold the one in slot 0: the visible
    state and inputs after the sale, the agent's History, and (for comparison only) the key of the joker left."""
    game, dump = _hand_point(points, jokers)
    history = skeleton.History()
    history.saw(visible.decode(_start(game)[0].visible()))
    for c in dump["jokers"]:
        c["facing"] = "back"
    turned = antezero_sim.Game("REAL", dump["back"], dump["stake"])
    turned.load_state(json.dumps(dump))
    real, rows = _start(turned)
    history.saw(visible.decode(real.visible()))
    assert not real.step(SELL_JOKER_0, [], rows)["illegal"]
    state = visible.decode(real.visible())
    history.saw(state)
    assert state["jokers"] == [visible.FACE_DOWN]
    (left,) = json.loads(real.game().state_json())["jokers"]
    return state, rows, history, left["key"]


def test_face_down_sale_must_rule_out_loyalty_before_sampling(points):
    loyalty = "inject_joker 24 0 0"
    # Banner and Loyalty both sell for $2. Sampling Banner as the survivor cannot
    # justify predicting a score: the real survivor here is Loyalty.
    state, rows, history, truth = _one_sold(points, ("inject_joker 21 0 0", loyalty))
    assert truth == "j_loyalty_card" and history.sold == [2] and state["hands_played"] > 0
    for seed in range(8):
        with pytest.raises(skeleton.DecodeError, match="Loyalty Card"):
            skeleton.decode(state, rows[0], rng=np.random.default_rng(seed),
                            face_down_jokers=history.face_down_jokers(state), sold=history.sold)

    # The $1 Joker cannot have been the card sold for $2.
    state, rows, history, truth = _one_sold(points, (loyalty, "inject_joker 0 0 0"))
    dump = skeleton.decode(state, rows[0], rng=np.random.default_rng(0),
                           face_down_jokers=history.face_down_jokers(state), sold=history.sold)
    assert dump["jokers"][0]["key"] == truth == "j_joker"


def test_after_a_face_down_joker_is_sold_the_one_left_is_drawn_among_those_the_sale_allows(points):
    # Joker and Jolly Joker both sell for $1: either may be the one left, the agent's random numbers draw it, and
    # each draw decodes to the real decision's inputs.
    state, rows, history, _ = _one_sold(points, ("inject_joker 0 0 0", "inject_joker 5 0 0"))
    assert history.sold == [1] and len(history.face_down_jokers(state)) == 2
    left = set()
    for seed in range(12):
        game = skeleton.skeleton(state, rows[0], rng=np.random.default_rng(seed),
                                 face_down_jokers=history.face_down_jokers(state), sold=history.sold)
        left |= {j["key"] for j in json.loads(game.state_json())["jokers"]}
        twin, twin_rows = _start(skeleton.fill(game, state["available"], np.random.default_rng(seed)))
        assert _same(rows, twin_rows)
    assert left == {"j_joker", "j_jolly"}
    # Joker sells for $1, Four Fingers for $3: the $1 the sale brought leaves Four Fingers, in whatever order the
    # jokers were remembered.
    state, rows, history, truth = _one_sold(points, ("inject_joker 0 0 0", "inject_joker 17 0 0"))
    assert history.sold == [1] and truth == "j_four_fingers"
    remembered = history.face_down_jokers(state)
    for order in (remembered, remembered[::-1]):
        for seed in range(4):
            dump = skeleton.decode(state, rows[0], rng=np.random.default_rng(seed), face_down_jokers=order,
                                   sold=history.sold)
            assert [j["key"] for j in dump["jokers"]] == ["j_four_fingers"]


def test_face_down_jokers_none_of_which_can_be_sold_keep_what_the_agent_remembers_of_them(points):
    # Both jokers eternal, turned face down: no joker can be sold.
    game, dump = _hand_point(points, ("inject_joker 0 0 1", "inject_joker 5 0 1"))
    history = skeleton.History()
    history.saw(visible.decode(_start(game)[0].visible()))
    for c in dump["jokers"]:
        c["facing"] = "back"
    turned = antezero_sim.Game("REAL", dump["back"], dump["stake"])
    turned.load_state(json.dumps(dump))
    real, rows = _start(turned)
    history.saw(visible.decode(real.visible()))
    cases = [(visible.decode(real.visible()), rows, history, ["j_joker", "j_jolly"])]
    # Joker sold from slot 0, the eternal Jolly Joker left: again none can be sold.
    state, rows, history, truth = _one_sold(points, ("inject_joker 0 0 0", "inject_joker 5 0 1"))
    assert history.sold == [1] and truth == "j_jolly"
    cases.append((state, rows, history, ["j_jolly"]))
    for state, rows, history, keys in cases:
        assert not any(a.startswith("sell_joker") for a in state["available"])
        rng = np.random.default_rng(0)
        for _ in range(3):
            filled = skeleton.fill(skeleton.skeleton(state, rows[0], rng=rng,
                                                     face_down_jokers=history.face_down_jokers(state),
                                                     sold=history.sold), state["available"], rng)
            twin, twin_rows = _start(filled)
            assert _same(rows, twin_rows) and visible.decode(twin.visible()) == state
            jokers = json.loads(filled.state_json())["jokers"]
            assert sorted(j["key"] for j in jokers) == keys and all(j["ability"]["eternal"] for j in jokers)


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
    filled = skeleton.fill(skeleton.skeleton(state, rows[0], rng=np.random.default_rng(1)), state["available"],
                           np.random.default_rng(1))
    assert _same(rows, _start(filled, jokers_reordered=history.jokers_reordered)[1])
    assert _start(filled)[1][2][REORDER], "without the agent's history the reorder would be legal again"


def test_a_skeleton_environment_copy_plays_on_without_moving_the_original(points):
    point = next(p for p in points["points"] if p["category"] == "hand")
    rows = _rows()
    state_bytes = invariance._replay(point, EvalSettings(), rows).visible()
    state = visible.decode(state_bytes)
    filled = skeleton.fill(skeleton.skeleton(state, rows[0], rng=np.random.default_rng(2)), state["available"],
                           np.random.default_rng(2))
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
        skeleton.decode(state_a, rows_b[0], rng=np.random.default_rng(0))
