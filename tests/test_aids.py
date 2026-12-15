"""The inference aids: their configuration, how a game's budget is spread over its decisions, what the aids charge
and decide on the real simulator, and the hidden-information and decode round-trip checks of aided agents in separate
processes. The network is a stand-in (`agents/scripted.py` FakeNet); the aids, decoder and simulator are real."""
import json

import numpy as np
import pytest

from jimbomind import budget, inference

INFO = {"back": "b_red", "state": "SHOP", "blind_on_deck": "Small", "ante": 2}


def test_each_aid_and_allocation_switches_on_alone_and_a_config_that_names_anything_unknown_is_refused(tmp_path):
    for aids in (["lookahead"], ["joker_order"], ["joker_order", "lookahead"]):
        for kind in inference.ALLOCATIONS:
            cfg = inference.normalize({"budget": 16, "aids": aids, "allocation": {"kind": kind}})
            assert cfg["aids"] == [a for a in inference.AIDS if a in aids]
            # Only the aids switched on carry parameters; the allocation carries its own, defaults filled in.
            assert {a for a in inference.AIDS if a in cfg} == set(aids)
            assert set(cfg["allocation"]) == {"kind", *inference.ALLOCATION_PARAMS[kind]}
    with_params = inference.normalize({"budget": 16, "aids": ["lookahead"], "lookahead": {"worlds": 2},
                                       "allocation": {"kind": "quota", "weights": {"shop": 3}}})
    assert with_params["lookahead"]["worlds"] == 2 and with_params["allocation"]["weights"]["shop"] == 3.0
    for bad in ({"budget": 16, "aids": []}, {"budget": 16, "aids": ["search"]}, {"budget": -1, "aids": ["lookahead"]},
                {"budget": 16, "aids": ["lookahead"], "joker_order": {}},
                {"budget": 16, "aids": ["lookahead"], "lookahead": {"world": 2}},
                {"budget": 16, "aids": ["lookahead"], "allocation": {"kind": "even"}},
                {"budget": 16, "aids": ["lookahead"], "allocation": {"kind": "equal", "gap": 0.1}},
                {"budget": 16, "aids": ["lookahead"],
                 "allocation": {"kind": "equal", "expected_decisions_by_deck": {"b_rainbow": 9}}}):
        with pytest.raises(inference.ConfigError):
            inference.normalize(bad)
    # The action layer's reorder mask goes into the configuration; a file that says otherwise is refused.
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps({"budget": 16, "aids": ["joker_order"]}))
    assert inference.load(path, reorder_mask=True)["reorder_mask"] is True
    path.write_text(json.dumps({"budget": 16, "aids": ["joker_order"], "reorder_mask": False}))
    with pytest.raises(inference.ConfigError):
        inference.load(path, reorder_mask=True)


def _alloc(kind, **kw):
    return inference.normalize({"budget": 100, "aids": ["lookahead"],
                                "allocation": {"kind": kind, "expected_decisions": 10, **kw}})["allocation"]


def test_allocations_spread_what_is_left_of_the_budget_over_the_decisions():
    def allow(alloc, remaining=60, decision=4, gap=0.0, **state):
        return inference.allowance(alloc, budget=100, remaining=remaining, decision=decision,
                                   state={**INFO, **state}, gap=gap)

    equal = _alloc("equal", expected_decisions_by_deck={"b_blue": 20})
    assert allow(equal) == pytest.approx(10)                      # 60 left over the 6 decisions expected to remain
    assert allow(equal, decision=12) == pytest.approx(60)         # past the expected count: what is left
    assert allow(equal, back="b_blue") == pytest.approx(60 / 16)  # the deck's own expectation

    quota = _alloc("quota")
    assert allow(quota) == pytest.approx(20)                      # a shop counts double
    assert allow(quota, state="SELECTING_HAND") == pytest.approx(10)
    assert allow(quota, state="SELECTING_HAND", blind_on_deck="Boss") == pytest.approx(20)
    assert allow(quota, state="BUFFOON_PACK") == pytest.approx(20)

    unc = _alloc("uncertainty")
    assert allow(unc, gap=0.5) == 0                               # the network is sure: nothing
    assert allow(unc, gap=0.1) == pytest.approx(35 / 6 * 4)       # 25 held for antes 7-8, 4x the even share
    assert allow(unc, gap=0.1, remaining=20) == 0                 # only the reserve is left
    assert allow(unc, gap=0.1, ante=7) == pytest.approx(40)       # the reserve is free from ante 7


pytest.importorskip("antezero_sim")

import antezero_sim   # noqa: E402
from agents.scripted import FakeAided   # noqa: E402
from conftest import agent_cmd   # noqa: E402
from jimbomind import invariance, roundtrip, search, skeleton, visible   # noqa: E402
from jimbomind.panel import Panel, load_panel   # noqa: E402
from jimbomind.simenv import EvalSettings, SimEnv   # noqa: E402

VERSION = {"simulator": "installed antezero_sim"}
SIM_UNITS = budget.SIMULATOR_CALL_UNITS


@pytest.fixture(scope="module")
def points():
    """Five points for each of two decks, from their first 40 panel openings."""
    p = load_panel()
    pick = [o for d in ("b_red", "b_plasma") for o in [o for o in p.openings if o.deck == d][:40]]
    return invariance.collect_points(Panel(p.name, p.sha256, tuple(pick)), EvalSettings(), VERSION, per_deck=5)


def _decide(policy, point, seed, meter):
    """One decision of a game in slot 0 whose meter is `meter`: (action row, usage)."""
    rows = invariance._rows(SimEnv.dims())
    env = invariance._replay(point, EvalSettings(), rows)
    prims = budget.Primitives([0], {0: meter})
    out = policy.act(np.zeros(1, np.uint32), *(r[None] for r in rows), [env.visible()], prims)
    return out[0], dict(zip(budget.USAGE, prims.usage(0.0)[0])), policy.forward(*(r[None] for r in rows))[0][0]


def test_lookahead_charges_its_work_to_the_game_and_keeps_the_greedy_action_once_the_budget_is_spent(points):
    # All of a decision's allowance (expected decisions: 1) goes to the lookahead; 40 units last a few decisions.
    policy = FakeAided({"budget": 40, "aids": ["lookahead"], "lookahead": {"worlds": 2, "rollout_units": 2},
                        "allocation": {"kind": "equal", "expected_decisions": 1}})
    point = next(p for p in points["points"] if p["category"] == "shop")
    meter = budget.Meter(40)
    policy.begin(0, 7)
    spent, changed, used = [], 0, []
    for _ in range(20):
        row, u, greedy = _decide(policy, point, 7, meter)
        used.append(u)
        spent.append(u["units"])
        changed += not np.array_equal(row, greedy)
        if u["units"] == 0:
            break
    else:
        pytest.fail(f"the budget was not spent in 20 decisions: {spent}")
    # What is left cannot pay for one world: two candidates' card picks and three lines of two planned units each.
    assert sum(spent) <= 40 + 1e-9 and meter.remaining < 2 + 3 * 2
    for u in used[:-1]:
        # Every unit is a charged forward sample or simulator call: the decision's skeleton, its worlds, the steps.
        assert u["units"] == pytest.approx(u["network_samples"] + u["simulator_calls"] * SIM_UNITS)
        assert u["network_samples"] >= 3 and u["simulator_calls"] >= 2 + 3
    # The last decision could pay for nothing: no aid work, the pure model's greedy action.
    assert np.array_equal(row, greedy) and used[-1]["simulator_calls"] == 0 and used[-1]["first_forward"] == 1
    assert changed, "the lookahead never chose another action than the greedy one"

    # A new game (BEGIN) with the same seed decides as the first one did: History and random numbers start anew.
    policy.begin(0, 7)
    again, u, _ = _decide(policy, point, 7, budget.Meter(40))
    policy2 = FakeAided(policy.cfg)
    policy2.begin(0, 7)
    first, u2, _ = _decide(policy2, point, 7, budget.Meter(40))
    assert np.array_equal(again, first) and u["units"] == u2["units"] == spent[0]


def _hand_game(points, joker_codes):
    """A real game at a hand decision with the jokers `joker_codes` injected, and two hand cards of one rank."""
    for point in (p for p in points["points"] if p["category"] == "hand"):
        env = invariance._replay(point, EvalSettings(), invariance._rows(SimEnv.dims()))
        dump = json.loads(env.game().state_json())
        free = [i for i, c in enumerate(dump["hand"]) if not c["ability"].get("forced_selection")]
        pair = next(([i, j] for i in free for j in free if i < j and dump["hand"][i]["rank"] == dump["hand"][j]["rank"]),
                    None)
        if pair:
            break
    else:
        pytest.fail("no hand decision with a pair among the points")
    jokers = antezero_sim.Game("JOKERS")
    for code in joker_codes:
        jokers.inject(code)
    dump["jokers"] = json.loads(jokers.state_json())["jokers"]
    game = antezero_sim.Game("REAL", dump["back"], dump["stake"])
    game.load_state(json.dumps(dump))
    real, rows = SimEnv(EvalSettings()), invariance._rows(SimEnv.dims())
    real.reset_game(game, rows)
    return real, rows, pair


DUO, JOKER = "inject_joker 130 0 0", "inject_joker 0 0 0"   # The Duo (x2 Mult with a Pair), Joker (+4 Mult)


def test_joker_order_solver_moves_added_mult_before_multiplied_mult(points):
    policy = FakeAided({"budget": 10, "aids": ["joker_order"]})
    for codes, expect in (((DUO, JOKER), [1, 0]), ((JOKER, DUO), None)):
        real, rows, pair = _hand_game(points, codes)
        state = visible.decode(real.visible())
        game = search.GameState(5)
        game.history.saw(state)
        prims = budget.Primitives([0], {0: budget.Meter(10)})
        play = search._row(0, pair)
        logp = policy.forward(*(r[None] for r in rows))[1][0]
        d = search.Decision(0, state, tuple(rows), play, logp, game, prims, policy.forward, policy.env, allow=10)
        out = search.joker_order(d, policy.cfg["joker_order"])
        u = dict(zip(budget.USAGE, prims.usage(0.0)[0]))
        # The skeleton, one world, then the play under the current order and, after a reorder, under each of the two
        # orders of two jokers.
        assert u["simulator_calls"] == 1 + 1 + 3 + 2 and u["network_samples"] == 0
        if expect is None:
            assert out is None
            continue
        assert out[0] == search.REORDER and list(out[1:3]) == expect
        # On the real game the solver's order scores more than the current one.
        scores = []
        for order in (None, expect):
            twin, twin_rows = real.clone(), [r.copy() for r in rows]
            if order:
                assert not twin.step(search.REORDER, order, twin_rows)["illegal"]
            scores.append(twin.step(0, pair, twin_rows)["hand_score"])
        assert scores[1] > scores[0]


def test_every_draw_of_a_world_is_charged_those_made_again_included(points, monkeypatch):
    # An eternal Joker and a Jolly Joker turned face down (The Amber Acorn): a draw that moves the eternal one to the
    # slot the player can sell changes what the game allows and is made again.
    policy = FakeAided({"budget": 10, "aids": ["lookahead"]})
    real, rows, _ = _hand_game(points, ("inject_joker 0 0 1", "inject_joker 5 0 0"))
    game = search.GameState(3)
    game.history.saw(visible.decode(real.visible()))
    dump = json.loads(real.game().state_json())
    for c in dump["jokers"]:
        c["facing"] = "back"
    turned = antezero_sim.Game("REAL", dump["back"], dump["stake"])
    turned.load_state(json.dumps(dump))
    real.reset_game(turned, rows)
    state = visible.decode(real.visible())
    game.history.saw(state)
    draws, draw = [], skeleton.draw
    monkeypatch.setattr(skeleton, "draw", lambda *a: draws.append(draw(*a)) or draws[-1])
    prims = budget.Primitives([0], {0: budget.Meter(10)})
    logp = policy.forward(*(r[None] for r in rows))[1][0]
    d = search.Decision(0, state, tuple(rows), search._row(1), logp, game, prims, policy.forward, policy.env,
                        allow=10)
    assert all(d.world() is not None for _ in range(8))
    assert any(x is None for x in draws), "a draw was made again"
    u = dict(zip(budget.USAGE, prims.usage(0.0)[0]))
    assert u["simulator_calls"] == 1 + len(draws)
    # A decision whose allowance pays for no more draws gets no world, and nothing runs unpaid.
    d.allow = d.allow - d.left()
    n = len(draws)
    assert d.world() is None and len(draws) == n


CONFIGS = {
    "lookahead": {"aids": ["lookahead"], "lookahead": {"worlds": 2, "rollout_units": 2},
                  "allocation": {"kind": "equal", "expected_decisions": 1}},
    "joker_order": {"aids": ["joker_order"]},
    "full_quota": {"aids": ["lookahead", "joker_order"], "lookahead": {"worlds": 2, "rollout_units": 2},
                   "allocation": {"kind": "quota", "expected_decisions": 2}},
    "full_uncertainty": {"aids": ["lookahead", "joker_order"], "lookahead": {"worlds": 2, "rollout_units": 2},
                         "allocation": {"kind": "uncertainty", "expected_decisions": 2, "gap": 1.0}},
}


@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_aided_agents_pass_the_invariance_and_round_trip_checks(points, name):
    cmd = agent_cmd("aided", json.dumps({"budget": 30, **CONFIGS[name]}))
    res = invariance.check(points, cmd, EvalSettings(), VERSION)
    assert res["passed"] and res["differences"] == 0, res["failures"][:3]
    assert res["budget"] == 30 and res["agent"]["inference"]["aids"] == sorted(CONFIGS[name]["aids"],
                                                                                key=inference.AIDS.index)
    rt = roundtrip.check(points, EvalSettings(), VERSION, agent_cmd=cmd)
    assert rt["passed"] and rt["differences"] == 0, rt["failures"][:3]
    assert sum(rt["rollouts"]["endings"].values()) == rt["points"]
    if "lookahead" in CONFIGS[name]["aids"]:
        # The aid did work at these points (the checks above would pass for an aid that never ran).
        policy, worked = FakeAided({"budget": 30, **CONFIGS[name]}), 0
        for i, p in enumerate(points["points"]):
            policy.begin(0, i)
            worked += _decide(policy, p, i, budget.Meter(30))[1]["network_samples"] > 0
        assert worked >= len(points["points"]) // 2
