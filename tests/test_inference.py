"""The inference configuration and how an allocation spreads a game's budget over its decisions; no simulator needed.
What the aids charge and decide on the real simulator is in `test_aids.py`."""
import json

import pytest

from jimbomind import inference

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
                {"budget": 16, "aids": ["lookahead"], "lookahead": {"worlds": 2, "min_worlds": 3}},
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


@pytest.mark.parametrize("text", ["1e309", "Infinity", "-Infinity", "NaN"])
def test_a_budget_that_is_not_a_finite_number_is_refused_and_a_fractional_one_round_trips(tmp_path, text):
    path = tmp_path / "cfg.json"
    path.write_text(f'{{"budget": {text}, "aids": ["lookahead"]}}')
    with pytest.raises(inference.ConfigError):
        inference.load(path, reorder_mask=False)
    path.write_text('{"budget": 2.5, "aids": ["lookahead"]}')
    cfg = inference.load(path, reorder_mask=False)
    assert cfg["budget"] == 2.5 and json.loads(json.dumps(cfg, allow_nan=False)) == cfg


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
