"""Evaluations on the real simulator (antezero_sim) with test agents: the process boundary and replays."""
import json
import os

import pytest

pytest.importorskip("antezero_sim")

from conftest import agent_cmd   # noqa: E402
from jimbomind import harness, protocol, records, visible   # noqa: E402
from jimbomind.panel import load_panel   # noqa: E402
from jimbomind.replay import matches, replay   # noqa: E402
from jimbomind.simenv import EvalSettings, SimEnv   # noqa: E402

VERSION = {"simulator": "installed antezero_sim"}


def test_agent_process_gets_only_visible_states_observations_and_legal_actions(tmp_path, monkeypatch):
    p = load_panel()
    openings = p.subset(1)[:4]
    seeds = [o.seed.encode() for o in openings]
    # Something in the harness's own environment that the agent must not inherit.
    monkeypatch.setenv("JIMBOMIND_PROBE", openings[0].seed)
    log = tmp_path / "spy.jsonl"
    harness.evaluate(tmp_path / "run", p, openings, agent_cmd("spy", str(log), "random-legal"), EvalSettings(),
                     VERSION, batch=4, log=lambda m: None)
    start, *frames = [json.loads(x) for x in log.read_text().splitlines()]

    assert start["argv"][1:] == ["spy", str(log), "random-legal"]
    assert set(start["env"]) <= set(harness.AGENT_ENV)
    assert not any(s.decode() in v for s in seeds for v in start["env"].values())
    assert os.path.realpath(start["cwd"]) != os.path.realpath(os.getcwd())

    run = json.loads((tmp_path / "run" / harness.RUN_FILE).read_text())
    allowed_seeds = {harness.agent_seed(bytes.fromhex(run["salt"]), o.index) for o in openings}
    dims = SimEnv.dims()
    kinds = [f["kind"] for f in frames]
    assert set(kinds) == {"B", "A", "Q"} and kinds[-1] == "Q"
    for f in frames:
        body = bytes.fromhex(f["body"])
        assert not any(s in body for s in seeds)
        if f["kind"] == "B":
            slot, agent_seed, units = protocol.decode_begin(body)
            assert agent_seed in allowed_seeds and units == 0
        elif f["kind"] == "A":
            # Exactly the arrays and the visible states: decode_act refuses any byte more or less.
            slots, obs, sel, mask, specs, hctx, states = protocol.decode_act(memoryview(body))
            assert (obs.shape[1], sel.shape[1], mask.shape[1], specs.shape[1], hctx.shape[1]) == dims
            assert mask.any(1).all()
            assert len(states) == len(slots)
            assert all(visible.decode(v)["format"] == visible.FORMAT for v in states)
    assert len(records.read(tmp_path / "run").by_id) == 4


def test_naturally_ended_games_replay_from_their_records(tmp_path):
    p = load_panel()
    run = tmp_path / "run"
    harness.evaluate(run, p, p.subset(1), agent_cmd("random-legal"), EvalSettings(), VERSION, batch=8,
                     log=lambda m: None)
    recs = list(records.read(run).by_id.values())
    assert len(recs) == 15
    natural = [r for r in recs if r["ending"] in records.NATURAL]
    assert len(natural) >= 10
    for r in natural:
        assert matches(r, replay(r)), r["opening"]["id"]
    # The replay follows the recorded actions: dropping the last one no longer reaches the recorded ending.
    cut = {**natural[0], "actions": natural[0]["actions"][:-1]}
    assert not matches(natural[0], replay(cut))


def test_with_the_reorder_mask_each_record_carries_its_checks_and_the_twin_follows_the_game(tmp_path):
    p = load_panel()
    run = tmp_path / "run"
    harness.evaluate(run, p, p.subset(1), agent_cmd("random-legal"), EvalSettings(reorder_mask=True), VERSION,
                     batch=8, log=lambda m: None)
    recs = list(records.read(run).by_id.values())
    assert len(recs) == 15
    for r in recs:
        c = r["reorder_mask_check"]
        # The twin took every action of the game and offered the same legal actions but for the reorder.
        assert c["broken"] is None and c["decisions"] == r["n_actions"], r["opening"]["id"]
        assert c["counterexamples"] == 0


def test_with_the_reorder_mask_a_game_whose_reset_keeps_failing_is_an_env_fault_with_its_own_checks(tmp_path):
    p = load_panel()
    openings = p.subset(1)[:3]
    bad = openings[1].seed

    class FailingReset(SimEnv):
        def reset(self, deck, seed, rows):
            if seed == bad:
                raise RuntimeError("injected reset failure")
            return super().reset(deck, seed, rows)

    run = tmp_path / "run"
    harness.evaluate(run, p, openings, agent_cmd("random-legal"), EvalSettings(reorder_mask=True), VERSION,
                     batch=1, env_factory=FailingReset, log=lambda m: None)
    recs = records.read(run).by_id
    assert len(recs) == 3
    r = recs[openings[1].id]
    assert r["ending"] == records.ENV_FAULT and r["replays"] == harness.MAX_REPLAYS
    assert r["reorder_mask_check"]["decisions"] == 0 and r["reorder_mask_check"]["masked"] == 0
