"""Evaluations on the real simulator (antezero_sim) with test agents: the process boundary and replays."""
import json
import os

import pytest

pytest.importorskip("antezero_sim")

from conftest import agent_cmd   # noqa: E402
from jimbomind import harness, protocol, records, visible   # noqa: E402
from jimbomind.panel import load_panel   # noqa: E402
from jimbomind import maskcheck   # noqa: E402
from jimbomind.maskcheck import recheck   # noqa: E402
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


def test_workers_share_out_the_games_and_each_plays_as_it_would_alone(tmp_path):
    p = load_panel()
    openings = p.subset(1)
    salt = "31" * 16
    harness.evaluate(tmp_path / "one", p, openings, agent_cmd("random-legal"), EvalSettings(), VERSION, batch=4,
                     salt=salt, log=lambda m: None)
    n = harness.evaluate(tmp_path / "three", p, openings, agent_cmd("random-legal"), EvalSettings(), VERSION,
                         batch=2, salt=salt, log=lambda m: None, workers=3)
    one, three = records.read(tmp_path / "one"), records.read(tmp_path / "three")
    assert n == len(openings) and three.duplicates == three.malformed == 0
    assert set(three.by_id) == {o.id for o in openings}
    for oid, rec in one.by_id.items():
        assert three.by_id[oid]["actions"] == rec["actions"] and three.by_id[oid]["won"] == rec["won"]
    # A rerun finds every opening recorded: nothing more is played.
    assert harness.evaluate(tmp_path / "three", p, openings, agent_cmd("random-legal"), EvalSettings(), VERSION,
                            salt=salt, log=lambda m: None, workers=3) == 0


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
        # The twin took every action of the game, and the steps the game took by itself, and offered the same legal
        # actions but for the reorder.
        assert c["broken"] is None and c["decisions"] == r["n_actions"] + c["auto_steps"], r["opening"]["id"]
        assert c["counterexamples"] == 0
        assert recheck(r) == c


@pytest.fixture
def masked_game():
    actions = [[2], [147, 2, 3, 1, 4, 6], [28], [32], [6], [2], [1, 7, 5, 6], [1, 7, 6], [150, 7, 0, 1, 2, 3],
               [146, 3, 2, 5, 6, 4], [9], [6], [1, 7, 5, 6, 4, 3], [148, 2, 3, 1, 4, 0], [1, 6, 7, 5, 4, 3],
               [147, 2, 1, 5, 7, 6], [147, 1, 0, 7, 6, 5], [8], [42], [28], [33], [6], [140, 1, 0, 2], [3], [2],
               [151, 7, 5, 6, 1, 2], [150, 7, 4, 3, 1, 0], [148, 7, 5, 6, 2, 4], [0, 5, 6, 7, 4], [149, 7, 6, 1, 3, 2],
               [151, 7, 5, 6, 4, 3], [7], [16], [7], [44], [7], [42], [9], [146, 1, 0, 5, 6, 4], [0, 7, 5, 6, 3, 2],
               [0, 4, 6, 5, 1, 2], [0, 6, 5, 4, 1, 2], [0, 6, 5, 4, 1, 2], [0, 6, 5, 4, 1, 2]]
    rec = {"opening": {"id": "b_black/GTATZSZK", "deck": "b_black", "seed": "GTATZSZK"}, "actions": actions,
           "eval_settings": EvalSettings(reorder_mask=True).eval_settings(),
           "action_layer": EvalSettings(reorder_mask=True).action_layer()}
    return dict(rec, ending="lost", won=False, softlock=False, final_ante=2, n_actions=len(actions))


def test_stage_trace_includes_automatic_bosses_but_not_skips_as_challenges(masked_game, tmp_path):
    import gzip
    from jimbomind import stages

    game = stages.trace(masked_game, tmp_path / "game.gz")
    with gzip.open(tmp_path / "game.gz") as f:
        points = [json.loads(line) for line in f]
    assert points[0]["state"]["blind_on_deck"] == "Small"
    assert 3 in points[0]["legal"] and points[0]["action"] == [2]
    assert points[1]["state"]["chips"] == 0 and "147" in points[1]["picks"]
    assert points[23]["action"] == [3] and "GTATZSZK" not in str(points)
    assert [v["outcome"] for v in game["visits"]] == ["later_loss"] * 3 + ["skipped", "later_loss", "failed"]
    report = stages.summarize([game])
    small, big, boss = [r for r in report["stages"] if r["ante"] == 2]
    assert small["reached"] == small["skipped"] == 1 and small["challenged"] == 0
    assert small["failure_rate"] is None and big["failure_rate"] == 0
    assert boss["failure_rate"] == boss["loss_share"] == 1
    assert report["bosses"][-1]["boss"] == "bl_fish"
    assert game["visits"][-1]["previous_start"] == 0
    assert game["visits"][-1]["ante_start"] == 17
    with pytest.raises(ValueError, match="mismatch"):
        stages.trace(dict(masked_game, final_ante=3), tmp_path / "bad.gz")


def test_a_voucher_can_lower_the_ante_to_zero_before_a_loss():
    from jimbomind import stages

    visit = dict(ante=0, blind="Boss", boss="bl_head", outcome="failed", plays=3, discards=2,
                 window_entry={"cash": 4}, entry={"cash": 0})
    report = stages.summarize([dict(deck="b_red", won=False, n_actions=16, visits=[visit])])
    failed, = [r for r in report["stages"] if r["failed"]]
    assert failed["ante"] == 0 and failed["loss_share"] == 1
    assert report["bosses"][0]["failed"] == 1


def test_stages_refuses_another_version_or_trajectory(tmp_path):
    from jimbomind import stages, versions

    version = dict(VERSION, wheel_sha256=versions.ADMITTED_WHEEL_SHA256)
    (tmp_path / "run.json").write_text(json.dumps({"run_version": version}))
    (tmp_path / "records.jsonl").write_text("{}\n")
    with pytest.raises(ValueError, match="simulator version"):
        stages.diagnose(tmp_path, VERSION, "0" * 64, tmp_path / "out")
    with pytest.raises(ValueError, match="digest mismatch"):
        stages.diagnose(tmp_path, version, "0" * 64, tmp_path / "out")


def test_where_the_mask_leaves_one_action_the_twin_takes_the_step_the_game_takes_by_itself(monkeypatch, masked_game):
    # After action 9 only the shop's exit and the reorder are left; the masked wrapper starts the round itself.
    rec, actions = masked_game, masked_game["actions"]
    monkeypatch.setattr(maskcheck, "CHECK_EVERY", 1)   # check every masked decision, the steps taken alone too
    c = recheck(rec)
    assert c["broken"] is None and c["auto_steps"] >= 1
    assert c["decisions"] == len(actions) + c["auto_steps"]
    assert c["checked"] == c["masked"] > c["auto_steps"] and c["counterexamples"] == 0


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
    # Redone from the records: the faulted game is reported as stopped, the others as they were played.
    assert recheck(r, FailingReset)["broken"] is not None
    for oid, other in recs.items():
        if oid != openings[1].id:
            assert recheck(other, FailingReset) == other["reorder_mask_check"]
