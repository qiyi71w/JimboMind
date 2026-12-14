"""Fault handling and resuming, with a scripted environment and real agent processes."""
import json

import pytest

from conftest import agent_cmd, fake_env_factory, make_panel
from jimbomind import harness, records
from jimbomind.report import build_report
from jimbomind.simenv import EvalSettings

VERSION = {"simulator": "fake"}


def play(run_dir, scenarios, agent=("first-legal",), batch=4, seeds=None):
    p = make_panel(seeds or list(scenarios))
    env = fake_env_factory(scenarios)
    harness.evaluate(run_dir, p, p.openings, agent_cmd(*agent), EvalSettings(), VERSION, batch=batch,
                     env_factory=env, log=lambda m: None)
    return records.read(run_dir).by_id, env


def by_seed(recs):
    return {r["opening"]["seed"]: r for r in recs.values()}


def test_faults_softlock_and_action_limit(run_dir):
    scenarios = {
        "CRASHALL": {"end": "win", "length": 5, "crash_attempts": 99},
        "CRASHONE": {"end": "win", "length": 5, "crash_attempts": 1},
        "SOFTLOCK": {"end": "softlock", "length": 4},
        "NEVEREND": {"end": "never"},
        "LOSSFLAG": {"end": "loss", "length": 6},
        "PLAINWIN": {"end": "win", "length": 7},
    }
    recs, env = play(run_dir, scenarios)
    r = by_seed(recs)
    rep = build_report(run_dir)

    # An environment fault is replayed twice, then recorded as a loss and listed with every failure.
    assert env.attempts["CRASHALL"] == 3
    assert r["CRASHALL"]["ending"] == records.ENV_FAULT and r["CRASHALL"]["won"] is False
    assert r["CRASHALL"]["replays"] == 2 and r["CRASHALL"]["fault"]["class"] == "env"
    assert [f["id"] for f in rep["env_faults"]] == ["b_red/CRASHALL"] and len(rep["env_faults"][0]["messages"]) == 3
    # A fault that does not recur: one replay, then the game plays out.
    assert env.attempts["CRASHONE"] == 2
    assert r["CRASHONE"]["ending"] == records.WON and r["CRASHONE"]["replays"] == 1
    # A softlock is an ordinary loss, not replayed.
    assert env.attempts["SOFTLOCK"] == 1
    assert r["SOFTLOCK"]["ending"] == records.LOST and r["SOFTLOCK"]["softlock"] and r["SOFTLOCK"]["fault"] is None
    assert r["SOFTLOCK"]["replays"] == 0 and rep["softlocks"] == 1
    # A game not over after 3,000 actions is an agent fault, listed; not replayed.
    assert env.attempts["NEVEREND"] == 1
    assert r["NEVEREND"]["ending"] == records.AGENT_FAULT and r["NEVEREND"]["fault"]["kind"] == "action_limit"
    assert r["NEVEREND"]["n_actions"] == 3000 and r["NEVEREND"]["action_limit_exceeded"]
    assert rep["action_limit_exceeded"] == 1 and rep["agent_faults"] == {"action_limit": 1}
    # The environment's own win flag does not decide.
    assert r["LOSSFLAG"]["ending"] == records.LOST and r["LOSSFLAG"]["won"] is False
    assert r["PLAINWIN"]["won"] is True and r["PLAINWIN"]["final_ante"] == 9
    assert len(recs) == len(scenarios)


def test_illegal_action_is_an_agent_fault(run_dir):
    recs, env = play(run_dir, {"AAAAAAAA": {"end": "win", "length": 5}}, agent=("illegal",))
    (r,) = recs.values()
    assert r["ending"] == records.AGENT_FAULT and r["fault"]["kind"] == "illegal_action" and r["replays"] == 0
    assert env.attempts["AAAAAAAA"] == 1


def test_agent_process_failure_is_an_agent_fault_for_the_games_in_progress(run_dir):
    recs, _ = play(run_dir, {"AAAAAAAA": {"end": "win", "length": 5}, "BBBBBBBB": {"end": "win", "length": 5}},
                   agent=("exit-after-one",))
    assert {r["ending"] for r in recs.values()} == {records.AGENT_FAULT}
    assert {r["fault"]["kind"] for r in recs.values()} == {"agent_failure"}


def test_resume_after_interruption_leaves_one_record_per_opening(run_dir):
    seeds = [f"SEED{i:04d}" for i in range(10)]
    scenarios = {s: {"end": "win" if i % 3 == 0 else "loss", "length": 3 + i} for i, s in enumerate(seeds)}
    scenarios[seeds[6]]["interrupt"] = True
    with pytest.raises(KeyboardInterrupt):
        play(run_dir, scenarios, batch=1)
    first = records.read(run_dir).by_id
    assert len(first) == 6
    # A write cut short by the stop leaves a partial line behind.
    with open(run_dir / records.RECORDS, "a") as f:
        f.write('{"record_format": "record-v1", "opening": {"id": "b_red/SEED00')

    del scenarios[seeds[6]]["interrupt"]
    recs, env = play(run_dir, scenarios, batch=3)
    assert set(recs) == {f"b_red/{s}" for s in seeds}
    assert all(env.attempts[s] == 1 for s in seeds[6:]) and not any(env.attempts[s] for s in seeds[:6])
    got = records.read(run_dir)
    assert got.duplicates == 0 and got.malformed == 0
    lines = (run_dir / records.RECORDS).read_text().splitlines()
    assert len(lines) == 10 and len({json.loads(x)["opening"]["id"] for x in lines}) == 10
    assert {r["opening"]["id"]: r for r in recs.values()} == got.by_id

    # Nothing left: a third run plays nothing.
    _, env3 = play(run_dir, scenarios)
    assert not env3.attempts


def test_resume_refuses_a_different_evaluation(run_dir):
    scenarios = {"AAAAAAAA": {"end": "win", "length": 3}}
    play(run_dir, scenarios)
    p = make_panel(list(scenarios))
    with pytest.raises(SystemExit):
        harness.evaluate(run_dir, p, p.openings, agent_cmd("first-legal"), EvalSettings(action_limit=10), VERSION,
                         env_factory=fake_env_factory(scenarios), log=lambda m: None)


def test_report_keeps_first_record_of_a_duplicated_opening(run_dir):
    recs, _ = play(run_dir, {"AAAAAAAA": {"end": "win", "length": 3}})
    (r,) = recs.values()
    records.append(run_dir, {**r, "won": False, "ending": records.LOST})
    rep = build_report(run_dir)
    assert rep["records"] == 1 and rep["duplicate_records"] == 1 and rep["decks"]["b_red"]["wins"] == 1
