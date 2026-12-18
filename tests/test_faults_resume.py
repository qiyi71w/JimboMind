"""Fault handling and resuming, with a scripted environment and real agent processes."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import agent_cmd, fake_env_factory, make_panel
from jimbomind import harness, records
from jimbomind.report import build_report
from jimbomind.simenv import EvalSettings

VERSION = {"simulator": "fake"}


def play(run_dir, scenarios, agent=("first-legal",), batch=4, panel=None, settings=None, salt=None):
    p = panel or make_panel(list(scenarios))
    env = fake_env_factory(scenarios)
    harness.evaluate(run_dir, p, p.openings, agent_cmd(*agent), settings or EvalSettings(), VERSION, batch=batch,
                     salt=salt, env_factory=env, log=lambda m: None)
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
    assert f"b_red/{seeds[6]}" not in first
    # A write cut short by the stop leaves a partial line behind.
    with open(run_dir / records.RECORDS, "a") as f:
        f.write('{"record_format": "record-v1", "opening": {"id": "b_red/SEED00')

    del scenarios[seeds[6]]["interrupt"]
    recs, env = play(run_dir, scenarios, batch=3)
    assert set(recs) == {f"b_red/{s}" for s in seeds}
    assert all(env.attempts[s] == (f"b_red/{s}" not in first) for s in seeds)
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


@pytest.mark.parametrize("first, again", [
    ((True, None), (False, None)),                               # --per-decision dropped
    ((False, None), (True, None)),                               # --per-decision added
    ((True, {"inject": {"wrong_action": 2}}), (True, None)),     # an injection dropped
    ((True, None), (True, {"inject": {"wrong_action": 2}})),     # an injection added
])
def test_resume_refuses_adding_or_dropping_per_decision_or_an_injection(tmp_path, first, again):
    scenarios = {s: {"end": "win", "length": 3} for s in ("AAAAAAAA", "BBBBBBBB", "CCCCCCCC")}
    p = make_panel(list(scenarios))
    run_dir = tmp_path / "run"

    def evaluate(per_decision, extra, agent=("first-legal",)):
        harness.evaluate(run_dir, p, p.openings, agent_cmd(*agent), EvalSettings(), VERSION,
                         env_factory=fake_env_factory(scenarios), log=lambda m: None, per_decision=per_decision,
                         binding_extra=extra)

    evaluate(*first)
    f = run_dir / records.RECORDS
    f.write_text(f.read_text().splitlines(keepends=True)[0])   # interrupted after the first game
    spy = tmp_path / "spy.log"
    with pytest.raises(SystemExit, match="another evaluation"):
        evaluate(*again, agent=("spy", str(spy), "first-legal"))
    assert not spy.exists() and len(records.read(run_dir).by_id) == 1   # no agent started, nothing appended
    # The same binding resumes, a run without either option in its own mode.
    evaluate(*first)
    assert len(records.read(run_dir).by_id) == 3


def test_report_keeps_first_record_of_a_duplicated_opening(run_dir):
    recs, _ = play(run_dir, {"AAAAAAAA": {"end": "win", "length": 3}})
    (r,) = recs.values()
    records.append(run_dir, {**r, "won": False, "ending": records.LOST})
    rep = build_report(run_dir)
    assert rep["records"] == 1 and rep["duplicate_records"] == 1 and rep["decks"]["b_red"]["wins"] == 1


def test_a_finished_run_refuses_a_different_agent(run_dir):
    scenarios = {"AAAAAAAA": {"end": "win", "length": 3}}
    play(run_dir, scenarios)
    with pytest.raises(SystemExit, match="another agent"):
        play(run_dir, scenarios, agent=("random-legal",))


def test_simulator_panic_is_an_environment_fault(run_dir):
    scenarios = {"PANICALL": {"end": "win", "length": 5, "crash_attempts": 99, "panic": True},
                 "PANICONE": {"end": "win", "length": 5, "crash_attempts": 1, "panic": True},
                 "PLAINWIN": {"end": "win", "length": 4}}
    recs, env = play(run_dir, scenarios)
    r = by_seed(recs)
    assert env.attempts["PANICALL"] == 3 and r["PANICALL"]["ending"] == records.ENV_FAULT
    assert "PanicException" in r["PANICALL"]["fault"]["message"]
    assert r["PANICONE"]["ending"] == records.WON and r["PANICONE"]["replays"] == 1
    assert r["PLAINWIN"]["won"]


def test_a_replayed_opening_accounts_for_every_attempt(run_dir):
    recs, _ = play(run_dir, {"CRASHONE": {"end": "win", "length": 5, "crash_attempts": 1, "reset_delay": 0.3}})
    (r,) = recs.values()
    assert r["n_actions"] == 5 and r["compute"]["decisions"] == 5
    # The failed attempt took three decisions (the third raised), the replay five.
    assert r["compute"]["all_attempts"]["decisions"] == 8
    assert r["wall_seconds"] >= 0.6


def test_play_order_is_a_salt_keyed_shuffle_of_the_openings(tmp_path):
    seeds = [f"S{i:03d}" for i in range(30)]
    scenarios = {s: {"end": "loss", "length": 2} for s in seeds}

    def order(name, salt):
        play(tmp_path / name, scenarios, batch=1, salt=salt)
        return [json.loads(x)["opening"]["seed"] for x in (tmp_path / name / records.RECORDS).read_text().splitlines()]

    a, a_again, b = order("a", "00" * 16), order("a2", "00" * 16), order("b", "11" * 16)
    assert a == a_again and a != b and a != seeds and sorted(a) == seeds


def test_a_stalled_agent_times_out_instead_of_hanging(tmp_path):
    """An agent that stops reading its input: the harness must not block writing a large request to it."""
    script = f"""
import sys
sys.path.insert(0, {str(Path(__file__).parent)!r})
from conftest import agent_cmd, fake_env_factory, make_panel
from jimbomind import harness
from jimbomind.simenv import EvalSettings
scenarios = {{"AAAAAAAA": {{"end": "win", "length": 3}}, "BBBBBBBB": {{"end": "win", "length": 3}}}}
p = make_panel(list(scenarios))
harness.evaluate({str(tmp_path / "run")!r}, p, p.openings, agent_cmd("stall"), EvalSettings(), {{"simulator": "fake"}},
                 batch=1, env_factory=fake_env_factory(scenarios, obs_width=1_000_000), act_timeout=2,
                 log=lambda m: None)
"""
    subprocess.run([sys.executable, "-c", script], timeout=60, check=True)
    recs = records.read(tmp_path / "run").by_id
    assert len(recs) == 2 and {r["fault"]["kind"] for r in recs.values()} == {"agent_failure"}


def test_a_run_json_write_cut_short_leaves_the_previous_content_and_the_run_resumes(tmp_path, monkeypatch):
    scenarios = {"a": {"end": "loss", "length": 4}, "b": {"end": "loss", "length": 4}}
    p = make_panel(list(scenarios))
    real_replace = harness.os.replace

    def interrupted(src, dst):   # the process dies after writing the new content, before it takes the old's place
        raise KeyboardInterrupt

    monkeypatch.setattr(harness.os, "replace", interrupted)
    with pytest.raises(KeyboardInterrupt):
        harness.evaluate(tmp_path / "run", p, p.openings, agent_cmd("first-legal"), EvalSettings(), VERSION,
                         env_factory=fake_env_factory(scenarios), log=lambda m: None)
    monkeypatch.setattr(harness.os, "replace", real_replace)
    assert not (tmp_path / "run" / harness.RUN_FILE).exists()
    play(tmp_path / "run", scenarios)
    first = json.loads((tmp_path / "run" / harness.RUN_FILE).read_text())
    monkeypatch.setattr(harness.os, "replace", interrupted)
    with pytest.raises(KeyboardInterrupt):
        harness._write_run(tmp_path / "run", {**first, "agent": "changed"})
    monkeypatch.setattr(harness.os, "replace", real_replace)
    assert json.loads((tmp_path / "run" / harness.RUN_FILE).read_text()) == first
    play(tmp_path / "run", scenarios)
    assert len(records.read(tmp_path / "run").by_id) == 2


@pytest.mark.parametrize("batch", ["0", "-3"])
def test_eval_refuses_a_batch_that_is_not_positive_before_writing_anything(tmp_path, batch):
    from jimbomind import cli

    with pytest.raises(SystemExit) as e:
        cli.main(["eval", "--checkpoint", "x.pt", "--sim-wheel", "x.whl", "--out", str(tmp_path / "run"),
                  "--batch", batch])
    assert e.value.code == 2 and not (tmp_path / "run").exists()
