"""Reports over scripted runs of all 15 decks."""
import json
import math

import pytest

from conftest import make_deck_panel
from jimbomind import records, report
from jimbomind.panel import DECKS
from jimbomind.simenv import EvalSettings
from test_faults_resume import play


def wilson95(wins, n):
    z = 1.959963984540054
    p = wins / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z / (1 + z * z / n) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return centre - half, centre + half


def scenarios_for(panel, wins_of_deck):
    return {o.seed: {"end": "win" if o.deck_index < wins_of_deck(o.deck) else "loss", "length": 2}
            for o in panel.openings}


def test_report_gives_every_deck_its_win_rate_and_interval(run_dir):
    panel = make_deck_panel(4)
    wins = {d: k % 5 for k, d in enumerate(DECKS)}   # 0..4 wins of 4
    play(run_dir, scenarios_for(panel, wins.get), panel=panel, batch=8)
    rep = report.build_report(run_dir)
    assert rep["standard_settings"] is True
    for d in DECKS:
        v = rep["decks"][d]
        assert (v["games"], v["expected"], v["wins"]) == (4, 4, wins[d])
        assert v["win_rate"] == wins[d] / 4
        assert v["ci95"] == pytest.approx(wilson95(wins[d], 4))
    assert rep["all_deck_win_rate"]["value"] == pytest.approx(sum(wins.values()) / 4 / 15)
    text = report.render(rep)
    assert "95% CI" in text.splitlines()[3]


def test_incomplete_run_withholds_rates_of_decks_with_openings_left(run_dir):
    panel = make_deck_panel(2)
    sc = scenarios_for(panel, lambda d: 1)
    sc[panel.openings[17].seed]["interrupt"] = True
    with pytest.raises(KeyboardInterrupt):
        play(run_dir, sc, panel=panel, batch=1, salt="ab" * 16)
    rep = report.build_report(run_dir)
    assert not rep["complete"] and rep["all_deck_win_rate"] is None
    partial = [d for d, v in rep["decks"].items() if 0 < v["games"] < v["expected"]]
    assert partial
    for v in rep["decks"].values():
        assert v["expected"] == 2
        if v["games"] < v["expected"]:
            assert v["win_rate"] is None and v["ci95"] is None


def test_non_standard_settings_are_marked(tmp_path):
    panel = make_deck_panel(2)
    sc = scenarios_for(panel, lambda d: 1)
    play(tmp_path / "std", sc, panel=panel, batch=8)
    play(tmp_path / "soft", sc, panel=panel, batch=8, settings=EvalSettings(disable_softlocks=True))
    rep = report.build_report(tmp_path / "soft")
    assert rep["standard_settings"] is False
    assert "not a standard reading" in report.render(rep)
    paired = report.paired_report(tmp_path / "std", tmp_path / "soft")
    assert paired["standard_settings"] is False
    assert "not a standard reading" in report.render_paired(paired)
    assert report.paired_report(tmp_path / "std", tmp_path / "std")["standard_settings"] is True


@pytest.mark.parametrize("legacy", [True, False])
def test_interrupted_per_decision_round_can_lose_replies_only_in_old_records(run_dir, legacy):
    recs, _ = play(run_dir, {s: {"end": "loss", "length": 4} for s in ("AAAAAAAA", "BBBBBBBB")})
    meta = run_dir / "run.json"
    meta.write_text(json.dumps({**json.loads(meta.read_text()), "agent_calls": "per_decision"}))
    for i, r in enumerate(recs.values()):
        r.update(ending=records.AGENT_FAULT, fault={"class": "agent", "kind": "agent_failure", "message": "exit"})
        extra = int(not legacy and i == 0)
        counts = {"decisions": 4 + extra, "decisions_over_outside_limit": extra,
                  "max_outside_seconds": .020 if extra else .005}
        r["compute"].update(**counts, all_attempts={"decisions": 4} if legacy else counts)
    (run_dir / records.RECORDS).write_text("".join(json.dumps(r) + "\n" for r in recs.values()))
    rep = report.build_report(run_dir)
    assert rep["compute"]["decisions_all_attempts"] == (None if legacy else 9)
    expected = "coverage unknown" if legacy else "1 of 9 (in 1 games, every attempt"
    assert expected in report.render(rep)


@pytest.mark.parametrize("evidence", ["primitive_seconds", "simulator_calls"])
def test_legacy_zero_peak_can_still_have_a_timed_reply(run_dir, evidence):
    recs, _ = play(run_dir, {"LASTFAIL": {"end": "win", "length": 5, "crash_attempts": 99}})
    (r,) = recs.values()
    r.update(n_actions=0, actions=[])
    c = r["compute"]
    c.update(decisions=0, first_forwards=0, decisions_over_outside_limit=0, max_outside_seconds=0,
             primitive_seconds=.001 if evidence == "primitive_seconds" else 0, outside_seconds=0,
             refused_calls=0, budgeted=dict.fromkeys(c["budgeted"], 0), all_attempts={"decisions": 7})
    if evidence == "simulator_calls":
        c["budgeted"]["simulator_calls"] = 1
    (run_dir / records.RECORDS).write_text(json.dumps(r) + "\n")
    rep = report.build_report(run_dir)
    assert rep["compute"]["decisions_with_outside_timing"] == 1
    assert "0 of 1 timed decisions" in report.render(rep)


@pytest.mark.parametrize("modern, actions, prior", [(False, 0, 0), (False, 2, 3), (True, 0, 0)])
def test_rejected_budget_reply_is_counted_once_before_aggregating(run_dir, modern, actions, prior):
    recs, _ = play(run_dir, {seed: {"end": "loss", "length": 4} for seed in ("AAAAAAAA", "BBBBBBBB")})
    normal, rejected = recs.values()
    normal["compute"].update(all_attempts={"decisions": 4}, decisions_over_outside_limit=0, max_outside_seconds=.005)
    rejected.update(ending=records.AGENT_FAULT, n_actions=actions, actions=rejected["actions"][:actions],
                    fault={"class": "agent", "kind": "budget_exceeded", "message": "over budget"})
    c = rejected["compute"]
    c["budgeted"]["units"] = c["budget"] + 1
    c.update(decisions=actions, first_forwards=actions + 1, decisions_over_outside_limit=1,
             max_outside_seconds=.020, all_attempts={"decisions": actions + prior})
    if modern:
        c["decisions"] += 1
        c["all_attempts"].update(decisions=actions + prior + 1, decisions_over_outside_limit=1, max_outside_seconds=.020)
    (run_dir / records.RECORDS).write_text("".join(json.dumps(r) + "\n" for r in recs.values()))
    rep = report.build_report(run_dir)
    assert rep["compute"]["decisions_with_outside_timing"] == 5 + actions
    assert rep["compute"]["decisions_all_attempts"] == 5 + actions + prior
    expected = "1 of 7 timed decisions (in 1 games, 3 decisions" if prior else "1 of 5 (in 1 games, every attempt"
    assert expected in report.render(rep)


@pytest.mark.parametrize("actions, forwards, total, timed", [(0, 0, 7, 1), (1, 2, 2, 2)])
def test_legacy_failed_step_with_a_timed_reply(run_dir, actions, forwards, total, timed):
    recs, _ = play(run_dir, {"LASTFAIL": {"end": "win", "length": 5, "crash_attempts": 99}})
    (r,) = recs.values()
    r.update(n_actions=actions, actions=r["actions"][:actions])
    # Unlike the final action count, the historical total includes the failed step's reply.
    r["compute"].update(decisions=actions, first_forwards=forwards, decisions_over_outside_limit=0,
                        max_outside_seconds=.005, all_attempts={"decisions": total})
    (run_dir / records.RECORDS).write_text(json.dumps(r) + "\n")
    rep = report.build_report(run_dir)
    assert rep["compute"]["decisions_with_outside_timing"] == timed
    expected = "0 of 1 timed decisions" if actions == 0 else "0 of 2 (in 0 games, every attempt"
    assert expected in report.render(rep)


@pytest.mark.parametrize("forwards, timed", [(3, 3), (0, None)])
def test_legacy_timing_includes_the_reply_before_a_failed_step(run_dir, forwards, timed):
    recs, _ = play(run_dir, {"LASTFAIL": {"end": "win", "length": 5, "crash_attempts": 99}})
    (r,) = recs.values()
    assert r["ending"] == records.ENV_FAULT and r["n_actions"] == 2
    r["compute"].update(decisions=2, first_forwards=forwards, decisions_over_outside_limit=1,
                        max_outside_seconds=.030, all_attempts={"decisions": 9})
    (run_dir / records.RECORDS).write_text(json.dumps(r) + "\n")
    rep = report.build_report(run_dir)
    assert rep["compute"]["decisions_with_outside_timing"] == timed
    expected = "1 of 3 timed decisions" if timed else "1 recorded (timing coverage unknown"
    assert expected in report.render(rep)


@pytest.mark.parametrize(("legacy", "timed", "over", "games", "longest", "rendered"), [
    ({"AAAAAAAA", "BBBBBBBB"}, 8, 1, 1, .020, "1 of 8 timed decisions (in 1 games, 6 decisions"),
    ({"AAAAAAAA"}, 11, 2, 2, .040, "2 of 11 timed decisions (in 2 games, 3 decisions"),
    (set(), 14, 4, 2, .080, "4 of 14 (in 2 games, every attempt; max 80.0 ms)"),
], ids=["legacy", "mixed", "modern"])
def test_report_uses_only_timed_decisions_for_outside_limit(run_dir, legacy, timed, over, games, longest, rendered):
    recs, _ = play(run_dir, {seed: {"end": "loss", "length": 4, "crash_attempts": 1}
                             for seed in ("AAAAAAAA", "BBBBBBBB")})
    # Fix the timing values so the test does not depend on wall-clock measurements.
    for r in recs.values():
        seed, c = r["opening"]["seed"], r["compute"]
        first = seed == "AAAAAAAA"
        c.update(decisions_over_outside_limit=1 if first else 0, max_outside_seconds=.020 if first else .005)
        c["all_attempts"] = {"decisions": 7}
        if seed not in legacy:
            c["all_attempts"].update(decisions_over_outside_limit=3 if first else 1,
                                     max_outside_seconds=.080 if first else .040)
    (run_dir / records.RECORDS).write_text("".join(json.dumps(r) + "\n" for r in recs.values()))

    rep = report.build_report(run_dir)
    c = rep["compute"]
    assert c["decisions"] == 8 and c["decisions_all_attempts"] == 14
    assert c["decisions_with_outside_timing"] == timed
    assert (c["decisions_over_outside_limit"], c["games_over_outside_limit"], c["max_outside_seconds"]) == (
        over, games, longest)
    line = next(line for line in report.render(rep).splitlines() if line.startswith("decisions over the"))
    assert rendered in line
    if legacy:
        assert "from prior attempts lack timing" in line
        assert "every attempt" not in line


@pytest.mark.parametrize("legacy", [False, True], ids=["timed", "timing-unavailable"])
def test_report_shows_prior_attempts_when_no_decisions_in_recorded_attempt(run_dir, legacy):
    recs, _ = play(run_dir, {"AAAAAAAA": {"end": "loss", "length": 4, "crash_attempts": 3}})
    (r,) = recs.values()
    # Model the last retry failing at startup instead of after it received replies.
    r.update(n_actions=0, actions=[])
    c = r["compute"]
    c.update(decisions=0, first_forwards=0, decisions_over_outside_limit=0, max_outside_seconds=0.0,
             primitive_seconds=0, outside_seconds=0, refused_calls=0, budgeted=dict.fromkeys(c["budgeted"], 0))
    c["all_attempts"] = {"decisions": 6}
    if not legacy:
        c["all_attempts"].update(decisions_over_outside_limit=2, max_outside_seconds=.030)
    (run_dir / records.RECORDS).write_text(json.dumps(r) + "\n")

    rep = report.build_report(run_dir)
    c = rep["compute"]
    assert c["decisions"] == 0 and c["decisions_all_attempts"] == 6
    line = next(line for line in report.render(rep).splitlines() if line.startswith("decisions over the"))
    if legacy:
        assert c["decisions_with_outside_timing"] == 0 and c["max_outside_seconds"] is None
        assert "timing unavailable for all 6 decisions" in line
    else:
        assert c["decisions_with_outside_timing"] == 6 and c["decisions_over_outside_limit"] == 2
        assert "2 of 6 (in 1 games, every attempt; max 30.0 ms)" in line
