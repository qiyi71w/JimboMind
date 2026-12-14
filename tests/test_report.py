"""Reports over scripted runs of all 15 decks."""
import math

import pytest

from conftest import make_deck_panel
from jimbomind import report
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
