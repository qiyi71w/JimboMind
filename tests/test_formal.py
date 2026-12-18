import pytest

from jimbomind import formal, heldout, panel, records, review_bundle


def test_gate_uses_committed_indices_and_only_rehearses_at_two():
    p = panel.load_panel()
    assert formal.sample(p, 20, False) == list(p.openings[:300])
    assert formal.sample(p, 40, False) == list(p.openings[:600])
    assert formal.sample(p, 2, True) == list(p.openings[:30])
    with pytest.raises(heldout.Refused):
        formal.sample(p, 2, False)
    with pytest.raises(heldout.Refused):
        formal.sample(p, 19, False)


def test_exactly_24_hours_uses_vanilla():
    assert formal.venue(3456, 600, 15000)["venue"] == "vanilla"
    assert formal.venue(3457, 600, 15000)["venue"] == "simulator"


def test_rehearsal_never_opens_the_real_store(tmp_path):
    real = heldout.Store(tmp_path / "real")
    real.save_register({"keys": {"existing": {}}})
    before = heldout.evidence(real.root)
    with pytest.raises(FileExistsError):
        formal.Rehearsal(real.root).create({}, True)
    trial = formal.Rehearsal(tmp_path / "trial")
    trial.create({}, True)
    with pytest.raises(heldout.Refused):
        heldout.Store(trial.root)
    assert heldout.evidence(real.root) == before
    assert panel.load_panel(trial.manifest_path(0)).openings == panel.load_panel().openings[:30]
    with pytest.raises(heldout.Refused, match="phase 1"):
        heldout.consume(trial, 0)


def test_resume_keeps_matching_games_and_refuses_replacement(tmp_path):
    gate, full = tmp_path / "gate", tmp_path / "full"
    gate.mkdir()
    game = {"opening": {"id": "x"}, "won": False}
    records.append(gate, game)
    review_bundle.reuse(gate, full)
    second = {"opening": {"id": "y"}, "won": True}
    records.append(full, second)
    review_bundle.reuse(gate, full)
    assert records.read(full).by_id == {"x": game, "y": second}
    with pytest.raises(heldout.Refused):
        review_bundle.reuse(full, gate)
