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
    assert review_bundle.venue(3456, 600, 15000)["venue"] == "vanilla"
    assert review_bundle.venue(3457, 600, 15000)["venue"] == "simulator"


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


def test_overspend_counts_only_as_agent_loss():
    r = {"compute": {"budgeted": {"units": 2}, "budget": 1}, "ending": records.AGENT_FAULT,
         "fault": {"kind": "budget_exceeded"}, "won": False}
    assert review_bundle.valid_budget(r)
    r.update(won=True, ending=records.WON)
    assert not review_bundle.valid_budget(r)
    r["compute"]["budgeted"]["units"] = 1.0000005
    assert review_bundle.valid_budget(r)


def test_repair_only_replays_unresolved_vanilla_games(tmp_path):
    van = tmp_path / "gate-vanilla"
    full = tmp_path / "vanilla" / "evaluated"
    full.mkdir(parents=True)
    van.mkdir()
    for key, ending in (("fault", records.LOST), ("ok", records.WON)):
        records.append(van, {"opening": {"id": key}, "ending": ending})
    formal.save(tmp_path / "binding.json", {})
    gate = tmp_path / "gate.json"
    formal.save(gate, {"passed": True, "venue": "vanilla", "games": [{"id": "fault", "class": "interface"}]})
    with pytest.raises(heldout.Refused, match="interface_fix"):
        formal.retry_interfaces(tmp_path, {}, {}, {})
    fix = tmp_path / "fix"
    fix.write_text("repaired encoding")
    formal.retry_interfaces(tmp_path, {"interface_fix": fix}, {}, {})
    assert set(records.read(van).by_id) == {"ok"}
    records.append(van, {"opening": {"id": "fault"}, "ending": records.WON})
    review_bundle.reuse(van, full)
    records.append(full, {"opening": {"id": "extra"}, "ending": records.INTERFACE})
    formal.save(gate, {"passed": True, "venue": "vanilla", "games": []})
    formal.retry_interfaces(tmp_path, {"interface_fix": fix}, {}, {})
    assert records.read(full).by_id == records.read(van).by_id


def test_replacement_requires_same_game_and_new_smoke_before_invalidation(tmp_path):
    prior = {"original": {"vanilla": "original", "bridge": "old"}}
    formal.save(tmp_path / "binding.json", prior)
    formal.save(tmp_path / "gate.json", {"passed": True, "venue": "vanilla",
                                        "games": [{"id": "bad", "class": "interface"}]})
    plan = {"interface_fix": tmp_path / "gate.json"}
    for game, message in (("different", "version"), ("original", "smoke")):
        with pytest.raises(heldout.Refused, match=message):
            formal.retry_interfaces(tmp_path, plan, {"original": {"vanilla": game, "bridge": "new"}}, {})
        assert (tmp_path / "gate.json").exists()
        assert heldout._read_json(tmp_path / "binding.json") == prior
