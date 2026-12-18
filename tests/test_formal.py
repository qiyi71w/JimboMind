import hashlib
import json
from pathlib import Path

import pytest

from conftest import make_deck_panel
from jimbomind import agent, formal, harness, heldout, panel, records, review_bundle, visible
from jimbomind.simenv import EvalSettings


def test_previous_uses_its_own_reviewed_bundle_and_must_match_the_frozen_identity(tmp_path, monkeypatch):
    root = tmp_path / "old version"
    jm = root / "jimbomind/src/jimbomind"
    az = root / "agent/src/antezero_agent"
    jm.mkdir(parents=True)
    az.mkdir(parents=True)
    (jm / "__init__.py").touch()
    for name in ("skeleton.py", "visible.py"):
        (jm / name).write_bytes(Path(formal.__file__).with_name(name).read_bytes())
    (az / "__init__.py").write_text('VERSION = "old"')
    (jm / "agent.py").write_text("""
import json, struct, sys
from antezero_agent import VERSION
identity = {"code": VERSION, "inference": json.loads(sys.argv[sys.argv.index("--inference") + 1])}
data = b'H' + json.dumps({"agent": identity}).encode()
sys.stdout.buffer.write(struct.pack('<I', len(data)) + data)
sys.stdout.buffer.flush()
sys.stdin.buffer.read(1)
""")
    checkpoint = tmp_path / "model.pt"
    checkpoint.touch()
    config = tmp_path / "config.json"
    config.write_text('{"budget": 1}')
    layer = {"reorder_mask": True}
    current = {"code": "new", "budget": 0, "inference": {"policy": agent.PURE_MODEL, "aids": []},
               "weights_sha256": "weights", "model_config": {}}
    old = {"code": "old", "inference": {"budget": 1, "reorder_mask": True}}
    rec = {"agents": {"evaluated": {"identity": current, "action_layer": layer},
                      "previous": {"identity": old, "action_layer": layer}}}
    previous = {"checkpoint": checkpoint, "inference": config, "agent_bundle": root}
    plan = {"players": {"evaluated": {"checkpoint": checkpoint}, "previous": previous}}
    identify = formal.identify
    default = formal.command(checkpoint, None, True)
    monkeypatch.setattr(formal, "identify", lambda cmd: current if cmd == default else identify(cmd))
    _, commands, _ = formal.check_inputs(rec, plan)
    assert identify(commands["previous"]) == old
    decoder = jm / "skeleton.py"
    original = decoder.read_bytes()
    decoder.write_bytes(original + b"\ndef fill(*args): raise ValueError('different decoder')\n")
    with pytest.raises(heldout.Refused, match="roundtrip implementation"):
        formal.check_inputs(rec, plan)
    decoder.write_bytes(original)
    for number in ("NaN", "1e309", "Infinity"):
        config.write_text('{"lookahead": {"value": ' + number + '}}')
        with pytest.raises(ValueError, match="JSON"):
            formal.command(checkpoint, config, True, agent_bundle=root)
    config.write_text('{"budget": 1}')
    (az / "__init__.py").write_text('VERSION = "another"')
    with pytest.raises(heldout.Refused, match="previous"):
        formal.check_inputs(rec, plan)
    config.write_text('{"reorder_mask": false}')
    with pytest.raises(heldout.Refused, match="action layer"):
        formal.check_inputs(rec, plan)
    previous["agent_bundle"] = tmp_path / "absent"
    with pytest.raises(heldout.Refused, match="missing agent bundle"):
        formal.check_inputs(rec, plan)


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


def _timed_run(path, p, frozen, salt, version, timings):
    settings = EvalSettings(action_limit=frozen["action_limit"])
    bindings = {"agent": frozen["identity"], "eval_settings": settings.eval_settings(),
                "action_layer": frozen["action_layer"], "run_version": version,
                "visible_state": visible.FORMAT, "judge": harness.JUDGE_VERSION}
    formal.save(path / "run.json", {**bindings, "salt": salt, "panel": {"name": p.name, "sha256": p.sha256},
                                   "agent_calls": harness.PER_DECISION, "openings": {"count": len(p.openings)}})
    for i, o in enumerate(p.openings):
        gpu, primitive, outside, wall, replays = timings[i % len(timings)]
        r = {**bindings, "record_format": records.RECORD_FORMAT, "gpu": gpu, "replays": replays,
             "opening": {"id": o.id, "panel": p.name, "deck": o.deck, "seed": o.seed, "index": o.index},
             "agent_seed": harness.agent_seed(bytes.fromhex(salt), o.index), "won": False,
             "ending": records.AGENT_FAULT, "fault": {"kind": "illegal_action"}, "final_ante": 1,
             "actions": [], "n_actions": 0, "wall_seconds": wall,
             "compute": {"budget": frozen["identity"]["budget"], "budgeted": {"units": 0},
                         "primitive_seconds": primitive, "outside_seconds": outside}}
        if "vanilla" in version:
            r["vanilla"] = {"input_digests": [], "rule_deviations": [], "interface_deviation": None,
                            "engine_seconds": 0.1, "legal_seconds": 0, "bridge_seconds": 0,
                            "commands": 0, "decisions": 0, "decision_categories": {}}
        records.append(path, r)


def test_formal_results_group_recorded_attempts_by_role_and_device(tmp_path):
    p = make_deck_panel(2)
    salt, version = "1f" * 32, {"vanilla": "test"}
    settings = EvalSettings()
    agents = {role: {"identity": {"budget": budget}, "action_limit": settings.action_limit,
                     "action_layer": settings.action_layer()}
              for role, budget in (("evaluated", 1), ("pure_model", 0))}
    runs = {role: tmp_path / role for role in agents}
    _timed_run(runs["evaluated"], p, agents["evaluated"], salt, version,
               [("GPU A", 0.125, 0.25, 5, 2), ("GPU B", 0.5, 0, 1, 0)])
    _timed_run(runs["pure_model"], p, agents["pure_model"], salt, version,
               [("GPU A", 0, 0.125, 2, 0), (None, 0, 0, 0, 0)])

    result = review_bundle.full_results(runs, agents, p, salt, version, ["reach-50"])
    timing = result["timing"]
    assert timing["inference_coverage"] == "recorded_attempt"
    evaluated = timing["by_role"]["evaluated"]["by_gpu"]
    assert evaluated == {
        "GPU A": {"primitive_seconds": 1.875, "outside_seconds": 3.75, "inference_seconds": 5.625,
                  "wall_seconds": 75, "recorded_attempts": 15, "replays_without_inference_timing": 30},
        "GPU B": {"primitive_seconds": 7.5, "outside_seconds": 0, "inference_seconds": 7.5,
                  "wall_seconds": 15, "recorded_attempts": 15, "replays_without_inference_timing": 0},
    }
    pure = timing["by_role"]["pure_model"]["by_gpu"]
    assert pure["GPU A"]["inference_seconds"] == 1.875
    assert pure["unknown"]["inference_seconds"] == 0
    assert pure["unknown"]["recorded_attempts"] == 15
    assert result["scores"]["evaluated"]["overall"]["value"] == 0

    path = runs["evaluated"] / records.RECORDS
    rows = path.read_text().splitlines()
    row = json.loads(rows[0])
    del row["compute"]["outside_seconds"]
    rows[0] = json.dumps(row)
    path.write_text("\n".join(rows) + "\n")
    with pytest.raises(heldout.Refused, match="invalid timing"):
        review_bundle.full_results(runs, agents, p, salt, version, ["reach-50"])


def test_verify_current_timing_and_legacy_review(tmp_path):
    pytest.importorskip("antezero_sim")
    torch = pytest.importorskip("torch")
    model = {"test": torch.tensor([0.0])}
    identity = {"weights_sha256": agent.weights_sha256(model), "budget": 0}
    checkpoint = tmp_path / "model.pt"
    torch.save({"model": model}, checkpoint)
    store = formal.Rehearsal(tmp_path / "trial")
    check_salt = store.create(identity, False)
    batch = store.batch_dir(0)
    work = batch / "evaluation"
    rec = store.load(0)
    p = panel.load_panel(store.manifest_path(0))
    salt = heldout.eval_salt(store.salt(0))
    sim_version = {"simulator": "test", "commit": "0" * 40}
    van_version = {"vanilla": "test", "simulator": sim_version}
    sim, van, full = work / "gate-simulator", work / "gate-vanilla", work / "vanilla" / "evaluated"
    frozen = rec["agents"]["evaluated"]
    _timed_run(sim, p, frozen, salt, sim_version, [("GPU A", 0.25, 0.5, 1, 0)])
    _timed_run(van, p, frozen, salt, van_version, [("cpu", 0.125, 0.25, 5, 1)])
    full.mkdir(parents=True)
    review_bundle.reuse(van, full)
    (full / "run.json").write_bytes((van / "run.json").read_bytes())
    report = review_bundle.paired_gate(sim, van, sim_version, p, 1)
    gate = work / "gate.json"
    formal.save(gate, report)
    for n, items in ((1, []), (2, [{"item": "gate", "passed": True, "evidence": [heldout.evidence(gate)]}])):
        proof = batch / "preflight" / f"phase{n}.json"
        formal.save(proof, {"phase": n, "passed": True, "venue": "vanilla", "items": items})
        rec["preflight"][str(n)].append({"file": proof.name, "sha256": heldout.evidence(proof)["sha256"]})
    store.save(rec)
    formal.save(work / "binding.json", {"version": sim_version, "original": van_version,
                                       "sample_per_deck": 2, "parallel": 1,
                                       "weights": {"evaluated": heldout.evidence(checkpoint)["sha256"]}})
    for name in ("invariance.json", "roundtrip.json"):
        formal.save(work / "checks" / "evaluated" / name,
                    {"passed": True, "agent": identity, "salt": check_salt, "action_layer": frozen["action_layer"],
                     "run_version": sim_version, "differences": 0, "device": "GPU A"})

    runs = {"evaluated": full, "pure_model": full}
    result = review_bundle.full_results(runs, rec["agents"], p, salt, van_version, rec["claims"])
    root = review_bundle.build(store, 0, report, result, runs, {"evaluated": checkpoint}, {"candidates": 1}, True)
    review_bundle.verify(root)
    timing = result["timing"]["by_role"]
    assert timing["pure_model"] == {"same_run_as": "evaluated"}
    cpu = timing["evaluated"]["by_gpu"]["cpu"]
    assert (cpu["recorded_attempts"], cpu["inference_seconds"], cpu["wall_seconds"]) == (30, 11.25, 150)

    results_file, index_file = root / "results.json", root / "index.json"
    index = json.loads(index_file.read_text())

    def reindex(format):
        formal.save(results_file, result)
        index["files"]["results.json"] = hashlib.sha256(results_file.read_bytes()).hexdigest()
        formal.save(index_file, {**index, "format": format})

    cpu["inference_seconds"] = 11.5
    reindex("formal-review-v2")
    with pytest.raises(heldout.Refused, match="timing disagree"):
        review_bundle.verify(root)
    del result["timing"]
    reindex("formal-review-v2")
    with pytest.raises(heldout.Refused, match="timing disagree"):
        review_bundle.verify(root)
    reindex("formal-review-v1")
    review_bundle.verify(root)
