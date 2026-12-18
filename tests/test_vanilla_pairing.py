"""Pairing a vanilla run with a simulator run, end to end on the real simulator, with an environment that stands in for
the vanilla bridge: it plays the simulator's game and reports to the harness as the bridge does (input digests, rule
deviations, an interface deviation raised as `harness.Unfinished`). Faults are planted per opening, so the pairing's
classes, its unfinished-comparison list and the gate decision can be checked against what was planted."""
import json
import os
from pathlib import Path

import pytest

from conftest import agent_cmd, make_panel
from jimbomind import harness, pairing, records
from jimbomind.agent import PURE_MODEL
from jimbomind.report import build_report
from jimbomind.simenv import EvalSettings, SimEnv
from jimbomind.vanilla import PROTOCOL, Bridge, BridgeConfig, input_digest

pytest.importorskip("antezero_sim")

COMMIT = "0" * 40
SIM_VERSION = {"simulator": "antezero", "commit": COMMIT}
VANILLA_VERSION = {"vanilla": {"lua51_sha256": "test"}, "bridge": {"exe_sha256": "test"},
                   "simulator": {"commit": COMMIT}}
SALT = "11" * 16


@pytest.mark.skipif(os.name != "posix", reason="the bridge runs under WSL")
def test_bridge_resolves_the_executable_before_changing_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "tools").mkdir()
    for exe in (Path("stub.exe"), Path("tools/stub.exe"), tmp_path / "tools/stub.exe"):
        hello = json.dumps({"protocol": PROTOCOL, "identity": {}})
        exe.write_text(f"#!/bin/sh\ntest -f ./stub.exe && echo '{hello}'\n")
        exe.chmod(0o700)
        bridge = Bridge(BridgeConfig(exe, "lua", "scripts"))
        bridge.close()
        assert bridge.identity == {}


def mirror(plans):
    """An environment class standing in for the bridge; plans[seed] lists (what, decision): `stop` raises an
    interface deviation at that decision point, `perturb` changes one observation float there, `rule` records a rule
    deviation there, `fault` fails there as the environment (on every attempt, so the replays run out)."""

    class Mirror:
        concurrent_steps = True
        dims = staticmethod(SimEnv.dims)

        def __init__(self, settings):
            self.env = SimEnv(settings)
            self.g = None

        def _decision(self, rows):
            k = len(self.g["input_digests"])
            what = plans.get(self.seed, ())
            if ("stop", k) in what:
                self.g["interface_deviation"] = {"kind": "read_back", "detail": "planted", "decision": k}
                raise harness.Unfinished("read_back", f"read_back at decision {k}: planted")
            if ("perturb", k) in what:
                rows[0][0] += 1.0
            if ("fault", k) in what:
                raise RuntimeError(f"the bridge did not answer at decision {k} (planted)")
            if ("rule", k) in what:
                self.g["rule_deviations"].append({"class": "rule", "kind": "transition", "decision": k,
                                                  "detail": "planted"})
            self.g["decision_categories"]["hand"] = self.g["decision_categories"].get("hand", 0) + 1
            self.g["input_digests"].append(input_digest(self.env.visible(), rows))

        def reset(self, deck, seed, rows):
            self.seed = seed
            self.g = {"engine_seconds": 0.5, "legal_seconds": 0.1, "bridge_seconds": 0.2, "commands": 0,
                      "frame_offsets": 0, "decisions": 0, "decision_categories": {}, "rule_deviations": [],
                      "interface_deviation": None, "input_digests": [], "history": []}
            ante = self.env.reset(deck, seed, rows)
            self._decision(rows)
            return ante

        def step(self, action, picks, rows):
            info = self.env.step(action, picks, rows)
            self.g["commands"] += 1
            if not (info["illegal"] or info["terminated"] or info["truncated"]):
                self._decision(rows)
            return info

        def visible(self):
            return self.env.visible()

        def record_extra(self):
            g, self.g = self.g, None
            if g is None:
                return None
            g["decisions"] = len(g["input_digests"])
            return {"vanilla": g}

    return Mirror


def run(run_dir, panel, version, env_factory):
    harness.evaluate(run_dir, panel, panel.openings, agent_cmd("visible-hash"), EvalSettings(), version, batch=4,
                     salt=SALT, env_factory=env_factory, log=lambda m: None, per_decision=True)


def test_pairing_classifies_planted_deviations_and_lists_unfinished_comparisons(tmp_path):
    seeds = ["AAAAAAAA", "BBBBBBBB", "CCCCCCCC", "DDDDDDDD", "EEEEEEEE", "FFFFFFFF", "GGGGGGGG"]
    p = make_panel(seeds)
    plans = {"BBBBBBBB": [("stop", 2)], "CCCCCCCC": [("stop", 0)], "DDDDDDDD": [("perturb", 1)],
             "EEEEEEEE": [("rule", 1)], "GGGGGGGG": [("perturb", 1), ("rule", 3)]}
    sim, van = tmp_path / "sim", tmp_path / "van"
    run(sim, p, SIM_VERSION, SimEnv)
    run(van, p, VANILLA_VERSION, mirror(plans))

    recs = {r["opening"]["seed"]: r for r in records.read(van).by_id.values()}
    # Interface deviations stop the game, unreplayed, as no win; the run report lists them apart.
    for s in ("BBBBBBBB", "CCCCCCCC"):
        assert recs[s]["ending"] == records.INTERFACE and recs[s]["won"] is False and recs[s]["replays"] == 0
        assert recs[s]["fault"]["class"] == "interface" and recs[s]["fault"]["kind"] == "read_back"
    assert recs["BBBBBBBB"]["n_actions"] == 2 and recs["CCCCCCCC"]["n_actions"] == 0
    assert {f["id"] for f in build_report(van)["interface_deviations"]} == {"b_red/BBBBBBBB", "b_red/CCCCCCCC"}

    rep = pairing.pair(sim, van, SIM_VERSION)
    cls = {g["id"].split("/")[1]: g for g in rep["games"]}
    assert cls["AAAAAAAA"]["class"] == "none" and cls["AAAAAAAA"]["first_divergence"] is None
    assert cls["FFFFFFFF"]["class"] == "none"
    assert cls["BBBBBBBB"]["class"] == cls["CCCCCCCC"]["class"] == "interface"
    # Inputs that differ with no deviation seen by the bridge: the read-back does not give the simulator's inputs.
    assert (cls["DDDDDDDD"]["class"], cls["DDDDDDDD"]["reason"]) == ("interface", "encoding")
    assert cls["DDDDDDDD"]["first_divergence"] == {"decision": 1, "kind": "inputs"}
    assert (cls["EEEEEEEE"]["class"], cls["EEEEEEEE"]["reason"]) == ("rule", "transition")
    # A rule deviation seen after the inputs diverged does not explain the divergence.
    assert (cls["GGGGGGGG"]["class"], cls["GGGGGGGG"]["reason"]) == ("interface", "encoding")
    assert set(rep["rule_deviation_games"]) == {"b_red/EEEEEEEE", "b_red/GGGGGGGG"}
    assert {u["id"] for u in rep["unfinished_comparisons"]} == {"b_red/BBBBBBBB", "b_red/CCCCCCCC",
                                                                "b_red/DDDDDDDD", "b_red/GGGGGGGG"}
    g = rep["gate"]
    assert g["unfinished_share"] == pytest.approx(4 / 7) and g["passed"] is False
    # The completed comparisons are the clean games and the rule deviation: no flips among 3.
    assert g["simulator_bias"]["compared"] == 3 and g["simulator_bias"]["upper_bound_95"] == pytest.approx(1.0)
    assert rep["vanilla_engine_seconds"]["mean"] == 0.5
    assert "NOT PASSED" in pairing.render(rep)


def test_an_opening_that_runs_out_of_environment_replays_pairs_as_an_environment_fault(tmp_path):
    p = make_panel(["AAAAAAAA", "BBBBBBBB", "CCCCCCCC"])
    sim, van = tmp_path / "sim", tmp_path / "van"
    run(sim, p, SIM_VERSION, SimEnv)
    run(van, p, VANILLA_VERSION, mirror({"BBBBBBBB": [("fault", 2), ("rule", 1)], "CCCCCCCC": [("stop", 1)]}))

    recs = {r["opening"]["seed"]: r for r in records.read(van).by_id.values()}
    b = recs["BBBBBBBB"]
    assert b["ending"] == records.ENV_FAULT and b["replays"] == harness.MAX_REPLAYS
    # The record keeps the vanilla side of the attempt that failed last, not the replacement environment's nothing.
    assert len(b["vanilla"]["input_digests"]) == 2 and b["vanilla"]["rule_deviations"][0]["decision"] == 1

    rep = pairing.pair(sim, van, SIM_VERSION)
    cls = {g["id"].split("/")[1]: g for g in rep["games"]}
    assert (cls["BBBBBBBB"]["class"], cls["BBBBBBBB"]["reason"]) == ("environment", "vanilla")
    assert cls["BBBBBBBB"]["flip"] is None and cls["BBBBBBBB"]["unfinished"]
    assert cls["AAAAAAAA"]["class"] == "none" and cls["CCCCCCCC"]["class"] == "interface"
    g = rep["gate"]
    assert g["environment_faults"] == ["b_red/BBBBBBBB"]
    assert g["unfinished"] == ["b_red/BBBBBBBB", "b_red/CCCCCCCC"]
    assert g["simulator_bias"]["compared"] == 1
    assert "environment faults: ['b_red/BBBBBBBB']" in pairing.render(rep)


def test_simulator_games_that_run_out_of_environment_replays_pair_as_environment_faults(tmp_path, monkeypatch):
    p = make_panel(["AAAAAAAA", "BBBBBBBB", "CCCCCCCC"])

    class Failing(SimEnv):   # on every attempt, BBBBBBBB fails at its start and CCCCCCCC at its third step
        def reset(self, deck, seed, rows):
            if seed == "BBBBBBBB":
                raise RuntimeError("planted reset failure")
            self.seed, self.steps = seed, 0
            return super().reset(deck, seed, rows)

        def step(self, action, picks, rows):
            self.steps += 1
            if self.seed == "CCCCCCCC" and self.steps == 3:
                raise RuntimeError("planted step failure")
            return super().step(action, picks, rows)

    sim, van = tmp_path / "sim", tmp_path / "van"
    run(sim, p, SIM_VERSION, Failing)
    run(van, p, VANILLA_VERSION, mirror({}))
    recs = {r["opening"]["seed"]: r for r in records.read(sim).by_id.values()}
    assert recs["BBBBBBBB"]["ending"] == recs["CCCCCCCC"]["ending"] == records.ENV_FAULT
    assert recs["CCCCCCCC"]["n_actions"] == 2

    monkeypatch.setattr(pairing, "SimEnv", Failing)   # pairing replays on the same simulator, which fails again
    rep = pairing.pair(sim, van, SIM_VERSION)
    cls = {g["id"].split("/")[1]: g for g in rep["games"]}
    for s in ("BBBBBBBB", "CCCCCCCC"):
        assert (cls[s]["class"], cls[s]["reason"], cls[s]["flip"]) == ("environment", "simulator", None)
    # Each is compared as far as its simulator side got: the reset fault not at all, the other up to its fault.
    for s, at in (("BBBBBBBB", 0), ("CCCCCCCC", 2)):
        d = cls[s]["first_divergence"]
        assert (d["decision"], d["kind"], d["sim_decisions"]) == (at, "length", at)
    assert cls["AAAAAAAA"]["class"] == "none"
    g = rep["gate"]
    assert g["environment_faults"] == ["b_red/BBBBBBBB", "b_red/CCCCCCCC"] and g["simulator_bias"]["compared"] == 1


def test_pairing_refuses_runs_that_do_not_pair(tmp_path):
    p = make_panel(["AAAAAAAA"])
    sim, van = tmp_path / "sim", tmp_path / "van"
    harness.evaluate(sim, p, p.openings, agent_cmd("visible-hash"), EvalSettings(), SIM_VERSION, salt=SALT,
                     log=lambda m: None)   # several decisions per message
    run(van, p, VANILLA_VERSION, mirror({}))
    with pytest.raises(ValueError, match="one decision per message"):
        pairing.pair(sim, van, SIM_VERSION)
    with pytest.raises(ValueError, match="not a vanilla run"):
        pairing.pair(sim, sim, SIM_VERSION)


def test_two_archived_runs_must_also_match_the_replay_projection(tmp_path):
    p = make_panel(["AAAAAAAA"])
    sim, van = tmp_path / "sim", tmp_path / "van"
    run(sim, p, SIM_VERSION, SimEnv)
    run(van, p, VANILLA_VERSION, mirror({}))
    with pytest.raises(ValueError, match="cannot replay projection visible-v1"):
        pairing.check_runs(dict(pairing._run(sim), visible_state="visible-v1"),
                           dict(pairing._run(van), visible_state="visible-v1"), SIM_VERSION)


def test_pairing_refuses_a_simulator_run_of_another_simulator_than_the_installed_one(tmp_path, monkeypatch):
    version = {**SIM_VERSION, "wheel_sha256": "a" * 64}
    p = make_panel(["AAAAAAAA"])
    sim, van = tmp_path / "sim", tmp_path / "van"
    run(sim, p, version, SimEnv)
    run(van, p, VANILLA_VERSION, mirror({}))

    class NoReplay(SimEnv):
        def __init__(self, settings):
            raise AssertionError("replayed before the simulator version was checked")

    monkeypatch.setattr(pairing, "SimEnv", NoReplay)
    # Another build of the same commit, and another commit.
    for installed in ({**version, "wheel_sha256": "b" * 64}, {**version, "commit": "1" * 40}):
        with pytest.raises(ValueError, match="the installed one"):
            pairing.pair(sim, van, installed)
    monkeypatch.setattr(pairing, "SimEnv", SimEnv)
    assert pairing.pair(sim, van, version)["classes"] == {"none": 1}


def test_an_agent_that_draws_random_numbers_pairs_only_with_a_run_of_the_same_salt(tmp_path):
    p = make_panel(["AAAAAAAA"])
    sim, van = tmp_path / "sim", tmp_path / "van"
    run(sim, p, SIM_VERSION, SimEnv)
    run(van, p, VANILLA_VERSION, mirror({}))
    sim_run, van_run = pairing._run(sim), pairing._run(van)
    aided = {**sim_run["agent"], "inference": {"policy": "pure_model_plus_aids", "aids": ["lookahead"]}}
    pure = {**sim_run["agent"], "inference": {"policy": PURE_MODEL}}
    other_salt = {**van_run, "salt": "22" * 16}
    # An aided agent's per-game seeds come from the salt and the opening: only the same salt pairs.
    with pytest.raises(ValueError, match="search wheel"):
        pairing.check_runs({**sim_run, "agent": aided}, {**van_run, "agent": aided, "search_version": {}}, SIM_VERSION)
    pairing.check_runs({**sim_run, "agent": aided}, {**van_run, "agent": aided, "search_version": SIM_VERSION},
                       SIM_VERSION)
    with pytest.raises(ValueError, match="same salt"):
        pairing.check_runs({**sim_run, "agent": aided}, {**other_salt, "agent": aided}, SIM_VERSION)
    # The pure model draws no random numbers: any salts pair.
    pairing.check_runs({**sim_run, "agent": pure}, {**other_salt, "agent": pure}, SIM_VERSION)


def test_vanilla_launches_the_agent_eval_launches_for_the_same_inference_config(tmp_path, monkeypatch):
    from jimbomind import cli, vanilla, versions

    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"budget": 16, "aids": ["joker_order"]}))
    launched = []

    class Launched(Exception):
        pass

    def evaluate(run_dir, panel, openings, cmd, *args, **kwargs):
        launched.append(cmd)
        raise Launched

    class Bridges:
        def __init__(self, config):
            pass

        def identity(self):
            return {}

        def close(self):
            pass

    monkeypatch.setattr(harness, "evaluate", evaluate)
    monkeypatch.setattr(versions, "simulator_version", lambda wheel: SIM_VERSION)
    monkeypatch.setattr(vanilla, "VanillaEnvs", Bridges)
    monkeypatch.setattr(vanilla, "run_version", lambda identity: VANILLA_VERSION)
    common = ["--checkpoint", "c.pt", "--per-deck", "1", "--inference", str(cfg)]
    vanilla_args = ["vanilla", "--bridge", "b.exe", "--lua51", "l", "--scripts", "s", "--out", str(tmp_path / "van")]
    with pytest.raises(SystemExit, match="--sim-wheel"):
        cli.main([*vanilla_args, *common])
    for argv in (["eval", "--sim-wheel", "w.whl", "--out", str(tmp_path / "sim")],
                 [*vanilla_args, "--sim-wheel", "w.whl"]):
        with pytest.raises(Launched):
            cli.main([*argv, *common])
    sim_cmd, van_cmd = launched
    assert van_cmd == sim_cmd and "--inference" in van_cmd


def test_first_divergence_on_known_trajectories():
    a, b = ["d0", "d1", "d2"], [[0], [5, 1], [6]]
    assert pairing.first_divergence(a, b, a, b) is None
    assert pairing.first_divergence(a, b, ["d0", "x", "d2"], b) == {"decision": 1, "kind": "inputs"}
    assert pairing.first_divergence(a, b, a, [[0], [5, 2], [6]])["kind"] == "action"
    assert pairing.first_divergence(a, b, a[:2], b[:2]) == {"decision": 2, "kind": "length", "sim_decisions": 3,
                                                            "vanilla_decisions": 2}
    # The decision point after a side's last action is not compared.
    assert pairing.first_divergence([*a, "end"], b, [*a, "other"], b) is None
