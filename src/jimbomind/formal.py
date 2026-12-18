"""Single-writer, resumable formal evaluation. All state stays in the private batch directory."""
import argparse
import fcntl
import json
import secrets
from pathlib import Path

from . import agent, harness, panel, records, review_bundle, vanilla, versions
from . import heldout as h
from .formal_worker import command, save
from .heldout import EVALUATED, PURE_MODEL, Refused
from .simenv import EvalSettings


class Rehearsal(h.Store):
    """A new private workspace with a different format, panel and publication namespace."""
    batch_format = "rehearsal-v1"

    def batch_dir(self, n):
        return self.root / "trial"

    def commitment_path(self, n):
        return self.batch_dir(n) / "mock.json"

    def create(self, identity, mask):
        self.root.mkdir(mode=0o700, parents=True, exist_ok=False)
        salt = secrets.token_bytes(32)
        manifest = panel.build_dev_panel()
        manifest.update(panel="rehearsal-v1", per_deck=2, generator="dev-panel-v1-prefix")
        manifest["openings"] = [o for o in manifest["openings"] if o["deck_index"] < 2]
        data = h.manifest_bytes(manifest)
        h._write(self.manifest_path(0), data)
        h._write(self.batch_dir(0) / "salt", salt.hex().encode())
        frozen = {"identity": identity, "sha256": h.agent_sha256(identity), "action_limit": EvalSettings().action_limit,
                  "action_layer": EvalSettings(reorder_mask=mask).action_layer()}
        self.save_agents({"agents": {frozen["sha256"]: frozen}})
        rec = {"batch": 0, "format": self.batch_format, "panel": manifest["panel"], "per_deck": 2,
               "claims": ["above-best-public", "pure-model-above-best-public", "reach-50"],
               "agents": {EVALUATED: frozen, PURE_MODEL: frozen}, "salt_sha256": h._sha256(salt),
               "manifest_sha256": h._sha256(data), "history": [], "preflight": {"1": [], "2": []},
               "state": h.COMMITTED, "venue": None}
        save(self.commitment_path(0), commitment(rec))
        rec["publication"] = {"repository": "rehearsal", "commit": "simulated", "committed_at": h._now(),
                              "commitment_sha256": versions.sha256_file(self.commitment_path(0))}
        self.save(rec)
        return h.check_salt(salt)


def commitment(rec):
    doc = h.commitment_doc(rec)
    if rec["format"] == Rehearsal.batch_format:
        doc.update(format="rehearsal-v1", generator="dev-panel-v1-prefix")
    return doc


def identify(cmd):
    proc = harness.AgentProcess(cmd)
    try:
        return proc.start()["agent"]
    finally:
        proc.close()


def sample(p, count, trial):
    if (trial and count != 2) or (not trial and not 20 <= count <= 40):
        raise Refused("the gate needs 20–40 games per deck (two in a rehearsal)")
    # The committed seed stream is already random within every stratum. Keep original indices for agent seeds.
    selected = p.subset(count)
    if any(sum(o.deck == deck for o in selected) != count for deck in panel.DECKS):
        raise Refused("incomplete gate sample")
    return selected


def check_inputs(rec, plan):
    agents = dict(rec["agents"])
    main = agents[EVALUATED]
    if PURE_MODEL not in agents:
        agents[PURE_MODEL] = main
    pure = agents[PURE_MODEL]
    policy = pure["identity"]
    if (policy["inference"]["policy"] != agent.PURE_MODEL or policy["inference"]["aids"] or policy["budget"] != 0
            or pure["action_layer"] != main["action_layer"]
            or any(policy[k] != main["identity"][k] for k in ("weights_sha256", "model_config", "code"))):
        raise Refused("the pure model must disable all aids on the same network and action layer")
    commands, weights = {}, {}
    for role, frozen in agents.items():
        if role == PURE_MODEL and pure["identity"] == main["identity"]:
            continue
        spec = plan["players"][role]
        cmd = command(spec["checkpoint"], spec.get("inference"), frozen["action_layer"]["reorder_mask"],
                      agent_bundle=spec.get("agent_bundle"))
        if identify(cmd) != frozen["identity"]:
            raise Refused(f"{role}: checkpoint, configuration or implementation differs from the frozen agent")
        commands[role] = cmd
        weights[role] = Path(spec["checkpoint"])
        if not weights[role].is_file():
            raise Refused("provide a single checkpoint file per agent")
    return agents, commands, weights


def phase_one(store, n, work, plan, version, identity, roles):
    inv, rt = [], []
    for role in roles:
        files = [Path(plan["players"][role]["checks"]) / f"{name}.json" for name in ("invariance", "roundtrip")]
        docs = [h._read_json(path) for path in files]
        for doc in docs:
            if (doc.get("platform") != "colab" or not doc.get("device") or doc["device"] == "cpu"
                    or doc["run_version"] != version or doc["eval_settings"] != EvalSettings().eval_settings()
                    or doc["points_by_deck"] != dict.fromkeys(panel.DECKS, 20)):
                raise Refused("need Colab GPU evidence for this simulator and 20 development points per deck")
        if docs[0]["device"] != docs[1]["device"] or docs[0]["points_sha256"] != docs[1]["points_sha256"]:
            raise Refused("mismatched Colab checks")
        for path, doc, dest in zip(files, docs, (inv, rt)):
            copy = work / "checks" / role / path.name
            save(copy, doc)
            dest.append(copy)
    save(work / "identity.json", identity)
    first = h.preflight_phase1(store, n, invariance=inv, roundtrip=rt, fixtures_run=plan["fixtures_run"],
                               manual_confirmation=plan["manual_confirmation"], parity_identity=work / "identity.json")
    if not first["passed"]:
        raise Refused("phase 1 failed: " + str([i for i in first["items"] if not i["passed"]]))


def replacement_smoke(plan, identity):
    if not plan.get("smoke_run"):
        raise Refused("a new bridge needs a matching client smoke run")
    path = Path(plan["smoke_run"])
    meta = h._read_json(path / "meta.json")
    report = h._read_json(path / "client-report.json")
    expected = {f"{deck}_{i}" for deck in panel.DECKS for i in range(2)}
    if (meta["plan"] != "client-smoke-v1" or meta["per_deck"] != 2 or meta["vanilla"] != identity["vanilla"]
            or meta["tool"]["exe_sha256"] != identity["tool"]["exe_sha256"]
            or h._client_mods(report["client"]) != h.MOD_PINS or report["kind"] != "smoke"
            or report["games"] != 30 or report["replayed"] != 30 or report["missing"] or report["unplanned"]
            or report["vanilla_problems"] or report["judge_disagreements"]
            or {g["id"] for g in report["per_game"]} != expected):
        raise Refused("client smoke run does not qualify the replacement bridge")
    evidence = [h.evidence(path / name) for name in ("meta.json", "client-report.json")]
    # An adjudicated mod difference may prevent a byte-identical replay on the modded client.
    if not report["passed"]:
        decision = plan.get("smoke_acceptance", {})
        if decision.get("report_sha256") != evidence[1]["sha256"] or not decision.get("explanation", "").strip():
            raise Refused("supply the reviewed mod differences for this client smoke report")
    return evidence


def retry_interfaces(work, plan, binding, identity):
    """Only a diagnosed interface failure permits invalidating already played vanilla games."""
    prior = h._read_json(work / "binding.json")
    changed = prior != binding
    if changed and (prior | {"original": prior["original"] | {"bridge": binding["original"]["bridge"]}}) != binding:
        raise Refused("cannot change the gate or version on resume")
    gate = work / "gate.json"
    report = h._read_json(gate) if gate.exists() else None
    bad = {}
    if report and report["passed"] and report["venue"] == "vanilla":
        bad[work / "gate-vanilla"] = {g["id"] for g in report["games"] if g["class"] == "interface"}
        for path in (work / "vanilla").glob("*/records.jsonl"):
            bad[path.parent] = {k for k, r in records.read(path.parent).by_id.items()
                                if r["ending"] == records.INTERFACE}
    if not any(bad.values()):
        if changed:
            raise Refused("cannot change the gate or version on resume")
        return
    if not plan.get("interface_fix"):
        raise Refused("repair the vanilla interface and supply interface_fix evidence before retrying")
    proof = {"fix": h.evidence(plan["interface_fix"]), "previous": prior}
    if changed:
        # A new bridge invalidates all vanilla samples, not the frozen simulator games.
        proof["smoke"] = replacement_smoke(plan, identity)
        if plan.get("smoke_acceptance"):
            proof["smoke_acceptance"] = plan["smoke_acceptance"]
        save(work / "identity.json", identity)
        _, proof["fixtures"] = h._check_fixtures(plan["fixtures_run"], work / "identity.json",
                                                plan["manual_confirmation"])
    archive = work / "repairs" / secrets.token_hex(8)
    save(archive / "repair.json", proof)
    if changed:
        for name in ("gate-vanilla", "vanilla"):
            if (work / name).exists():
                (work / name).rename(archive / name)
        save(work / "binding.json", binding)
    else:
        for path, ids in bad.items():
            if not ids:
                continue
            records.drop_partial_tail(path)
            data = records.read(path)
            if data.malformed or data.duplicates:
                raise Refused("cannot repair ambiguous records")
            save(archive / path.name / "invalid.json", [r for k, r in data.by_id.items() if k in ids])
            h._write(path / records.RECORDS, b"".join(json.dumps(r).encode() + b"\n"
                                                    for k, r in data.by_id.items() if k not in ids))
    gate.rename(archive / gate.name)


def evaluate(store, n, plan):
    rec = store.load(n)
    trial = isinstance(store, Rehearsal)
    work = store.batch_dir(n) / "evaluation"
    work.mkdir(mode=0o700, exist_ok=True)
    with (work / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (work / "review" / "index.json").exists():
            bundle = work / "review"
            review_bundle.verify(bundle)
            if (h._read_json(bundle / "commitment.json") != commitment(rec)
                    or h._read_json(bundle / "context.json")["rehearsal"] != trial):
                raise Refused("review bundle belongs to a different batch")
        else:
            bundle = _run(store, n, plan, work, trial)
        if bundle is None:
            return None
        results = h._read_json(bundle / "results.json")
        if not trial:
            register = store.register()
            for name, decision in results["claims"].items():
                key = rec["agents"][h.CLAIMS[name]]["sha256"]
                status = h._attempt_on(register, key, name, n)["status"]
                if status == h.IN_PROGRESS:
                    h.record_result(store, n, name, decision["passed"], [h.evidence(bundle / "index.json")])
                elif status != (h.PASSED if decision["passed"] else h.NOT_PASSED):
                    raise Refused("the batch was voided or its registered result differs")
        return bundle


def _run(store, n, plan, work, trial):
    rec = store.load(n)
    h._require_state(rec, h.COMMITTED, h.CONSUMED)
    salt = store.salt(n)
    manifest = store.manifest_path(n)
    if (commitment(rec) != h._read_json(store.commitment_path(n)) or h._sha256(salt) != rec["salt_sha256"]
            or versions.sha256_file(manifest) != rec["manifest_sha256"]):
        raise Refused("commitment, salt or manifest changed")
    count = 2 if trial else plan.get("per_deck", 40)
    parallel = plan.get("parallel", 8)
    if (not trial and (type(count) is not int or not 20 <= count <= 40)) or type(parallel) is not int or parallel < 1:
        raise Refused("invalid sample or parallelism")
    if type(plan["candidates"]) is not int or plan["candidates"] < 1:
        raise Refused("give the number of screened candidates")
    version = versions.simulator_version(plan["wheel"])
    agents, commands, weights = check_inputs(rec, plan)
    envs = vanilla.VanillaEnvs(vanilla.BridgeConfig(Path(plan["bridge"]), plan["lua51"], plan["scripts"]))
    try:
        identity = envs.identity()
        original = vanilla.run_version(identity)
        binding = {"version": version, "original": original, "parallel": parallel, "sample_per_deck": count,
                   "candidates": plan["candidates"], "commitment": rec["publication"]}
        binding["weights"] = {role: versions.sha256_file(path) for role, path in weights.items()}
        if rec["state"] == h.COMMITTED:
            phase_one(store, n, work, plan, version, identity, commands)
            save(work / "binding.json", binding)
        else:
            retry_interfaces(work, plan, binding, identity)
        h.consume(store, n, [h.evidence(path) for path in plan.get("fix_evidence", [])])
        p = panel.load_panel(manifest)
        selected = sample(p, count, trial)
        run_salt = h.eval_salt(salt)

        def play(path, role, openings, *, local=True):
            frozen = agents[role]
            settings = EvalSettings(action_limit=frozen["action_limit"], reorder_mask=frozen["action_layer"]["reorder_mask"])
            options = {}
            if local:
                options.update(env_factory=envs, binding_extra={"search_version": version} if
                               frozen["identity"]["inference"]["aids"] else None)
            harness.evaluate(path, p, openings, commands[role], settings, original if local else version,
                             expected_agent=frozen["identity"], per_decision=True, salt=run_salt, batch=parallel, **options)

        sim, van = work / "gate-simulator", work / "gate-vanilla"
        play(sim, EVALUATED, selected, local=False)
        play(van, EVALUATED, selected)
        expected = {o.id for o in selected}
        for directory in (sim, van):
            data = records.read(directory)
            run = h._read_json(directory / "run.json")
            if (data.malformed or data.duplicates or data.by_id.keys() != expected or any(
                    not h._record_matches(data.by_id[o.id], o.index, vars(o), run) for o in selected)):
                raise Refused("incomplete or mismatched gate records")
        gate_path = work / "gate.json"
        report = review_bundle.paired_gate(sim, van, version, p, min(len(selected), parallel))
        save(gate_path, report)
        target = report["venue"]
        if report["passed"] and target == "vanilla" and any(g["class"] == "interface" for g in report["games"]):
            raise Refused("repair the vanilla interface and supply interface_fix evidence before retrying")
        second = h.preflight_phase2(store, n, gate=gate_path, venue=target, admission_run=plan.get("admission_run"),
                                    sim_wheel=plan["wheel"])
        if not second["passed"]:
            if not report["passed"]:
                h.void(store, n, "vanilla-gate-failed", [h.evidence(gate_path)])
            elif target == "simulator" and report["material_deviations"]:
                h.void(store, n, "material-deviation", [h.evidence(gate_path)])
            raise Refused("phase 2 failed: " + str([i for i in second["items"] if not i["passed"]]))
        runs = {role: work / target / role for role in commands}
        if target == "vanilla":
            for role, out in runs.items():
                if role == EVALUATED:
                    review_bundle.reuse(van, out)
                play(out, role, p.openings)
        else:
            job = {"venue": target, "phase": 2, "passed": True, "version": version, "panel": report["panel"],
                   "salt": run_salt, "agents": {r: {k: agents[r][k] for k in ("identity", "action_limit", "action_layer")}
                                               for r in commands}}
            save(work / "simulation.json", job)
            if not all((out / "records.jsonl.zst").exists() for out in runs.values()):
                return None
            for out in runs.values():
                review_bundle.unpack(out)
    finally:
        envs.close()
    runs.setdefault(PURE_MODEL, runs[EVALUATED])
    results = review_bundle.full_results(runs, agents, p, run_salt, report[target + "_version"], rec["claims"])
    return review_bundle.build(store, n, report, results, runs, weights, plan, trial)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    trial = sub.add_parser("rehearse")
    trial.add_argument("directory", type=Path)
    trial.add_argument("--checkpoint", required=True)
    trial.add_argument("--reorder-mask", action="store_true")
    run = sub.add_parser("run")
    run.add_argument("plan", type=Path)
    mode = run.add_mutually_exclusive_group(required=True)
    mode.add_argument("--rehearsal", type=Path)
    mode.add_argument("--store", type=Path)
    run.add_argument("--batch", type=int)
    sub.add_parser("verify").add_argument("directory", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.operation == "rehearse":
            identity = identify(command(args.checkpoint, None, args.reorder_mask))
            print(Rehearsal(args.directory).create(identity, args.reorder_mask))
        elif args.operation == "verify":
            review_bundle.verify(args.directory)
            print("verified")
        else:
            if bool(args.store) != (args.batch is not None):
                parser.error("use --store with --batch, or --rehearsal alone")
            store = h.Store(args.store) if args.store else Rehearsal(args.rehearsal)
            result = evaluate(store, args.batch or 0, h._read_json(args.plan))
            if result is None:
                print("phase 2 passed: run the Colab simulation request and resume")
                return 2
            print(result)
    except (ValueError, Refused, OSError) as e:
        raise SystemExit(f"refused: {e}") from e


if __name__ == "__main__":
    raise SystemExit(main())
