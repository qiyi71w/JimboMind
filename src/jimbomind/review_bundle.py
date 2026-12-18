"""Private, self-contained evidence. Publish only after independent review and approval."""
import json
import math
from pathlib import Path

from . import agent, claims, harness, pairing, panel, provenance, records, versions
from . import heldout as h
from .formal_worker import save
from .heldout import EVALUATED, PURE_MODEL, Refused
from .simenv import EvalSettings

_LEGACY_FORMAT = "formal-review-v1"
_REVIEW_FORMAT = "formal-review-v2"
_TIME_FIELDS = ("primitive_seconds", "outside_seconds", "wall_seconds")


def reuse(sample, target):
    """Seed a new full run with the matching games. The harness binds the full selection on first launch."""
    if not (target / records.RECORDS).exists():
        h._write(target / records.RECORDS, (sample / records.RECORDS).read_bytes())
    else:
        full = records.read(target).by_id
        if any(full.get(k) != v for k, v in records.read(sample).by_id.items()):
            raise Refused("the resumed vanilla run differs from its paired sample")


def unpack(out):
    import zstandard

    raw = zstandard.ZstdDecompressor().decompress((out / "records.jsonl.zst").read_bytes())
    h._write(out / records.RECORDS, raw)


def venue(seconds, sampled, total):
    hours = seconds * total / sampled / 3600
    if not math.isfinite(hours) or hours <= 0:
        raise Refused("missing gate timing")
    return {"vanilla_seconds": seconds, "estimated_machine_hours": hours,
            "venue": "vanilla" if hours <= 24 else "simulator"}


def paired_gate(sim, van, version, p, parallelism):
    report = pairing.pair(sim, van, version)
    del report["simulator_run"], report["vanilla_run"]
    games = report["games"]
    # Wall time includes inference, bridging and retries. Occupied slot seconds at full capacity exclude idle tails.
    seconds = sum(r["wall_seconds"] for r in records.read(van).by_id.values()) / parallelism
    material = [g["id"] for g in games if g["flip"] or any(
        d["kind"] != "pack_variant" for d in g["rule_deviations"])]
    report.update(panel={"name": p.name, "sha256": p.sha256}, passed=report["gate"]["passed"],
                  parallelism=parallelism, material_deviations=material, **venue(seconds, len(games), len(p.openings)))
    return report


def valid_budget(record):
    compute = record["compute"]
    if compute["budgeted"]["units"] <= compute["budget"] + harness.BUDGET_TOLERANCE:
        return True
    return (record["ending"] == records.AGENT_FAULT and not record["won"]
            and (record["fault"] or {}).get("kind") == "budget_exceeded")


def _add_timing(by_gpu, record, role, index):
    compute = record["compute"]
    times = compute.get("primitive_seconds"), compute.get("outside_seconds"), record.get("wall_seconds")
    replays = record.get("replays")
    gpu = record.get("gpu")
    if (any(type(value) not in (int, float) or not 0 <= value < math.inf for value in times)
            or type(replays) is not int or replays < 0 or (gpu is not None and (not isinstance(gpu, str) or not gpu))):
        raise Refused(f"{role}: invalid timing or GPU for opening {index}")
    device = gpu if gpu is not None else "unknown"
    if device not in by_gpu:
        by_gpu[device] = dict.fromkeys((*_TIME_FIELDS, "recorded_attempts", "replays_without_inference_timing"), 0)
    bucket = by_gpu[device]
    for key, value in zip(_TIME_FIELDS, times):
        bucket[key] += value
    bucket["recorded_attempts"] += 1
    bucket["replays_without_inference_timing"] += replays


def full_results(runs, agents, p, salt, version, requested_claims, *, include_timing=True):
    """Recompute claim results and, for current reviews, timings from the bound full runs."""
    scores = {}
    timing = {}
    pure_alias = runs[PURE_MODEL] == runs[EVALUATED]
    for role, path in runs.items():
        if role == PURE_MODEL and pure_alias:
            continue
        run = h._read_json(path / "run.json")
        a = agents[role]
        data = records.read(path)
        settings = EvalSettings(action_limit=a["action_limit"])
        simulator = "vanilla" not in version
        if (run["panel"] != {"name": p.name, "sha256": p.sha256} or run["salt"] != salt
                or run["agent"] != a["identity"] or run["action_layer"] != a["action_layer"]
                or run["eval_settings"] != settings.eval_settings() or run["run_version"] != version
                or (simulator and run.get("platform") != "colab") or run.get("inject")
                or data.duplicates or data.malformed or len(data.by_id) != len(p.openings)):
            raise Refused(f"{role}: incomplete or mismatched full run")
        scores[role] = {}
        by_gpu = {}
        for o in p.openings:
            r = data.by_id.get(o.id)
            if (not r or not h._record_matches(r, o.index, vars(o), run) or r["opening"]["panel"] != p.name
                    or r["run_version"] != version or type(r["won"]) is not bool or r["ending"] == records.INTERFACE
                    or r["compute"]["budget"] != a["identity"]["budget"]
                    or not valid_budget(r)
                    or (simulator and (not r["gpu"] or r["gpu"] == "cpu"))):
                raise Refused(f"{role}: invalid record or unresolved interface deviation for opening {o.index}")
            scores[role][o.id] = (o.deck, r["won"])
            if include_timing:
                _add_timing(by_gpu, r, role, o.index)
        if include_timing:
            for bucket in by_gpu.values():
                for key in _TIME_FIELDS:
                    bucket[key] = round(bucket[key], 6)
                bucket["inference_seconds"] = round(bucket["primitive_seconds"] + bucket["outside_seconds"], 6)
            timing[role] = {"by_gpu": by_gpu}
    if pure_alias:
        scores[PURE_MODEL] = scores[EVALUATED]
        if include_timing:
            timing[PURE_MODEL] = {"same_run_as": EVALUATED}
    results = claims.decide(requested_claims, scores)
    if include_timing:
        results["timing"] = {"inference_coverage": "recorded_attempt", "by_role": timing}
    return results


def _history(store, n, results):
    history = {}
    for entry in store.register()["keys"].values():
        for attempt in entry["attempts"]:
            number = attempt["batch"]
            name = entry["claim"]
            status = attempt["status"]
            if number == n:
                status = h.PASSED if results["claims"][name]["passed"] else h.NOT_PASSED
            timeline = [event["status"] for event in attempt["history"]]
            if number == n:
                timeline.append(status)
            history.setdefault(str(number), {})[name] = {
                "agent": entry["agent_sha256"], "status": status, "timeline": timeline}
    return history


def _hashes(root):
    return {p.relative_to(root).as_posix(): versions.sha256_file(p) for p in sorted(root.rglob("*"))
            if p.is_file() and p != root / "index.json"}


def build(store, n, report, results, runs, weights, plan, trial):
    batch = store.batch_dir(n)
    work = batch / "evaluation"
    root = work / "review"
    rec = store.load(n)
    save(root / "results.json", results)
    h._write(root / "gate.json", (work / "gate.json").read_bytes())
    save(root / "commitment.json", h._read_json(store.commitment_path(n)))
    h._write(root / "openings.json", store.manifest_path(n).read_bytes())
    agents = {r: {key: a[key] for key in ("identity", "action_limit", "action_layer")} for r, a in rec["agents"].items()}
    save(root / "agents.json", agents)
    save(root / "inventory.json", provenance.inventory(agents[EVALUATED]["action_layer"]["reorder_mask"]))
    history = {} if trial else _history(store, n, results)
    save(root / "context.json", {"rehearsal": trial, "salt": store.salt(n).hex(), "publication": rec["publication"],
                                  "screened_candidates": plan["candidates"], "formal_evaluations": history,
                                  "evaluation_count": len(history), "multiple_comparison_correction": False,
                                  "privileged_training_signal": plan.get("privileged_training_signal", False),
                                  "own_gains": plan.get("own_gains", [])})
    for phase in (1, 2):
        info = rec["preflight"][str(phase)][-1]
        path = batch / "preflight" / info["file"]
        if versions.sha256_file(path) != info["sha256"]:
            raise Refused("changed preflight evidence")
        doc = h._read_json(path)
        for item in doc["items"]:
            for ev in item["evidence"]:
                ev["path"] = Path(ev["path"]).name
                if item["item"] in ("invariance", "decode_roundtrip", "gate") and not any(
                        versions.sha256_file(p) == ev["sha256"] for p in work.rglob(ev["path"]) if root not in p.parents):
                    raise Refused("changed check or gate evidence")
        save(root / f"phase{phase}.json", doc)
    binding = h._read_json(work / "binding.json")
    save(root / "binding.json", binding)
    frozen_weights = binding["weights"]
    for repair in (work / "repairs").glob("*/repair.json"):
        proof = h._read_json(repair)
        for ev in [proof["fix"], *proof.get("fixtures", []), *proof.get("smoke", [])]:
            ev["path"] = Path(ev["path"]).name
        save(root / "repairs" / repair.parent.name / repair.name, proof)
    for role, path in weights.items():
        h._write(root / "weights" / f"{role}.pt", path.read_bytes())
        if versions.sha256_file(root / "weights" / f"{role}.pt") != frozen_weights[role]:
            raise Refused("checkpoint changed while evaluating")
        for check in ("invariance.json", "roundtrip.json"):
            h._write(root / "checks" / role / check, (work / "checks" / role / check).read_bytes())
    sources = {"gate-vanilla": work / "gate-vanilla", "gate-simulator": work / "gate-simulator"}
    sources.update({role: runs[role] for role in weights})
    for key, directory in sources.items():
        for name in ("run.json", records.RECORDS):
            h._write(root / key / name, (directory / name).read_bytes())
    index = {"format": _REVIEW_FORMAT, "files": _hashes(root)}
    _validate(root, _REVIEW_FORMAT)
    save(root / "index.json", index)
    return root


def _validate(root, review_format):
    context = h._read_json(root / "context.json")
    doc = h._read_json(root / "commitment.json")
    manifest = root / "openings.json"
    salt = bytes.fromhex(context["salt"])
    p = panel.load_panel(manifest)
    agents = h._read_json(root / "agents.json")
    trial = context["rehearsal"]
    if trial:
        if (doc["format"] != "rehearsal-v1" or doc["salt_sha256"] != h._sha256(salt)
                or doc["manifest_sha256"] != p.sha256 or p.openings != tuple(panel.load_panel().subset(2))):
            raise Refused("invalid rehearsal")
    elif not h.verify(doc, salt.hex(), manifest.read_bytes())["passed"]:
        raise Refused("invalid commitment")
    for phase in (1, 2):
        check = h._read_json(root / f"phase{phase}.json")
        if check["phase"] != phase or not check["passed"] or not all(i["passed"] for i in check["items"]):
            raise Refused("failed preflight")
    report = h._read_json(root / "gate.json")
    binding = h._read_json(root / "binding.json")
    slots = min(len(panel.DECKS) * binding["sample_per_deck"], binding["parallel"])
    gate_evidence = [ev["sha256"] for i in check["items"] if i["item"] == "gate" for ev in i["evidence"]]
    if (gate_evidence != [versions.sha256_file(root / "gate.json")] or report["venue"] != check["venue"]
            or report["parallelism"] != slots or binding["original"] != report["vanilla_version"]
            or len(report["games"]) != len(panel.DECKS) * binding["sample_per_deck"]):
        raise Refused("paired gate differs from launch or phase 2")
    replayed = paired_gate(root / "gate-simulator", root / "gate-vanilla", binding["version"], p, slots)
    if report != replayed or not report["passed"] or report["agent"] != agents[EVALUATED]["identity"]:
        raise Refused("invalid paired gate")
    ids = {g["id"] for g in report["games"]}
    per_deck, extra = divmod(len(ids), len(panel.DECKS))
    if (extra or (per_deck != 2 if trial else not 20 <= per_deck <= 40)
            or ids != {o.id for o in p.subset(per_deck)} or len(ids) != len(report["games"])):
        raise Refused("wrong gate sample")
    for side in ("simulator", "vanilla"):
        path = root / f"gate-{side}"
        sample = records.read(path)
        run = h._read_json(path / "run.json")
        key = "sim_won" if side == "simulator" else "vanilla_won"
        if (sample.duplicates or sample.malformed or sample.by_id.keys() != ids or run["agent"] != report["agent"]
                or run["salt"] != h.eval_salt(salt) or run["run_version"] != report[side + "_version"]
                or any(sample.by_id[g["id"]]["won"] != g[key] for g in report["games"])):
            raise Refused("gate records do not match")
    if report["venue"] == "vanilla":
        if any(g["class"] == "interface" for g in report["games"]):
            raise Refused("unresolved vanilla interface deviation")
        full = records.read(root / EVALUATED).by_id
        if any(full.get(oid) != record for oid, record in sample.by_id.items()):
            raise Refused("vanilla gate games missing from the full run")
    elif report["material_deviations"]:
        raise Refused("material simulator deviation")
    runs = {}
    for role, frozen in agents.items():
        if (h.agent_sha256(frozen["identity"]) != doc["agents"][role]
                or frozen["action_layer"] != doc["action_layers"][role]
                or frozen["action_limit"] != doc["action_limits"][role]):
            raise Refused("agent or settings mismatch")
        if role == PURE_MODEL and frozen == agents[EVALUATED]:
            continue
        runs[role] = root / role
        import torch

        model = torch.load(root / "weights" / f"{role}.pt", weights_only=True, map_location="cpu")["model"]
        if agent.weights_sha256(model) != frozen["identity"]["weights_sha256"]:
            raise Refused("checkpoint weights differ from the frozen agent")
        for name in ("invariance.json", "roundtrip.json"):
            check = h._read_json(root / "checks" / role / name)
            if (not check["passed"] or check["agent"] != frozen["identity"] or check["salt"] != h.check_salt(salt)
                    or check["action_layer"] != frozen["action_layer"] or check["run_version"] != report["simulator_version"]
                    or check["differences"] != 0 or not check["device"]):
                raise Refused("invalid check")
    runs.setdefault(PURE_MODEL, runs[EVALUATED])
    version = report[report["venue"] + "_version"]
    include_timing = review_format == _REVIEW_FORMAT
    expected = full_results(runs, agents, p, h.eval_salt(salt), version, doc["claims"], include_timing=include_timing)
    actual = h._read_json(root / "results.json")
    if include_timing:
        # JSON equality also distinguishes boolean values from numeric totals and counts.
        expected, actual = (json.dumps(value, sort_keys=True) for value in (expected, actual))
    if expected != actual:
        raise Refused("scores, claims or timing disagree with records" if include_timing else
                      "scores or claims disagree with records")
    if (context["screened_candidates"] < 1 or context["evaluation_count"] != len(context["formal_evaluations"])
            or context["multiple_comparison_correction"] or h._read_json(root / "inventory.json") !=
            provenance.inventory(agents[EVALUATED]["action_layer"]["reorder_mask"])):
        raise Refused("invalid context or inventory")


def verify(root):
    index = json.loads((root / "index.json").read_text())
    if index["format"] not in (_LEGACY_FORMAT, _REVIEW_FORMAT) or index["files"] != _hashes(root):
        raise Refused("review bundle contents differ from the index")
    _validate(root, index["format"])
