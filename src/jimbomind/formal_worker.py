"""GPU side of a formal evaluation. Receives no store, register or game files."""
import argparse
import json
from pathlib import Path

from . import harness, heldout, inference, invariance, panel, roundtrip, versions
from .simenv import EvalSettings


# Run the reviewed archive only in the agent process. Keep the current interpreter, simulator
# and harness; do not change the coordinator's imports or take executable paths from a job.
_BUNDLED_AGENT = """
import runpy, sys
sys.path[:0] = sys.argv[1:3]
del sys.argv[1:3]
runpy.run_module('jimbomind.agent', run_name='__main__')
"""


def command(checkpoint, config, mask, *, agent_bundle=None):
    cmd = harness.agent_command(checkpoint, device="cuda", autocast="none")
    if agent_bundle is not None:
        root = Path(agent_bundle).resolve()
        jm, az = root / "jimbomind/src", root / "agent/src"
        for source in (jm / "jimbomind/__init__.py", jm / "jimbomind/agent.py", az / "antezero_agent/__init__.py"):
            if not source.is_file():
                raise heldout.Refused(f"missing agent bundle source: {source}")
        # Roundtrip runs in this worker, not in the agent. A shared format name does not
        # establish that the decoder and its visible-state input are the ones being tested.
        for name in ("skeleton.py", "visible.py"):
            archived = jm / "jimbomind" / name
            if not archived.is_file() or archived.read_bytes() != Path(__file__).with_name(name).read_bytes():
                raise heldout.Refused(f"agent bundle differs from the roundtrip implementation: {name}")
        cmd = [cmd[0], "-c", _BUNDLED_AGENT, str(jm), str(az), *cmd[3:]]
    if config:
        if agent_bundle is None:
            cfg = inference.load(config, reorder_mask=mask)
        else:
            # The archived policy, not the current one, fills in version-specific defaults.
            cfg = json.loads(Path(config).read_text())
            if not isinstance(cfg, dict) or cfg.get("reorder_mask", mask) is not mask:
                raise heldout.Refused("agent bundle inference configuration must match the action layer")
            cfg["reorder_mask"] = mask
        cmd += ["--inference", json.dumps(cfg, sort_keys=True, allow_nan=False)]
    return cmd


def save(path, doc):
    heldout._write(path, (json.dumps(doc, indent=1, ensure_ascii=False, allow_nan=False) + "\n").encode())


def checks(out, cmd, settings, version, salt):
    points = invariance.collect_points(panel.load_panel(), settings, version, per_deck=20)
    counts = {deck: sum(p["deck"] == deck for p in points["points"]) for deck in panel.DECKS}
    for name, check in (("invariance", invariance.check), ("roundtrip", roundtrip.check)):
        result = check(points, settings=settings, run_version=version, agent_cmd=cmd, salt=salt)
        result.update(platform="colab", points_by_deck=counts)
        save(out / f"{name}.json", result)
        print(name, result["device"], result["points"], result["differences"], flush=True)
        if not result["passed"]:
            raise SystemExit(f"{name} failed")


def simulate(out, cmd, version, request, manifest, role, workers):
    from .train import pack_records

    job = json.loads(request.read_text())
    p = panel.load_panel(manifest)
    if (job["venue"] != "simulator" or job["phase"] != 2 or job["passed"] is not True
            or job["panel"] != {"name": p.name, "sha256": p.sha256} or job["version"] != version):
        raise SystemExit("simulation requires phase 2 for this manifest and simulator")
    agent = job["agents"][role]
    settings = EvalSettings(action_limit=agent["action_limit"], reorder_mask=agent["action_layer"]["reorder_mask"])
    harness.evaluate(out, p, p.openings, cmd, settings, version, salt=job["salt"], workers=workers,
                     expected_agent=agent["identity"], binding_extra={"platform": "colab"})
    pack_records(out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True, dest="operation")
    first = sub.add_parser("checks")
    first.add_argument("--salt", required=True, help="the batch's check_salt")
    first.add_argument("--reorder-mask", action="store_true")
    full = sub.add_parser("simulate")
    full.add_argument("--request", type=Path, required=True)
    full.add_argument("--manifest", type=Path, required=True)
    full.add_argument("--role", required=True, choices=(heldout.EVALUATED, heldout.PURE_MODEL, heldout.PREVIOUS))
    full.add_argument("--workers", type=int, default=1)
    for p in (first, full):
        p.add_argument("--checkpoint", required=True)
        p.add_argument("--agent-bundle", type=Path, help="unpacked, reviewed code bundle for this agent only")
        p.add_argument("--inference")
        p.add_argument("--sim-wheel", required=True)
        p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if not Path("/content").is_dir():
        raise SystemExit("run this worker in the allocated Colab GPU runtime")
    version = versions.simulator_version(args.sim_wheel)
    if args.operation == "checks":
        cmd = command(args.checkpoint, args.inference, args.reorder_mask, agent_bundle=args.agent_bundle)
        checks(args.out, cmd, EvalSettings(reorder_mask=args.reorder_mask), version, args.salt)
    else:
        agent = json.loads(args.request.read_text())["agents"][args.role]
        cmd = command(args.checkpoint, args.inference, agent["action_layer"]["reorder_mask"],
                      agent_bundle=args.agent_bundle)
        simulate(args.out, cmd, version, args.request, args.manifest, args.role, args.workers)


if __name__ == "__main__":
    main()
