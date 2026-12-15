"""`jimbomind`: evaluate checkpoints on the development panel, report, compare and replay runs, check that agents see
only player-visible information, and measure the counting primitives' conversion factor."""
import argparse
import json
import sys
from pathlib import Path

from . import buckets, panel, records


def _positive(text):
    n = int(text)
    if n < 1:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {n}")
    return n


def _write_or_print(text, out):
    if out:
        Path(out).write_text(text)
    else:
        sys.stdout.write(text)


def cmd_eval(a):
    from . import harness, report, versions
    from .simenv import EvalSettings

    p = panel.load_panel(a.panel)
    openings = p.subset(a.per_deck)
    settings = EvalSettings(action_limit=a.action_limit, disable_softlocks=a.disable_softlocks,
                            reorder_mask=a.reorder_mask)
    harness.evaluate(a.out, p, openings, harness.agent_command(a.checkpoint, a.device, a.autocast), settings,
                     versions.simulator_version(a.sim_wheel), per_deck=a.per_deck, salt=a.salt, batch=a.batch)
    rep = report.build_report(a.out)
    (Path(a.out) / "report.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(report.render(rep))


def cmd_report(a):
    from . import report

    rep = report.build_report(a.run)
    print(json.dumps(rep, indent=1) if a.json else report.render(rep))


def cmd_paired(a):
    from . import report

    rep = report.paired_report(a.run_a, a.run_b)
    print(json.dumps(rep, indent=1) if a.json else report.render_paired(rep))


def _term(text):
    from fractions import Fraction

    weight, sep, run = text.partition(":")
    try:
        if not sep or not run:
            raise ValueError
        return Fraction(weight), run
    except (ValueError, ZeroDivisionError):
        raise argparse.ArgumentTypeError(f"a term is WEIGHT:RUN (e.g. 1/3:runs/a), got {text!r}") from None


def cmd_contrast(a):
    from . import report

    rep = report.contrast_report(a.terms)
    print(json.dumps(rep, indent=1) if a.json else report.render_contrast(rep))


def cmd_replay(a):
    from . import versions
    from .replay import matches, replay

    version = versions.simulator_version(a.sim_wheel)
    recs = records.read(a.run).by_id
    ids = a.ids or [oid for oid, r in recs.items() if r["ending"] in records.NATURAL]
    bad = 0
    for oid in ids:
        rec = recs[oid]
        if rec["run_version"] != version:
            raise SystemExit(f"{oid} was played on simulator {rec['run_version']}, the installed one is {version}")
        res = replay(rec)
        ok = matches(rec, res)
        bad += not ok
        if not ok or a.verbose:
            print(f"{'ok ' if ok else 'MISMATCH'} {oid}: recorded {rec['ending']} ante {rec['final_ante']} after "
                  f"{rec['n_actions']} actions; replayed {res['ending']} ante {res['final_ante']} after "
                  f"{res['n_actions']}")
    print(f"{len(ids) - bad} of {len(ids)} replays match")
    return 1 if bad else 0


def cmd_mask_check(a):
    from . import report, versions
    from .harness import RUN_FILE
    from .maskcheck import recheck

    version = versions.simulator_version(a.sim_wheel)
    run_file = Path(a.run) / RUN_FILE
    if not run_file.is_file():
        raise SystemExit(f"{a.run} is not an evaluation run: no {RUN_FILE}")
    run = json.loads(run_file.read_text())
    if not run["action_layer"]["reorder_mask"]:
        raise SystemExit(f"{a.run} was played without the reorder mask")
    rs = list(records.read(a.run).by_id.values())
    for r in [run, *rs]:
        if r["run_version"] != version:
            raise SystemExit(f"{a.run} was played on simulator {r['run_version']}, the installed one is {version}")
    rep = report.mask_check_summary([{**r, "reorder_mask_check": recheck(r)} for r in rs])
    print(json.dumps(rep, indent=1) if a.json else report.render_mask_check(rep))
    return 1 if rep["counterexamples"] or rep["games_checks_stopped_count"] else 0


def cmd_panel(a):
    _write_or_print(panel.dump_manifest(panel.build_dev_panel()), a.out)


def cmd_init_checkpoint(a):
    from .checkpoints import init_checkpoint

    init_checkpoint(a.out, a.seed)


def cmd_bucket(a):
    for s in a.seeds:
        print(f"{s}\t{buckets.bucket(s)}")


def cmd_invariance_points(a):
    from . import invariance, versions
    from .simenv import EvalSettings

    doc = invariance.collect_points(panel.load_panel(a.panel), EvalSettings(reorder_mask=a.reorder_mask),
                                    versions.simulator_version(a.sim_wheel), per_deck=a.per_deck, seed=a.seed,
                                    log=lambda m: print(m, file=sys.stderr))
    Path(a.out).write_text(json.dumps(doc, indent=1) + "\n")
    print(f"{len(doc['points'])} decision points written to {a.out}"
          + (f"; categories short: {doc['shortfall']}" if doc["shortfall"] else ""))


def cmd_invariance(a):
    from . import harness, invariance, versions
    from .simenv import EvalSettings

    points = invariance.load_points(a.points)
    settings = EvalSettings(reorder_mask=points["action_layer"]["reorder_mask"])
    res = invariance.check(points, harness.agent_command(a.checkpoint, a.device, a.autocast), settings,
                           versions.simulator_version(a.sim_wheel), salt=a.salt,
                           log=lambda m: print(m, file=sys.stderr))
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print(f"{'PASSED' if res['passed'] else 'FAILED'}: {res['points']} points, {res['perturbations']} perturbations "
          f"({res['discarded_perturbations']} discarded and drawn again), {res['differences']} differences"
          + (f"; no points of {', '.join(res['uncovered_categories'])}" if res["uncovered_categories"] else ""))
    for f in res["failures"][:20]:
        print(f"  point {f['point']} {f['opening']} ({f['category']}) perturbation {f['perturbation']}: "
              f"{', '.join(f['differs'])} {f['visible_keys'] or ''}")
    return 0 if res["passed"] else 1


def cmd_measure_conversion(a):
    from . import conversion, versions

    res = conversion.measure(panel.load_panel(a.panel), a.checkpoint, versions.simulator_version(a.sim_wheel),
                             games=a.games, repeats=a.repeats, forwards=a.forwards, device=a.device,
                             autocast=a.autocast, log=lambda m: print(m, file=sys.stderr))
    _write_or_print(json.dumps(res, indent=1) + "\n", a.out)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="jimbomind", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("eval", help="play a panel (or its per-deck prefix) with a checkpoint, greedy pure model")
    e.add_argument("--checkpoint", required=True, help="AnteZero 4475dad checkpoint (ckpt.pt, model.pt or run dir)")
    e.add_argument("--sim-wheel", required=True, help="the antezero_sim wheel installed in this environment")
    e.add_argument("--out", required=True, help="run directory; rerunning the command resumes it")
    e.add_argument("--panel", help="panel manifest (default: the packaged development panel v1)")
    e.add_argument("--per-deck", type=int, help="only the first N openings of each deck (a stratified subset)")
    e.add_argument("--batch", type=_positive, default=256, help="games played at once")
    e.add_argument("--device", default="auto")
    e.add_argument("--autocast", default="auto", choices=["auto", "bf16", "none"])
    e.add_argument("--salt", help="evaluation salt (hex); default: a random one, kept in run.json")
    e.add_argument("--action-limit", type=int, default=3000)
    e.add_argument("--disable-softlocks", action="store_true",
                   help="let the wrapper skip packs the game would be stuck in (off for every evaluation reading)")
    e.add_argument("--reorder-mask", action="store_true", help="AnteZero's mask of joker reorders that do nothing")
    e.set_defaults(fn=cmd_eval)

    r = sub.add_parser("report", help="per-deck and all-deck win rates of a run")
    r.add_argument("run")
    r.add_argument("--json", action="store_true")
    r.set_defaults(fn=cmd_report)

    pr = sub.add_parser("paired", help="paired win-rate difference of two runs on the same openings")
    pr.add_argument("run_a")
    pr.add_argument("run_b")
    pr.add_argument("--json", action="store_true")
    pr.set_defaults(fn=cmd_paired)

    co = sub.add_parser("contrast", help="paired contrast sum w_i x_i of runs on the same openings, e.g. a "
                                         "difference of differences or a mean of readings against another's")
    co.add_argument("terms", nargs="+", type=_term, metavar="WEIGHT:RUN",
                    help="weight (an integer, decimal or fraction such as 1/3) and run directory; put -- before the "
                         "terms when a weight is negative")
    co.add_argument("--json", action="store_true")
    co.set_defaults(fn=cmd_contrast)

    rp = sub.add_parser("replay", help="replay recorded games from their records and compare the endings")
    rp.add_argument("run")
    rp.add_argument("--sim-wheel", required=True)
    rp.add_argument("--ids", nargs="*", help="opening ids (default: every naturally ended game)")
    rp.add_argument("--verbose", action="store_true")
    rp.set_defaults(fn=cmd_replay)

    mk = sub.add_parser("mask-check", help="redo the reorder mask's spot checks of a run from its records")
    mk.add_argument("run")
    mk.add_argument("--sim-wheel", required=True)
    mk.add_argument("--json", action="store_true")
    mk.set_defaults(fn=cmd_mask_check)

    pa = sub.add_parser("panel", help="regenerate the development panel v1 manifest")
    pa.add_argument("--out")
    pa.set_defaults(fn=cmd_panel)

    ic = sub.add_parser("init-checkpoint", help="write a randomly initialised AnteZero 4475dad-format checkpoint")
    ic.add_argument("--out", required=True)
    ic.add_argument("--seed", type=int, default=0)
    ic.set_defaults(fn=cmd_init_checkpoint)

    b = sub.add_parser("bucket", help=f"the seed bucket ({buckets.BUCKET_VERSION}) of each seed")
    b.add_argument("seeds", nargs="+")
    b.set_defaults(fn=cmd_bucket)

    ip = sub.add_parser("invariance-points", help="draw the decision points of the hidden-information check")
    ip.add_argument("--sim-wheel", required=True)
    ip.add_argument("--out", required=True)
    ip.add_argument("--panel", help="panel manifest (default: the packaged development panel v1)")
    ip.add_argument("--per-deck", type=int, default=20)
    ip.add_argument("--seed", type=int, default=0, help="the driver's random seed")
    ip.add_argument("--reorder-mask", action="store_true")
    ip.set_defaults(fn=cmd_invariance_points)

    iv = sub.add_parser("invariance", help="hidden-information invariance check of a checkpoint's pure-model agent")
    iv.add_argument("--checkpoint", required=True)
    iv.add_argument("--sim-wheel", required=True)
    iv.add_argument("--points", required=True, help="decision points from `jimbomind invariance-points`")
    iv.add_argument("--out", required=True, help="result JSON")
    iv.add_argument("--device", default="auto")
    iv.add_argument("--autocast", default="auto", choices=["auto", "bf16", "none"])
    iv.add_argument("--salt", help="salt of the agent seeds (hex); default: a random one, kept in the result")
    iv.set_defaults(fn=cmd_invariance)

    mc = sub.add_parser("measure-conversion", help="time a simulator call against a shared-network forward")
    mc.add_argument("--checkpoint", required=True)
    mc.add_argument("--sim-wheel", required=True)
    mc.add_argument("--panel")
    mc.add_argument("--games", type=int, default=30)
    mc.add_argument("--repeats", type=int, default=9)
    mc.add_argument("--forwards", type=int, default=1000)
    mc.add_argument("--device", default="auto")
    mc.add_argument("--autocast", default="auto", choices=["auto", "bf16", "none"])
    mc.add_argument("--out")
    mc.set_defaults(fn=cmd_measure_conversion)

    a = ap.parse_args(argv)
    sys.exit(a.fn(a) or 0)


if __name__ == "__main__":
    main()
