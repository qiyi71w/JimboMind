"""`jimbomind`: evaluate checkpoints on the development panel, report, compare and replay runs, play them on the vanilla
game and pair those games with the simulator's, check that agents see only player-visible information, measure the
counting primitives' conversion factor, and keep held-out batches with their commitments, one-chance register and
preflight checks."""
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


def _openings(a, p):
    """The openings a run plays: `--openings` (a JSON list of opening ids) or the per-deck prefix."""
    if a.openings:
        if a.per_deck:
            raise SystemExit("--openings and --per-deck exclude each other")
        return p.pick(json.loads(Path(a.openings).read_text()))
    return p.subset(a.per_deck)


def _agent_command(a, settings):
    """The agent process of the checkpoint `a.checkpoint`: the pure model, or with `a.inference` (a configuration
    file, `jimbomind.inference`) the aided agent, its search environments on the action layer of `settings`."""
    from . import harness, inference

    cmd = harness.agent_command(a.checkpoint, a.device, a.autocast)
    if a.inference:
        try:
            cfg = inference.load(a.inference, reorder_mask=settings.reorder_mask)
        except inference.ConfigError as e:
            raise SystemExit(f"{a.inference}: {e}")
        cmd += ["--inference", json.dumps(cfg, sort_keys=True)]
    return cmd


def cmd_eval(a):
    from . import harness, report, versions
    from .simenv import EvalSettings

    p = panel.load_panel(a.panel)
    openings = _openings(a, p)
    settings = EvalSettings(action_limit=a.action_limit, disable_softlocks=a.disable_softlocks,
                            reorder_mask=a.reorder_mask)
    harness.evaluate(a.out, p, openings, _agent_command(a, settings), settings,
                     versions.simulator_version(a.sim_wheel), per_deck=a.per_deck, salt=a.salt, batch=a.batch,
                     per_decision=a.per_decision, workers=a.workers)
    rep = report.build_report(a.out)
    (Path(a.out) / "report.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(report.render(rep))


def cmd_vanilla(a):
    from . import harness, report, vanilla
    from .simenv import EvalSettings

    p = panel.load_panel(a.panel)
    openings = _openings(a, p)
    settings = EvalSettings(action_limit=a.action_limit, reorder_mask=a.reorder_mask)
    agent_cmd = _agent_command(a, settings)
    inject = {k: v for k, v in (("wrong_action", a.inject_wrong_action), ("wrong_state", a.inject_wrong_state))
              if v is not None}
    binding = {"inject": inject} if inject else {}
    if a.inference:
        from . import versions

        if not a.sim_wheel:
            raise SystemExit("vanilla --inference requires --sim-wheel")
        binding["search_version"] = versions.simulator_version(a.sim_wheel)
    envs = vanilla.VanillaEnvs(vanilla.BridgeConfig(Path(a.bridge), a.lua51, a.scripts, inject))
    try:
        harness.evaluate(a.out, p, openings, agent_cmd, settings,
                         vanilla.run_version(envs.identity()), per_deck=a.per_deck, salt=a.salt, batch=a.workers,
                         env_factory=envs, per_decision=True, binding_extra=binding)
    finally:
        envs.close()
    rep = report.build_report(a.out)
    (Path(a.out) / "report.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(report.render(rep))


def cmd_pair(a):
    from . import pairing, versions

    rep = pairing.pair(a.sim_run, a.vanilla_run, versions.simulator_version(a.sim_wheel))
    if a.out:
        Path(a.out).write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep, indent=1) if a.json else pairing.render(rep), end="")
    return 0 if rep["gate"]["passed"] else 1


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


def cmd_stages(a):
    from . import stages, versions

    version = versions.simulator_version(a.sim_wheel)
    rep = stages.diagnose(a.run, version, a.records_sha256, a.out, workers=a.workers, per_deck=a.per_deck)
    print(json.dumps({k: rep[k] for k in ("complete", "games", "wins", "losses", "decisions", "timing")}, indent=1))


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


def cmd_last_hand(a):
    from . import lasthand, versions
    from .harness import RUN_FILE

    version = versions.simulator_version(a.sim_wheel, a.sim_commit or versions.FORK_COMMIT)
    run_file = Path(a.run) / RUN_FILE
    if not run_file.is_file():
        raise SystemExit(f"{a.run} is not an evaluation run: no {RUN_FILE}")
    run = json.loads(run_file.read_text())
    recs = records.read(a.run).by_id
    rs = [recs[oid] for oid in a.ids] if a.ids else list(recs.values())
    for r in [run, *rs]:
        if r["run_version"] != version:
            raise SystemExit(f"{a.run} was played on simulator {r['run_version']}, the installed one is {version}")
    rep = lasthand.diagnose_run(rs, worlds=a.worlds or lasthand.WORLDS, log=lambda m: print(m, file=sys.stderr))
    rep["run"] = {k: run[k] for k in ("panel", "run_version", "action_layer", "eval_settings", "agent")}
    if a.out:
        Path(a.out).write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep, indent=1) if a.json else lasthand.render(rep))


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
    from . import invariance, versions
    from .simenv import EvalSettings

    points = invariance.load_points(a.points)
    settings = EvalSettings(reorder_mask=points["action_layer"]["reorder_mask"])
    res = invariance.check(points, _agent_command(a, settings), settings,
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


def cmd_roundtrip(a):
    from . import invariance, roundtrip, versions
    from .simenv import EvalSettings

    points = invariance.load_points(a.points)
    settings = EvalSettings(reorder_mask=points["action_layer"]["reorder_mask"])
    if a.inference and not a.checkpoint:
        raise SystemExit("--inference needs --checkpoint")
    agent = _agent_command(a, settings) if a.checkpoint else None
    res = roundtrip.check(points, settings, versions.simulator_version(a.sim_wheel), agent_cmd=agent, salt=a.salt,
                          log=lambda m: print(m, file=sys.stderr))
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print(f"{'PASSED' if res['passed'] else 'FAILED'}: {res['points']} points, {res['differences']} differences"
          + (f"; no points of {', '.join(res['uncovered_categories'])}" if res["uncovered_categories"] else ""))
    if "rollouts" in res:
        print(f"rollouts to the end of the round: {res['rollouts']['actions']} actions, {res['rollouts']['endings']}")
    for f in res["failures"][:20]:
        print(f"  point {f['point']} {f['opening']} ({f['category']}): {', '.join(f['differs'])}")
    return 0 if res["passed"] else 1


def cmd_measure_conversion(a):
    from . import conversion, versions

    res = conversion.measure(panel.load_panel(a.panel), a.checkpoint, versions.simulator_version(a.sim_wheel),
                             games=a.games, repeats=a.repeats, forwards=a.forwards, device=a.device,
                             autocast=a.autocast, log=lambda m: print(m, file=sys.stderr))
    _write_or_print(json.dumps(res, indent=1) + "\n", a.out)


def _print_json(doc):
    print(json.dumps(doc, indent=1))


def _evidence(paths):
    from .heldout import evidence

    return [evidence(p) for p in paths or ()]


def cmd_heldout(a):
    from . import heldout

    try:
        return a.heldout_fn(heldout, heldout.Store(a.store) if a.store else None, a)
    except heldout.Refused as e:
        raise SystemExit(f"refused: {e}")


def _ho_new(h, store, a):
    runs = {h.EVALUATED: a.dev_run}
    if a.previous_dev_run:
        runs[h.PREVIOUS] = a.previous_dev_run
    if a.pure_model_dev_run:
        runs[h.PURE_MODEL] = a.pure_model_dev_run
    rec = h.new_batch(store, a.claim, runs, per_deck=a.per_deck, size_approval=a.size_approval)
    print(f"batch {rec['batch']} ({rec['panel']}): {rec['per_deck']} openings per deck, claims "
          f"{', '.join(rec['claims'])}; action limits "
          + ", ".join(f"{r} {x['action_limit']}" for r, x in sorted(rec["agents"].items())))


def _ho_commit(h, store, a):
    path = h.commit_batch(store, a.batch)
    print(f"commitment written to {path}; publish it as is, then record the commit with `heldout publish`")
    sys.stdout.write(path.read_text())


def _ho_publish(h, store, a):
    _print_json(h.record_publication(store, a.batch, a.repo, a.commit, a.path))


def _ho_preflight(h, store, a):
    if a.phase == 1:
        doc = h.preflight_phase1(store, a.batch, invariance=a.invariance or (), roundtrip=a.roundtrip or (),
                                 fixtures_run=a.fixtures_run, parity_identity=a.parity_identity,
                                 manual_confirmation=a.manual_confirmation)
    else:
        if not (a.gate and a.venue):
            raise SystemExit("phase 2 needs --gate and --venue")
        doc = h.preflight_phase2(store, a.batch, gate=a.gate, venue=a.venue, admission_run=a.admission_run,
                                 sim_wheel=a.sim_wheel)
    for i in doc["items"]:
        print(f"{'ok  ' if i['passed'] else 'FAIL'} {i['item']}: {i['detail']}")
    print(f"phase {doc['phase']} {'PASSED' if doc['passed'] else 'FAILED: do not go on'}")
    return 0 if doc["passed"] else 1


def _ho_consume(h, store, a):
    res = h.consume(store, a.batch, _evidence(a.fix_evidence))
    print(f"batch {a.batch}: {'resume the evaluation' if res['resumed'] else 'consumed; its keys are bound to it'}")


def _ho_result(h, store, a):
    print(h.record_result(store, a.batch, a.claim, a.outcome == "passed", _evidence(a.evidence)))


def _ho_void(h, store, a):
    print("voided: " + ", ".join(h.void(store, a.batch, a.reason, _evidence(a.evidence))))


def _ho_reveal(h, store, a):
    _print_json(h.reveal(store, a.batch, a.run or ()))


def _ho_demote(h, store, a):
    print(f"batch {a.batch} is a development panel: jimbomind eval --panel {h.demote(store, a.batch)} ...")


def _ho_status(h, store, a):
    _print_json(h.status(store, a.batch))


def _ho_verify(h, store, a):
    res = h.verify(json.loads(Path(a.commitment).read_text()), a.salt, Path(a.manifest).read_bytes(), a.run or ())
    for c in res["checks"]:
        print(f"{'ok  ' if c['passed'] else 'FAIL'} {c['check']}: {c['detail']}")
    print("the commitment checks" if res["passed"] else "the commitment does NOT check")
    return 0 if res["passed"] else 1


def main(argv=None):
    ap = argparse.ArgumentParser(prog="jimbomind", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    inference_help = "inference configuration file (JSON, see jimbomind.inference): the aided agent; none: pure model"
    e = sub.add_parser("eval", help="play a panel (or its per-deck prefix) with a checkpoint's agent")
    e.add_argument("--checkpoint", required=True, help="AnteZero 4475dad checkpoint (ckpt.pt, model.pt or run dir)")
    e.add_argument("--sim-wheel", required=True, help="the antezero_sim wheel installed in this environment")
    e.add_argument("--out", required=True, help="run directory; rerunning the command resumes it")
    e.add_argument("--panel", help="panel manifest (default: the packaged development panel v1)")
    e.add_argument("--per-deck", type=int, help="only the first N openings of each deck (a stratified subset)")
    e.add_argument("--openings", help="a JSON list of the panel's opening ids to play instead")
    e.add_argument("--per-decision", action="store_true",
                   help="one decision per message to the agent (for pairing with a vanilla run)")
    e.add_argument("--batch", type=_positive, default=256, help="games played at once (by each worker)")
    e.add_argument("--workers", type=_positive, default=1,
                   help="worker processes, each with its own agent process, sharing out the games")
    e.add_argument("--device", default="auto")
    e.add_argument("--autocast", default="auto", choices=["auto", "bf16", "none"])
    e.add_argument("--salt", help="evaluation salt (hex); default: a random one, kept in run.json")
    e.add_argument("--action-limit", type=int, default=3000)
    e.add_argument("--disable-softlocks", action="store_true",
                   help="let the wrapper skip packs the game would be stuck in (off for every evaluation reading)")
    e.add_argument("--reorder-mask", action="store_true", help="AnteZero's mask of joker reorders that do nothing")
    e.add_argument("--inference", help=inference_help)
    e.set_defaults(fn=cmd_eval)

    v = sub.add_parser("vanilla", help="play a panel's openings on the vanilla game (Windows, via the bridge)")
    v.add_argument("--checkpoint", required=True, help="AnteZero 4475dad checkpoint (ckpt.pt, model.pt or run dir)")
    v.add_argument("--sim-wheel", help="installed search wheel (required for --inference)")
    v.add_argument("--bridge", required=True, help="jimbomind-parity.exe (built for Windows), as a WSL path")
    v.add_argument("--lua51", required=True, help="the frozen game copy's lua51.dll, as a Windows path")
    v.add_argument("--scripts", required=True, help="the game's extracted scripts, as a Windows path")
    v.add_argument("--out", required=True, help="run directory; rerunning the command resumes it")
    v.add_argument("--panel", help="panel manifest (default: the packaged development panel v1)")
    v.add_argument("--per-deck", type=int, help="only the first N openings of each deck (a stratified subset)")
    v.add_argument("--openings", help="a JSON list of the panel's opening ids to play instead")
    v.add_argument("--workers", type=_positive, default=8, help="vanilla games played at once (one bridge each)")
    v.add_argument("--device", default="auto")
    v.add_argument("--autocast", default="auto", choices=["auto", "bf16", "none"])
    v.add_argument("--salt", help="evaluation salt (hex); default: a random one, kept in run.json")
    v.add_argument("--action-limit", type=int, default=3000)
    v.add_argument("--reorder-mask", action="store_true", help="AnteZero's mask of joker reorders that do nothing")
    v.add_argument("--inference", help=inference_help)
    v.add_argument("--inject-wrong-action", type=int, metavar="K",
                   help="test the checks: at decision K of every game vanilla performs another legal action")
    v.add_argument("--inject-wrong-state", type=int, metavar="K",
                   help="test the checks: at decision K of every game the read-back is altered")
    v.set_defaults(fn=cmd_vanilla)

    pa = sub.add_parser("pair", help="pair a vanilla run with a simulator run game by game, and decide the gate")
    pa.add_argument("sim_run")
    pa.add_argument("vanilla_run")
    pa.add_argument("--sim-wheel", required=True,
                    help="the antezero_sim wheel installed in this environment; it must be the simulator run's")
    pa.add_argument("--out", help="write the pairing report (JSON) here")
    pa.add_argument("--json", action="store_true")
    pa.set_defaults(fn=cmd_pair)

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

    st = sub.add_parser("stages", help="trace and group a frozen development panel by blind")
    st.add_argument("run")
    st.add_argument("--sim-wheel", required=True)
    st.add_argument("--records-sha256", required=True, help="previously frozen digest of records.jsonl")
    st.add_argument("--out", required=True, help="private trace and report directory")
    st.add_argument("--workers", type=_positive, default=1)
    st.add_argument("--per-deck", type=_positive, help="time a prefix of each deck; the input must still be complete")
    st.set_defaults(fn=cmd_stages)

    mk = sub.add_parser("mask-check", help="redo the reorder mask's spot checks of a run from its records")
    mk.add_argument("run")
    mk.add_argument("--sim-wheel", required=True)
    mk.add_argument("--json", action="store_true")
    mk.set_defaults(fn=cmd_mask_check)

    lh = sub.add_parser("last-hand", help="find the last-hand misses of a run's lost games by replaying their records")
    lh.add_argument("run")
    lh.add_argument("--sim-wheel", required=True)
    lh.add_argument("--sim-commit", default=None,
                    help="the fork commit the wheel was built from (default: the pinned one); the run's records must "
                         "bind this commit and the wheel")
    lh.add_argument("--worlds", type=_positive, default=None,
                    help="worlds drawn anew per play besides the game as it is (default: 16)")
    lh.add_argument("--ids", nargs="*", help="opening ids (default: every game of the run)")
    lh.add_argument("--out", help="also write the JSON report (every lost game's diagnosis) to this file")
    lh.add_argument("--json", action="store_true")
    lh.set_defaults(fn=cmd_last_hand)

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

    iv = sub.add_parser("invariance", help="hidden-information invariance check of a checkpoint's agent")
    iv.add_argument("--checkpoint", required=True)
    iv.add_argument("--sim-wheel", required=True)
    iv.add_argument("--points", required=True, help="decision points from `jimbomind invariance-points`")
    iv.add_argument("--out", required=True, help="result JSON")
    iv.add_argument("--device", default="auto")
    iv.add_argument("--autocast", default="auto", choices=["auto", "bf16", "none"])
    iv.add_argument("--salt", help="salt of the agent seeds (hex); default: a random one, kept in the result")
    iv.add_argument("--inference", help=inference_help)
    iv.set_defaults(fn=cmd_invariance)

    rt = sub.add_parser("roundtrip", help="decode round-trip check: decode, fill and re-encode each decision point")
    rt.add_argument("--sim-wheel", required=True)
    rt.add_argument("--points", required=True, help="decision points from `jimbomind invariance-points`")
    rt.add_argument("--out", required=True, help="result JSON")
    rt.add_argument("--checkpoint", help="also roll each skeleton out to the end of the round with this agent")
    rt.add_argument("--device", default="auto")
    rt.add_argument("--autocast", default="auto", choices=["auto", "bf16", "none"])
    rt.add_argument("--salt", help="salt of the fill seeds (hex); default: a random one, kept in the result")
    rt.add_argument("--inference", help=inference_help)
    rt.set_defaults(fn=cmd_roundtrip)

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

    ho = sub.add_parser("heldout", help="held-out batches: generate, commit, check, consume, reveal")
    ho.set_defaults(fn=cmd_heldout)
    hs = ho.add_subparsers(dest="heldout_cmd", required=True)

    def ho_cmd(name, fn, help, store=True, batch=True):
        p = hs.add_parser(name, help=help)
        p.set_defaults(heldout_fn=fn, store=None)
        if store:
            p.add_argument("--store", required=True, help="the private store directory (outside any Git work tree)")
        if batch:
            p.add_argument("--batch", type=_positive, required=True)
        return p

    from .heldout import CLAIMS, PER_DECK, REDUCED_PER_DECK, VENUES, VOID_REASONS

    p = ho_cmd("new", _ho_new, "generate the next batch for the agents of complete development-panel runs",
               batch=False)
    p.add_argument("--claim", action="append", required=True, choices=list(CLAIMS))
    p.add_argument("--dev-run", required=True, help="development-panel run of the evaluated agent")
    p.add_argument("--previous-dev-run", help="that of the previous agent (better-than-previous)")
    p.add_argument("--pure-model-dev-run", help="that of the pure model (pure-model-above-best-public)")
    p.add_argument("--per-deck", type=int, default=PER_DECK, choices=[PER_DECK, REDUCED_PER_DECK])
    p.add_argument("--size-approval", help=f"the developer's approval of {REDUCED_PER_DECK} per deck")
    ho_cmd("commit", _ho_commit, "write the batch's commitment, the content to publish")
    p = ho_cmd("publish", _ho_publish, "record the public commit holding the commitment")
    p.add_argument("--repo", required=True, help="local clone of the public repository")
    p.add_argument("--commit", required=True)
    p.add_argument("--path", required=True, help="the commitment file's path in the repository")
    p = ho_cmd("preflight", _ho_preflight, "the checks before consuming (phase 1) or before the whole batch (phase 2)")
    p.add_argument("--phase", type=int, choices=[1, 2], required=True)
    p.add_argument("--invariance", action="append", help="phase 1: invariance result of each agent of the batch")
    p.add_argument("--roundtrip", action="append", help="phase 1: decode round-trip result of each agent")
    p.add_argument("--fixtures-run", help="phase 1: the endgame fixtures run directory, replayed on the modded client "
                                          "(fixtures-report.json, client-report.json and the games)")
    p.add_argument("--parity-identity", help="phase 1: `jimbomind-parity version` output of the tool in use")
    p.add_argument("--manual-confirmation", help="phase 1: the manual fixture playthrough record (manual-fixtures-v1 "
                                                 "JSON: the SHA-256 of the four saves played, game files, judge)")
    p.add_argument("--gate", help="phase 2: result of the paired vanilla gate")
    p.add_argument("--venue", choices=VENUES, help="phase 2: where the main score is measured")
    p.add_argument("--admission-run", help="phase 2, simulator venue: admission parity run of the simulator version")
    p.add_argument("--sim-wheel", help="phase 2, simulator venue: the wheel the batch runs on")
    p = ho_cmd("consume", _ho_consume, "the first real use of the batch (or resuming it): binds its one-chance keys")
    p.add_argument("--fix-evidence", action="append", help="evidence of the fix, to retest a voided evaluation")
    p = ho_cmd("result", _ho_result, "record the valid result of one claim")
    p.add_argument("--claim", required=True, choices=list(CLAIMS))
    p.add_argument("--outcome", required=True, choices=["passed", "not-passed"])
    p.add_argument("--evidence", action="append", required=True)
    p = ho_cmd("void", _ho_void, "void the batch's evaluation")
    p.add_argument("--reason", required=True, choices=VOID_REASONS)
    p.add_argument("--evidence", action="append", required=True)
    p = ho_cmd("reveal", _ho_reveal, "check the commitment and write the reveal (the salt)")
    p.add_argument("--run", action="append", help="simulator run directory on the batch, checked against it")
    ho_cmd("demote", _ho_demote, "make a revealed batch a development panel")
    p = ho_cmd("status", _ho_status, "batches and the one-chance register", batch=False)
    p.add_argument("--batch", type=_positive, help="one batch, with its private manifest and evaluation salt")
    p = ho_cmd("verify", _ho_verify, "check a revealed batch against its commitment", store=False, batch=False)
    p.add_argument("--commitment", required=True)
    p.add_argument("--salt", required=True, help="the revealed salt (hex)")
    p.add_argument("--manifest", required=True, help="the revealed openings manifest")
    p.add_argument("--run", action="append", help="simulator run directory on the batch")

    a = ap.parse_args(argv)
    sys.exit(a.fn(a) or 0)


if __name__ == "__main__":
    main()
