"""The training driver: AnteZero's training loop (the fork's `antezero_agent`, unchanged) with this project's
checkpoint, evaluation and run-record rules. Runs on a Colab runtime under `jimbomind.colab`, or anywhere with the
training environment installed:

    python -m jimbomind.train --spec run.json --runs <dir> --agent-dir <fork>/agent --sim-wheel <antezero_sim wheel>

The specification (JSON) names the run, AnteZero's config file (relative to --agent-dir, as the trainer expects) and
key=value overrides, the target update, and the schedule (`runfiles.Schedule`): a checkpoint every
`checkpoint_minutes` of wall time, at every `milestone_every` updates, at the declared updates and at the target; the
development-panel evaluation (`jimbomind eval`, pure-model greedy, with the run's own action layer: AnteZero's
`reorder_mask` as the config sets it) after the checkpoint of every `eval.every` updates and of the target, at the
target with `average` also of the equal-weight average of those updates' kept checkpoints, and with
`eval.softlocks_on_at_end` once more at the target with `disable_softlocks` on. The run lives in <runs>/<run>;
rerunning the same command resumes it from ckpt.pt (model, optimizer, the learning-rate and KL controller state,
counters, the envs' next game seed, curriculum and completion tables), and AnteZero's logger drops log.csv rows past
the checkpoint. A pending evaluation of a saved checkpoint runs first on a resume, playing only the openings without
a record.

A run with a `source` ({"run", "update", "sha256"}: another run's checkpoint) starts from that checkpoint, which must
be in place as the run directory's ckpt.pt before the first start: the driver checks its SHA-256 and update, records
it as the run's first checkpoint (kind `source`, not evaluated again unless the specification's `eval.source` asks for
its routine evaluation on this run's simulator, played before training) and resumes from it like from its own. With
the KL controller off (`target_kl=0`) the learning rate carries no controller factor: a factor resumed from a
checkpoint the controller had moved is set back to 1 (`segments.jsonl` records the old one).

With `early_stop` ({"from", "lag", "patience"}, `runfiles.EarlyStop`) the run ends after the routine evaluation that
makes `patience` consecutive ones from update `from` on each play no better, opening by opening, than the checkpoint
`lag` updates before it; it exits 0 like at the target, and the segment's end line records the comparisons.

A STOP file in the run directory, or SIGTERM, ends the run after the current update with a checkpoint (exit 143); an
evaluation under way is stopped too (the next start finishes it). The target reached exits 0. The trainer's own greedy
evaluation, kept copies and W&B are off: the driver keeps its own copies (ckpts/) and evaluates on the development
panel. See `runfiles` for the files it writes.
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from . import runfiles as rf
from . import versions

RECORDS_RAW = "records.jsonl"
RECORDS_PACKED = "records.jsonl.zst"


def bind_spec(run_dir: Path, spec: dict) -> dict:
    """The run's specification: written on the first start; a resume must bring the same one but for the target."""
    p = run_dir / rf.RUN_SPEC
    if p.exists():
        old = json.loads(p.read_text())
        diff = sorted(k for k in set(old) | set(spec) if k not in rf.MUTABLE and old.get(k) != spec.get(k))
        if diff:
            raise SystemExit(f"{run_dir} holds another run (differs in {', '.join(diff)})")
        if old == spec:
            return old
    rf.write_json_atomic(p, spec)
    return spec


def pack_records(out: Path) -> str:
    """Packs a finished evaluation's records.jsonl into records.jsonl.zst, checks the packed copy reads back to the
    same bytes, and returns their SHA-256. The raw file stays until the evaluation is recorded as finished."""
    import hashlib

    import zstandard

    raw = (out / RECORDS_RAW).read_bytes()
    packed = zstandard.ZstdCompressor(level=19).compress(raw)
    if zstandard.ZstdDecompressor().decompress(packed) != raw:
        raise RuntimeError(f"{out}: the packed records do not read back")
    tmp = out / f".{RECORDS_PACKED}.tmp"
    tmp.write_bytes(packed)
    os.replace(tmp, out / RECORDS_PACKED)
    return hashlib.sha256(raw).hexdigest()


def evaluated(run_dir: Path) -> set:
    """The (update, variant) evaluations that are done: on record in evals.jsonl, with their packed records present."""
    return {(int(e["update"]), e.get("variant")) for e in rf.read_jsonl(run_dir / rf.EVALS)
            if (run_dir / e["dir"] / e.get("records", RECORDS_PACKED)).exists()}


def pending_evals(run_dir: Path, sched: rf.Schedule, update: int) -> list:
    """The (update, variant) evaluations of the saved checkpoints up to `update` that are due and not done yet, in
    the order they run. A source checkpoint is its own run's to evaluate, unless the schedule plays its routine
    evaluation here too (`eval_source`)."""
    done = evaluated(run_dir)
    out = []
    for u, e in rf.latest_by_update(rf.read_jsonl(run_dir / rf.CHECKPOINTS)).items():
        if u > update:
            continue
        due = ([None] if sched.eval_source else []) if rf.SOURCE in e.get("kinds", ()) else sched.evals_due(u)
        out += [(u, v) for v in due if (u, v) not in done]
    return out


def routine_wins(run_dir: Path, update: int) -> dict:
    """Opening id -> won in the routine evaluation of `update`, from its packed records (an opening's first record)."""
    import zstandard

    raw = zstandard.ZstdDecompressor().decompress((run_dir / rf.eval_name(update) / RECORDS_PACKED).read_bytes())
    out = {}
    for line in raw.decode("utf-8").splitlines():
        rec = json.loads(line)
        out.setdefault(rec["opening"]["id"], bool(rec["won"]))
    return out


def early_stop_due(run_dir: Path, sched: rf.Schedule, update: int) -> dict | None:
    """The early stop the routine evaluations up to `update` call for: the first routine evaluation from the rule's
    start on that ends `patience` consecutive ones whose wins, over the same openings, minus those of the checkpoint
    `lag` updates before come to 0 or less. Returns its update and those comparisons (update, reference, openings,
    win difference), or None. A comparison waits for both evaluations; a pending one ends the search."""
    es = sched.early_stop
    if es is None:
        return None
    done = evaluated(run_dir)
    streak = []
    for k in range(es.start, update + 1, sched.eval_every):
        ref = k - es.lag
        if (k, None) not in done or (ref, None) not in done:
            return None
        a, b = routine_wins(run_dir, k), routine_wins(run_dir, ref)
        if a.keys() != b.keys():
            raise SystemExit(f"the routine evaluations of updates {k} and {ref} played other openings; cannot pair them")
        diff = sum(a.values()) - sum(b.values())
        streak = streak + [{"update": k, "reference": ref, "openings": len(a), "win_difference": diff}] \
            if diff <= 0 else []
        if len(streak) >= es.patience:
            return {"update": k, "comparisons": streak[-es.patience:]}
    return None


def eval_command(run_dir: Path, spec: dict, update: int, wheel: Path, variant: str | None = None,
                 reorder_mask: bool = False, *, device_type: str) -> list:
    ev = spec.get("eval") or {}
    weights = rf.average_name(update) if variant == rf.AVERAGE else rf.kept_name(update)
    # These readings drive early stopping; keep their historical precision across resumes.
    autocast = "bf16" if device_type == "cuda" else "none"
    cmd = [sys.executable, "-m", "jimbomind.cli", "eval", "--checkpoint", str(run_dir / weights),
           "--sim-wheel", str(wheel), "--out", str(run_dir / rf.eval_name(update, variant)),
           "--batch", str(int(ev.get("batch", 256))), "--autocast", autocast]
    if ev.get("per_deck"):
        cmd += ["--per-deck", str(int(ev["per_deck"]))]
    if reorder_mask:
        cmd.append("--reorder-mask")
    if variant == rf.SOFTLOCKS_ON:
        cmd.append("--disable-softlocks")
    elif variant not in (None, rf.AVERAGE):
        raise ValueError(f"unknown evaluation variant {variant!r}")
    return cmd


def average_checkpoints(run_dir: Path, updates, target: int) -> dict:
    """Writes averages/u<target>.pt: the equal-weight average of the networks of the kept checkpoints of `updates`
    (summed in float64, stored in each tensor's own dtype), in the trainer's model-file format, through a rename. It is
    computed afresh each time, from kept copies that match their recorded SHA-256. Returns its file and SHA-256 and
    the checkpoints it averages."""
    import torch

    out = run_dir / rf.average_name(target)
    entries = rf.latest_by_update(rf.read_jsonl(run_dir / rf.CHECKPOINTS))
    sources = [{"update": u, "file": rf.kept_name(u), "sha256": entries[u]["sha256"]} for u in updates]
    for s in sources:
        if rf.sha256_file(run_dir / s["file"]) != s["sha256"]:
            raise SystemExit(f"{s['file']}: SHA-256 differs from its checkpoint record; cannot average it")
    cks = [torch.load(run_dir / s["file"], map_location="cpu", weights_only=False) for s in sources]
    first = cks[0]
    for s, ck in zip(sources, cks):
        if ck["config"] != first["config"] or ck["model"].keys() != first["model"].keys():
            raise SystemExit(f"{s['file']}: another network than {sources[0]['file']}; cannot average them")
    avg = {}
    for k, t in first["model"].items():
        if t.is_floating_point():
            avg[k] = (sum(ck["model"][k].double() for ck in cks) / len(cks)).to(t.dtype)
        elif all(torch.equal(ck["model"][k], t) for ck in cks):
            avg[k] = t.clone()
        else:
            raise SystemExit(f"{k}: a non-float tensor that differs between the checkpoints")
    out.parent.mkdir(exist_ok=True)
    tmp = out.with_name(f".{out.name}.tmp")
    torch.save({"model": avg, "config": first["config"]}, tmp)
    os.replace(tmp, out)
    return {"file": rf.average_name(target), "sha256": rf.sha256_file(out), "of": sources}


def run_eval(run_dir: Path, spec: dict, update: int, wheel: Path, variant: str | None = None, log=print,
             should_stop=lambda: False, reorder_mask: bool = False, weights: dict | None = None, *, device_type: str):
    """Plays the development panel (or its per-deck prefix) with the kept checkpoint of `update` (or, for the
    `AVERAGE` variant, the averaged network `weights` describes): `jimbomind eval` in a subprocess, which resumes a
    directory left unfinished. Packs the records and appends the reading to evals.jsonl. None when `should_stop`
    turns true first: the evaluation is stopped, to be resumed later."""
    name = rf.eval_name(update, variant)
    out = run_dir / name
    log(f"development-panel evaluation of update {update}{f' ({variant})' if variant else ''}: {out}", flush=True)
    t0 = time.time()
    cmd = eval_command(run_dir, spec, update, wheel, variant, reorder_mask, device_type=device_type)
    proc = subprocess.Popen(cmd, start_new_session=True)
    while proc.poll() is None:
        if should_stop():
            log(f"stopping the evaluation of update {update}", flush=True)
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(60)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            return None
        time.sleep(2)
    if proc.returncode != 0:
        raise SystemExit(f"the evaluation of update {update} failed")
    t1 = time.time()
    rep = json.loads((out / "report.json").read_text())
    line = {"update": update, "variant": variant, "dir": name, "started": t0, "finished": t1,
            "seconds": round(t1 - t0, 3), "games": rep["records"], "complete": rep["complete"],
            "all_deck_win_rate": rep["all_deck_win_rate"], "mean_actions": rep["mean_actions"],
            "max_actions": rep["max_actions"], "action_limit_exceeded": rep["action_limit_exceeded"],
            "disable_softlocks": rep["eval_settings"]["disable_softlocks"],
            "reorder_mask": rep["action_layer"]["reorder_mask"], "reorder_mask_check": rep.get("reorder_mask_check"),
            "gpu": rep["gpu"], "records": RECORDS_PACKED, "records_sha256": pack_records(out)}
    if weights is not None:
        line["weights"] = weights
    rf.append_jsonl(run_dir / rf.EVALS, line)
    (out / RECORDS_RAW).unlink()
    return line


def mixed_train_win(games) -> float | None:
    """The sampled win rate of the last (up to) 2,000 finished training games, start-pool games included, from
    AnteZero's `GameStats`: `last` holds each finished start-pool game's totals and None for each new run, whose results
    are the newest entries of `recent` in the same order (neither is checkpointed: both start empty with the driver).
    None before a game has ended."""
    last = list(games.last)
    if not last:
        return None
    recent = list(games.recent)
    new = recent[len(recent) - sum(g is None for g in last):]
    return (sum(bool(g["win"]) for g in last if g is not None) + sum(bool(g["win"]) for g in new)) / len(last)


def _gpu_memory(torch):
    if not torch.cuda.is_available():
        return None
    return {"allocated_peak": torch.cuda.max_memory_allocated(), "reserved_peak": torch.cuda.max_memory_reserved()}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m jimbomind.train", description=__doc__.split("\n\n")[0])
    ap.add_argument("--spec", required=True, help="the run's specification (JSON)")
    ap.add_argument("--runs", required=True, help="the directory of run directories")
    ap.add_argument("--agent-dir", required=True, help="the fork's agent/ directory (configs, data, pools)")
    ap.add_argument("--sim-wheel", required=True, help="the antezero_sim wheel installed in this environment")
    a = ap.parse_args(argv)

    spec = json.loads(Path(a.spec).read_text())
    wheel = Path(a.sim_wheel).resolve()
    version = versions.simulator_version(wheel)
    if spec.get("simulator") not in (None, version):
        raise SystemExit(f"the run is bound to simulator {spec['simulator']}, the installed one is {version}")
    spec = {**spec, "format": rf.RUN_FORMAT, "simulator": version}
    runs = Path(a.runs).resolve()
    run_dir = runs / spec["run"]
    run_dir.mkdir(parents=True, exist_ok=True)
    spec = bind_spec(run_dir, spec)
    sched = rf.Schedule.from_spec(spec)
    source = spec.get("source")
    base = int(source["update"]) if source else 0   # the update the run's first segment starts from
    try:
        sched.check_start(base, bool(source))
    except ValueError as e:
        raise SystemExit(str(e))
    os.chdir(Path(a.agent_dir).resolve())   # the trainer's paths (config, embeddings, start pool) are relative to it

    import numpy as np
    import torch
    from antezero_agent import algorithms, models
    from antezero_agent.algorithms.collector import Collector
    from antezero_agent.checkpoint import Run
    from antezero_agent.config import parse
    from antezero_agent.curriculum import Curriculum
    from antezero_agent.env import make_vec_env
    from antezero_agent.logging import Logger, Trackers

    cfg = parse([spec["config"], *spec.get("overrides", []), f"name={spec['run']}", f"out_dir={runs}", "wandb=",
                 "eval_every=0", "keep_ckpt_every=0", f"save_every={1 << 40}", "resume=True"])
    run = Run(cfg)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True

    env = make_vec_env(cfg)
    net = models.build(cfg, env.groups, dev)
    algo = algorithms.make(cfg, net, dev)
    from_source = bool(source) and not rf.read_jsonl(run_dir / rf.CHECKPOINTS)
    if from_source:
        ck = run_dir / "ckpt.pt"
        if not ck.exists():
            raise SystemExit(f"{run_dir}: put the source checkpoint ({source['run']}, update {source['update']}) "
                             f"in place as ckpt.pt first")
        if rf.sha256_file(ck) != source["sha256"]:
            raise SystemExit(f"{ck}: not the source checkpoint (SHA-256 differs from {source['sha256']})")
    state, saved = run.resume(net, algo, env, dev)
    if from_source and state.update != base:
        raise SystemExit(f"the source checkpoint holds update {state.update}, not {base}")
    kl_reset = None
    st = algo.state_dict()
    if cfg.target_kl == 0 and "kl_ctl" in st and st["kl_ctl"]["m"] != 1.0:
        kl_reset = st["kl_ctl"]["m"]   # the controller is off: the lr is the schedule's, without its factor
        algo.load_state_dict({**st, "kl_ctl": {**st["kl_ctl"], "m": 1.0}})
    start_seed = int(env.next_seed)   # the game-seed cursor resumed from (the first games below advance it)
    run.save_config()
    params = sum(p.numel() for p in net.model.parameters())
    segment = len([s for s in rf.read_jsonl(run_dir / rf.SEGMENTS) if s.get("event") == "start"])

    def record_checkpoint(kinds):
        kept = run_dir / rf.kept_name(state.update)
        kept.parent.mkdir(exist_ok=True)
        kept.unlink(missing_ok=True)
        os.link(run_dir / "ckpt.pt", kept)
        log_csv = run_dir / rf.LOG
        rf.append_jsonl(run_dir / rf.CHECKPOINTS, {
            "update": state.update, "steps": state.steps, "games": state.games, "next_seed": int(env.next_seed),
            "file": rf.kept_name(state.update), "sha256": rf.sha256_file(kept), "bytes": kept.stat().st_size,
            "kinds": kinds, "log_rows": state.update - base,
            "log_bytes": log_csv.stat().st_size if log_csv.exists() else 0,
            "time": time.time(), "segment": segment, "gpu_memory": _gpu_memory(torch)})

    if from_source:
        record_checkpoint([rf.SOURCE])
    elif saved is not None:
        # The checkpoint resumed from must be on record; a copy pulled between its save and its line gets one here.
        known = {(int(c["update"]), int(c["next_seed"])) for c in rf.read_jsonl(run_dir / rf.CHECKPOINTS)}
        if (state.update, int(env.next_seed)) not in known:
            record_checkpoint([])

    def evaluate(u, variant):
        weights = average_checkpoints(run_dir, sched.average, u) if variant == rf.AVERAGE else None
        return run_eval(run_dir, spec, u, wheel, variant, should_stop=run.should_stop,
                        reorder_mask=bool(cfg.reorder_mask), weights=weights, device_type=dev.type)

    plan = Curriculum(cfg, env, state.update, saved)
    plan.start()
    tally = Trackers(cfg, env, run.dir, saved)
    collector = Collector(cfg, env, net, dev, plan, tally, run.dir)
    first = collector.reset(state)
    if cfg.compile:
        net.probe(first, collector.amp, algo.opt, greedy=False)
    algo.setup(first[0].shape[1], env.n_actions, collector.amp)
    device = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"
    log = Logger(cfg, run.dir, algo.opt, plan, tally, state, {"code": run.code, "params": params, "device": device})
    log_csv = run_dir / rf.LOG
    rows = len(rf.log_rows(log_csv.read_text())) if log_csv.exists() else 0
    rf.append_jsonl(run_dir / rf.SEGMENTS, {
        "event": "start", "segment": segment, "time": time.time(), "update": state.update, "steps": state.steps,
        "next_seed": start_seed, "log_rows": rows, "gpu": device, "torch": torch.__version__,
        "cuda": torch.version.cuda, "params": params, "simulator": version, "kl_factor_reset": kl_reset})
    print(f"{cfg.name}: segment {segment} from update {state.update} ({params / 1e6:.2f}M params on {device}), "
          f"target {sched.target_updates}" + (f"; KL factor {kl_reset} set back to 1" if kl_reset else ""),
          flush=True)

    reason = "target"
    for u, v in pending_evals(run_dir, sched, state.update):
        line = evaluate(u, v)
        if line is None:
            reason = "stopped"
            break
        log.last_time += line["seconds"]
    early = None if reason == "stopped" else early_stop_due(run_dir, sched, state.update)
    if early:
        reason = "early stop"
    progress = run_dir / rf.PROGRESS
    if not progress.exists():
        progress.write_text("update,steps,time,segment,train_win_mixed\n")
    last_save = time.monotonic()
    while reason == "target" and state.update < sched.target_updates:
        plan.set_update(state.update)
        algo.begin_update(state)
        t0 = time.perf_counter()
        roll = collector.collect(algo.buffer, state)
        t1 = time.perf_counter()
        state.advance(cfg.num_steps * cfg.num_envs, roll)
        metrics = algo.update(collector.last_x, state)
        log.update(state, roll, metrics, {"t_rollout": t1 - t0, "t_learn": time.perf_counter() - t1})
        mixed = mixed_train_win(tally.games)
        with open(progress, "a") as f:
            f.write(f"{state.update},{state.steps},{time.time():.3f},{segment},"
                    f"{'' if mixed is None else f'{mixed:.6f}'}\n")
        stopping = run.should_stop()
        kinds = sched.kinds(state.update, (time.monotonic() - last_save) / 60, stopping)
        if kinds:
            run.save(state, net, algo, env, plan, tally)
            log.tables(state)
            record_checkpoint(kinds)
            last_save = time.monotonic()
        if stopping:
            reason = "stopped"
            break
        due = sched.evals_due(state.update)
        for variant in due:
            line = evaluate(state.update, variant)
            if line is None:
                reason = "stopped"
                break
            log.last_time += line["seconds"]
        if reason == "target" and None in due:
            early = early_stop_due(run_dir, sched, state.update)
            if early:
                reason = "early stop"
    if early:
        print(f"{cfg.name}: early stop at update {early['update']}: {early['comparisons']}", flush=True)
    end = {"event": "end", "segment": segment, "time": time.time(), "update": state.update, "steps": state.steps,
           "reason": reason, "gpu_memory": _gpu_memory(torch)}
    rf.append_jsonl(run_dir / rf.SEGMENTS, {**end, "early_stop": early} if early else end)
    log.finish(stopped=run.stopped)
    run.finish(net)


if __name__ == "__main__":
    main()
