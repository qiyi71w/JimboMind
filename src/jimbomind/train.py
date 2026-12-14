"""The training driver: AnteZero's training loop (the fork's `antezero_agent`, unchanged) with this project's
checkpoint, evaluation and run-record rules. Runs on a Colab runtime under `jimbomind.colab`, or anywhere with the
training environment installed:

    python -m jimbomind.train --spec run.json --runs <dir> --agent-dir <fork>/agent --sim-wheel <antezero_sim wheel>

The specification (JSON) names the run, AnteZero's config file (relative to --agent-dir, as the trainer expects) and
key=value overrides, the target update, and the schedule (`runfiles.Schedule`): a checkpoint every
`checkpoint_minutes` of wall time, at every `milestone_every` updates, at the declared updates and at the target; the
development-panel evaluation (`jimbomind eval`, pure-model greedy) after the checkpoint of every `eval.every` updates
and of the target, and with `eval.softlocks_on_at_end` once more at the target with `disable_softlocks` on. The run
lives in <runs>/<run>; rerunning the same command resumes it from ckpt.pt (model, optimizer, the learning-rate and KL
controller state, counters, the envs' next game seed, curriculum and completion tables), and AnteZero's logger drops
log.csv rows past the checkpoint. A pending evaluation of a saved checkpoint runs first on a resume, playing only the
openings without a record.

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
    the order they run."""
    done = evaluated(run_dir)
    return [(u, v) for u in rf.latest_by_update(rf.read_jsonl(run_dir / rf.CHECKPOINTS)) if u <= update
            for v in sched.evals_due(u) if (u, v) not in done]


def eval_command(run_dir: Path, spec: dict, update: int, wheel: Path, variant: str | None = None) -> list:
    ev = spec.get("eval") or {}
    cmd = [sys.executable, "-m", "jimbomind.cli", "eval", "--checkpoint", str(run_dir / rf.kept_name(update)),
           "--sim-wheel", str(wheel), "--out", str(run_dir / rf.eval_name(update, variant)),
           "--batch", str(int(ev.get("batch", 256)))]
    if ev.get("per_deck"):
        cmd += ["--per-deck", str(int(ev["per_deck"]))]
    if variant == rf.SOFTLOCKS_ON:
        cmd.append("--disable-softlocks")
    elif variant is not None:
        raise ValueError(f"unknown evaluation variant {variant!r}")
    return cmd


def run_eval(run_dir: Path, spec: dict, update: int, wheel: Path, variant: str | None = None, log=print,
             should_stop=lambda: False):
    """Plays the development panel (or its per-deck prefix) with the kept checkpoint of `update`: `jimbomind eval`
    in a subprocess, which resumes a directory left unfinished. Packs the records and appends the reading to
    evals.jsonl. None when `should_stop` turns true first: the evaluation is stopped, to be resumed later."""
    name = rf.eval_name(update, variant)
    out = run_dir / name
    log(f"development-panel evaluation of update {update}{f' ({variant})' if variant else ''}: {out}", flush=True)
    t0 = time.time()
    proc = subprocess.Popen(eval_command(run_dir, spec, update, wheel, variant), start_new_session=True)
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
            "disable_softlocks": rep["eval_settings"]["disable_softlocks"], "gpu": rep["gpu"],
            "records": RECORDS_PACKED, "records_sha256": pack_records(out)}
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
    state, saved = run.resume(net, algo, env, dev)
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
            "kinds": kinds, "log_rows": state.update, "log_bytes": log_csv.stat().st_size if log_csv.exists() else 0,
            "time": time.time(), "segment": segment, "gpu_memory": _gpu_memory(torch)})

    if saved is not None:
        # The checkpoint resumed from must be on record; a copy pulled between its save and its line gets one here.
        known = {(int(c["update"]), int(c["next_seed"])) for c in rf.read_jsonl(run_dir / rf.CHECKPOINTS)}
        if (state.update, int(env.next_seed)) not in known:
            record_checkpoint([])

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
        "cuda": torch.version.cuda, "params": params, "simulator": version})
    print(f"{cfg.name}: segment {segment} from update {state.update} ({params / 1e6:.2f}M params on {device}), "
          f"target {sched.target_updates}", flush=True)

    reason = "target"
    for u, v in pending_evals(run_dir, sched, state.update):
        line = run_eval(run_dir, spec, u, wheel, v, should_stop=run.should_stop)
        if line is None:
            reason = "stopped"
            break
        log.last_time += line["seconds"]
    progress = run_dir / rf.PROGRESS
    if not progress.exists():
        progress.write_text("update,steps,time,segment,train_win_mixed\n")
    last_save = time.monotonic()
    while reason != "stopped" and state.update < sched.target_updates:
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
        for variant in sched.evals_due(state.update):
            line = run_eval(run_dir, spec, state.update, wheel, variant, should_stop=run.should_stop)
            if line is None:
                reason = "stopped"
                break
            log.last_time += line["seconds"]
    rf.append_jsonl(run_dir / rf.SEGMENTS, {
        "event": "end", "segment": segment, "time": time.time(), "update": state.update, "steps": state.steps,
        "reason": reason, "gpu_memory": _gpu_memory(torch)})
    log.finish(stopped=run.stopped)
    run.finish(net)


if __name__ == "__main__":
    main()
