"""A stand-in for the training driver (`jimbomind.train`) in the controller's tests: it writes the run directory the
way the driver does (checkpoints with their kept copies and lines, segments, progress, log.csv), resumes from
ckpt.pt, starts from a `source` checkpoint put in place as ckpt.pt (checking its SHA-256 and recording it), honours
the STOP file (exit 143) and SIGTERM, and can be told never to save (`fake_never_checkpoint`)."""
import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path

from jimbomind import runfiles as rf

STEPS = 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--runs", required=True)
    a = ap.parse_args()
    spec = json.loads(Path(a.spec).read_text())
    run_dir = Path(a.runs) / spec["run"]
    run_dir.mkdir(parents=True, exist_ok=True)
    if not (run_dir / rf.RUN_SPEC).exists():
        rf.write_json_atomic(run_dir / rf.RUN_SPEC, spec)
    sched = rf.Schedule.from_spec(spec)
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))

    update, seed = 0, 0
    source = spec.get("source")
    base = source["update"] if source else 0
    from_source = bool(source) and not rf.read_jsonl(run_dir / rf.CHECKPOINTS)
    if from_source and rf.sha256_file(run_dir / "ckpt.pt") != source["sha256"]:
        sys.exit("not the source checkpoint")
    if (run_dir / "ckpt.pt").exists():
        ck = json.loads((run_dir / "ckpt.pt").read_text().splitlines()[0])
        update, seed = ck["update"], ck["next_seed"]

    def record(kinds):
        kept = run_dir / rf.kept_name(update)
        kept.parent.mkdir(exist_ok=True)
        kept.unlink(missing_ok=True)
        os.link(run_dir / "ckpt.pt", kept)
        rf.append_jsonl(run_dir / rf.CHECKPOINTS, {
            "update": update, "steps": update * STEPS, "games": update, "next_seed": seed,
            "file": rf.kept_name(update), "sha256": rf.sha256_file(kept), "bytes": kept.stat().st_size,
            "kinds": kinds, "log_rows": update - base, "log_bytes": log.stat().st_size, "time": time.time(),
            "segment": segment})

    log = run_dir / rf.LOG
    rows = rf.log_rows(log.read_text()) if log.exists() else []
    rows = [r for r in rows if int(r["update"]) <= update]
    log.write_text("update,steps,win\n" + "".join(f"{r['update']},{r['steps']},{r['win']}\n" for r in rows))
    segment = len([s for s in rf.read_jsonl(run_dir / rf.SEGMENTS) if s.get("event") == "start"])
    if from_source:
        record([rf.SOURCE])
    rf.append_jsonl(run_dir / rf.SEGMENTS, {"event": "start", "segment": segment, "time": time.time(),
                                            "update": update, "steps": update * STEPS, "next_seed": seed,
                                            "log_rows": len(rows)})
    progress = run_dir / rf.PROGRESS
    if not progress.exists():
        progress.write_text("update,steps,time,segment\n")
    last_save = time.monotonic()
    while update < sched.target_updates:
        time.sleep(float(spec.get("fake_step_seconds", 0.1)))
        update += 1
        seed += 7
        with open(log, "a") as f:
            f.write(f"{update},{update * STEPS},0.0\n")
        with open(progress, "a") as f:
            f.write(f"{update},{update * STEPS},{time.time():.3f},{segment}\n")
        stopping = bool(stop) or (run_dir / rf.STOP).exists()
        (run_dir / rf.STOP).unlink(missing_ok=True)
        kinds = sched.kinds(update, (time.monotonic() - last_save) / 60, stopping)
        if kinds and not spec.get("fake_never_checkpoint"):
            tmp = run_dir / "ckpt.tmp"
            tmp.write_text(json.dumps({"update": update, "next_seed": seed}) + "\n" + "x" * 4096)
            os.replace(tmp, run_dir / "ckpt.pt")
            record(kinds)
            last_save = time.monotonic()
        if stopping:
            rf.append_jsonl(run_dir / rf.SEGMENTS, {"event": "end", "segment": segment, "time": time.time(),
                                                    "update": update, "reason": "stopped"})
            sys.exit(rf.EXIT_STOPPED)
    rf.append_jsonl(run_dir / rf.SEGMENTS, {"event": "end", "segment": segment, "time": time.time(),
                                            "update": update, "reason": "target"})


if __name__ == "__main__":
    main()
