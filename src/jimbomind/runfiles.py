"""The files of a training run directory that the training driver (`jimbomind.train`) writes and the Colab controller
(`jimbomind.colab`) reads, and the rules both apply to them. Standard library only: the controller runs on a server
without the training dependencies.

Besides what AnteZero's trainer writes there (config.json, log.csv, ckpt.pt, the interval tables), a run directory
holds:

- `jimbomind-run.json`: the run's specification, written on the first start; a resume must bring the same one (only
  the target may change).
- `checkpoints.jsonl`: one line per saved checkpoint: its update, steps, games, the envs' next game seed, the kept
  copy under `ckpts/` with its SHA-256 and size, why it was saved (`kinds`), and the log offset (rows and bytes of
  log.csv when it was saved).
- `segments.jsonl`: one `start` line each time the driver starts (resumed update, next seed, log rows, GPU, torch)
  and one `end` line when it stops normally (update reached, why, peak GPU memory, and for an early stop the routine
  evaluations that called for it).
- `progress.csv`: update, steps, unix time and segment of every update, for the learning curve's time axes, and
  `train_win_mixed`: the sampled win rate of the last 2,000 finished training games, start-pool games included.
- `evals.jsonl`: one line per finished development-panel evaluation (`evals/uNNNNN/`), with its timing and reading;
  a variant of the routine evaluation (`variant`, e.g. `softlocks-on`) has its own directory `evals/uNNNNN-<variant>/`.
  A run from a source checkpoint whose specification sets `eval.source` evaluates that checkpoint too.
- `averages/uNNNNN.pt`: the equal-weight average of the kept checkpoints the specification's `average` names, played
  as the `avg` variant at the target.

A run that starts from another run's checkpoint (`source` in the specification) holds no log rows before it: its
log.csv starts at the update after the source's.

Appended lines are synced as they are written; a reader skips a last line an interrupted write left unfinished.
"""
import csv
import hashlib
import io
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

RUN_SPEC = "jimbomind-run.json"
RUN_FORMAT = "train-run-v2"   # v2: progress.csv has train_win_mixed
CHECKPOINTS = "checkpoints.jsonl"
SEGMENTS = "segments.jsonl"
PROGRESS = "progress.csv"
EVALS = "evals.jsonl"
EVAL_DIR = "evals"
KEPT_DIR = "ckpts"
LOG = "log.csv"
STOP = "STOP"
KEEP_LATEST = 3
# Exit code of a driver that stopped on request (AnteZero's trainer uses the same) with a checkpoint written.
EXIT_STOPPED = 143

# The development panel at the target played again with `disable_softlocks` on (the routine reading keeps it off).
SOFTLOCKS_ON = "softlocks-on"
# The development panel at the target played by the average of the checkpoints the specification's `average` names.
AVERAGE = "avg"
AVERAGE_DIR = "averages"

# Why a checkpoint was saved; `source` is the other run's checkpoint a run started from.
ROLLING, MILESTONE, DECLARED, FINAL, STOPPED, SOURCE = "rolling", "milestone", "declared", "final", "stopped", "source"
KEPT_KINDS = (MILESTONE, DECLARED, FINAL)

# Fields of the specification a resume may change.
MUTABLE = ("target_updates",)


def kept_name(update: int) -> str:
    return f"{KEPT_DIR}/ckpt_u{update:05d}.pt"


def average_name(update: int) -> str:
    return f"{AVERAGE_DIR}/u{update:05d}.pt"


def eval_name(update: int, variant: str | None = None) -> str:
    return f"{EVAL_DIR}/u{update:05d}" + (f"-{variant}" if variant else "")


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json_atomic(path, obj):
    """Writes through a temporary file and a rename, so the file is always the whole old or the whole new content."""
    path = Path(path)
    tmp = path.with_name(f".{path.name}.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(json.dumps(obj, indent=1) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def append_jsonl(path, obj):
    """Appends one line and syncs it; a line an interrupted write left without its newline is cut first."""
    path = Path(path)
    if path.exists():
        with open(path, "rb+") as f:
            data = f.read()
            if data and not data.endswith(b"\n"):
                f.truncate(data.rfind(b"\n") + 1)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, separators=(",", ":")) + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_jsonl(path) -> list:
    """The whole JSON lines of a file (none when it is missing); malformed and unfinished lines are skipped."""
    out = []
    try:
        text = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        return out
    for line in text.splitlines(keepends=True):
        if not line.endswith("\n"):
            break
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


@dataclass(frozen=True)
class EarlyStop:
    """Ends a run at a routine evaluation once `patience` consecutive routine evaluations, from update `start` on,
    each played no better than the checkpoint `lag` updates before it: over the same openings, the later
    checkpoint's wins minus the earlier one's sum to zero or less (the paired difference's point estimate is not
    above 0; its interval plays no part)."""
    start: int
    lag: int
    patience: int = 2

    @classmethod
    def from_spec(cls, spec: dict | None) -> "EarlyStop | None":
        if spec is None:
            return None
        try:
            return cls(start=int(spec["from"]), lag=int(spec["lag"]), patience=int(spec.get("patience", 2)))
        except (KeyError, TypeError, ValueError, AttributeError):
            raise ValueError(f"early_stop {spec!r}: needs integer from and lag, and optionally patience") from None


@dataclass(frozen=True)
class Schedule:
    """When the driver saves a checkpoint and runs the development-panel evaluation.

    A checkpoint is saved when `checkpoint_minutes` of wall time have passed since the last save (rolling), at every
    multiple of `milestone_every` updates, at each declared update, at the target (final) and when the run is told to
    stop. The evaluation runs after the checkpoints at every multiple of `eval_every` and at the target; once when
    both fall on the same update. At the target, after its routine evaluation, the average of the kept checkpoints of
    the `average` updates is played (`AVERAGE`), then with `softlocks_on_at_end` the target's checkpoint once more
    with `disable_softlocks` on. With `eval_source` a run from a source checkpoint plays that checkpoint's routine
    evaluation first (its own run's reading was taken on another simulator); with `early_stop` the run ends at the
    routine evaluation the rule names."""
    target_updates: int
    checkpoint_minutes: float = 30.0
    milestone_every: int = 1000
    declared: tuple = ()
    eval_every: int = 1000
    eval_at_end: bool = True
    softlocks_on_at_end: bool = False
    average: tuple = ()
    eval_source: bool = False
    early_stop: EarlyStop | None = None

    def __post_init__(self):
        kept = [u for u in self.average if u in self.declared or u == self.target_updates
                or (self.milestone_every and u % self.milestone_every == 0)]
        if self.average and (kept != list(self.average) or max(self.average) > self.target_updates
                             or min(self.average) < 1 or len(self.average) < 2):
            raise ValueError(f"average {list(self.average)}: two or more updates up to the target, each a declared, "
                             f"milestone or the target's checkpoint (kept to the end)")
        es = self.early_stop
        if es is not None and not (self.eval_every > 0 and es.lag > 0 and es.patience >= 1
                                   and es.start % self.eval_every == 0 and es.lag % self.eval_every == 0):
            raise ValueError(f"early_stop {es}: from and lag multiples of eval.every (above 0), patience 1 or more")

    def check_start(self, base: int, source: bool) -> None:
        """Raises ValueError when a run starting at update `base` (from a `source` checkpoint, or 0) would not play
        every reference evaluation of the early stop: the first one, `lag` before its `start`, must be a later routine
        evaluation of the run, or the source checkpoint's with `eval_source`."""
        es = self.early_stop
        if es is None:
            return
        ref = es.start - es.lag
        if ref < base or (ref == base and not (source and self.eval_source)):
            raise ValueError(f"early_stop from {es.start} with lag {es.lag} compares with update {ref}, which a run "
                             f"from update {base} does not evaluate" + (" (set eval.source)" if source else ""))

    @classmethod
    def from_spec(cls, spec: dict) -> "Schedule":
        ev = spec.get("eval") or {}
        return cls(target_updates=int(spec["target_updates"]),
                   checkpoint_minutes=float(spec.get("checkpoint_minutes", 30.0)),
                   milestone_every=int(spec.get("milestone_every", 1000)),
                   declared=tuple(sorted(int(u) for u in spec.get("declared_updates", ()))),
                   eval_every=int(ev.get("every", 1000)), eval_at_end=bool(ev.get("at_end", True)),
                   softlocks_on_at_end=bool(ev.get("softlocks_on_at_end", False)),
                   average=tuple(sorted({int(u) for u in spec.get("average", ())})),
                   eval_source=bool(ev.get("source", False)),
                   early_stop=EarlyStop.from_spec(spec.get("early_stop")))

    def kinds(self, update: int, minutes_since_save: float, stopping: bool = False) -> list:
        out = []
        if self.milestone_every and update % self.milestone_every == 0:
            out.append(MILESTONE)
        if update in self.declared:
            out.append(DECLARED)
        if update >= self.target_updates:
            out.append(FINAL)
        if stopping:
            out.append(STOPPED)
        if not out and (minutes_since_save >= self.checkpoint_minutes or self.eval_due(update)):
            out.append(ROLLING)   # an evaluation plays a saved checkpoint
        return out

    def eval_due(self, update: int) -> bool:
        if update <= 0:
            return False
        return bool(self.eval_every and update % self.eval_every == 0) or (self.eval_at_end
                                                                           and update == self.target_updates)

    def evals_due(self, update: int) -> list:
        """The evaluations of the checkpoint of `update`, in the order they run: the routine one (variant None) and,
        at the target, the `AVERAGE` one with `average` and the `SOFTLOCKS_ON` one with `softlocks_on_at_end`."""
        out = [None] if self.eval_due(update) else []
        if update == self.target_updates:
            out += [AVERAGE] if self.average else []
            out += [SOFTLOCKS_ON] if self.softlocks_on_at_end else []
        return out


def latest_by_update(entries) -> dict:
    """The last checkpoint line of each update (a resumed run can save an update again)."""
    out = {}
    for e in entries:
        out[int(e["update"])] = e
    return dict(sorted(out.items()))


def keep_updates(entries, keep_latest: int = KEEP_LATEST) -> set:
    """The updates whose kept copies retention keeps: the latest `keep_latest`, and every milestone, declared and final
    checkpoint."""
    by = latest_by_update(entries)
    keep = set(list(by)[-keep_latest:]) if keep_latest > 0 else set()
    keep |= {u for u, e in by.items() if set(e.get("kinds", ())) & set(KEPT_KINDS)}
    return keep


def must_mirror(entries) -> dict:
    """{update: entry} of the checkpoints that must be mirrored and hash-checked before any old checkpoint is
    removed: every milestone, declared and final one."""
    return {u: e for u, e in latest_by_update(entries).items() if set(e.get("kinds", ())) & set(KEPT_KINDS)}


def prunable(entries, present, keep_latest: int = KEEP_LATEST) -> list:
    """The kept copies (relative paths) among `present` that retention may remove: recorded ones only (a copy pulled
    before its checkpoint line is written may be the newest milestone)."""
    recorded = {kept_name(int(e["update"])) for e in entries}
    keep = {kept_name(u) for u in keep_updates(entries, keep_latest)}
    return sorted(p for p in present if p in recorded and p not in keep)


def log_rows(text: str) -> list:
    """The rows of a log.csv as dicts; a last row an interrupted write left unfinished is dropped."""
    if not text.strip():
        return []
    whole = text if text.endswith("\n") else text[:text.rfind("\n") + 1]
    rows = list(csv.DictReader(io.StringIO(whole)))
    return [r for r in rows if None not in r.values() and None not in r]


@dataclass
class Continuity:
    """Whether a run's updates count without a gap or a repeat: log.csv holds updates b+1..N once each, b being the
    update the first segment started from (0, or a source checkpoint's), and each later segment, and a first one from
    a source, started at the update and next game seed of a checkpoint on record."""
    ok: bool
    updates: int
    problems: list = field(default_factory=list)


def check_continuity(run_dir) -> Continuity:
    run_dir = Path(run_dir)
    problems = []
    try:
        rows = log_rows((run_dir / LOG).read_text(encoding="utf-8"))
    except FileNotFoundError:
        rows = []
    starts = [s for s in read_jsonl(run_dir / SEGMENTS) if s.get("event") == "start"]
    base = int(starts[0]["update"]) if starts else 0
    ups = [int(float(r["update"])) for r in rows]
    if ups != list(range(base + 1, base + len(ups) + 1)):
        seen, dups = set(), []
        for u in ups:
            if u in seen:
                dups.append(u)
            seen.add(u)
        gaps = sorted(set(range(base + 1, max(ups, default=base) + 1)) - seen)
        problems.append(f"log.csv updates not {base + 1}..{base + len(ups)} once each: repeated {dups[:10]}, "
                        f"missing {gaps[:10]}")
    steps_per_update = None
    for r in rows:
        u, s = int(float(r["update"])), int(float(r["steps"]))
        if steps_per_update is None:
            steps_per_update = s // u
        if s != u * steps_per_update:
            problems.append(f"log.csv update {u} has {s} steps, not {u} x {steps_per_update}")
            break
    cks = read_jsonl(run_dir / CHECKPOINTS)
    saved = {(int(c["update"]), int(c["next_seed"])) for c in cks}
    for i, s in enumerate(starts):
        u = int(s["update"])
        if i == 0 and u == 0:
            continue
        if (u, int(s["next_seed"])) not in saved:
            problems.append(f"segment {s.get('segment')} started at update {u}, next seed {s['next_seed']}: no "
                            f"checkpoint saved with those")
        if int(s.get("log_rows", u - base)) != u - base:
            problems.append(f"segment {s.get('segment')} started at update {u} with {s.get('log_rows')} log rows")
    last = ups[-1] if ups else base
    latest = max((int(c["update"]) for c in cks), default=0)
    if latest > last:
        problems.append(f"log.csv ends at update {last}, before the checkpoint of update {latest}")
    return Continuity(not problems, last, problems)


def progress_rows(run_dir) -> list:
    """progress.csv rows (update, steps, time, segment, train_win_mixed), the last of each update (the one a resume
    kept). Rows of a segment past the update a later segment resumed from are work a lost session threw away; they are
    left out."""
    try:
        text = (Path(run_dir) / PROGRESS).read_text(encoding="utf-8")
    except FileNotFoundError:
        return []
    starts = {int(s["segment"]): int(s["update"]) for s in read_jsonl(Path(run_dir) / SEGMENTS)
              if s.get("event") == "start"}
    by = {}
    for r in log_rows(text):
        u, seg = int(r["update"]), int(r["segment"])
        if any(k > seg and resumed < u for k, resumed in starts.items()):
            continue
        by[u] = {"update": u, "steps": int(r["steps"]), "time": float(r["time"]), "segment": seg,
                 "train_win_mixed": _float(r.get("train_win_mixed"))}
    return [by[u] for u in sorted(by)]


def learning_curve(run_dir) -> list:
    """The learning curve: per update, the environment steps (the x axis), training GPU hours and wall-clock hours
    (time spent by the driver, counting work that a lost session threw away, and time since the first start), the
    sampled training win rates (`train_win_mixed`: the last 2,000 finished games, start-pool games included, from the
    driver; from AnteZero's log, `win`: the last 2,000 new runs, start-pool games left out; `win_unweighted`: every
    deck's last 500 new runs alike; `start_win` and `start_share`: the start-pool games among the last 2,000 finished
    games and their share) and, where the development panel was played, its routine all-deck reading."""
    run_dir = Path(run_dir)
    try:
        logs = {int(float(r["update"])): r for r in log_rows((run_dir / LOG).read_text(encoding="utf-8"))}
    except FileNotFoundError:
        logs = {}
    prog = progress_rows(run_dir)
    starts = {int(s["segment"]): float(s["time"]) for s in read_jsonl(run_dir / SEGMENTS) if s.get("event") == "start"}
    # A segment's span: from its start to the last progress time seen in it (including updates a later resume redid).
    last_seen = {}
    for r in _all_progress(run_dir):
        last_seen[r["segment"]] = max(last_seen.get(r["segment"], 0.0), r["time"])
    evals = {int(e["update"]): e for e in read_jsonl(run_dir / EVALS) if not e.get("variant")}
    t0 = min(starts.values()) if starts else None
    out = []
    for p in prog:
        seg = p["segment"]
        before = sum(last_seen.get(s, t) - t for s, t in starts.items() if s < seg)
        gpu = before + p["time"] - starts.get(seg, p["time"])
        log = logs.get(p["update"], {})
        ev = evals.get(p["update"])
        rate = (ev or {}).get("all_deck_win_rate") or {}
        out.append({"update": p["update"], "steps": p["steps"], "gpu_hours": round(gpu / 3600, 4),
                    "wall_hours": round((p["time"] - t0) / 3600, 4) if t0 is not None else None,
                    "train_win_mixed": p.get("train_win_mixed"),
                    "train_win": _float(log.get("win")), "train_win_unweighted": _float(log.get("win_unweighted")),
                    "train_start_win": _float(log.get("start_win")),
                    "train_start_share": _float(log.get("start_share")),
                    "dev_panel_win": rate.get("value"), "dev_panel_ci95": rate.get("ci95")})
    return out


def _all_progress(run_dir):
    try:
        text = (Path(run_dir) / PROGRESS).read_text(encoding="utf-8")
    except FileNotFoundError:
        return []
    return [{"segment": int(r["segment"]), "time": float(r["time"])} for r in log_rows(text)]


def _float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def write_curve_csv(rows, path):
    cols = ["update", "steps", "gpu_hours", "wall_hours", "train_win_mixed", "train_win", "train_win_unweighted",
            "train_start_win", "train_start_share", "dev_panel_win", "dev_panel_ci95"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow(["" if r[c] is None else (json.dumps(r[c]) if isinstance(r[c], list) else r[c]) for c in cols])
