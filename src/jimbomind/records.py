"""Per-opening records: one JSON line per finished opening in <run>/records.jsonl, appended and synced as each game
ends. A run that stops midway resumes by playing only the openings without a record; readers keep the first record
of each opening id.

A record holds the opening, the judge's result and how the game ended, faults and replays, the actions with their
card picks, compute (the counting primitives' use against the budget, wall time outside the primitives) and wall
time, and the bindings: agent identity (C4), GPU, simulator version (C3), action layer, visible-state format and
evaluation settings.
"""
import fcntl
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

RECORD_FORMAT = "record-v2"
RECORDS = "records.jsonl"

# How a game ended. WON and LOST are natural endings (a softlock is a LOST game with `softlock` set); the faults
# count as losses. INTERFACE is a game stopped by an interface deviation of the vanilla bridge: its comparison with the
# simulator stays unfinished, and it counts as no win.
WON, LOST, AGENT_FAULT, ENV_FAULT, INTERFACE = "won", "lost", "agent_fault", "env_fault", "interface_deviation"
NATURAL = (WON, LOST)


def append(run_dir, rec: dict):
    """Appends one record and syncs it to disk, under an exclusive lock: the workers of one evaluation append to the
    same file."""
    line = json.dumps(rec, separators=(",", ":")) + "\n"
    with open(Path(run_dir) / RECORDS, "a", encoding="utf-8") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(line)
        f.flush()
        os.fsync(f.fileno())


def drop_partial_tail(run_dir):
    """Cuts a last line that an interrupted write left without its newline, so appends start on a fresh line."""
    p = Path(run_dir) / RECORDS
    if not p.exists():
        return
    with open(p, "rb+") as f:
        data = f.read()
        if data and not data.endswith(b"\n"):
            f.truncate(data.rfind(b"\n") + 1)


@dataclass
class Records:
    by_id: dict = field(default_factory=dict)   # opening id -> its first record, in file order
    duplicates: int = 0                         # later records of an opening already seen
    malformed: int = 0                          # lines that are not a whole record


def read(run_dir) -> Records:
    out = Records()
    p = Path(run_dir) / RECORDS
    if not p.exists():
        return out
    with open(p, encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
                oid = rec["opening"]["id"]
            except (json.JSONDecodeError, KeyError, TypeError):
                out.malformed += 1
                continue
            if oid in out.by_id:
                out.duplicates += 1
            else:
                out.by_id[oid] = rec
    return out
