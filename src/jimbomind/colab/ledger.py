"""Compute-unit accounting: what each Colab session cost, which task and run it went to, the spending caps, and each
training's lineage. One ledger serves the controllers of both accounts (a file lock serialises them); it is private
(C8) and stays on the server.

A session's charge is measured from the account's `colab usage`. The two accounts are shared with other projects, so
the account's balance may fall for runtimes that are not ours:

- `balance`: the balance before the session was requested minus the balance after it stopped, when the account held
  no other runtime at any sample of the session;
- `rate`: otherwise, the hourly rate the session added to the account (the account's rate with the session minus the
  rate just before it was assigned) times the hours it was held.

While a session runs, its charge so far is the rate times the hours held (an assumed rate per GPU until the account's
rate shows it). A session's charge is shared among the tasks it ran by time: a task from its start to the next
task's (the first from the assignment, the last to the release).
"""
import contextlib
import fcntl
import json
import os
import time
from pathlib import Path

LEDGER = "ledger.json"
CAPS = "caps.json"


def _empty():
    return {"sessions": [], "runs": {}}


class Ledger:
    def __init__(self, directory: Path):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / LEDGER

    @contextlib.contextmanager
    def locked(self, *, write=True):
        """Exclusive across controllers, including reservations that update controller state only."""
        with open(self.dir / "ledger.lock", "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            data = json.loads(self.path.read_text()) if self.path.exists() else _empty()
            yield data
            if not write:
                return
            tmp = self.dir / f".{LEDGER}.tmp"
            tmp.write_text(json.dumps(data, indent=1) + "\n")
            os.replace(tmp, self.path)

    def read(self) -> dict:
        with open(self.dir / "ledger.lock", "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_SH)
            return json.loads(self.path.read_text()) if self.path.exists() else _empty()

    def caps(self) -> dict:
        p = self.dir / CAPS
        return json.loads(p.read_text()).get("pools", {}) if p.exists() else {}


def find(data: dict, session: str) -> dict:
    for s in data["sessions"]:
        if s["session"] == session:
            return s
    raise KeyError(session)


def session_rate(s: dict, now: float, guesses: dict) -> float:
    """The session's hourly rate: measured, or the assumed rate of its GPU while it is not."""
    if s.get("rate") is not None:
        return s["rate"]
    return float(guesses.get(s.get("gpu") or "CPU", guesses.get("default", 15.0)))


def session_charge(s: dict, now: float, guesses: dict) -> float:
    """The session's charge: final once it has ended, else so far."""
    if s.get("charge") is not None:
        return s["charge"]
    end = s.get("ended_at") or now
    return session_rate(s, now, guesses) * max(0.0, end - s["assigned_at"]) / 3600


def task_shares(s: dict, now: float, guesses: dict) -> list:
    """[(task entry, charge)] of the session's tasks, by time."""
    tasks = s.get("tasks") or []
    if not tasks:
        return []
    charge = session_charge(s, now, guesses)
    start, end = s["assigned_at"], s.get("ended_at") or now
    total = max(1e-9, end - start)
    out = []
    for i, t in enumerate(tasks):
        a = start if i == 0 else t["start"]
        b = tasks[i + 1]["start"] if i + 1 < len(tasks) else end
        out.append((t, charge * max(0.0, b - a) / total))
    return out


def spend(data: dict, now: float, guesses: dict, *, pool=None, task=None, run=None) -> float:
    """CU charged so far to a cap pool, a task or a run (all three: the whole project)."""
    total = 0.0
    for s in data["sessions"]:
        for t, c in task_shares(s, now, guesses):
            if pool is not None and t.get("pool") != pool:
                continue
            if task is not None and t.get("task") != task:
                continue
            if run is not None and t.get("run") != run:
                continue
            total += c
    return total


def observe(s: dict, usage) -> None:
    """Adds a `colab usage` sample of the session's account: the rate the session added, from the first sample that
    shows one more runtime than before the request; any other change of the account's runtimes marks others as seen,
    and a later sample with as many runtimes but another added rate (another project's runtime changed in between)
    marks the rate as conflicting. Without a sample before the request the added rate is unknown."""
    s.setdefault("samples", []).append([round(usage.time, 1), usage.balance, usage.rate, usage.assignments])
    before = s["before"]
    if before["assignments"] is None:
        s["others_seen"] = True
        return
    if usage.assignments == before["assignments"] + 1:
        added = round(usage.rate - before["rate"], 4)
        if added > 0 and s.get("rate") is None:
            s["rate"] = added
        elif s.get("rate") is not None and added != s["rate"]:
            s["rate_conflict"] = s["others_seen"] = True
    if before["assignments"] > 0 or usage.assignments > before["assignments"] + 1:
        s["others_seen"] = True


def close(s: dict, usage, now: float, guesses: dict) -> None:
    """Fixes the charge of a session that has stopped, from a usage sample taken after it."""
    s["ended_at"] = s.get("ended_at") or now
    before = s["before"]
    if usage is not None:
        s.setdefault("samples", []).append([round(usage.time, 1), usage.balance, usage.rate, usage.assignments])
        s["after"] = {"balance": usage.balance, "rate": usage.rate, "assignments": usage.assignments}
        if before["assignments"] is None or usage.assignments > before["assignments"]:
            s["others_seen"] = True
    hours = (s["ended_at"] - s["assigned_at"]) / 3600
    by_rate = session_rate(s, now, guesses) * hours
    by_balance = before["balance"] - usage.balance if usage is not None and before["balance"] is not None else None
    s["charge_by_rate"] = round(by_rate, 4)
    s["charge_by_balance"] = None if by_balance is None else round(by_balance, 4)
    if by_balance is not None and not s.get("others_seen") and s["before"]["assignments"] == 0:
        s["charge"], s["charge_method"] = round(by_balance, 4), "balance"
    else:
        method = "assumed rate" if s.get("rate") is None else "rate"
        if s.get("rate_conflict"):
            method = "rate (conflicting samples)"
        s["charge"], s["charge_method"] = round(by_rate, 4), method


def _measured(s: dict) -> bool:
    return s.get("charge_method") in ("balance", "rate")


def lineage(data: dict, run: str, now: float, guesses: dict) -> dict:
    """A training's lineage line: its source checkpoint, the steps and CU of this run, the lineage's total (the
    source lineage's CU plus this run's) and the project's total (every session, screened and measurement runs
    included). `final` once every session the run used has its charge fixed; `estimated` while any of their charges
    is not a measured one (still running, an assumed rate, or conflicting rate samples), and `project_estimated`
    while any session of the project's is not."""
    r = data["runs"].get(run, {})
    cu = spend(data, now, guesses, run=run)
    source = r.get("source")
    source_cu = 0.0
    if source and source.get("run") in data["runs"]:
        source_cu = lineage(data, source["run"], now, guesses)["lineage_cu"]
    used = [s for s in data["sessions"] if any(t.get("run") == run for t in s.get("tasks", []))]
    return {"run": run, "measurement": r.get("measurement", False), "source": source,
            "start_steps": r.get("start_steps"), "end_steps": r.get("end_steps"),
            "steps": (r.get("end_steps") or 0) - (r.get("start_steps") or 0),
            "cu": round(cu, 4), "lineage_cu": None if r.get("measurement") else round(source_cu + cu, 4),
            "project_cu": round(spend(data, now, guesses), 4),
            "final": all(s.get("charge") is not None for s in used),
            "estimated": not all(_measured(s) for s in used),
            "project_estimated": not all(_measured(s) for s in data["sessions"])}


def summary(data: dict, caps: dict, now=None, guesses=None) -> dict:
    now = now or time.time()
    guesses = guesses or {}
    return {"project_cu": round(spend(data, now, guesses), 4),
            "pools": {p: {"cap": c, "spent": round(spend(data, now, guesses, pool=p), 4)} for p, c in caps.items()},
            "runs": {r: lineage(data, r, now, guesses) for r in data["runs"]},
            "sessions": [{k: s.get(k) for k in ("session", "account", "gpu", "assigned_at", "ended_at", "rate",
                                                  "charge", "charge_method", "charge_by_rate", "charge_by_balance",
                                                  "others_seen", "end_reason")}
                         | {"charge_so_far": round(session_charge(s, now, guesses), 4),
                            "tasks": [t["task"] for t in s.get("tasks", [])]}
                         for s in data["sessions"]]}
