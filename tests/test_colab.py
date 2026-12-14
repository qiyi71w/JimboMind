"""The Colab controller against stand-ins: runtimes are local directories (the controller's own scripts and rsync run
on them), the account's usage is simulated, Drive is a local directory, and the training driver is
tests/agents/fake_trainer.py. Plus the run-directory rules and the CU accounting they rely on."""
import fnmatch
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from jimbomind import runfiles as rf
from jimbomind.colab import control as C
from jimbomind.colab import ledger as L
from jimbomind.colab.tools import SSH_HOST, RemoteError, Usage

FAKE_TRAINER = Path(__file__).parent / "agents" / "fake_trainer.py"


class FakeColab:
    """An account: runtimes are directories; usage charges `rate` CU an hour per runtime, plus `others` runtimes of
    another project at `other_rate` each. A runtime disappears `lose_after` seconds after it is assigned."""

    def __init__(self, base, rate=36.0, balance=100.0, others=0, other_rate=5.0, lose_after=None):
        self.base, self.rate, self.balance = Path(base), rate, balance
        self.others, self.other_rate, self.lose_after = others, other_rate, lose_after
        self.live, self.t = {}, time.time()
        self.assigned = []

    def _tick(self):
        now = time.time()
        self.balance -= (self.rate * len(self.live) + self.other_rate * self.others) * (now - self.t) / 3600
        self.t = now
        if self.lose_after is not None:
            for name, (_, since) in list(self.live.items()):
                if now - since > self.lose_after:
                    self.stop(name)

    def new(self, name, gpu, high_mem=False):
        self._tick()
        root = self.base / name / "jm"
        root.mkdir(parents=True)
        self.live[name] = (root, time.time())
        self.assigned.append(name)
        return "ok", ""

    def sessions(self):
        self._tick()
        return list(self.live)

    def stop(self, name):
        if name not in self.live:
            return
        root, _ = self.live.pop(name)
        for f in ("runner", "pid"):
            try:
                os.killpg(int((root / "task" / f).read_text()), signal.SIGKILL)
            except (OSError, ValueError):
                pass

    def usage(self):
        self._tick()
        return Usage(self.balance, self.rate * len(self.live) + self.other_rate * self.others,
                     len(self.live) + self.others, time.time())


class FakeConnection:
    def __init__(self, colab, session):
        self.colab, self.session = colab, session

    @property
    def root(self):
        if self.session not in self.colab.live:
            raise RemoteError("the runtime is gone")
        return str(self.colab.live[self.session][0])

    def _map(self, s):
        return s.replace(f"{SSH_HOST}:", "").replace(C.ROOT, self.root)

    def open(self, within, force=False):
        return self.session in self.colab.live

    def alive(self):
        return self.session in self.colab.live

    def close(self):
        pass

    def run(self, command, *, input=None, timeout=600):
        done = subprocess.run(["bash", "-c", self._map(command)], input=input, capture_output=True, text=True,
                              timeout=timeout, stdin=None if input is not None else subprocess.DEVNULL)
        if done.returncode != 0:
            raise RemoteError(f"{command[:60]}: {done.stderr[-300:]}")
        return done.stdout

    def script(self, body, *args, timeout=600):
        return self.run("bash -s -- " + shlex.join(args), input=body, timeout=timeout)

    def send(self, local, remote, timeout=3600):
        shutil.copy(local, self._map(remote))

    def rsync(self, *args, timeout=3600):
        done = subprocess.run(["rsync", "-a", "--modify-window=-1", *[self._map(a) for a in args]],
                              capture_output=True, text=True)
        if done.returncode != 0:
            raise RemoteError(done.stderr[-300:])

    def remote(self, path):
        return f"{SSH_HOST}:{path}"


class FakeDrive:
    """Drive as a directory; `corrupt` names files whose SHA-256 Drive reports wrongly."""

    def __init__(self, base, corrupt=()):
        self.base, self.corrupt = Path(base), set(corrupt)

    def copy_tree(self, local, relative, excludes=()):
        for p in Path(local).rglob("*"):
            rel = p.relative_to(local).as_posix()
            if p.is_dir() or any(fnmatch.fnmatch("/" + rel, e) for e in excludes):
                continue
            dest = self.base / relative / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dest)

    def copy_file(self, local, relative):
        dest = self.base / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(local, dest)

    def sha256(self, relative):
        top = self.base / relative
        return {p.relative_to(top).as_posix(): ("0" * 64 if p.name in self.corrupt else rf.sha256_file(p))
                for p in top.rglob("*") if p.is_file()}

    def delete(self, relative):
        (self.base / relative).unlink()

    def files(self, relative):
        top = self.base / relative
        return sorted(p.relative_to(top).as_posix() for p in top.rglob("*") if p.is_file())


class Ctl(C.Controller):
    def new_connection(self, session):
        return FakeConnection(self.colab, session)

    def setup_env(self, task, envdir):
        return {"python": "3.12", "torch": "fake", "cuda_available": "True"}

    def command(self, task, envdir):
        spec = {**task["train"], "run": task["run"]}
        self.conn.run(f"cat > {C.ROOT}/task/spec.json", input=json.dumps(spec))
        return [sys.executable, str(FAKE_TRAINER), "--spec", f"{C.ROOT}/task/spec.json", "--runs", f"{C.ROOT}/runs"]


def make(tmp_path, *, colab=None, drive=None, caps=None, **cfg):
    home = tmp_path / "home"
    (home / "packages").mkdir(parents=True)
    manifest = {}
    for name in ("bundle.tar.gz", "sim.whl"):
        (home / "packages" / name).write_bytes(os.urandom(256))
        manifest[name] = {"sha256": rf.sha256_file(home / "packages" / name)}
    (home / "packages" / "manifest.json").write_text(json.dumps(manifest))
    (home / "ledger").mkdir()
    (home / "ledger" / "caps.json").write_text(json.dumps({"pools": caps or {"segment-1": 1000.0}}))
    conf = C.Config({"name": "main", "account": "main", "colab": "colab", "identity": "key", "home": str(home),
                     "drive": "fake:", "poll_seconds": 0.05, "usage_minutes": 0, "sync_minutes": 0.002,
                     "settle_seconds": 0, "reconnect_seconds": 1, "lanes": 1, "grab_period_seconds": 0.1,
                     "cap_margin_minutes": 0.01, **cfg}, tmp_path)
    colab = colab or FakeColab(tmp_path / "runtimes")
    drive = drive or FakeDrive(tmp_path / "drive")
    return Ctl(conf, colab=colab, drive=drive, sleep=lambda s: time.sleep(min(s, 0.05))), colab, drive


def train_task(name="t", run="r", **extra):
    train = {"config": "fake.yaml", "target_updates": 12, "checkpoint_minutes": 0, "milestone_every": 4,
             "declared_updates": [10], "eval": {"every": 0, "at_end": False}, "fake_step_seconds": 0.15}
    train.update(extra.pop("train", {}))
    return {"name": name, "kind": "train", "run": run, "gpu": "L4", "bundle": "bundle.tar.gz", "wheel": "sim.whl",
            "measurement": True, "cap_pool": "segment-1", "train": train, **extra}


def test_a_controlled_interruption_resumes_from_the_mirror_and_retention_waits_for_drive(tmp_path):
    ctl, colab, drive = make(tmp_path)
    ctl.submit(train_task(interrupt={"after_update": 5}))
    assert ctl.run() == 0
    res = json.loads((ctl.cfg.home / "runs" / "r" / "results.json").read_text())
    assert res["outcome"] == "done"
    assert res["interrupt"]["progress"] >= 5
    [rec] = res["recoveries"]
    assert rec["resumed_update"] >= 5 and rec["seconds"] >= 0
    assert res["continuity"] == {"ok": True, "updates": 12, "problems": []}
    # The second runtime started from the mirror: its first segment resumed where the mirrored checkpoint was.
    starts = [s for s in rf.read_jsonl(ctl.cfg.home / "runs/r/mirror" / rf.SEGMENTS) if s["event"] == "start"]
    assert [s["update"] for s in starts][0] == 0 and starts[1]["update"] == rec["resumed_update"]
    # Old rolling checkpoints were removed, each time with every milestone and declared one so far on Drive.
    assert res["prunes"]
    for p in res["prunes"]:
        for f, sha in p["kept_verified"].items():
            assert rf.sha256_file(drive.base / "runs/r" / f) == sha
    kept = {f"ckpts/ckpt_u{u:05d}.pt" for u in (4, 8, 10, 11, 12)}
    assert set(drive.files("runs/r/ckpts")) == {k.split("/")[1] for k in kept}
    assert {p.name for p in (ctl.cfg.home / "runs/r/mirror/ckpts").iterdir()} == {k.split("/")[1] for k in kept}
    assert "ckpt.pt" not in drive.files("runs/r")
    assert (ctl.cfg.home / "runs/r/curve.csv").read_text().count("\n") == 13
    data = ctl.ledger.read()
    assert [s["end_reason"] for s in data["sessions"]] == ["lost", "idle"]
    assert all(s["charge"] > 0 and s["tasks"][0]["task"] == "t" for s in data["sessions"])
    assert res["lineage"]["lineage_cu"] is None and res["lineage"]["cu"] > 0
    assert not colab.live


def test_two_sessions_in_a_row_without_a_new_checkpoint_halt_the_controller(tmp_path):
    colab = FakeColab(tmp_path / "runtimes", lose_after=1.0)
    ctl, _, _ = make(tmp_path, colab=colab)
    ctl.submit(train_task(train={"fake_never_checkpoint": True, "target_updates": 1000}))
    assert ctl.run() == 1
    assert "2 sessions in a row without progress" in ctl.state["halted"]
    assert len(colab.assigned) == 2 and not colab.live
    assert [s["end_reason"] for s in ctl.ledger.read()["sessions"]] == ["lost", "lost"]
    assert [t["name"] for _, t in ctl.queue()] == ["t"]


def test_a_lost_session_after_progress_does_not_count_toward_the_pause(tmp_path):
    colab = FakeColab(tmp_path / "runtimes", lose_after=1.6)
    ctl, _, _ = make(tmp_path, colab=colab)
    ctl.submit(train_task(train={"target_updates": 30, "fake_step_seconds": 0.1}))
    assert ctl.run() == 0
    assert len(colab.assigned) >= 3
    res = json.loads((ctl.cfg.home / "runs/r/results.json").read_text())
    assert res["outcome"] == "done" and res["continuity"]["ok"]


def test_the_cap_stops_the_training_with_a_checkpoint_and_hands_over_the_learning_curve(tmp_path):
    colab = FakeColab(tmp_path / "runtimes", rate=360.0)   # 0.1 CU a second
    ctl, _, drive = make(tmp_path, colab=colab)
    ctl.submit(train_task(cap_cu=0.4, train={"target_updates": 10_000, "fake_step_seconds": 0.05,
                                             "checkpoint_minutes": 30}))
    assert ctl.run() == 1
    assert ctl.state["halted"].startswith("t: cap: cap: task cap 0.4 CU")
    res = json.loads((ctl.cfg.home / "runs/r/results.json").read_text())
    assert res["outcome"] == "cap"
    ends = [s for s in rf.read_jsonl(ctl.cfg.home / "runs/r/mirror" / rf.SEGMENTS) if s["event"] == "end"]
    assert ends[-1]["reason"] == "stopped"
    last = rf.read_jsonl(ctl.cfg.home / "runs/r/mirror" / rf.CHECKPOINTS)[-1]
    assert "stopped" in last["kinds"]
    curve = (drive.base / "reports/r/curve.csv").read_text().splitlines()
    assert curve[0].startswith("update,steps,gpu_hours,wall_hours") and len(curve) - 1 == last["update"]
    [s] = ctl.ledger.read()["sessions"]
    assert s["end_reason"].startswith("cap") and not colab.live
    # Stopped at the cap, give or take the stop itself (a few polls and one release).
    assert 0.3 < s["charge"] < 1.0


def test_an_idle_runtime_is_released(tmp_path):
    ctl, colab, _ = make(tmp_path, policy="hold", idle_release_minutes=0.02)
    ctl.submit(train_task(train={"target_updates": 2}))
    t0 = time.time()
    assert ctl.run() == 0
    assert not colab.live
    [s] = ctl.ledger.read()["sessions"]
    assert s["end_reason"] == "idle 0.02 minutes"
    assert s["ended_at"] - t0 >= 1.2


def test_retention_keeps_old_checkpoints_while_a_milestone_is_not_on_drive_with_its_hash(tmp_path):
    ctl, _, drive = make(tmp_path, drive=FakeDrive(tmp_path / "drive", corrupt={"ckpt_u00004.pt"}))
    ctl.submit(train_task())
    assert ctl.run() == 0
    res = json.loads((ctl.cfg.home / "runs/r/results.json").read_text())
    assert "prunes" not in res
    assert len(list((ctl.cfg.home / "runs/r/mirror/ckpts").iterdir())) == 12


def test_a_session_charge_is_the_balance_drop_alone_and_the_added_rate_with_others_present():
    s = {"session": "a", "gpu": "L4", "assigned_at": 0.0, "before": {"balance": 100.0, "rate": 0.0,
                                                                    "assignments": 0}, "tasks": []}
    L.observe(s, Usage(99.9, 2.0, 1, 60.0))
    assert s["rate"] == 2.0 and not s.get("others_seen")
    L.close(s, Usage(98.7, 0.0, 0, 3600.0), 3600.0, {})
    assert (s["charge"], s["charge_method"]) == (1.3, "balance")
    shared = {"session": "b", "gpu": "L4", "assigned_at": 0.0, "before": {"balance": 100.0, "rate": 5.0,
                                                                         "assignments": 1}, "tasks": []}
    L.observe(shared, Usage(99.0, 7.5, 2, 60.0))
    L.close(shared, Usage(92.0, 5.0, 1, 7200.0), 7200.0, {})
    assert (shared["charge"], shared["charge_method"]) == (5.0, "rate") and shared["others_seen"]


def test_a_session_charge_is_shared_by_its_tasks_by_time_and_counted_per_pool():
    s = {"session": "a", "assigned_at": 0.0, "ended_at": 400.0, "charge": 4.0,
         "tasks": [{"task": "x", "run": "rx", "start": 100.0, "pool": "p"},
                   {"task": "y", "run": "ry", "start": 300.0, "pool": "q"}]}
    data = {"sessions": [s], "runs": {}}
    assert L.spend(data, 500.0, {}, task="x") == pytest.approx(3.0)
    assert L.spend(data, 500.0, {}, pool="q") == pytest.approx(1.0)
    assert L.spend(data, 500.0, {}) == pytest.approx(4.0)


def test_the_schedule_saves_by_wall_time_milestone_declared_target_and_stop():
    s = rf.Schedule(target_updates=9000, checkpoint_minutes=30, milestone_every=1000, declared=(8800, 8900),
                    eval_every=1000)
    assert s.kinds(500, 10) == [] and s.kinds(500, 30) == [rf.ROLLING]
    assert s.kinds(8000, 0) == [rf.MILESTONE] and s.kinds(8800, 40) == [rf.DECLARED]
    assert s.kinds(9000, 0) == [rf.MILESTONE, rf.FINAL]
    assert s.kinds(8801, 0, stopping=True) == [rf.STOPPED]
    assert [u for u in range(1, 9001) if s.eval_due(u)] == list(range(1000, 9001, 1000))
    odd = rf.Schedule(target_updates=8500, eval_every=1000)
    assert [u for u in range(1, 8501) if odd.eval_due(u)][-2:] == [8000, 8500]


def test_retention_keeps_the_latest_three_and_every_milestone_declared_and_final():
    e = [{"update": u, "kinds": k} for u, k in ((100, ["rolling"]), (1000, ["milestone"]), (1200, ["rolling"]),
                                                 (1400, ["rolling"]), (1500, ["declared"]), (1600, ["rolling"]),
                                                 (1700, ["rolling"]))]
    assert rf.keep_updates(e) == {1000, 1500, 1600, 1700}
    present = [rf.kept_name(x["update"]) for x in e]
    assert rf.prunable(e, present) == [rf.kept_name(100), rf.kept_name(1200), rf.kept_name(1400)]


def test_continuity_catches_a_repeated_update_and_a_resume_from_no_checkpoint(tmp_path):
    (tmp_path / rf.LOG).write_text("update,steps\n1,10\n2,20\n2,20\n3,30\n")
    rf.append_jsonl(tmp_path / rf.CHECKPOINTS, {"update": 2, "next_seed": 9})
    rf.append_jsonl(tmp_path / rf.SEGMENTS, {"event": "start", "segment": 0, "update": 0, "next_seed": 0})
    rf.append_jsonl(tmp_path / rf.SEGMENTS, {"event": "start", "segment": 1, "update": 2, "next_seed": 8,
                                            "log_rows": 2})
    c = rf.check_continuity(tmp_path)
    assert not c.ok
    assert any("repeated [2]" in p for p in c.problems)
    assert any("next seed 8" in p for p in c.problems)
