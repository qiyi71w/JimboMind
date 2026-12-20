"""The Colab controller against stand-ins: runtimes are local directories (the controller's own scripts and rsync run
on them), the account's usage is simulated, Drive is a local directory, and the training driver is
tests/agents/fake_trainer.py. Plus the run-directory rules and the CU accounting they rely on."""
import concurrent.futures
import fcntl
import fnmatch
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from jimbomind import runfiles as rf
from jimbomind.colab import control as C
from jimbomind.colab import ledger as L
from jimbomind.colab.tools import SSH_HOST, Colab, RemoteError, Usage

FAKE_TRAINER = Path(__file__).parent / "agents" / "fake_trainer.py"


class FakeColab:
    """An account: runtimes are directories; usage charges `rate` CU an hour per runtime, plus `others` runtimes of
    another project at `other_rate` each. A runtime disappears `lose_after` seconds after it is assigned."""

    def __init__(self, base, rate=36.0, balance=100.0, others=0, other_rate=5.0, lose_after=None, grant=True):
        self.base, self.rate, self.balance = Path(base), rate, balance
        self.others, self.other_rate, self.lose_after, self.grant = others, other_rate, lose_after, grant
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
        if not self.grant:
            return "too_many", ""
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
        return FakeConnection(self.colab_of(), session)

    def setup_env(self, task, envdir):
        return {"python": "3.12", "torch": "fake", "cuda_available": "True"}

    def command(self, task, envdir):
        self.conn.run(f"cat > {C.ROOT}/task/spec.json", input=json.dumps(self.train_spec(task)))
        return [sys.executable, str(FAKE_TRAINER), "--spec", f"{C.ROOT}/task/spec.json", "--runs", f"{C.ROOT}/runs"]


def make(tmp_path, *, colab=None, drive=None, caps=None, cls=None, sleep=None, race_colabs=None, **cfg):
    if shutil.which("rsync") is None:
        pytest.skip("the controller pulls run directories with rsync")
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
    sleep = sleep or (lambda s: time.sleep(min(s, 0.05)))
    return (cls or Ctl)(conf, colab=colab, drive=drive, sleep=sleep, race_colabs=race_colabs), colab, drive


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
    colab = FakeColab(tmp_path / "runtimes", lose_after=3.0)   # room for setup on a busy machine
    ctl, _, _ = make(tmp_path, colab=colab)
    ctl.submit(train_task(train={"target_updates": 60, "fake_step_seconds": 0.1}))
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


class WatchedDrive(FakeDrive):
    """Notes how many runtimes the account holds each time Drive is asked for hashes."""

    def __init__(self, base, colab, corrupt=()):
        super().__init__(base, corrupt)
        self.colab, self.live_at_check = colab, []

    def sha256(self, relative):
        self.live_at_check.append(len(self.colab.live))
        return super().sha256(relative)


class DecayingDrive(FakeDrive):
    """Reports a wrong SHA-256 for `name` once it has reported it correctly `after` times."""

    def __init__(self, base, name, after):
        super().__init__(base)
        self.name, self.after, self.seen = name, after, 0

    def sha256(self, relative):
        out = super().sha256(relative)
        if self.name in out:
            self.seen += 1
            if self.seen > self.after:
                out[self.name] = "0" * 64
        return out


def test_a_milestone_not_on_drive_with_its_hash_keeps_old_checkpoints_and_withholds_completion(tmp_path):
    colab = FakeColab(tmp_path / "runtimes")
    drive = WatchedDrive(tmp_path / "drive", colab, corrupt={"ckpt_u00004.pt"})
    ctl, _, _ = make(tmp_path, colab=colab, drive=drive)
    ctl.submit(train_task())
    assert ctl.run() == 1
    assert "not verified on Drive: ckpts/ckpt_u00004.pt" in ctl.state["halted"]
    res = json.loads((ctl.cfg.home / "runs/r/results.json").read_text())
    assert res["outcome"] == "error" and "prunes" not in res
    assert len(list((ctl.cfg.home / "runs/r/mirror/ckpts").iterdir())) == 12
    assert not colab.live
    assert drive.live_at_check[-1] == 0   # the retries ran from the mirror, with the runtime already released


def test_a_checkpoint_spoiled_on_drive_after_its_check_withholds_completion(tmp_path):
    ctl, _, _ = make(tmp_path, drive=DecayingDrive(tmp_path / "drive", "ckpt_u00004.pt", after=1))
    ctl.submit(train_task())
    assert ctl.run() == 1
    assert "not verified on Drive: ckpts/ckpt_u00004.pt" in ctl.state["halted"]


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


class StuckColab(FakeColab):
    """Stop requests do nothing: a runtime stays assigned (and billed)."""

    def stop(self, name):
        pass


class Unreachable(Ctl):
    """No connection to the runtime ever comes up."""

    def new_connection(self, session):
        conn = FakeConnection(self.colab, session)
        conn.open = lambda within, force=False: False
        return conn


class FailingSetup(Ctl):
    def setup_env(self, task, envdir):
        time.sleep(0.3)
        raise C.ControlError("the environment did not install")


def test_a_lost_session_colab_still_lists_is_not_replaced_until_it_stops(tmp_path):
    colab = StuckColab(tmp_path / "runtimes")
    ctl, _, _ = make(tmp_path, colab=colab, cls=Unreachable)
    ctl.submit(train_task())
    assert ctl.run() == 1
    assert len(colab.assigned) == 1 and list(colab.live) == colab.assigned
    assert "did not stop" in ctl.state["halted"]
    assert ctl.state["session"]["session"] == colab.assigned[0]


def test_a_session_that_fails_during_setup_is_charged_to_its_task_pool_and_project(tmp_path):
    colab = FakeColab(tmp_path / "runtimes", rate=360.0)   # 0.1 CU a second
    ctl, _, _ = make(tmp_path, colab=colab, cls=FailingSetup)
    ctl.submit(train_task())
    assert ctl.run() == 1
    data = ctl.ledger.read()
    [s] = data["sessions"]
    assert s["charge"] > 0
    for by in ({"task": "t"}, {"pool": "segment-1"}, {}):
        assert L.spend(data, time.time(), {}, **by) == pytest.approx(s["charge"])


def test_the_reported_lineage_is_the_ledger_one_once_the_session_is_settled(tmp_path):
    colab = FakeColab(tmp_path / "runtimes", rate=360.0)
    ctl, _, drive = make(tmp_path, colab=colab)
    ctl.submit(train_task(train={"target_updates": 3}))
    assert ctl.run() == 0
    res = json.loads((ctl.cfg.home / "runs/r/results.json").read_text())
    assert res["lineage"] == L.lineage(ctl.ledger.read(), "r", time.time(), {}) and res["lineage"]["final"]
    assert json.loads((drive.base / "reports/r/results.json").read_text())["lineage"] == res["lineage"]


def test_the_recovery_time_counts_from_the_loss(tmp_path):
    ctl, _, _ = make(tmp_path, settle_seconds=1.0, sleep=lambda s: time.sleep(min(s, 1.0)))
    ctl.submit(train_task(interrupt={"after_update": 5}))
    assert ctl.run() == 0
    res = json.loads((ctl.cfg.home / "runs/r/results.json").read_text())
    [rec] = res["recoveries"]
    assert rec["lost_at"] - res["interrupt"]["at"] < 0.5


def test_a_spent_pool_grabs_no_runtime(tmp_path):
    ctl, colab, _ = make(tmp_path, caps={"segment-1": 1.0})
    with ctl.ledger.locked() as data:
        data["sessions"].append({"session": "old", "assigned_at": 0.0, "ended_at": 3600.0, "charge": 1.0,
                                 "tasks": [{"task": "x", "run": "rx", "start": 0.0, "pool": "segment-1"}]})
    ctl.submit(train_task())
    assert ctl.run() == 1
    assert colab.assigned == [] and "pool segment-1 cap" in ctl.state["halted"]
    assert [t["name"] for _, t in ctl.queue()] == ["t"]


def test_the_cap_margin_counts_every_open_session_of_the_pool(tmp_path):
    ctl, colab, _ = make(tmp_path, caps={"segment-1": 5.0}, cap_margin_minutes=1.0)
    now = time.time()
    with ctl.ledger.locked() as data:   # the other account's runtime, still open, at 600 CU an hour
        data["sessions"].append({"session": "other", "assigned_at": now, "rate": 600.0,
                                 "tasks": [{"task": "x", "run": "rx", "start": now, "pool": "segment-1"}]})
    ctl.submit(train_task())
    assert ctl.run() == 1 and colab.assigned == []


def test_a_training_from_another_runs_checkpoint_starts_there_and_carries_its_lineage(tmp_path):
    ctl, _, _ = make(tmp_path)
    ctl.submit(train_task(name="base", run="base", measurement=False, train={"target_updates": 8,
                                                                             "declared_updates": []}))
    ctl.submit(train_task(name="cont", run="cont", measurement=False, source={"run": "base", "update": 8},
                          train={"target_updates": 11, "declared_updates": [10]}))
    assert ctl.run() == 0
    base = rf.latest_by_update(rf.read_jsonl(ctl.cfg.home / "runs/base/mirror" / rf.CHECKPOINTS))[8]
    m = ctl.cfg.home / "runs/cont/mirror"
    first = rf.read_jsonl(m / rf.CHECKPOINTS)[0]
    assert (first["update"], first["kinds"], first["sha256"]) == (8, [rf.SOURCE], base["sha256"])
    assert [int(r["update"]) for r in rf.log_rows((m / rf.LOG).read_text())] == [9, 10, 11]
    res = json.loads((ctl.cfg.home / "runs/cont/results.json").read_text())
    assert res["outcome"] == "done" and res["continuity"] == {"ok": True, "updates": 11, "problems": []}
    lin, src = res["lineage"], L.lineage(ctl.ledger.read(), "base", time.time(), {})
    assert lin["source"] == {"run": "base", "update": 8, "sha256": base["sha256"]}
    assert lin["steps"] == 3 * 100 and lin["lineage_cu"] == pytest.approx(src["lineage_cu"] + lin["cu"], abs=1e-3)


def test_a_source_must_name_another_run_and_an_update(tmp_path):
    ctl, _, _ = make(tmp_path)
    for bad in ({"run": "older"}, {"run": "r", "update": 8}, {"checkpoint": "ckpts/ckpt_u08000.pt"}):
        with pytest.raises(C.ControlError, match="source"):
            ctl.submit(train_task(source=bad))


def racing_controllers(tmp_path, own, other):
    config = {"name": "c", "account": "c", "colab": "colab-c", "identity": "key", "home": "home",
              "drive": "fake:", "settle_seconds": 0, "grab_hours": 0.0002, "lanes": 1, "grab_period_seconds": 0.05}
    (tmp_path / "c.json").write_text(json.dumps(config))
    ctl, _, drive = make(tmp_path, colab=own, race=["c.json"], race_colabs={"c": other}, grab_hours=0.0002,
                         caps={"segment-1": 1000, "other": 1000})
    return ctl, Ctl(C.Config(config, tmp_path), colab=other, drive=drive, sleep=ctl.sleep)


def test_two_queues_can_hold_different_accounts(tmp_path):
    own, other = FakeColab(tmp_path / "own"), FakeColab(tmp_path / "other")
    ctl, sibling = racing_controllers(tmp_path, own, other)
    assert sibling.grab(train_task("u", "u"))
    assert ctl.grab(train_task(cap_cu=40))
    assert len(own.live) == len(other.live) == 1
    assert len(other.assigned) == 1
    ctl.release("done")
    sibling.release("done")


def test_two_queues_reserve_before_requesting_the_same_account(tmp_path):
    requesting, proceed = threading.Event(), threading.Event()

    class Shared(FakeColab):
        def new(self, *args):
            if not requesting.is_set():
                requesting.set()
                assert proceed.wait(5)
            return super().new(*args)

    other = Shared(tmp_path / "shared")
    ctl, sibling = racing_controllers(tmp_path, FakeColab(tmp_path / "own", grant=False), other)
    with concurrent.futures.ThreadPoolExecutor() as pool:
        first = pool.submit(ctl.grab, train_task(cap_cu=40))
        try:
            assert requesting.wait(5)
            assert not sibling.grab(train_task("u", "u"))
            assert not other.assigned
        finally:
            proceed.set()
        assert first.result()
    assert list(other.live) == [ctl.state["session"]["session"]]
    ctl.release("done")
    assert sibling.grab(train_task("u", "u"))
    sibling.release("done")
    rows = ctl.ledger.read()["sessions"]
    assert [s["tasks"][0]["task"] for s in rows] == ["t", "u"]
    assert all(s["account"] == "c" and "charge" in s for s in rows)


@pytest.mark.parametrize("failure", ["auth", "listing", "stop", None])
def test_every_grant_is_charged_even_when_the_race_fails(tmp_path, failure):
    ready = threading.Barrier(2, timeout=5)

    class Racing(FakeColab):
        def new(self, *args):
            ready.wait()
            if self is other and failure == "auth":
                return "auth", "denied"
            return super().new(*args)

        def sessions(self):
            if self is other and failure == "listing":
                raise C.AuthError("denied")
            return super().sessions()

        def stop(self, name):
            if failure != "stop":
                super().stop(name)

    own, other = Racing(tmp_path / "own"), Racing(tmp_path / "other")
    ctl, sibling = racing_controllers(tmp_path, own, other)
    if failure:
        ctl.submit(train_task(cap_cu=40))
        assert ctl.run() == 1 and ctl.state["halted"]
    else:
        assert ctl.grab(train_task(cap_cu=40))
        assert len(own.live) + len(other.live) == 1
        ctl.release("done")
    rows = ctl.ledger.read()["sessions"]
    assert {(s["session"], s["account"]) for s in rows} == (
        {(n, "main") for n in own.assigned} | {(n, "c") for n in other.assigned})
    assert all(s["tasks"][0]["pool"] == "segment-1" for s in rows)
    if failure == "listing":
        assert "denied" in ctl.state["halted"]
        pending, = (s for s in rows if "ended_at" not in s)
        assert pending["account"] == "c"
    if failure == "auth":
        assert "denied" in ctl.state["halted"] and not own.live and not other.live
    if failure == "stop":
        assert len(own.live) + len(other.live) == 2 and all("ended_at" not in s for s in rows)
        assert not sibling.grab(train_task("u", "u"))
        failure = None
        ctl.state["halted"] = None
        ctl.save()
        (ctl.dir / "stop-requested").touch()
        restarted = Ctl(ctl.cfg, colab=own, race_colabs={"c": other}, drive=ctl.drive, sleep=ctl.sleep)
        assert restarted.run() == 1
        assert not own.live and not other.live
    if failure != "listing":
        assert all("charge" in s for s in ctl.ledger.read()["sessions"])


def test_a_grab_racing_another_account_runs_the_task_there_unless_that_account_holds_a_runtime(tmp_path):
    (tmp_path / "c.json").write_text(json.dumps({"name": "c", "account": "c", "colab": "colab-c", "identity": "key",
                                                 "home": "home", "drive": "fake:"}))
    other = FakeColab(tmp_path / "runtimes-c")
    ctl, own, _ = make(tmp_path, colab=FakeColab(tmp_path / "runtimes", grant=False), race=["c.json"],
                       race_colabs={"c": other}, grab_hours=0.001)
    busy = ctl.cfg.home / "controllers" / "c" / "state.json"
    busy.parent.mkdir(parents=True)
    for held in ({"session": "x", "account": "c"}, {"session": "x"}):   # the latter from a state without accounts
        busy.write_text(json.dumps({"session": held}))
        assert not ctl.grab(train_task(cap_cu=40)) and other.assigned == []   # C9: account c already runs a task
    busy.write_text(json.dumps({"session": None}))
    ctl.submit(train_task(cap_cu=40))
    assert ctl.run() == 0
    [s] = ctl.ledger.read()["sessions"]
    assert s["account"] == "c" and other.assigned == [s["session"]] and own.assigned == [] and not other.live
    assert json.loads((ctl.cfg.home / "runs/r/results.json").read_text())["outcome"] == "done"


@pytest.mark.parametrize("mask", [True, False])
def test_eval_submission_checks_explicit_inference_mask_before_queueing(tmp_path, mask):
    ctl, colab, _ = make(tmp_path)
    cfg = {"budget": 1056, "aids": ["lookahead"], "reorder_mask": not mask}
    ev = {"checkpoint": "sim.whl", "inference": cfg}
    if mask:
        ev["reorder_mask"] = True
    task = dict(name="a", kind="eval", run="a", gpu="G4", bundle="bundle.tar.gz", wheel="sim.whl",
                cap_pool="segment-1", eval=ev)
    with pytest.raises(C.ControlError, match="reorder_mask"):
        ctl.submit(task)
    assert not ctl.queue() and not colab.assigned
    cfg["reorder_mask"] = mask
    assert json.loads(ctl.submit(task).read_text())["eval"] == ev


class EvalCtl(Ctl):
    def setup_env(self, task, envdir):
        self.conn.run(f"mkdir -p {envdir}/.venv/bin; ln -sf {shlex.quote(sys.executable)} {envdir}/.venv/bin/python")
        return super().setup_env(task, envdir)

    def command(self, task, envdir):
        # Only a restored first record lets the next run finish.
        return ["bash", "-c", r"""
mkdir -p "$1" && cd "$1" || exit 1
echo '{"openings":{"count":2}}' > run.json
if [ ! -f records.jsonl ]; then
    echo '{"opening":{"id":1}}' > records.jsonl
    exit 1
fi
if [ "$(wc -l < records.jsonl)" = 1 ]; then echo '{"opening":{"id":2}}' >> records.jsonl; fi
""", "eval", f"{C.ROOT}/runs/{task['run']}"]


def test_eval_resumes_raw_and_retires_it_only_after_archive_verification(tmp_path, monkeypatch):
    zstd = pytest.importorskip("zstandard")
    ctl, _, drive = make(tmp_path, cls=EvalCtl)
    task = dict(name="a", kind="eval", run="a", gpu="G4", bundle="bundle.tar.gz", wheel="sim.whl",
                cap_pool="segment-1", eval={"checkpoint": "sim.whl"})
    ctl.submit(task)
    mirror = ctl.run_dir(task) / "mirror"
    raw = mirror / "records.jsonl"
    packed = mirror / "records.jsonl.zst"
    assert ctl.run() != 0
    assert ctl.progress(task) == 1 and raw.exists() and not packed.exists()
    with monkeypatch.context() as patch:
        patch.setattr(C, "EVAL_PACK_SCRIPT", C.EVAL_PACK_SCRIPT + "echo damaged > records.jsonl.zst")
        ctl.resume()
        assert ctl.run() != 0 and ctl.queue()
        assert raw.exists() and raw.name in drive.files("runs/a")
    drive.corrupt.add(packed.name)
    ctl.resume()
    assert ctl.run() != 0 and ctl.queue()
    assert raw.exists() and raw.name in drive.files("runs/a")
    expected = raw.read_bytes()
    assert list(map(json.loads, expected.splitlines())) == [{"opening": {"id": i}} for i in (1, 2)]
    drive.corrupt.clear()
    ctl.resume()
    assert ctl.run() == 0 and not ctl.queue()
    for root in (mirror, drive.base / "runs/a"):
        assert not (root / raw.name).exists()
        assert zstd.ZstdDecompressor().decompress((root / packed.name).read_bytes()) == expected
    assert ctl.progress(task) == 2
    assert ctl.results(task)["records"] == {"count": 2, "duplicates": 0, "malformed": 0, "expected": 2,
                                            "packed_sha256": rf.sha256_file(packed)}
    ctl.submit({**task, "name": "again"})
    saved = ctl.results(task)["records"]

    def failed_setup(task, envdir):
        raise RemoteError("setup interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(ctl, "setup_env", failed_setup)
        assert ctl.run() != 0 and ctl.queue()
        assert ctl.progress(task) == 2 and ctl.results(task)["records"] == saved
        assert json.loads((drive.base / "reports/a/results.json").read_text())["records"] == saved
    # Same opening IDs, still valid zstd, but not the bytes we verified.
    verified = packed.read_bytes()
    packed.write_bytes(zstd.ZstdCompressor().compress(expected.replace(b'{"opening"', b'{"altered":true,"opening"')))
    ctl.resume()
    assert ctl.run() != 0 and ctl.queue()
    assert (drive.base / "runs/a" / packed.name).read_bytes() == verified
    assert ctl.results(task)["records"] == saved
    packed.write_bytes(verified)
    ctl.resume()
    assert ctl.run() == 0 and ctl.progress(task) == 2


def test_an_evaluation_task_runs_the_aided_agent_masked_salted_in_workers_and_refuses_a_bad_configuration(tmp_path):
    packages = {"bundle.tar.gz": {}, "sim.whl": {}, "n1.pt": {}}
    ev = {"checkpoint": "n1.pt", "reorder_mask": True, "salt": "ab" * 16, "workers": 12,
          "inference": {"budget": 1056, "aids": ["lookahead"]}}
    task = {"name": "a", "kind": "eval", "run": "a", "gpu": "G4", "bundle": "bundle.tar.gz", "wheel": "sim.whl",
            "cap_pool": "segment-1", "eval": ev}
    C.check_task(task, packages)
    for bad, what in (({"aids": ["search"]}, "inference"), ({"budget": float("nan")}, "inference"), ("x", "inference")):
        with pytest.raises(C.ControlError, match=what):
            C.check_task({**task, "eval": {**ev, "inference": bad}}, packages)
    with pytest.raises(C.ControlError, match="salt"):
        C.check_task({**task, "eval": {**ev, "salt": "not hex"}}, packages)
    with pytest.raises(C.ControlError, match="workers"):
        C.check_task({**task, "eval": {**ev, "workers": 0}}, packages)

    ctl, colab, _ = make(tmp_path)
    colab.new("s", "G4")
    ctl.conn = FakeConnection(colab, "s")
    root = Path(ctl.conn.root)
    (root / "task").mkdir()
    cmd = C.Controller.command(ctl, task, f"{C.ROOT}/env/x")
    opt = lambda k: cmd[cmd.index(k) + 1]   # noqa: E731
    assert opt("--workers") == "12" and opt("--salt") == "ab" * 16 and "--reorder-mask" in cmd
    assert opt("--checkpoint") == f"{C.ROOT}/pkgs/n1.pt"
    assert json.loads((root / "task" / "a-inference.json").read_text()) == ev["inference"]
    assert opt("--inference") == f"{C.ROOT}/task/a-inference.json"
    plain = C.Controller.command(ctl, {**task, "eval": {"checkpoint": "n1.pt"}}, f"{C.ROOT}/env/x")
    assert not {"--workers", "--salt", "--reorder-mask", "--inference"} & set(plain)


def test_a_source_checkpoint_not_on_the_server_halts_before_a_runtime_is_grabbed(tmp_path):
    ctl, colab, _ = make(tmp_path)
    ctl.submit(train_task(source={"run": "older", "update": 8}))
    assert ctl.run() == 1
    assert colab.assigned == [] and "no checkpoint of update 8 of run older" in ctl.state["halted"]


def test_a_source_entry_naming_another_file_or_a_changed_mirror_copy_is_refused_before_sending(tmp_path):
    ctl, _, _ = make(tmp_path)
    mirror = ctl.cfg.home / "runs/base/mirror"
    (mirror / "ckpts").mkdir(parents=True)
    private = tmp_path / "server-private"
    private.write_bytes(b"must stay on the server")
    rf.append_jsonl(mirror / rf.CHECKPOINTS, {"update": 8, "next_seed": 1, "file": str(private),
                                             "sha256": rf.sha256_file(private)})
    task = train_task(source={"run": "base", "update": 8})
    with pytest.raises(C.ControlError, match="update 8 of run base"):
        ctl.source_checkpoint(task)
    kept = mirror / rf.kept_name(8)
    kept.write_bytes(b"a checkpoint")
    rf.append_jsonl(mirror / rf.CHECKPOINTS, {"update": 8, "next_seed": 1, "file": rf.kept_name(8),
                                             "sha256": "0" * 64})
    with pytest.raises(C.ControlError, match="SHA-256"):
        ctl.source_checkpoint(task)


def test_the_average_is_computed_from_its_checked_inputs_never_taken_from_an_existing_file(tmp_path):
    torch = pytest.importorskip("torch")
    from jimbomind import train
    for update, value in ((1, 1.0), (2, 3.0)):
        path = tmp_path / rf.kept_name(update)
        path.parent.mkdir(exist_ok=True)
        torch.save({"config": {}, "model": {"w": torch.tensor([value])}}, path)
        rf.append_jsonl(tmp_path / rf.CHECKPOINTS, {"update": update, "sha256": rf.sha256_file(path)})
    out = tmp_path / rf.average_name(2)
    out.parent.mkdir()
    torch.save({"config": {}, "model": {"w": torch.tensor([99.0])}}, out)
    w = train.average_checkpoints(tmp_path, [1, 2], 2)
    assert torch.load(out, weights_only=True)["model"]["w"].item() == 2.0 and w["sha256"] == rf.sha256_file(out)
    torch.save({"config": {}, "model": {"w": torch.tensor([5.0])}}, tmp_path / rf.kept_name(1))   # replaced input
    with pytest.raises(SystemExit, match="SHA-256"):
        train.average_checkpoints(tmp_path, [1, 2], 2)


def test_the_average_is_played_at_the_target_after_the_routine_reading_and_only_of_kept_checkpoints():
    s = rf.Schedule.from_spec({"target_updates": 9000, "declared_updates": [8800, 8900, 9000],
                               "average": [8800, 8900, 9000], "eval": {"every": 1000}})
    assert s.evals_due(8800) == [] and s.evals_due(9000) == [None, rf.AVERAGE]
    for bad in ([8850, 9000], [9000], [8800, 9100]):
        with pytest.raises(ValueError, match="average"):
            rf.Schedule.from_spec({"target_updates": 9000, "declared_updates": [8800], "average": bad})


def test_a_source_checkpoint_is_not_evaluated_again(tmp_path):
    from jimbomind import train
    s = rf.Schedule.from_spec({"target_updates": 9000, "eval": {"every": 1000}})
    rf.append_jsonl(tmp_path / rf.CHECKPOINTS, {"update": 8000, "next_seed": 1, "kinds": [rf.SOURCE]})
    rf.append_jsonl(tmp_path / rf.CHECKPOINTS, {"update": 9000, "next_seed": 2, "kinds": [rf.FINAL]})
    assert train.pending_evals(tmp_path, s, 9000) == [(9000, None)]


def test_a_source_checkpoint_on_another_simulator_is_evaluated_first_when_asked(tmp_path):
    from jimbomind import train
    s = rf.Schedule.from_spec({"target_updates": 11000, "eval": {"every": 1000, "source": True}})
    rf.append_jsonl(tmp_path / rf.CHECKPOINTS, {"update": 9000, "next_seed": 1, "kinds": [rf.SOURCE]})
    rf.append_jsonl(tmp_path / rf.CHECKPOINTS, {"update": 10000, "next_seed": 2, "kinds": [rf.MILESTONE]})
    assert train.pending_evals(tmp_path, s, 10000) == [(9000, None), (10000, None)]


def _routine_eval(run_dir, update, wins, openings=10):
    """A finished routine evaluation of `update` that won the openings numbered in `wins`."""
    import zstandard

    from jimbomind import train
    out = run_dir / rf.eval_name(update)
    out.mkdir(parents=True)
    raw = "".join(json.dumps({"opening": {"id": f"o{i}"}, "won": i in wins}) + "\n" for i in range(openings))
    (out / train.RECORDS_PACKED).write_bytes(zstandard.ZstdCompressor().compress(raw.encode()))
    rf.append_jsonl(run_dir / rf.EVALS, {"update": update, "variant": None, "dir": rf.eval_name(update)})


def test_the_early_stop_ends_at_the_second_reading_in_a_row_no_better_than_the_one_three_thousand_before(tmp_path):
    pytest.importorskip("zstandard")
    from jimbomind import train
    s = rf.Schedule.from_spec({"target_updates": 20000, "eval": {"every": 1000, "source": True},
                               "early_stop": {"from": 12000, "lag": 3000}})
    wins = {9000: {0, 1, 2}, 10000: {0, 1, 2, 3}, 11000: {0, 1, 2, 3},
            12000: {3, 4, 5},           # as many as 9,000 (other openings): no better
            13000: {0, 1, 2, 3, 4},     # better than 10,000: the run of no-better readings starts over
            14000: {0, 1, 2},           # worse than 11,000
            15000: {7, 8, 9}}           # as many as 12,000: the second in a row
    for u, w in wins.items():
        _routine_eval(tmp_path, u, w)
    assert train.early_stop_due(tmp_path, s, 14000) is None
    assert train.early_stop_due(tmp_path, s, 16000) == {"update": 15000, "comparisons": [
        {"update": 14000, "reference": 11000, "openings": 10, "win_difference": -1},
        {"update": 15000, "reference": 12000, "openings": 10, "win_difference": 0}]}
    _routine_eval(tmp_path, 16000, {0}, openings=9)
    s1 = rf.Schedule.from_spec({"target_updates": 20000, "early_stop": {"from": 16000, "lag": 3000, "patience": 1}})
    with pytest.raises(SystemExit, match="other openings"):
        train.early_stop_due(tmp_path, s1, 16000)


def test_an_early_stop_must_compare_with_readings_the_run_takes(tmp_path):
    es = {"from": 12000, "lag": 3000}
    rf.Schedule.from_spec({"target_updates": 20000, "early_stop": es}).check_start(0, False)
    sourced = rf.Schedule.from_spec({"target_updates": 20000, "eval": {"source": True}, "early_stop": es})
    sourced.check_start(9000, True)
    with pytest.raises(ValueError, match="update 9000"):
        sourced.check_start(10000, True)   # the reference precedes the run
    with pytest.raises(ValueError, match="eval.every"):
        rf.Schedule.from_spec({"target_updates": 20000, "early_stop": {"from": 12500, "lag": 3000}})
    ctl, _, _ = make(tmp_path)
    with pytest.raises(C.ControlError, match="eval.source"):   # the source's own reading came from elsewhere
        ctl.submit(train_task(source={"run": "base", "update": 8},
                              train={"eval": {"every": 4}, "early_stop": {"from": 12, "lag": 4}}))
    with pytest.raises(C.ControlError, match="no source"):
        ctl.submit(train_task(train={"eval": {"every": 4, "source": True}}))
    with pytest.raises(C.ControlError, match="early_stop"):
        ctl.submit(train_task(train={"early_stop": {"lag": 4}}))


def test_continuity_of_a_run_from_a_source_counts_from_the_source_update(tmp_path):
    (tmp_path / rf.LOG).write_text("update,steps\n9,90\n10,100\n")
    rf.append_jsonl(tmp_path / rf.CHECKPOINTS, {"update": 8, "next_seed": 5})
    rf.append_jsonl(tmp_path / rf.SEGMENTS, {"event": "start", "segment": 0, "update": 8, "next_seed": 5,
                                            "log_rows": 0})
    assert rf.check_continuity(tmp_path) == rf.Continuity(True, 10, [])
    (tmp_path / rf.LOG).write_text("update,steps\n1,10\n9,90\n10,100\n")   # a row from before the source
    assert not rf.check_continuity(tmp_path).ok


def test_conflicting_rate_samples_mark_the_session_charge():
    s = {"session": "a", "gpu": "L4", "assigned_at": 0.0, "before": {"balance": 100.0, "rate": 5.0,
                                                                    "assignments": 1}, "tasks": []}
    L.observe(s, Usage(99.0, 7.5, 2, 60.0))
    L.observe(s, Usage(98.0, 9.0, 2, 120.0))   # as many runtimes, another rate: another project's changed
    L.close(s, Usage(90.0, 5.0, 1, 3600.0), 3600.0, {})
    assert s["rate"] == 2.5 and s["charge_method"] == "rate (conflicting samples)"


def test_an_evaluation_due_between_milestones_gets_a_checkpoint():
    s = rf.Schedule(target_updates=10, checkpoint_minutes=30, milestone_every=4, eval_every=2)
    assert s.kinds(2, 0) == [rf.ROLLING] and s.kinds(3, 0) == []


def test_retention_never_removes_a_kept_copy_whose_checkpoint_line_is_not_written_yet():
    e = [{"update": u, "kinds": ["rolling"]} for u in (1, 2, 3, 4)]
    present = [rf.kept_name(u) for u in (1, 2, 3, 4, 5)]
    assert rf.prunable(e, present) == [rf.kept_name(1)]


def test_continuity_catches_log_rows_short_of_the_latest_checkpoint(tmp_path):
    (tmp_path / rf.LOG).write_text("update,steps\n1,10\n2,20\n3,30\n")
    rf.append_jsonl(tmp_path / rf.CHECKPOINTS, {"update": 5, "next_seed": 9})
    rf.append_jsonl(tmp_path / rf.SEGMENTS, {"event": "start", "segment": 0, "update": 0, "next_seed": 0})
    c = rf.check_continuity(tmp_path)
    assert not c.ok and any("checkpoint of update 5" in p for p in c.problems)


def test_the_progress_of_a_tail_a_resume_threw_away_leaves_the_curve(tmp_path):
    rows = "".join(f"{u},{u * 100},{1000.0 + u},0\n" for u in range(1, 21))
    rows += "".join(f"{u},{u * 100},{2000.0 + u},1\n" for u in range(13, 16))
    (tmp_path / rf.PROGRESS).write_text("update,steps,time,segment\n" + rows)
    rf.append_jsonl(tmp_path / rf.SEGMENTS, {"event": "start", "segment": 0, "time": 1000.0, "update": 0,
                                            "next_seed": 0})
    rf.append_jsonl(tmp_path / rf.SEGMENTS, {"event": "start", "segment": 1, "time": 2000.0, "update": 12,
                                            "next_seed": 5})
    assert [r["update"] for r in rf.learning_curve(tmp_path)] == list(range(1, 16))


def test_an_evaluation_without_its_packed_records_counts_as_not_done(tmp_path):
    from jimbomind import train
    rf.append_jsonl(tmp_path / rf.EVALS, {"update": 4, "dir": rf.eval_name(4), "records": train.RECORDS_PACKED})
    assert train.evaluated(tmp_path) == set()
    (tmp_path / rf.eval_name(4)).mkdir(parents=True)
    (tmp_path / rf.eval_name(4) / train.RECORDS_PACKED).write_bytes(b"packed")
    assert train.evaluated(tmp_path) == {(4, None)}


def test_the_softlocks_on_reading_follows_the_routine_one_at_the_target_only():
    s = rf.Schedule.from_spec({"target_updates": 8, "eval": {"every": 4, "softlocks_on_at_end": True}})
    assert [s.evals_due(u) for u in (3, 4, 8)] == [[], [None], [None, rf.SOFTLOCKS_ON]]
    assert rf.Schedule.from_spec({"target_updates": 8, "eval": {"every": 4}}).evals_due(8) == [None]


@pytest.mark.parametrize("device, precision", [("cuda", "bf16"), ("cpu", "none")])
def test_training_readings_share_precision_but_isolate_softlocks_and_outputs(tmp_path, device, precision):
    from jimbomind import train
    routine = train.eval_command(tmp_path, {}, 8, tmp_path / "sim.whl", device_type=device)
    on = train.eval_command(tmp_path, {}, 8, tmp_path / "sim.whl", rf.SOFTLOCKS_ON, device_type=device)
    for cmd in (routine, on):
        assert cmd[cmd.index("--autocast") + 1] == precision
    assert "--disable-softlocks" not in routine and "--disable-softlocks" in on
    assert on[on.index("--out") + 1] == str(tmp_path / "evals/u00008-softlocks-on")
    assert routine[routine.index("--out") + 1] == str(tmp_path / "evals/u00008")


def test_a_resume_after_the_routine_target_reading_owes_only_the_softlocks_on_one(tmp_path):
    from jimbomind import train
    s = rf.Schedule.from_spec({"target_updates": 8, "eval": {"every": 4, "softlocks_on_at_end": True}})
    for u in (4, 8):
        rf.append_jsonl(tmp_path / rf.CHECKPOINTS, {"update": u, "next_seed": u})
        (tmp_path / rf.eval_name(u)).mkdir(parents=True)
        (tmp_path / rf.eval_name(u) / train.RECORDS_PACKED).write_bytes(b"packed")
        rf.append_jsonl(tmp_path / rf.EVALS, {"update": u, "variant": None, "dir": rf.eval_name(u)})
    assert train.pending_evals(tmp_path, s, 8) == [(8, rf.SOFTLOCKS_ON)]


def test_the_curve_keeps_the_routine_reading_and_the_pool_inclusive_training_win_rate(tmp_path):
    (tmp_path / rf.PROGRESS).write_text("update,steps,time,segment,train_win_mixed\n1,10,1001.0,0,\n"
                                        "2,20,1002.0,0,0.0395\n")
    (tmp_path / rf.LOG).write_text("update,steps,win\n1,10,0.01\n2,20,0.03\n")
    rf.append_jsonl(tmp_path / rf.SEGMENTS, {"event": "start", "segment": 0, "time": 1000.0, "update": 0,
                                            "next_seed": 0})
    rf.append_jsonl(tmp_path / rf.EVALS, {"update": 2, "variant": None, "all_deck_win_rate": {"value": 0.25}})
    rf.append_jsonl(tmp_path / rf.EVALS, {"update": 2, "variant": rf.SOFTLOCKS_ON,
                                         "all_deck_win_rate": {"value": 0.27}})
    first, last = rf.learning_curve(tmp_path)
    assert first["train_win_mixed"] is None
    assert (last["dev_panel_win"], last["train_win_mixed"], last["train_win"]) == (0.25, 0.0395, 0.03)


def test_the_pool_inclusive_training_win_rate_counts_the_last_finished_games_of_both_kinds():
    from collections import deque
    from types import SimpleNamespace

    from jimbomind import train
    # 400 new runs (16 won) end, then 1,600 new runs (59 won) and 400 start-pool games (20 won) interleaved.
    recent = deque([{"win": i < 16} for i in range(400)] + [{"win": i < 59} for i in range(1600)], maxlen=2000)
    last = deque(maxlen=2000)
    for i in range(400):
        last.append(None)
    pool = iter([{"win": i < 20} for i in range(400)])
    for i in range(2000):
        last.append(next(pool) if i % 5 == 4 else None)
    games = SimpleNamespace(recent=recent, last=last)
    assert train.mixed_train_win(games) == pytest.approx(79 / 2000)
    assert train.mixed_train_win(SimpleNamespace(recent=deque(), last=deque())) is None


def test_a_stop_during_the_in_session_evaluation_ends_it(tmp_path, monkeypatch):
    from jimbomind import train
    monkeypatch.setattr(train, "eval_command",
                        lambda *a, **k: [sys.executable, "-c", "import time; time.sleep(60)"])
    t0 = time.time()
    assert train.run_eval(tmp_path, {}, 4, tmp_path / "sim.whl", log=lambda *a, **k: None,
                          should_stop=lambda: True, device_type="cpu") is None
    assert time.time() - t0 < 10


class BlindColab(FakeColab):
    """The session listing fails once a runtime has been granted."""

    def sessions(self):
        return None if self.assigned else super().sessions()


class SecondSetupFails(Ctl):
    def setup_env(self, task, envdir):
        if task["name"] == "u":
            time.sleep(0.3)
            raise C.ControlError("the environment did not install")
        return super().setup_env(task, envdir)


def test_restart_after_a_definite_refusal_can_request_again(tmp_path):
    ctl, account, drive = make(tmp_path)
    ctl.state["grab"] = {"requests": {}, "task": train_task()}
    ctl.save()
    restarted = Ctl(ctl.cfg, colab=account, drive=drive, sleep=ctl.sleep)
    assert restarted.run() == 0
    assert restarted.grab(train_task())
    restarted.release("done")
    row, = restarted.ledger.read()["sessions"]
    assert [row["session"]] == account.assigned


@pytest.mark.parametrize("diagnostic", ["[colab] Allocation refused (precondition failed). This can mean too many "
                                        "active sessions, or a temporary usage or capacity limit for the requested runtime.",
                                        "[colab] Backend rejected accelerator 'L4'."])
def test_explicit_refusal_retries_even_when_another_project_is_spending(tmp_path, diagnostic):
    class Refused(Colab):
        def _run(self, *args, **kwargs):
            return subprocess.CompletedProcess(args, 1, "", diagnostic)

    class Shared(FakeColab):
        attempts = 0

        def new(self, *args):
            self.attempts += 1
            if self.attempts == 1:
                self.balance -= 0.1
                return Refused("unused").new(*args)
            return super().new(*args)

        def sessions(self):
            return ["other-project", *super().sessions()]

    ctl, account, _ = make(tmp_path, colab=Shared(tmp_path / "own", others=1), grab_hours=0.001)
    assert ctl.grab(train_task())
    ctl.release("done")
    row, = ctl.ledger.read()["sessions"]
    assert account.attempts == 2 and [row["session"]] == account.assigned
    assert row["charge_method"] == "rate" and "grab" not in ctl.state


def test_service_unavailable_does_not_confirm_a_refusal():
    class Unavailable(Colab):
        def _run(self, *args, **kwargs):
            return subprocess.CompletedProcess(args, 1, "", "[colab] Backend returned HTTP 503 while allocating L4.")

    assert Unavailable("unused").new("request", "L4")[0] == "busy"


def test_transient_listing_failure_still_allows_a_retry_within_the_deadline(tmp_path):
    class Transient(FakeColab):
        listing_failed = False

        def new(self, *args):
            if not self.listing_failed:
                return "busy", "connection lost"
            return super().new(*args)

        def sessions(self):
            if not self.listing_failed:
                self.listing_failed = True
                return None
            return super().sessions()

    ctl, account, _ = make(tmp_path, colab=Transient(tmp_path / "own"), grab_hours=0.001)
    assert ctl.grab(train_task())
    ctl.release("done")
    row, = ctl.ledger.read()["sessions"]
    assert [row["session"]] == account.assigned and not account.live


@pytest.mark.parametrize("reply", ["timeout", "connection lost"])
def test_pending_account_blocks_a_second_queue_until_restart_settles_it(tmp_path, reply):
    class LostReply(FakeColab):
        blind = True

        def new(self, *args):
            if not self.blind:
                return super().new(*args)
            if not self.assigned:
                super().new(*args)
            return "busy", reply

        def sessions(self):
            return None if self.blind else super().sessions()

        def stop(self, name):
            self._tick()
            super().stop(name)

    other = LostReply(tmp_path / "shared")
    ctl, sibling = racing_controllers(tmp_path, FakeColab(tmp_path / "own", grant=False), other)
    restarted = Ctl(ctl.cfg, colab=ctl.colab, race_colabs={"c": other}, drive=ctl.drive, sleep=ctl.sleep)
    ctl.submit(train_task(cap_cu=40))
    assert ctl.run() == 1 and len(other.live) == 1
    other.blind = False
    restarted.resume()
    second = train_task("u", "u", cap_pool="other")
    assert not sibling.grab(second)
    assert len(other.assigned) == 1
    (ctl.dir / "stop-requested").touch()
    assert restarted.run() == 1 and not other.live
    assert sibling.grab(second)
    sibling.release("done")
    data = ctl.ledger.read()
    a, b = data["sessions"]
    assert [a["session"], b["session"]] == other.assigned
    assert a["charge"] > 0 and a["ended_at"] <= b["assigned_at"]
    assert L.spend(data, time.time(), {}, pool="segment-1") == pytest.approx(a["charge"])
    assert L.spend(data, time.time(), {}, pool="other") == pytest.approx(b["charge"])
    assert L.spend(data, time.time(), {}) == pytest.approx(100 - other.balance, abs=0.0002)


def test_waiting_queue_checks_the_pool_again_at_handover(tmp_path):
    other = FakeColab(tmp_path / "shared")
    ctl, sibling = racing_controllers(tmp_path, FakeColab(tmp_path / "own", grant=False), other)
    assert ctl.grab(train_task(cap_cu=40))
    (ctl.cfg.home / "ledger/caps.json").write_text(json.dumps({"pools": {"segment-1": 50}}))
    waiting = threading.Event()

    def wait(seconds):
        waiting.set()
        time.sleep(min(0.01, seconds))

    sibling.sleep = wait
    sibling.submit(train_task("u", "u"))
    with concurrent.futures.ThreadPoolExecutor() as pool:
        run = pool.submit(sibling.run)
        assert waiting.wait(5)
        other.balance -= 50
        ctl.release("done")
        assert run.result() == 1
    assert "pool segment-1 cap" in sibling.state["halted"]
    assert len(other.assigned) == 1


def test_recovery_excludes_a_settled_overlap_from_an_older_controller(tmp_path):
    ctl, account, _ = make(tmp_path)
    before = account.usage()
    start = time.time() - 10
    account.new("delayed", "L4")
    account.balance -= 1.0
    ctl.state["grab"] = {"task": train_task(), "requests": {"delayed": {
        "account": "main", "requested_at": start, "before": vars(before)}}}
    ctl.save()
    with ctl.ledger.locked() as data:
        data["sessions"].append({"session": "sibling", "account": "main", "charge": 1.0,
                                 "assigned_at": start + 1, "ended_at": start + 9})
    assert ctl.run() == 0 and not account.live
    settled, recovered = ctl.ledger.read()["sessions"]
    assert settled["charge"] == 1.0 and recovered["charge_method"] == "rate"
    assert recovered["charge"] == pytest.approx((recovered["ended_at"] - start) * account.rate / 3600, abs=0.0001)


def test_resume_cannot_overwrite_a_running_controllers_reservations(tmp_path):
    ctl, _, _ = make(tmp_path)
    with open(ctl.dir / "control.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with pytest.raises(C.ControlError, match="running"):
            ctl.resume()


@pytest.mark.parametrize("outcome", ["live", "gone", "refused"])
def test_restart_reconciles_a_timed_out_request_before_processing_the_queue(tmp_path, outcome):
    class LostReply(FakeColab):
        blind = True

        def new(self, *args):
            if outcome != "refused" and not self.assigned:
                super().new(*args)
            return "busy", "timeout"

        def sessions(self):
            return None if self.blind else super().sessions()

    account = LostReply(tmp_path / "own")
    ctl, _, drive = make(tmp_path, colab=account, grab_hours=0.00005)
    ctl.submit(train_task())
    assert ctl.run() == 1
    account.blind = False
    if outcome == "gone":
        account.balance -= 1
        account.stop(account.assigned[0])
    ctl.state["halted"] = None
    ctl.save()
    (ctl.dir / "stop-requested").touch()
    restarted = Ctl(ctl.cfg, colab=account, drive=drive, sleep=ctl.sleep)
    assert restarted.run() == 1
    assert not account.live
    rows = ctl.ledger.read()["sessions"]
    if outcome == "gone":
        assert "cannot verify" in restarted.state["halted"]
        pending = restarted.state["grab"]
        assert list(pending["requests"]) == account.assigned and pending["task"]["cap_pool"] == "segment-1"
        assert rows == []
    elif outcome == "live":
        row, = rows
        assert row["session"] == account.assigned[0] and row["account"] == "main" and row["charge"] > 0
        task, = row["tasks"]
        assert (task["task"], task["run"], task["pool"]) == ("t", "r", "segment-1")
    else:
        assert rows == []
        assert "grab" not in restarted.state


def test_a_runtime_granted_while_colab_cannot_list_sessions_stays_on_record(tmp_path):
    colab = BlindColab(tmp_path / "runtimes")
    ctl, _, _ = make(tmp_path, colab=colab)
    ctl.submit(train_task())
    assert ctl.run() == 1
    [name] = colab.assigned
    assert ctl.state["session"]["session"] == name
    assert [s["session"] for s in ctl.ledger.read()["sessions"]] == [name]


def test_a_task_failing_setup_on_a_held_runtime_is_charged_to_itself(tmp_path):
    ctl, _, _ = make(tmp_path, cls=SecondSetupFails, policy="hold", idle_release_minutes=0.02,
                     caps={"segment-1": 1000.0, "other": 1000.0})
    ctl.submit(train_task(train={"target_updates": 2}))
    ctl.submit(train_task(name="u", run="ru", cap_pool="other", train={"target_updates": 2}))
    assert ctl.run() == 1
    [s] = ctl.ledger.read()["sessions"]
    assert [(t["task"], t["pool"]) for t in s["tasks"]] == [("t", "segment-1"), ("u", "other")]


def test_a_later_lower_rate_sample_also_conflicts():
    s = {"session": "a", "gpu": "L4", "assigned_at": 0.0, "before": {"balance": 100.0, "rate": 5.0,
                                                                    "assignments": 1}, "tasks": []}
    L.observe(s, Usage(99.0, 7.5, 2, 60.0))
    L.observe(s, Usage(98.0, 4.5, 2, 120.0))
    L.close(s, Usage(90.0, 5.0, 1, 3600.0), 3600.0, {})
    assert s["charge_method"] == "rate (conflicting samples)"


def test_settling_a_session_leaves_the_report_of_a_run_under_way_alone(tmp_path):
    ctl, _, _ = make(tmp_path)
    rd = ctl.run_dir({"run": "r"})
    old = {"task": "t", "events": [], "lineage": {"cu": 1.0}}
    C._save_json(rd / "results.json", old)
    with open(rd / "run.lock", "a") as lock:   # the run's next task holds it (on this or the other account)
        fcntl.flock(lock, fcntl.LOCK_EX)
        ctl.refresh_lineage(["r"])
    assert json.loads((rd / "results.json").read_text()) == old


def test_the_cap_margin_leaves_out_a_runtime_now_charging_another_pool(tmp_path):
    ctl, _, _ = make(tmp_path, caps={"segment-1": 5.0, "other": 1000.0}, cap_margin_minutes=1.0)
    now = time.time()
    with ctl.ledger.locked() as data:   # the other account's runtime moved on from segment-1 to another pool
        data["sessions"].append({"session": "other", "assigned_at": now - 1, "rate": 600.0,
                                 "tasks": [{"task": "x", "run": "rx", "start": now - 1, "pool": "segment-1"},
                                           {"task": "y", "run": "ry", "start": now, "pool": "other"}]})
    ctl.submit(train_task(train={"target_updates": 2}))
    assert ctl.run() == 0


class FlipDrive(FakeDrive):
    """Each hash listing reports one of two checkpoints wrong, in turn."""

    def __init__(self, base):
        super().__init__(base)
        self.calls = 0

    def sha256(self, relative):
        out = super().sha256(relative)
        self.calls += 1
        bad = "ckpt_u00004.pt" if self.calls % 2 else "ckpt_u00008.pt"
        if bad in out:
            out[bad] = "0" * 64
        return out


class NoFirstSample(FakeColab):
    """The account's usage cannot be read just before the first request."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.first = True

    def usage(self):
        if self.first:
            self.first = False
            return None
        return super().usage()


def test_a_training_completes_only_after_one_final_pass_finds_every_checkpoint_on_drive(tmp_path):
    ctl, _, _ = make(tmp_path, drive=FlipDrive(tmp_path / "drive"))
    ctl.submit(train_task())
    assert ctl.run() == 1
    assert "not verified on Drive" in ctl.state["halted"]


def test_a_lineage_with_an_assumed_rate_charge_says_it_is_estimated(tmp_path):
    ctl, _, _ = make(tmp_path, colab=NoFirstSample(tmp_path / "runtimes"))
    ctl.submit(train_task(train={"target_updates": 2}))
    assert ctl.run() == 0
    [s] = ctl.ledger.read()["sessions"]
    assert s["charge_method"] == "assumed rate"
    res = json.loads((ctl.cfg.home / "runs/r/results.json").read_text())
    assert res["lineage"]["final"] and res["lineage"]["estimated"]


def test_the_project_total_says_when_another_run_was_charged_an_estimate():
    def session(name, run, method):
        return {"session": name, "assigned_at": 0.0, "ended_at": 3600.0, "charge": 1.0, "charge_method": method,
                "tasks": [{"task": run, "run": run, "start": 0.0, "pool": "p"}]}
    data = {"sessions": [session("a", "older", "assumed rate"), session("b", "r", "balance")], "runs": {}}
    line = L.lineage(data, "r", 7200.0, {})
    assert (line["cu"], line["estimated"]) == (1.0, False)
    assert (line["project_cu"], line["project_estimated"]) == (2.0, True)


def test_parallel_placement_accounts_for_each_limit_and_does_not_grab(tmp_path):
    a = FakeColab(tmp_path / 'a', balance=40)
    b = FakeColab(tmp_path / 'b', balance=24.29)
    ctl, sibling = racing_controllers(tmp_path, a, b)
    plan = ctl.plan(24.29, 40)
    assert plan['mode'] == 'parallel' and plan['accounts'] == ['c', 'main']
    assert ctl.plan(40)['accounts'] == ['main']
    assert sibling.plan(24.29, 40)['mode'] == 'blocked'
    a.balance = 64.29
    b.balance = 24.28
    assert ctl.plan(24.29, 40)['mode'] == 'serial'
    a.balance = 64.28
    assert ctl.plan(24.29, 40)['mode'] == 'blocked'
    assert not a.assigned and not b.assigned


def test_single_account_can_run_both_but_not_in_parallel(tmp_path):
    ctl, account, _ = make(tmp_path)
    assert ctl.plan(40, 40)['mode'] == 'serial'
    assert ctl.plan(40)['accounts'] == ['main']
    account.others = 1
    assert ctl.plan(40)['mode'] == 'blocked'
    with pytest.raises(C.ControlError, match='idle account'):
        ctl.grab(train_task(cap_cu=40))
    assert not account.assigned and not ctl.state.get('grab')


def test_race_checks_balance_again_and_never_spends_on_a_blind_account(tmp_path):
    a = FakeColab(tmp_path / 'a')
    b = FakeColab(tmp_path / 'b')
    ctl, _ = racing_controllers(tmp_path, a, b)
    assert ctl.plan(40)['accounts'] == ['main', 'c']
    with pytest.raises(C.ControlError, match='cap_cu'):
        ctl.grab(train_task())
    a.balance = 39.99
    b.usage = lambda: None
    with pytest.raises(C.ControlError, match='idle account'):
        ctl.grab(train_task(cap_cu=40))
    assert not a.assigned and not b.assigned and 'grab' not in ctl.state
    a.balance = 40
    assert ctl.grab(train_task(cap_cu=40))
    assert ctl.state['session']['account'] == 'main' and not b.assigned
    ctl.release('done')


def test_plan_cli_uses_eight_lanes_per_eligible_account(tmp_path, capsys, monkeypatch):
    from jimbomind.colab import __main__ as cli

    cfg = dict(name='one', account='a', colab='a-cli', home='home', identity='key', drive='fake:')
    (tmp_path / 'two.json').write_text(json.dumps(dict(cfg, name='two', account='b', colab='b-cli')))
    path = tmp_path / 'main.json'
    path.write_text(json.dumps(dict(cfg, race=['two.json'])))
    monkeypatch.setattr(Colab, 'usage', lambda self: Usage(40, 0, 0, time.time()))
    with pytest.raises(SystemExit) as exit_code:
        cli.main(['plan', '40', '--config', str(path)])
    assert exit_code.value.code == 0
    assert json.loads(capsys.readouterr().out) == dict(configured=2, available=2, lanes=8, mode='race',
                                                       accounts=['a', 'b'])
    with pytest.raises(SystemExit) as exit_code:
        cli.main(['plan', '41', '40', '--config', str(path)])
    assert exit_code.value.code == 1 and json.loads(capsys.readouterr().out)['mode'] == 'blocked'


@pytest.mark.parametrize('spent, balance', [(25, 15), (29.99, 10.01)])
def test_race_requires_limit_on_submission_and_counts_charges_on_retry(tmp_path, spent, balance):
    a = FakeColab(tmp_path / 'a', balance=balance - .01)
    b = FakeColab(tmp_path / 'b', balance=0)
    ctl, _ = racing_controllers(tmp_path, a, b)
    with pytest.raises(C.ControlError, match='cap_cu'):
        ctl.submit(train_task())
    with ctl.ledger.locked() as data:
        data['sessions'].append(dict(session='old', assigned_at=1, ended_at=10, charge=spent,
                                     tasks=[dict(task='t', run='r', start=1)]))
    with pytest.raises(C.ControlError, match='idle account'):
        ctl.grab(train_task(cap_cu=40))
    assert not a.assigned and not b.assigned
    a.balance = balance
    assert ctl.grab(train_task(cap_cu=40))
    assert not b.assigned and ctl.state['session']['account'] == 'main'
    ctl.release('done')


def test_excluded_account_cannot_send_an_older_in_flight_sample(tmp_path):
    reading, excluded = threading.Event(), threading.Event()

    class Late(FakeColab):
        def usage(self):
            if reading.is_set():
                return None
            reading.set()
            assert excluded.wait(5)
            return super().usage()

    class Observe(Ctl):
        def save(self):
            super().save()
            if reading.is_set() and len(self.state.get('grab', {}).get('requests', {})) == 1:
                excluded.set()

    ctl, account, _ = make(tmp_path, colab=Late(tmp_path / 'a'), cls=Observe, lanes=2, grab_period_seconds=.1)
    with pytest.raises(C.ControlError, match='idle account'):
        ctl.grab(train_task(cap_cu=40))
    assert not account.assigned and not ctl.state.get('grab')
