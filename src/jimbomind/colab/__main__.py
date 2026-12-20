"""`python3 -m jimbomind.colab`: the controller of one Colab account's queue, the CU ledger, and the archive.

    run --config C          run the queue (one task at a time; stops for the developer when it must)
    submit TASK --config C  queue a task (checked first)
    cancel NAME --config C  drop a queued task that is not running
    status --config C       the controller's state, queue and cap pools
    plan CU [CU] --config C check accounts for one race or two independent tasks without requesting a runtime
    stop --config C         stop the running task (with a checkpoint), release the runtime and halt
    resume --config C       clear a halt
    ledger --config C       sessions, charges, lineage and pool totals
    archive-put FILE... --drive REMOTE:PATH     archive files on Drive with their SHA-256 (archive/manifest.json)
    archive-get NAME... --config C              fetch archived files into the server's packages, checking SHA-256
    bundle --fork DIR --out DIR                 the code bundle a runtime installs: this repository's HEAD and the
                                                fork's agent/ at the pinned commit
"""
import argparse
import fcntl
import io
import json
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

from .. import runfiles as rf
from .. import versions
from . import ledger as L
from .control import Config, Controller
from .tools import ControlError, Drive


def cmd_run(a):
    return Controller(Config.load(a.config)).run()


def cmd_submit(a):
    c = Controller(Config.load(a.config))
    print(c.submit(json.loads(Path(a.task).read_text())))


def cmd_cancel(a):
    c = Controller(Config.load(a.config))
    q = c.queue()
    with open(c.dir / "control.lock", "a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            running = False
        except BlockingIOError:
            running = True
    for i, (p, t) in enumerate(q):
        if t["name"] == a.name:
            if i == 0 and running:
                raise SystemExit(f"{a.name} is running: use stop")
            p.unlink()
            print(f"cancelled {a.name}")
            return 0
    raise SystemExit(f"no queued task {a.name}")


def cmd_status(a):
    cfg = Config.load(a.config)
    c = Controller(cfg)
    data = c.ledger.read()
    out = {"controller": cfg.name, "account": cfg.account, "policy": cfg.policy, "halted": c.state["halted"],
           "session": c.state["session"], "losses": c.state["losses"],
           "queue": [t["name"] for _, t in c.queue()],
           "pools": L.summary(data, c.ledger.caps(), time.time(), cfg.rate_guess)["pools"]}
    print(json.dumps(out, indent=1))


def cmd_stop(a):
    c = Controller(Config.load(a.config))
    (c.dir / "stop-requested").touch()
    print("stop requested")


def cmd_plan(a):
    if len(a.cu) > 2:
        raise ControlError('plan accepts one or two CU limits')
    plan = Controller(Config.load(a.config)).plan(*a.cu)
    print(json.dumps(plan, indent=1))
    return int(plan['mode'] == 'blocked')


def cmd_resume(a):
    Controller(Config.load(a.config)).resume()
    print("resumed: start the controller again")


def cmd_ledger(a):
    cfg = Config.load(a.config)
    c = Controller(cfg)
    print(json.dumps(L.summary(c.ledger.read(), c.ledger.caps(), time.time(), cfg.rate_guess), indent=1))


def cmd_archive_put(a):
    drive = Drive(a.rclone, a.drive)
    with tempfile.TemporaryDirectory() as tmp:
        manifest = json.loads(drive.read("archive/manifest.json") or "{}")
        for f in map(Path, a.files):
            key = f"{a.dir.strip('/')}/{f.name}" if a.dir else f.name
            sha = rf.sha256_file(f)
            if manifest.get(key, {}).get("sha256") not in (None, sha):
                raise SystemExit(f"archive/{key} holds another file ({manifest[key]['sha256']})")
            drive.copy_file(f, f"archive/{key}")
            got = drive.sha256(f"archive/{key}").get(f.name)
            if got != sha:
                raise SystemExit(f"archive/{key} on Drive has SHA-256 {got}, the file {sha}")
            manifest[key] = {"sha256": sha, "bytes": f.stat().st_size, "note": a.note or ""}
            print(f"{sha}  archive/{key}")
        drive.write_text("archive/manifest.json", json.dumps(manifest, indent=1, sort_keys=True) + "\n",
                         Path(tmp) / "manifest.json")


def cmd_archive_get(a):
    cfg = Config.load(a.config)
    drive = Drive(cfg.rclone, cfg.drive)
    remote = json.loads(drive.read("archive/manifest.json") or "{}")
    cfg.packages.mkdir(parents=True, exist_ok=True)
    local_path = cfg.packages / "manifest.json"
    local = json.loads(local_path.read_text()) if local_path.exists() else {}
    for name in a.names:
        if name not in remote:
            raise SystemExit(f"{name} is not in the archive")
        sha, dest = remote[name]["sha256"], cfg.packages / name
        if not (dest.exists() and rf.sha256_file(dest) == sha):
            dest.parent.mkdir(parents=True, exist_ok=True)
            drive.fetch_file(f"archive/{name}", dest)
            if rf.sha256_file(dest) != sha:
                dest.unlink()
                raise SystemExit(f"{name}: the fetched file's SHA-256 differs from the archive's")
        local[name] = remote[name]
        print(f"{sha}  {dest}")
    rf.write_json_atomic(local_path, local)


def _git(*args, cwd):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True).stdout


def cmd_bundle(a):
    repo = Path(_git("rev-parse", "--show-toplevel", cwd=Path.cwd()).decode().strip())
    commit = _git("rev-parse", "HEAD", cwd=repo).decode().strip()
    if _git("status", "--porcelain", "--untracked-files=no", cwd=repo).strip():
        raise SystemExit("the working tree has uncommitted changes: the bundle holds HEAD only; commit first")
    fork = Path(a.fork).resolve()
    if _git("rev-parse", f"{versions.FORK_COMMIT}^{{commit}}", cwd=fork).decode().strip() != versions.FORK_COMMIT:
        raise SystemExit(f"{fork} lacks the pinned fork commit {versions.FORK_COMMIT}")
    out = Path(a.out) / f"jimbomind-{commit[:12]}.tar.gz"
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for data in (_git("archive", "--prefix=jimbomind/", commit, cwd=repo),
                     _git("archive", versions.FORK_COMMIT, "agent", "LICENSE", cwd=fork)):
            with tarfile.open(fileobj=io.BytesIO(data)) as t:
                t.extractall(tmp, filter="data")
        (tmp / "LICENSE").rename(tmp / "agent" / "LICENSE")
        (tmp / "BUNDLE.json").write_text(json.dumps({"jimbomind_commit": commit, "fork": versions.FORK_REPO,
                                                     "fork_commit": versions.FORK_COMMIT}, indent=1) + "\n")
        with tarfile.open(out, "w:gz") as t:
            for name in ("BUNDLE.json", "jimbomind", "agent"):
                t.add(tmp / name, arcname=name)
    print(f"{rf.sha256_file(out)}  {out}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python3 -m jimbomind.colab", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("run", cmd_run), ("status", cmd_status), ("stop", cmd_stop), ("resume", cmd_resume),
                     ("ledger", cmd_ledger)):
        p = sub.add_parser(name)
        p.add_argument("--config", required=True)
        p.set_defaults(fn=fn)
    p = sub.add_parser('plan')
    p.add_argument('cu', nargs='+', type=float)
    p.add_argument('--config', required=True)
    p.set_defaults(fn=cmd_plan)
    p = sub.add_parser("submit")
    p.add_argument("task")
    p.add_argument("--config", required=True)
    p.set_defaults(fn=cmd_submit)
    p = sub.add_parser("cancel")
    p.add_argument("name")
    p.add_argument("--config", required=True)
    p.set_defaults(fn=cmd_cancel)
    p = sub.add_parser("archive-put")
    p.add_argument("files", nargs="+")
    p.add_argument("--drive", required=True, help="the archive's Drive target, e.g. remote:JimboMind")
    p.add_argument("--rclone", default="rclone")
    p.add_argument("--note")
    p.add_argument("--dir", help="a subdirectory of archive/ (files of the same name, e.g. wheels of two commits)")
    p.set_defaults(fn=cmd_archive_put)
    p = sub.add_parser("archive-get")
    p.add_argument("names", nargs="+")
    p.add_argument("--config", required=True)
    p.set_defaults(fn=cmd_archive_get)
    p = sub.add_parser("bundle")
    p.add_argument("--fork", required=True, help="a checkout of the fork holding the pinned commit")
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_bundle)
    a = ap.parse_args(argv)
    try:
        sys.exit(a.fn(a) or 0)
    except ControlError as e:
        raise SystemExit(str(e))


if __name__ == "__main__":
    main()
