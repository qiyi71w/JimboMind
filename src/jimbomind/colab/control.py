"""The controller: runs the tasks of one Colab account's queue, one at a time on one runtime (C9 allows one task per
account at a time; the two accounts' controllers run side by side and share the CU ledger and caps). With `race` a
controller also requests runtimes on other controllers' accounts, keeps whichever is granted first, and runs its task
there.

For each task it holds a runtime of the task's GPU, prepares the environment from the archive (the code bundle and
the simulator wheel, both checked by SHA-256 at both ends; nothing is built on the runtime), puts back the run
directory from the server's mirror, and starts the training driver (`jimbomind.train`) or an evaluation. While it
runs, the controller polls it, pulls the run directory to the mirror (each new checkpoint, and every `sync_minutes`),
copies the mirror to Google Drive and checks every checkpoint's SHA-256 there, and removes old checkpoints only after
every milestone and declared checkpoint is on Drive with a matching hash. It charges the session's compute units to
the ledger and stops the training at the cap. A lost session is replaced and the run resumed from the mirror; two
sessions in a row without a new checkpoint stop the controller for the developer. An idle runtime is released.

Adapted from NeowMind's Colab controller (MIT License, Copyright (c) 2026 qiyi71w): the session, mirror and resume
mechanics; runs, directories and the Drive target are this project's own.
"""
import fcntl
import json
from decimal import Decimal
import math
import random
import re
import secrets
import shutil
import shlex
import threading
import time
from pathlib import Path

from .. import inference, records
from .. import runfiles as rf
from . import ledger as L
from .tools import AuthError, Colab, Connection, ControlError, Drive, RemoteError

ROOT = "/content/jm"
NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
SHA256 = re.compile(r"^[0-9a-f]{64}$")

DEFAULTS = {
    "policy": "release", "idle_release_minutes": 60.0, "lanes": 8, "grab_period_seconds": 55.0, "grab_hours": 3.0,
    "session_hours": 23.0, "sync_minutes": 10.0, "poll_seconds": 30.0, "usage_minutes": 5.0,
    "reconnect_seconds": 120.0, "stop_timeout_minutes": 40.0, "cap_margin_minutes": 10.0, "loss_limit": 2,
    "settle_seconds": 90.0, "upload_tries": 3, "upload_retry_seconds": 60.0, "rclone": "rclone", "python": "3.12",
    "torch": "torch==2.15.0+cu132", "race": [],
    "torch_index": "https://download.pytorch.org/whl/cu132",
    # Assumed hourly rates (CU) while a session's own is not measured yet: high on purpose, for the cap.
    "rate_guess": {"CPU": 0.2, "T4": 2.0, "L4": 2.5, "A100": 12.0, "G4": 12.0, "H100": 15.0, "default": 15.0},
}
REQUIRED = ("name", "account", "colab", "identity", "home", "drive")

TOOLS_SCRIPT = r"""
set -euo pipefail
root=$1
command -v rsync >/dev/null || { apt-get update -qq >/dev/null && apt-get install -y -qq rsync >/dev/null; }
mkdir -p "$root/pkgs" "$root/runs" "$root/task" "$root/inputs" "$root/env"
if command -v nvidia-smi >/dev/null; then
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader | head -1 |
    awk -F', ' '{print "gpu=" $1; print "gpu_driver=" $2; print "gpu_memory=" $3}'
  echo "cuda=$(nvidia-smi | grep -o 'CUDA Version: [0-9.]*' | awk '{print $3}')"
else
  echo gpu=
fi
echo "image=$(tr '\0' '\n' < /proc/1/environ 2>/dev/null | sed -n 's/^COLAB_RELEASE_TAG=//p')"
echo "cpus=$(nproc)"
echo "memory_kb=$(awk '/MemTotal/ {print $2}' /proc/meminfo)"
"""

HAS_SCRIPT = r"""
f=$1 h=$2
[ -f "$f" ] && echo "$h  $f" | sha256sum -c --status && echo present || echo missing
"""

CHECK_SCRIPT = r"""
f=$1 h=$2
echo "$h  $f" | sha256sum -c --status || { rm -f "$f"; echo "$f: SHA-256 differs from the archive's" >&2; exit 1; }
"""

SETUP_SCRIPT = r"""
set -euo pipefail
root=$1 envdir=$2 bundle=$3 wheel=$4 py=$5 torch=$6 index=$7
if [ ! -f "$envdir/.ready" ]; then
  rm -rf "$envdir"
  mkdir -p "$envdir"
  tar -xzf "$root/pkgs/$bundle" -C "$envdir"
  export PATH=$HOME/.local/bin:$PATH
  command -v uv >/dev/null || pip install -q uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null
  uv venv -q --python "$py" "$envdir/.venv"
  P=$envdir/.venv/bin/python
  uv pip install -q --python "$P" --index-strategy unsafe-best-match --extra-index-url "$index" \
    "$torch" numpy pyyaml zstandard
  # --no-sources: the fork's agent/ names antezero-sim as a uv workspace member; the wheel above stands in for it.
  uv pip install -q --python "$P" --no-deps --no-sources "$root/pkgs/$wheel" "$envdir/agent" "$envdir/jimbomind"
  touch "$envdir/.ready"
fi
"$envdir/.venv/bin/python" - <<'PY'
import platform, torch
print("python=" + platform.python_version())
print("torch=" + torch.__version__)
print("torch_cuda=" + str(torch.version.cuda))
print("cuda_available=" + str(torch.cuda.is_available()))
PY
"""

LAUNCH_SCRIPT = r"""
set -euo pipefail
root=$1 token=$2 log=$3
shift 3
t=$root/task
mkdir -p "$t"
rm -f "$t/exit" "$t/pid" "$t/runner"
printf '%s' "$token" > "$t/token.tmp"
mv "$t/token.tmp" "$t/token"
cat > "$t/run.sh" <<'EOF'
echo $$ > "$JM_TASK/runner"
"$@" >> "$JM_LOG" 2>&1 &
echo $! > "$JM_TASK/pid"
wait $!
echo $? > "$JM_TASK/exit.tmp"
mv "$JM_TASK/exit.tmp" "$JM_TASK/exit"
EOF
JM_TASK=$t JM_LOG=$log setsid nohup bash "$t/run.sh" "$@" </dev/null >/dev/null 2>&1 &
for _ in $(seq 300); do [ -s "$t/pid" ] && break; sleep 0.1; done
cat "$t/pid"
"""

POLL_SCRIPT = r"""
root=$1 run=$2 token=$3
t=$root/task d=$root/runs/$run
alive() { [ -s "$1" ] && kill -0 "$(cat "$1")" 2>/dev/null; }
if [ "$(cat "$t/token" 2>/dev/null)" != "$token" ]; then echo status=absent
elif [ -f "$t/exit" ]; then echo "status=exit $(cat "$t/exit")"
elif alive "$t/pid" || alive "$t/runner"; then echo status=running
elif [ -f "$t/exit" ]; then echo "status=exit $(cat "$t/exit")"
else echo status=vanished
fi
echo "checkpoints=$(cat "$d/checkpoints.jsonl" 2>/dev/null | wc -l)"
echo "segments=$(cat "$d/segments.jsonl" 2>/dev/null | wc -l)"
echo "records=$(cat "$d/records.jsonl" 2>/dev/null | wc -l)"
if command -v nvidia-smi >/dev/null; then
  echo "gpu_mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)"
fi
"""

EVAL_PACK_SCRIPT = r"""
set -eu
cd "$1"
"$2" -c 'from pathlib import Path; from jimbomind.train import pack_records; print(pack_records(Path.cwd()))'
"""

EVAL_READBACK_SCRIPT = r"""
set -eu
cd "$1"
"$2" - <<'PY'
from hashlib import sha256
from pathlib import Path
import zstandard

packed = Path("records.jsonl.zst").read_bytes()
print(sha256(zstandard.ZstdDecompressor().decompress(packed, allow_extra_data=False)).hexdigest())
print(sha256(packed).hexdigest())
PY
"""

EVAL_UNPACK_SCRIPT = r"""
set -eu
cd "$1"
"$2" -c 'import zstandard, sys; zstandard.ZstdDecompressor().copy_stream(sys.stdin.buffer, sys.stdout.buffer)' \
  < records.jsonl.zst > records.jsonl.tmp
mv records.jsonl.tmp records.jsonl
"""

# What the Drive copy of a run leaves out: the resume pointer and its link (the kept copy under ckpts/ is the same
# checkpoint), a stop request, and an evaluation's raw records until they are packed.
DRIVE_EXCLUDES = ("/ckpt.pt", "/last.pt", "/STOP", "/evals/*/records.jsonl")
# The mirror leaves out temporary files and the trainer's resume pointer and its link (ckpt.pt, last.pt: hard links
# to the newest kept copy, which is mirrored). Files are pulled one by one, without hard links: rsync -H links a
# name to the wrong content when the runtime's link groups change between pulls.
PULL_EXCLUDES = ("*.tmp", ".*.tmp", "/last.pt", "/ckpt.pt")


def log(message: str) -> None:
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}", flush=True)


def _kv(text: str) -> dict:
    out = {}
    for line in text.splitlines():
        k, sep, v = line.partition("=")
        if sep:
            out[k.strip()] = v.strip()
    return out


class Config:
    def __init__(self, data: dict, base: Path):
        missing = [k for k in REQUIRED if k not in data]
        if missing:
            raise ControlError(f"config: missing {', '.join(missing)}")
        merged = {**DEFAULTS, **data}
        merged["rate_guess"] = {**DEFAULTS["rate_guess"], **data.get("rate_guess", {})}
        for k, v in merged.items():
            setattr(self, k, v)
        if not NAME.match(self.name):
            raise ControlError(f"config: name {self.name!r} cannot name a directory")
        if self.policy not in ("release", "hold"):
            raise ControlError("config: policy is release or hold")
        self.home = (base / self.home).resolve()
        self.identity = str((base / self.identity).resolve())
        if not (isinstance(self.race, list) and all(isinstance(p, str) for p in self.race)):
            raise ControlError("config: race lists other controllers' config files")
        self.race = [str((base / p).resolve()) for p in self.race]

    @classmethod
    def load(cls, path) -> "Config":
        path = Path(path).resolve()
        return cls(json.loads(path.read_text()), path.parent)

    @property
    def control(self) -> Path:
        return self.home / "controllers" / self.name

    @property
    def packages(self) -> Path:
        return self.home / "packages"


def _quote(cu):
    if type(cu) not in (float, int) or not 0 < cu < math.inf:
        raise ControlError('expected a positive, finite CU limit (cap_cu)')
    return cu


def _available(usage):
    if (usage is None or usage.assignments != 0 or usage.rate != 0 or usage.balance is None
            or not 0 < usage.balance < math.inf):
        return 0
    return usage.balance


def check_task(task: dict, packages: dict) -> dict:
    """Validates a task description against the archive's packages; returns it."""
    def bad(msg):
        raise ControlError(f"task {task.get('name')!r}: {msg}")

    for k in ("name", "run"):
        if not isinstance(task.get(k), str) or not NAME.match(task[k]):
            bad(f"{k} must name a directory")
    kind = task.get("kind")
    if kind not in ("train", "eval"):
        bad("kind is train or eval")
    for k in ("bundle", "wheel"):
        if task.get(k) not in packages:
            bad(f"{k} {task.get(k)!r} is not in the archive")
    if task.get("cap_pool") is None and task.get("cap_cu") is None:
        bad("needs a cap_pool or a cap_cu")
    if kind == "train":
        t = task.get("train") or {}
        if not isinstance(t.get("config"), str) or not isinstance(t.get("target_updates"), int):
            bad("train needs config and an integer target_updates")
        src = task.get("source")
        if src is not None and not (isinstance(src, dict) and isinstance(src.get("run"), str)
                                    and NAME.match(src["run"]) and src["run"] != task["run"]
                                    and isinstance(src.get("update"), int)):
            bad("source names another run and the update of its checkpoint to start from")
        try:
            sched = rf.Schedule.from_spec(t)
            if sched.eval_source and src is None:
                raise ValueError("eval.source evaluates a source checkpoint, and the task has no source")
            sched.check_start(src["update"] if src else 0, src is not None)
        except (ValueError, TypeError) as e:
            bad(str(e))
    else:
        e = task.get("eval") or {}
        if e.get("checkpoint") not in packages:
            bad("eval needs a checkpoint from the archive")
        mask = e.get("reorder_mask", False)
        if not isinstance(mask, bool):
            bad("eval reorder_mask must be a boolean")
        if "inference" in e:
            try:
                cfg = e["inference"]
                if not isinstance(cfg, dict) or cfg.get("reorder_mask", mask) is not mask:
                    bad("eval inference must be an object with reorder_mask omitted or matching the task")
                inference.normalize({**cfg, "reorder_mask": mask})
            except (inference.ConfigError, TypeError) as err:
                bad(f"eval inference: {err}")
        if "salt" in e and not (isinstance(e["salt"], str) and re.fullmatch(r"(?:[0-9a-f]{2})+", e["salt"])):
            bad("eval salt must be hex")
        for k in ("per_deck", "batch", "workers"):
            if k in e and e[k] is not None and not (isinstance(e[k], int) and e[k] > 0):
                bad(f"eval {k} must be a positive integer")
    if task.get('cap_cu') is not None:
        _quote(task['cap_cu'])
    it = task.get("interrupt")
    if it is not None and not (isinstance(it, dict) and (isinstance(it.get("after_update"), int)
                                                       or isinstance(it.get("after_records"), int))):
        bad("interrupt needs after_update (train) or after_records (eval)")
    return task


def _load_json(path: Path, default):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return default


def _save_json(path: Path, data) -> None:
    rf.write_json_atomic(path, data)


class Controller:
    def __init__(self, cfg: Config, *, colab=None, drive=None, sleep=time.sleep, clock=time.time, race_colabs=None):
        self.cfg = cfg
        self.dir = cfg.control
        for sub in ("queue", "done", "ssh", "sessions"):
            (self.dir / sub).mkdir(parents=True, exist_ok=True)
        self.colab = colab or Colab(cfg.colab)
        # Each account a grab requests on (the own one, then those of `race`): its colab CLI and the wrapper's path.
        others = [Config.load(p) for p in cfg.race]
        configs = [cfg, *others]
        wrappers = {Path(shutil.which(o.colab) or o.colab).resolve() for o in configs}
        if (any(o.home != cfg.home for o in others) or len({o.account for o in configs}) != len(configs)
                or len({o.control.resolve() for o in configs}) != len(configs) or len(wrappers) != len(configs)):
            raise ControlError('race requires distinct controllers, accounts and wrappers sharing one home')
        self.colabs = {cfg.account: self.colab,
                       **{o.account: (race_colabs or {}).get(o.account) or Colab(o.colab) for o in others}}
        self.wrappers = {cfg.account: cfg.colab, **{o.account: o.colab for o in others}}
        self.drive = drive or Drive(cfg.rclone, cfg.drive)
        self.ledger = L.Ledger(cfg.home / "ledger")
        self.sleep, self.clock = sleep, clock
        self.state_path = self.dir / "state.json"
        self.conn = None
        self._load_state()

    def _load_state(self):
        self.state = _load_json(self.state_path, {})
        self.state.setdefault("session", None)
        self.state.setdefault("halted", None)
        self.state.setdefault("losses", {"run": None, "count": 0})
        self.state.setdefault("environment", None)

    # ---- state ------------------------------------------------------------------------------------------------------

    def save(self):
        _save_json(self.state_path, self.state)

    def halt(self, reason: str) -> int:
        log(f"HALT: {reason}")
        self.state["halted"] = reason
        self.save()
        return 1

    def packages(self) -> dict:
        return _load_json(self.cfg.packages / "manifest.json", {})

    def queue(self) -> list:
        out = []
        for p in sorted((self.dir / "queue").glob("*.json")):
            try:
                out.append((p, json.loads(p.read_text())))
            except (OSError, json.JSONDecodeError):
                continue
        return out

    def submit(self, task: dict) -> Path:
        check_task(task, self.packages())
        if len(self.colabs) > 1:
            _quote(task.get('cap_cu'))
        names = {t["name"] for _, t in self.queue()} | {p.stem for p in (self.dir / "done").glob("*.json")}
        if task["name"] in names:
            raise ControlError(f"a task named {task['name']} is queued or done already")
        seq = max([int(p.name.split("-", 1)[0]) for p, _ in self.queue()] + [0]) + 1
        p = self.dir / "queue" / f"{seq:04d}-{task['name']}.json"
        _save_json(p, task)
        return p

    def run_dir(self, task) -> Path:
        d = self.cfg.home / "runs" / task["run"]
        (d / "mirror").mkdir(parents=True, exist_ok=True)
        (d / "logs").mkdir(exist_ok=True)
        return d

    def source_checkpoint(self, task):
        """({run, update, sha256}, path) of the checkpoint a training starts from: the kept copy of that update on
        this server's mirror of its source run, checked against the source run's record of it; None for a training
        from scratch."""
        src = task.get("source")
        if not src:
            return None
        mirror = self.cfg.home / "runs" / src["run"] / "mirror"
        name = rf.kept_name(int(src["update"]))
        entry = rf.latest_by_update(rf.read_jsonl(mirror / rf.CHECKPOINTS)).get(int(src["update"]))
        if entry is None or entry.get("file") != name or not (mirror / name).is_file():
            raise ControlError(f"no checkpoint of update {src['update']} of run {src['run']} on this server's mirror")
        if rf.sha256_file(mirror / name) != entry["sha256"]:
            raise ControlError(f"{mirror / name}: SHA-256 differs from the source run's record of it")
        return {"run": src["run"], "update": int(src["update"]), "sha256": entry["sha256"]}, mirror / name

    def results(self, task) -> dict:
        return _load_json(self.run_dir(task) / "results.json", {"task": task["name"], "kind": task["kind"],
                                                                 "gpu": task.get("gpu"), "events": []})

    def save_results(self, task, res) -> None:
        _save_json(self.run_dir(task) / "results.json", res)

    def event(self, task, what: str, **data) -> None:
        res = self.results(task)
        res["events"].append({"time": round(self.clock(), 1), "what": what, **data})
        self.save_results(task, res)
        log(f"{task['name']}: {what} {json.dumps(data) if data else ''}")

    # ---- the loop ---------------------------------------------------------------------------------------------------

    def resume(self):
        with open(self.dir / "control.lock", "a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as e:
                raise ControlError(f"controller {self.cfg.name} is running") from e
            self._load_state()
            self.state["halted"] = None
            self.state["losses"] = {"run": None, "count": 0}
            self.save()
            (self.dir / "stop-requested").unlink(missing_ok=True)

    def run(self) -> int:
        with open(self.dir / "control.lock", "a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                log(f"another controller {self.cfg.name} is running")
                return 1
            self._load_state()
            if self.state["halted"]:
                log(f"halted: {self.state['halted']} (resume first)")
                return 1
            try:
                try:
                    self._recover_grab()
                finally:
                    self._release_extras()
                return self._loop()
            except ControlError as e:
                if self.state["session"]:
                    try:
                        self.release(f"halted: {e}")
                    except ControlError as again:
                        log(str(again))
                return self.halt(str(e))
            finally:
                if self.conn:
                    self.conn.close()

    def _loop(self) -> int:
        while True:
            q = self.queue()
            if (self.dir / "stop-requested").exists():
                (self.dir / "stop-requested").unlink()
                if self.state["session"]:
                    self.release("stop requested")
                return self.halt("stop requested")
            if not q:
                return self.idle()
            path, task = q[0]
            check_task(task, self.packages())
            if len(self.colabs) > 1:
                _quote(task.get('cap_cu'))
            outcome = self.do_task(task)
            if outcome == "done":
                path.rename(self.dir / "done" / f"{task['name']}.json")
                continue
            return 1

    def idle(self) -> int:
        """The queue is empty: release the runtime now (release), or after idle_release_minutes without a task."""
        if not self.state["session"]:
            log("queue empty, no runtime held")
            return 0
        if self.cfg.policy == "hold":
            since = self.clock()
            name = self.state["session"]["session"]
            log(f"queue empty: holding {name} for up to {self.cfg.idle_release_minutes:g} minutes")
            while self.clock() - since < self.cfg.idle_release_minutes * 60:
                self.sleep(self.cfg.poll_seconds)
                self.sample_usage()
                if self.queue() or (self.dir / "stop-requested").exists():
                    return self._loop()
                listed = self.colab_of().sessions()
                if listed is not None and name not in listed:
                    self.session_gone("lost while idle")
                    return 0
            self.release(f"idle {self.cfg.idle_release_minutes:g} minutes")
        else:
            self.release("idle")
        return 0

    def do_task(self, task) -> str:
        rd = self.run_dir(task)
        with open(rd / "run.lock", "a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                self.halt(f"run {task['run']} is held by another controller")
                return "halt"
            _save_json(rd / "task.json", task)
            try:
                src = self.source_checkpoint(task)
            except ControlError as e:
                self.halt(f"{task['name']}: {e}")
                return "halt"
            with self.ledger.locked() as data:
                r = data["runs"].setdefault(task["run"], {"measurement": bool(task.get("measurement")),
                                                          "source": src[0] if src else None})
                r.setdefault("tasks", [])
                if task["name"] not in r["tasks"]:
                    r["tasks"].append(task["name"])
            while True:
                if self.state["session"] and self.state["session"]["gpu"] != task.get("gpu"):
                    self.release("next task needs another GPU")
                if not self.state["session"]:
                    reason = self.cap_reached(task)
                    if reason:
                        self.halt(f"{task['name']}: cap: {reason}")
                        return "halt"
                    if not self.grab(task):
                        self.halt(f"no {task.get('gpu') or 'CPU'} runtime within {self.cfg.grab_hours:g} hours"
                                  if not (self.dir / "stop-requested").exists() else "stop requested")
                        return "halt"
                    if (self.dir / 'stop-requested').exists():
                        self.release('stop requested while grabbing')
                        self.halt('stop requested')
                        return 'halt'
                outcome, detail = self.on_session(task)
                self.event(task, f"session {outcome}", detail=detail)
                if outcome == "done":
                    self.finish_task(task)
                    return "done"
                if outcome == "switch":
                    self.release(detail)
                    continue
                if outcome == "lost":
                    if self.count_loss(task):
                        return "halt"
                    continue
                self.release(detail)
                self.finish_task(task, ended=outcome)
                self.halt(f"{task['name']}: {outcome}: {detail}")
                return "halt"

    # ---- sessions ---------------------------------------------------------------------------------------------------

    def colab_of(self, s=None):
        """The colab CLI of the account a session is on (the held one by default; the own account without one)."""
        s = s or self.state["session"]
        return self.colabs[s.get("account", self.cfg.account)] if s else self.colab

    def account_busy(self, account: str, data=None) -> bool:
        """C9: pending requests and unsettled sessions both hold the account. Legacy sessions without
        an account hold all accounts."""
        if data is None:
            data = self.ledger.read()
        if any(s.get("account") == account and "ended_at" not in s for s in data["sessions"]):
            return True
        for p in (self.cfg.home / "controllers").glob("*/state.json"):
            if p.parent == self.dir:
                continue
            state = _load_json(p, {})
            requests = state.get("grab", {}).get("requests", {})
            if any(r["account"] == account for r in requests.values()):
                return True
            s = state.get("session")
            if s and s.get("account", account) == account:
                return True
        return False

    def plan(self, first_cu, second_cu=None):
        """Plan one race or two independent tasks. No reservation or assignment request."""

        first = Decimal(str(_quote(first_cu)))
        second = None if second_cu is None else Decimal(str(_quote(second_cu)))
        free = {}
        pending = self.state.get('grab', {}).get('requests', {})
        for account, colab in self.colabs.items():
            if self.account_busy(account) or any(r['account'] == account for r in pending.values()):
                continue
            try:
                balance = _available(colab.usage())
            except (ControlError, OSError):
                continue
            if balance:
                free[account] = Decimal(str(balance))

        def result(mode, accounts):
            return dict(configured=len(self.colabs), available=len(free), lanes=self.cfg.lanes,
                        mode=mode, accounts=accounts)

        eligible = [a for a in free if free[a] >= first]
        if second is None:
            return result('race' if eligible else 'blocked', eligible)
        for a in eligible:
            for b in free:
                if b != a and free[b] >= second:
                    return result('parallel', [a, b])
        for a in eligible:
            if free[a] >= first + second:
                return result('serial', [a])
        return result('blocked', [])

    def _reserve_request(self, account, name, task):
        """Called under the lane lock. Publish the reservation before sampling the account or calling Colab.
        The same ledger lock serializes grant registration, so there is no gap when a request becomes a session."""
        with self.ledger.locked(write=False) as data:
            if self.account_busy(account, data):
                return False
            if reason := self._cap_reached(task, data):
                raise ControlError(f"{task['name']}: cap: {reason}")
            self.state["grab"]["requests"][name] = {"account": account}
            self.save()
            return True

    def sample_usage(self, s=None):
        s = s or self.state["session"]
        u = self.colab_of(s).usage()
        if u is not None and s:
            with self.ledger.locked() as data:
                try:
                    L.observe(L.find(data, s["session"]), u)
                except KeyError:
                    pass
        return u

    def grab(self, task) -> bool:
        """Staggered assignment requests in `lanes` lanes on each account (the own one and those of `race`) until
        one is granted; any other runtime this grab got is stopped. An account's lanes wait while another controller
        holds a runtime on it (C9). The session is entered in the ledger on the account that granted it, with that
        account's usage sampled just before its request."""
        if self.state.get("grab"):
            raise ControlError("resume and reconcile outstanding requests before grabbing")
        if task.get('cap_cu') is not None or len(self.colabs) > 1:
            _quote(task.get('cap_cu'))
        started = self.clock()
        while not self._race(task, started):
            # Reconciliation may rule out a grant after a transient error. Keep the original deadline.
            if self.clock() - started >= self.cfg.grab_hours * 3600 or (self.dir / "stop-requested").exists():
                return False
            if reason := self.cap_reached(task):
                raise ControlError(f"{task['name']}: cap: {reason}")
        return True

    def _race(self, task, started):
        gpu, high_mem = task.get("gpu"), bool(task.get("high_mem"))
        base = f"jimbomind-{self.cfg.name}-{secrets.token_hex(3)}"
        grants, finished, lock = {}, threading.Event(), threading.Lock()
        failures, errors = [], []
        period = self.cfg.grab_period_seconds
        pending = {}
        attempted = set()
        excluded = set()
        required = task.get('cap_cu')
        if required is not None:
            spent = L.spend(self.ledger.read(), self.clock(), self.cfg.rate_guess, task=task['name'])
            # Ledger shares use binary floats. Remove summation noise before comparing decimal CU.
            required = Decimal(str(required)) - Decimal(str(round(spent, 12)))
        self.state["grab"] = {"requests": pending,
                              "task": {k: task.get(k) for k in ("name", "run", "gpu", "cap_pool")}}

        def lane(account, n):
            colab = self.colabs[account]
            tag = "" if account == self.cfg.account else f"{account}-"
            if finished.wait((n - 1) * period / self.cfg.lanes):
                return
            attempt = 0
            while not finished.is_set():
                began = time.monotonic()
                name = f"{base}-{tag}{n}-{attempt + 1}"
                with lock:
                    if finished.is_set() or account in excluded:
                        return
                    try:
                        reserved = self._reserve_request(account, name, task)
                    except (ControlError, OSError) as e:
                        errors.append(ControlError(f"cannot reserve {account}: {e}"))
                        finished.set()
                        return
                if reserved:
                    attempt += 1
                    try:
                        try:
                            before = colab.usage()
                        except (ControlError, OSError):
                            if required is None:
                                raise
                            before = None
                        with lock:
                            if finished.is_set() or account in excluded or (self.dir / 'stop-requested').exists():
                                del pending[name]
                                self.save()
                                return
                            if required is not None and Decimal(str(_available(before))) < required:
                                del pending[name]
                                self.save()
                                excluded.add(account)
                                if len(excluded) == len(accounts):
                                    finished.set()
                                return
                            attempted.add(account)
                            pending[name].update(requested_at=self.clock(), before={
                                k: getattr(before, k, None) for k in ("balance", "rate", "assignments")})
                            self.save()
                        result, out = colab.new(name, gpu, high_mem)
                        # A nonzero CLI exit can mean a lost reply, even without a timeout. Do not
                        # keep retrying for hours while an unacknowledged runtime may be running.
                        if result == "busy":
                            listed = colab.sessions()
                            if listed is None:
                                finished.set()
                                return
                            if name in listed:
                                with lock:
                                    grants[account, name] = (pending[name]["before"], pending[name]["requested_at"])
                                    finished.set()
                                return
                            if not self._uncharged(pending[name], colab.usage()):
                                finished.set()
                                return
                    except (ControlError, OSError) as e:
                        with lock:
                            errors.append(ControlError(f"cannot request {name}: {e}"))
                            finished.set()
                        return
                    with lock:
                        if result == "ok":
                            grants[account, name] = (pending[name]["before"], self.clock())
                            finished.set()
                            return
                        del pending[name]
                        self.save()
                        failures.append(result)
                        if result == "auth":
                            errors.append(AuthError(f"Colab authorisation failed: {out.strip()[-300:]}"))
                            finished.set()
                            return
                rest = period - (time.monotonic() - began)
                if finished.wait(max(0.0, rest + random.uniform(0, period / 5))):
                    return

        accounts = list(self.colabs)
        log(f"grabbing a {gpu or 'CPU'} runtime ({base})"
            + (f" on {', '.join(accounts)}" if len(accounts) > 1 else ""))
        lanes = [threading.Thread(target=lane, args=(a, n), daemon=True)
                 for a in accounts for n in range(1, self.cfg.lanes + 1)]
        for t in lanes:
            t.start()
        while any(t.is_alive() for t in lanes):
            if self.clock() - started > self.cfg.grab_hours * 3600 or (self.dir / "stop-requested").exists():
                finished.set()
            self.sleep(1)
        # Even a timed-out request can have succeeded. Reconcile listings with every explicit grant before
        # propagating errors from another lane or account.
        live = set()
        checked = set()
        for a in accounts:
            if a not in attempted:
                continue
            try:
                for _ in range(5):
                    listed = self.colabs[a].sessions()
                    if listed is not None:
                        checked.add(a)
                        for name in listed:
                            if name.startswith(f"{base}-"):
                                live.add((a, name))
                                request = pending.get(name)
                                if request:
                                    grants.setdefault((a, name), (request["before"], request["requested_at"]))
                                else:
                                    grants.setdefault((a, name), (None, self.clock()))
                        break
                    self.sleep(10)
                else:
                    errors.append(ControlError(f"cannot list sessions after grabbing ({base}); check Colab"))
                    live.update(key for key in grants if key[0] == a)
            except (ControlError, OSError) as e:
                errors.append(ControlError(f"cannot list sessions after grabbing ({base}): {e}"))
        keep = self._register_grants(grants, live, task)
        errors.extend(self._finish_requests(checked))
        if keep:
            account, name = keep
            assigned = grants[keep][1]
            self.state["session"] = {"session": name, "account": account, "gpu": gpu, "assigned_at": assigned,
                                     "grab_seconds": round(assigned - started, 1), "grab_failures": len(failures),
                                     "prepared": [], "task_start": {}}
            self.save()
            self.sample_usage()
        self._release_extras()
        if errors:
            raise errors[0]
        if not keep and len(excluded) == len(accounts):
            raise ControlError('no idle account with sufficient verified CU')
        if not keep:
            return False
        log(f"holding {name}" + (f" on {account}" if len(accounts) > 1 else "")
            + f" after {assigned - started:.0f} s, {len(failures)} refusals")
        return True

    @staticmethod
    def _uncharged(request, usage):
        before = request.get("before") or {}
        return usage is not None and usage.balance is not None and before.get("balance") == usage.balance

    def _finish_requests(self, checked):
        """A listing only shows live runtimes. Keep an absent request if we cannot rule out a charge.
        A reservation without a request time was interrupted before the CLI could be called."""
        grab = self.state["grab"]
        recorded = {s["session"] for s in self.ledger.read()["sessions"]}
        samples, errors = {}, []
        for name, request in list(grab["requests"].items()):
            account = request["account"]
            if name not in recorded and "requested_at" in request:
                if account not in checked:
                    continue
                if account not in samples:
                    try:
                        samples[account] = self.colabs[account].usage()
                    except (ControlError, OSError) as e:
                        samples[account] = None
                        errors.append(ControlError(f"cannot sample {account}: {e}"))
                if not self._uncharged(request, samples[account]):
                    errors.append(ControlError(f"cannot verify cost of missing request {name} on {account}; "
                                               "check account usage before resuming"))
                    continue
            del grab["requests"][name]
        if not grab["requests"]:
            del self.state["grab"]
        self.save()
        return errors

    def _recover_grab(self):
        grab = self.state.get("grab")
        if not grab:
            return
        requests = grab["requests"]
        errors = []
        checked = set()
        for account in {r["account"] for r in requests.values() if "requested_at" in r}:
            if account not in self.colabs:
                errors.append(f"restore the account configuration to check {account}")
                continue
            try:
                listed = self.colabs[account].sessions()
            except (ControlError, OSError) as e:
                errors.append(f"cannot reconcile pending requests on {account}: {e}")
                continue
            if listed is None:
                errors.append(f"cannot reconcile pending requests on {account}")
                continue
            checked.add(account)
            grants = {(account, name): (requests[name]["before"], requests[name]["requested_at"])
                      for name in listed if name in requests and requests[name]["account"] == account}
            self._register_grants(grants, set(), grab["task"])
        errors.extend(map(str, self._finish_requests(checked)))
        if errors:
            raise ControlError("; ".join(errors))

    def _register_grants(self, grants, live, task):
        """Claim at most one free account and charge every grant under the same cross-controller lock."""
        keep = None
        with self.ledger.locked() as data:
            for (account, name), (before, assigned) in grants.items():
                # Recovery may follow a crash between the ledger commit and clearing the pending requests.
                if any(s["session"] == name for s in data["sessions"]):
                    continue
                if keep is None and (account, name) in live and not self.account_busy(account, data):
                    keep = account, name
                # Overlapping grants share the account balance. Neither can claim the entire drop.
                overlap = False
                for other in data["sessions"]:
                    if other.get("account") != account:
                        continue
                    if "ended_at" not in other:
                        other["others_seen"] = True
                        overlap = True
                    elif other["ended_at"] >= assigned:
                        # A pending request from before reservations can span a sibling's entire settled session.
                        overlap = True
                data["sessions"].append({
                    "session": name, "account": account, "controller": self.cfg.name, "gpu": task.get("gpu"),
                    "assigned_at": assigned, "others_seen": overlap,
                    "before": before or dict.fromkeys(("balance", "rate", "assignments")),
                    "tasks": [{"task": task["name"], "run": task["run"], "start": assigned, "pool": task.get("cap_pool")}],
                })
        return keep

    def _release_extras(self):
        """Unsettled grants other than the held session remain recoverable from the ledger across restarts."""
        held = (self.state["session"] or {}).get("session")
        errors = []
        for s in self.ledger.read()["sessions"]:
            if s.get("controller") != self.cfg.name or "ended_at" in s or s["session"] == held:
                continue
            if s.get("account", self.cfg.account) not in self.colabs:
                errors.append(ControlError(f"restore the account configuration to stop {s['session']}"))
                continue
            try:
                self.sample_usage(s)
                self._stop(s)
                self._settle(s, "extra grant")
            except ControlError as e:
                errors.append(e)
        if errors:
            raise ControlError("; ".join(map(str, errors)))

    def new_connection(self, session: str) -> Connection:
        return Connection(self.wrappers[(self.state["session"] or {}).get("account", self.cfg.account)],
                          self.cfg.identity, session, self.dir / "ssh" / f"{session[-24:]}.sock",
                          self.dir / "sessions" / session / "ssh.log")

    def connect(self) -> bool:
        """Opens the connection to the held runtime; False when the session is gone or no connection comes up
        within reconnect_seconds (the session counts as lost)."""
        s = self.state["session"]
        self.conn = self.conn or self.new_connection(s["session"])
        deadline, tries = time.monotonic() + self.cfg.reconnect_seconds, 0
        while time.monotonic() < deadline:
            listed = self.colab_of().sessions()
            if listed is not None and s["session"] not in listed:
                return False
            if listed is not None and self.conn.open(min(60.0, max(1.0, deadline - time.monotonic())),
                                                     force=tries > 0):
                return True
            tries += 1
            self.sleep(5)
        return False

    def release(self, reason: str) -> None:
        """Stops the held runtime, confirms it is gone, and fixes its charge from a usage sample taken after."""
        s = self.state["session"]
        if not s:
            return
        if self.conn:
            self.conn.close()
            self.conn = None
        self._stop(s)
        self.session_gone(reason)

    def _stop(self, s):
        for _ in range(5):
            self.colab_of(s).stop(s["session"])
            listed = self.colab_of(s).sessions()
            if listed is not None and s["session"] not in listed:
                break
            self.sleep(10)
        else:
            raise ControlError(f"{s['session']} did not stop: stop it in Colab, then resume")

    def session_gone(self, reason: str) -> None:
        self._settle(self.state["session"], reason)
        if self.conn:
            self.conn.close()
            self.conn = None
        self.state["session"] = None
        self.save()

    def _settle(self, s, reason):
        ended = self.clock()
        self.sleep(self.cfg.settle_seconds)   # let the account's balance and rate settle
        u = self.colab_of(s).usage()
        runs = []
        with self.ledger.locked() as data:
            try:
                e = L.find(data, s["session"])
                e["end_reason"] = reason
                e["ended_at"] = ended
                L.close(e, u, ended, self.cfg.rate_guess)
                runs = [t["run"] for t in e.get("tasks", [])]
                log(f"released {s['session']} ({reason}): {e['charge']} CU by {e['charge_method']}")
            except KeyError:
                pass
        self.refresh_lineage(runs)

    def refresh_lineage(self, runs) -> None:
        """Rewrites the lineage of the finished runs among `runs` (results.json and its Drive copy) once a session's
        charge is final. A run with a task under way (its run.lock held, on this account or the other) is left to
        that task, which writes its own lineage."""
        data = self.ledger.read()
        for run in dict.fromkeys(runs):
            rd = self.cfg.home / "runs" / run
            p = rd / "results.json"
            if not p.exists():
                continue
            with open(rd / "run.lock", "a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                res = _load_json(p, {})
                if "lineage" not in res:
                    continue
                res["lineage"] = L.lineage(data, run, self.clock(), self.cfg.rate_guess)
                _save_json(p, res)
            try:
                self.drive.copy_file(p, f"reports/{run}/results.json")
            except RemoteError as e:
                log(f"{run}: Drive: {e}")

    def count_loss(self, task) -> bool:
        """Records a lost session; True when the controller halts: `loss_limit` sessions in a row ended without a
        new checkpoint (or, for an evaluation, new records). The runtime is released (stopped, and confirmed gone)
        before another is requested: an unreachable runtime may still be held and billed."""
        lost_at = self.clock()
        s = self.state["session"]
        start = s["task_start"].get(task["name"], 0) if s else 0
        now_at = self.progress(task)
        if s:
            self.release("lost")
        losses = self.state["losses"]
        if losses["run"] != task["run"] or now_at > start:
            losses = {"run": task["run"], "count": 0}
        if now_at <= start:
            losses["count"] += 1
        self.state["losses"] = losses
        self.save()
        res = self.results(task)
        res.setdefault("pending_recovery", {"lost_at": lost_at, "segments": len(self.mirror_starts(task)),
                                            "records": now_at})
        self.save_results(task, res)
        self.event(task, "lost session", progress_before=start, progress_after=now_at,
                   sessions_without_progress=losses["count"])
        if losses["count"] >= self.cfg.loss_limit:
            self.halt(f"{losses['count']} sessions in a row without progress on {task['run']} "
                      f"(latest {'checkpoint update' if task['kind'] == 'train' else 'record count'} {now_at})")
            return True
        return False

    # ---- one task on the held session ------------------------------------------------------------------------------

    def progress(self, task) -> int:
        m = self.run_dir(task) / "mirror"
        if task["kind"] == "train":
            entries = rf.read_jsonl(m / rf.CHECKPOINTS)
            return max((int(e["update"]) for e in entries), default=0)
        if not (m / records.RECORDS).exists() and (m / "records.jsonl.zst").exists():
            return self.results(task)["records"]["count"]
        return len(rf.read_jsonl(m / "records.jsonl"))

    def mirror_starts(self, task) -> list:
        return [s for s in rf.read_jsonl(self.run_dir(task) / "mirror" / rf.SEGMENTS) if s.get("event") == "start"]

    def on_session(self, task) -> tuple:
        s = self.state["session"]
        # Progress counts from where this session found the run (for the lost-session rule).
        s["task_start"].setdefault(task["name"], self.progress(task))
        self.save()
        with self.ledger.locked() as data:   # the task is charged from here (the first one from the assignment)
            e = L.find(data, s["session"])
            if not any(t["task"] == task["name"] for t in e["tasks"]):
                e["tasks"].append({"task": task["name"], "run": task["run"], "start": self.clock(),
                                   "pool": task.get("cap_pool")})
        if not self.connect():
            return "lost", "no connection"
        try:
            token = s.get("launched", {}).get(task["name"])
            status = self.poll(task, token).get("status", "absent") if token else "absent"
            if status == "running" or status.startswith("exit"):
                log(f"{task['name']}: adopting the run already started on {s['session']}")
            else:
                reason = self.cap_reached(task)
                if reason:
                    return "cap", reason
                token = self.prepare_and_launch(task)
            return self.watch(task, token)
        except RemoteError as e:
            if self.conn and self.conn.alive():
                return "error", str(e)
            return "lost", str(e)

    def prepare_and_launch(self, task) -> str:
        s, c = self.state["session"], self.conn
        if not s["prepared"]:
            env = _kv(c.script(TOOLS_SCRIPT, ROOT, timeout=900))
            changed = None
            prev = self.state.get("environment")
            if prev:
                changed = {k: [prev.get(k), env.get(k)] for k in ("gpu", "gpu_driver", "cuda", "image")
                           if prev.get(k) != env.get(k)}
            s["environment"] = env
            self.event(task, "runtime", session=s["session"], environment=env, environment_changed=changed or None)
        pk = self.packages()
        names = [task["bundle"], task["wheel"]] + ([task["eval"]["checkpoint"]] if task["kind"] == "eval" else [])
        t_send = self.clock()
        for name in names:
            sha = pk[name]["sha256"]
            local = self.cfg.packages / name
            if rf.sha256_file(local) != sha:
                raise ControlError(f"packages/{name} differs from the archive's SHA-256: fetch it again")
            remote = f"{ROOT}/pkgs/{name}"
            if c.script(HAS_SCRIPT, remote, sha).strip() != "present":
                c.run(f"mkdir -p {shlex.quote(remote.rsplit('/', 1)[0])}")
                c.send(local, remote)
                c.script(CHECK_SCRIPT, remote, sha)
        t_setup = self.clock()
        envdir = self.env_dir(task)
        versions = self.setup_env(task, envdir)
        if versions.get("cuda_available") != "True" and task.get("gpu"):
            raise ControlError(f"torch sees no GPU on {s['session']}: {versions}")
        if s.get("environment") is not None:
            s["environment"].update(versions)
            self.state["environment"] = s["environment"]
        t_restore = self.clock()
        self.restore(task)
        token = secrets.token_hex(8)
        cmd = self.command(task, envdir)
        logname = f"{ROOT}/task/{task['name']}-{s['session'][-12:]}.log"
        c.script(LAUNCH_SCRIPT, ROOT, token, logname, *cmd)
        launched = self.clock()
        s.setdefault("launched", {})[task["name"]] = token
        if task["name"] not in s["prepared"]:
            s["prepared"].append(task["name"])
        self.save()
        self.event(task, "launched", session=s["session"], gpu=task.get("gpu"),
                   seconds_since_assigned=round(launched - s["assigned_at"], 1), grab_seconds=s["grab_seconds"],
                   send_seconds=round(t_setup - t_send, 1), setup_seconds=round(t_restore - t_setup, 1),
                   restore_seconds=round(launched - t_restore, 1), versions=versions)
        return token

    def env_dir(self, task) -> str:
        return f"{ROOT}/env/{self.packages()[task['bundle']]['sha256'][:16]}"

    def setup_env(self, task, envdir) -> dict:
        """Unpacks the bundle and installs the environment (once per bundle on a runtime); the versions it has."""
        return _kv(self.conn.script(SETUP_SCRIPT, ROOT, envdir, task["bundle"], task["wheel"], self.cfg.python,
                                    self.cfg.torch, self.cfg.torch_index, timeout=3600))

    def train_spec(self, task) -> dict:
        """The training driver's specification: the task's `train`, the run, and the source checkpoint if any."""
        spec = {**task["train"], "run": task["run"], "measurement": bool(task.get("measurement"))}
        src = self.source_checkpoint(task)
        return {**spec, "source": src[0]} if src else spec

    def command(self, task, envdir) -> list:
        """The task's command on the runtime: the training driver, or an evaluation of an archived checkpoint."""
        if task["kind"] == "train":
            self.conn.run(f"cat > {ROOT}/task/spec.json", input=json.dumps(self.train_spec(task)))
            return [f"{envdir}/.venv/bin/python", "-m", "jimbomind.train", "--spec", f"{ROOT}/task/spec.json",
                    "--runs", f"{ROOT}/runs", "--agent-dir", f"{envdir}/agent", "--sim-wheel",
                    f"{ROOT}/pkgs/{task['wheel']}"]
        ev = task["eval"]
        cmd = [f"{envdir}/.venv/bin/python", "-m", "jimbomind.cli", "eval", "--checkpoint",
               f"{ROOT}/pkgs/{ev['checkpoint']}", "--sim-wheel", f"{ROOT}/pkgs/{task['wheel']}", "--out",
               f"{ROOT}/runs/{task['run']}", "--batch", str(int(ev.get("batch", 256)))]
        if ev.get("per_deck"):
            cmd += ["--per-deck", str(int(ev["per_deck"]))]
        if ev.get("workers"):
            cmd += ["--workers", str(int(ev["workers"]))]
        if ev.get("reorder_mask"):
            cmd += ["--reorder-mask"]
        if ev.get("salt"):
            cmd += ["--salt", ev["salt"]]
        if "inference" in ev:
            path = f"{ROOT}/task/{task['run']}-inference.json"
            self.conn.run(f"cat > {path}", input=json.dumps(ev["inference"]))
            cmd += ["--inference", path]
        return cmd

    def restore(self, task) -> None:
        """Puts the server's mirror of the run back on a runtime that does not hold it yet. A training from a source
        checkpoint with no checkpoint of its own mirrored gets the source checkpoint as its ckpt.pt, checked on the
        runtime against the source run's record of it."""
        mirror = self.run_dir(task) / "mirror"
        marker = f"{ROOT}/task/restored-{task['run']}"
        if self.conn.run(f"[ -f {marker} ] && echo yes || echo no").strip() == "yes":
            return
        remote = f"{ROOT}/runs/{task['run']}"
        saved = []
        if any(mirror.iterdir()):
            self.conn.run(f"mkdir -p {remote}")
            self.conn.rsync(f"{mirror}/", self.conn.remote(f"{remote}/"))
            if (task["kind"] == "eval" and not (mirror / records.RECORDS).exists()
                    and (mirror / "records.jsonl.zst").exists()):
                # A controller can restart between saving the final result and retiring the queue entry.
                digest = self.results(task)["records"]["packed_sha256"]
                if rf.sha256_file(mirror / "records.jsonl.zst") != digest:
                    raise ControlError("evaluation archive differs from the verified result")
                self.conn.script(CHECK_SCRIPT, f"{remote}/records.jsonl.zst", digest)
                self.conn.script(EVAL_UNPACK_SCRIPT, remote, f"{self.env_dir(task)}/.venv/bin/python")
            saved = [e for e in rf.latest_by_update(rf.read_jsonl(mirror / rf.CHECKPOINTS)).values()
                     if (mirror / e["file"]).exists()]
            if saved:   # the trainer resumes from ckpt.pt: the newest checkpoint mirrored
                self.conn.run(f"ln -f {remote}/{saved[-1]['file']} {remote}/ckpt.pt")
            log(f"{task['name']}: restored the mirror ({self.progress(task)}) on the runtime")
        if not saved and task.get("source"):
            src, path = self.source_checkpoint(task)
            self.conn.run(f"mkdir -p {remote}")
            self.conn.send(path, f"{remote}/ckpt.pt")
            self.conn.script(CHECK_SCRIPT, f"{remote}/ckpt.pt", src["sha256"])
            log(f"{task['name']}: put the source checkpoint (run {src['run']}, update {src['update']}) in place")
        self.conn.run(f"touch {marker}")

    def poll(self, task, token) -> dict:
        return _kv(self.conn.script(POLL_SCRIPT, ROOT, task["run"], token, timeout=120))

    def cap_reached(self, task) -> str | None:
        """Why the task must not run on: its own spending, or its pool's (both accounts), plus the stop margin
        reaches the cap. The margin is `cap_margin_minutes` at the hourly rate of the runtime held (or about to be:
        the GPU's assumed rate) and, for the pool, of every other open session charged to it."""
        return self._cap_reached(task, self.ledger.read())

    def _cap_reached(self, task, data):
        now = self.clock()
        g = self.cfg.rate_guess
        s = self.state["session"]
        mine = s["session"] if s else None
        rate = float(g.get(task.get("gpu") or "CPU", g["default"]))
        if mine:
            try:
                rate = L.session_rate(L.find(data, mine), now, g)
            except KeyError:
                pass
        per = self.cfg.cap_margin_minutes / 60
        if task.get("cap_cu") is not None:
            spent = L.spend(data, now, g, task=task["name"])
            if spent + rate * per >= task["cap_cu"]:
                return f"task cap {task['cap_cu']} CU: {spent:.2f} spent, {rate * per:.2f} margin"
        pool = task.get("cap_pool")
        if pool is not None:
            caps = self.ledger.caps()
            if pool not in caps:
                return f"cap pool {pool} has no cap in caps.json"
            others = sum(L.session_rate(o, now, g) for o in data["sessions"]   # charging the pool now: last task's
                         if o["session"] != mine and o.get("charge") is None
                         and (o.get("tasks") or [{}])[-1].get("pool") == pool)
            spent = L.spend(data, now, g, pool=pool)
            margin = (rate + others) * per
            if spent + margin >= caps[pool]:
                return f"pool {pool} cap {caps[pool]} CU: {spent:.2f} spent, {margin:.2f} margin"
        return None

    def watch(self, task, token) -> tuple:
        s = self.state["session"]
        last_sync = last_usage = 0.0
        seen_ck = seen_seg = seen_rec = -1
        stop_reason, stop_sent = None, None
        gpu_mem_max = 0
        res = self.results(task)
        while True:
            now = self.clock()
            if now - last_usage >= self.cfg.usage_minutes * 60:
                self.sample_usage()
                last_usage = now
            try:
                st = self.poll(task, token)
            except RemoteError:
                if self.connect():
                    continue
                return "lost", "connection lost"
            if "gpu_mem" in st and st["gpu_mem"].isdigit():
                gpu_mem_max = max(gpu_mem_max, int(st["gpu_mem"]))
                if gpu_mem_max > res.get("gpu_mem_used_max_mib", 0):
                    res = self.results(task)
                    res["gpu_mem_used_max_mib"] = gpu_mem_max
                    self.save_results(task, res)
            status = st.get("status", "absent")
            if status in ("absent", "vanished"):
                self.sync(task)
                return "error", f"the task's process is {status}"
            if stop_reason is None and status == "running":
                if (self.dir / "stop-requested").exists():
                    stop_reason = "stop requested"
                elif now - s["assigned_at"] >= self.cfg.session_hours * 3600:
                    stop_reason = "session hours"
                else:
                    stop_reason = self.cap_reached(task)
                    if stop_reason:
                        stop_reason = f"cap: {stop_reason}"
                if stop_reason:
                    self.request_stop(task)
                    stop_sent = now
                    self.event(task, "stop requested", reason=stop_reason)
            elif stop_sent and status == "running" and now - stop_sent > self.cfg.stop_timeout_minutes * 60:
                self.conn.run(f"kill -TERM $(cat {ROOT}/task/pid) 2>/dev/null || true")
                stop_sent = now
            ck, seg, rec = int(st.get("checkpoints", 0)), int(st.get("segments", 0)), int(st.get("records", 0))
            if ck != seen_ck or seg != seen_seg or (task["kind"] == "eval" and rec != seen_rec) \
                    or now - last_sync >= self.cfg.sync_minutes * 60 or status != "running":
                self.sync(task)
                seen_ck, seen_seg, seen_rec, last_sync = ck, seg, rec, now
                self.note_recovery(task)
                drill = self.interrupt_due(task) if status == "running" and stop_reason is None else None
                if drill:
                    return drill
            if status.startswith("exit"):
                code = int(status.split()[1])
                final = code == 0 or (code == rf.EXIT_STOPPED and stop_reason not in (None, "session hours"))
                missing = self.confirm_drive(task) if final and task["kind"] == "train" else []
                unverified = f"kept checkpoints not verified on Drive: {', '.join(missing)}" if missing else ""
                if code == 0:
                    return ("error", unverified) if missing else ("done", "finished")
                if code == rf.EXIT_STOPPED and stop_reason:
                    detail = f"{stop_reason}; {unverified}" if missing else stop_reason
                    if stop_reason == "session hours":
                        return "switch", "session hours"
                    if stop_reason.startswith("cap"):
                        return "cap", detail
                    return "stopped", detail
                if code == rf.EXIT_STOPPED:
                    return "switch", "the driver stopped without a request"
                return "error", f"exit code {code}; see logs/"
            self.sleep(self.cfg.poll_seconds)

    def request_stop(self, task) -> None:
        if task["kind"] == "train":
            self.conn.run(f"touch {ROOT}/runs/{task['run']}/{rf.STOP}")
        else:
            self.conn.run(f"kill -TERM $(cat {ROOT}/task/pid) 2>/dev/null || true")

    def note_recovery(self, task) -> None:
        """After a lost session: the time from the loss to the driver's start on a new runtime (train), or to the
        first new record (eval)."""
        res = self.results(task)
        pend = res.get("pending_recovery")
        if not pend:
            return
        if task["kind"] == "train":
            starts = self.mirror_starts(task)
            if len(starts) <= pend["segments"]:
                return
            back = float(starts[-1]["time"])
            what = {"resumed_update": starts[-1]["update"], "next_seed": starts[-1]["next_seed"]}
        else:
            if self.progress(task) <= pend["records"]:
                return
            back = self.clock()
            what = {"records_before": pend["records"]}
        res.setdefault("recoveries", []).append({"lost_at": pend["lost_at"], "resumed_at": back,
                                                 "seconds": round(back - pend["lost_at"], 1), **what})
        del res["pending_recovery"]
        self.save_results(task, res)
        log(f"{task['name']}: recovered in {back - pend['lost_at']:.0f} s")

    def interrupt_due(self, task):
        """The controlled interruption: once the run has passed the given point and that is mirrored (and, for a
        training, its checkpoints are on Drive), the runtime is stopped without warning; the run must resume on a
        new one from the mirror."""
        it = task.get("interrupt")
        res = self.results(task)
        if not it or res.get("interrupt"):
            return None
        if task["kind"] == "train":
            p = self.progress(task)
            if p < it["after_update"]:
                return None
            tr = _load_json(self.run_dir(task) / "transfers.json", {})
            entries = rf.latest_by_update(rf.read_jsonl(self.run_dir(task) / "mirror" / rf.CHECKPOINTS))
            if tr.get("verified", {}).get(entries[p]["file"]) != entries[p]["sha256"]:
                return None
        else:
            p = self.progress(task)
            if p < it["after_records"]:
                return None
        s = self.state["session"]
        res["interrupt"] = {"at": self.clock(), "session": s["session"], "progress": p}
        self.save_results(task, res)
        self.event(task, "controlled interruption: stopping the runtime", progress=p)
        self.conn.close()
        self.conn = None
        self.colab_of(s).stop(s["session"])
        return "lost", "controlled interruption"

    # ---- mirror, Drive, retention -----------------------------------------------------------------------------------

    def sync(self, task) -> None:
        rd = self.run_dir(task)
        c = self.conn
        excl = [x for e in PULL_EXCLUDES for x in ("--exclude", e)]
        c.rsync("--delete", *excl, c.remote(f"{ROOT}/runs/{task['run']}/"), f"{rd / 'mirror'}/")
        c.rsync("--include", f"{task['name']}-*.log", "--exclude", "*", c.remote(f"{ROOT}/task/"), f"{rd / 'logs'}/")
        try:
            self.upload(task)
            if task["kind"] == "train":
                self.retain(task)
        except RemoteError as e:
            log(f"{task['name']}: Drive: {e} (trying again at the next sync)")
        if task["kind"] == "train":
            rows = rf.learning_curve(rd / "mirror")
            rf.write_curve_csv(rows, rd / "curve.csv")

    def unverified(self, task) -> list:
        """The kept checkpoints on the mirror without the SHA-256 the driver recorded on Drive."""
        rd = self.run_dir(task)
        verified = _load_json(rd / "transfers.json", {}).get("verified", {})
        return [e["file"] for e in rf.latest_by_update(rf.read_jsonl(rd / "mirror" / rf.CHECKPOINTS)).values()
                if (rd / "mirror" / e["file"]).exists() and verified.get(e["file"]) != e["sha256"]]

    def confirm_drive(self, task) -> list:
        """At the end of a training: checks every kept checkpoint on the mirror against Drive afresh (one checked
        earlier may have changed there), and uploads again up to `upload_tries` times, from the mirror with the
        runtime released (it has nothing left to do). Each pass checks them all, so a training completes only after
        one pass finds every one of them on Drive with its hash; the ones the last pass did not are returned."""
        rd = self.run_dir(task)
        missing = []
        for attempt in range(self.cfg.upload_tries + 1):
            if attempt:
                if self.state["session"]:
                    self.release("final Drive check")
                self.sleep(self.cfg.upload_retry_seconds)
            tr = _load_json(rd / "transfers.json", {})
            tr["verified"] = {}
            _save_json(rd / "transfers.json", tr)
            try:
                self.upload(task)
            except RemoteError as e:
                log(f"{task['name']}: Drive: {e}")
            missing = self.unverified(task)
            if not missing:
                break
        return missing

    def drive_run(self, task) -> str:
        return f"runs/{task['run']}"

    def upload(self, task) -> None:
        """Copies the mirror to Drive (rclone checks sizes and hashes), then checks the SHA-256 Drive reports for
        every checkpoint against the one the driver recorded."""
        rd = self.run_dir(task)
        self.drive.copy_tree(rd / "mirror", self.drive_run(task), DRIVE_EXCLUDES)
        if task["kind"] != "train":
            return
        tr = _load_json(rd / "transfers.json", {"verified": {}})
        entries = rf.latest_by_update(rf.read_jsonl(rd / "mirror" / rf.CHECKPOINTS))
        todo = {e["file"]: e["sha256"] for e in entries.values()
                if (rd / "mirror" / e["file"]).exists() and tr["verified"].get(e["file"]) != e["sha256"]}
        if todo:
            sums = self.drive.sha256(f"{self.drive_run(task)}/{rf.KEPT_DIR}")
            for f, sha in todo.items():
                got = sums.get(f.split("/", 1)[1])
                if got == sha:
                    tr["verified"][f] = sha
                else:
                    log(f"{task['name']}: {f} on Drive has SHA-256 {got}, the driver recorded {sha}")
            _save_json(rd / "transfers.json", tr)
        self.drive.copy_file(rd / "results.json", f"reports/{task['run']}/results.json")
        if (rd / "curve.csv").exists():
            self.drive.copy_file(rd / "curve.csv", f"reports/{task['run']}/curve.csv")

    def retain(self, task) -> None:
        """Removes kept checkpoints retention does not keep (the latest 3, milestones, declared and final ones stay),
        from the runtime, the mirror and Drive; only once every milestone, declared and final checkpoint saved so far
        is mirrored and on Drive with the SHA-256 the driver recorded."""
        rd = self.run_dir(task)
        m = rd / "mirror"
        entries = rf.read_jsonl(m / rf.CHECKPOINTS)
        present = [f"{rf.KEPT_DIR}/{p.name}" for p in (m / rf.KEPT_DIR).glob("*.pt")]
        drop = rf.prunable(entries, present)
        if not drop:
            return
        tr = _load_json(rd / "transfers.json", {"verified": {}})
        need = rf.must_mirror(entries)
        waiting = sorted(u for u, e in need.items() if tr["verified"].get(e["file"]) != e["sha256"])
        if waiting:
            log(f"{task['name']}: retention waits for updates {waiting} to be on Drive")
            return
        res = self.results(task)
        for p in drop:
            target = f"{ROOT}/runs/{task['run']}/{p}"
            self.conn.run(f"rm -f {shlex.quote(target)}")
            (m / p).unlink(missing_ok=True)
            try:
                self.drive.delete(f"{self.drive_run(task)}/{p}")
            except RemoteError:
                pass
            tr["verified"].pop(p, None)
            res.setdefault("prunes", []).append({"file": p, "time": round(self.clock(), 1),
                                                 "kept_verified": {need[u]["file"]: need[u]["sha256"]
                                                                   for u in sorted(need)}})
            log(f"{task['name']}: removed {p}; on Drive and checked: {sorted(need)}")
        _save_json(rd / "transfers.json", tr)
        self.save_results(task, res)

    # ---- the end of a task ------------------------------------------------------------------------------------------

    def archive_eval(self, task, mirror: Path) -> str:
        """Verify both copies against the runtime's checked archive before retiring either raw file."""
        remote = f"{ROOT}/runs/{task['run']}"
        packed = mirror / "records.jsonl.zst"
        dest = self.drive_run(task)
        try:
            python = f"{self.env_dir(task)}/.venv/bin/python"
            original = self.conn.script(EVAL_PACK_SCRIPT, remote, python, timeout=3600).strip()
            hashes = self.conn.script(EVAL_READBACK_SCRIPT, remote, python, timeout=3600).splitlines()
            self.conn.rsync("--checksum", self.conn.remote(f"{remote}/{packed.name}"), str(packed))
            digest = rf.sha256_file(packed)
            if original != rf.sha256_file(mirror / records.RECORDS) or hashes != [original, digest]:
                raise ControlError("evaluation records differ between runtime and mirror")
            self.upload(task)
            sums = self.drive.sha256(dest)
            if sums.get(packed.name) != digest:
                raise ControlError("evaluation archive not verified on Drive")
            if records.RECORDS in sums:
                self.drive.delete(f"{dest}/{records.RECORDS}")
            return digest
        except RemoteError as e:
            raise ControlError(f"could not archive evaluation records: {e}") from e

    def finish_task(self, task, ended="done") -> None:
        rd = self.run_dir(task)
        res = self.results(task)
        res["outcome"] = ended
        m = rd / "mirror"
        if task["kind"] == "train":
            cont = rf.check_continuity(m)
            res["continuity"] = {"ok": cont.ok, "updates": cont.updates, "problems": cont.problems}
            entries = rf.latest_by_update(rf.read_jsonl(m / rf.CHECKPOINTS))
            starts = self.mirror_starts(task)
            with self.ledger.locked() as data:
                r = data["runs"][task["run"]]
                r["start_steps"] = int(starts[0]["steps"]) if starts else 0
                r["end_steps"] = int(list(entries.values())[-1]["steps"]) if entries else 0
            if task.get("probe"):
                res["probe"] = probe_summary(m, int(task["probe"].get("warmup", 20)))
        elif ended != "done" and not (m / records.RECORDS).exists() and (m / "records.jsonl.zst").exists():
            # Setup failed before the first sync. The mirror still holds the last verified archive.
            if rf.sha256_file(m / "records.jsonl.zst") != res["records"]["packed_sha256"]:
                raise ControlError("evaluation archive differs from the verified result")
        else:
            recs = records.read(m)
            run = _load_json(m / "run.json", {})
            res["records"] = {"count": len(recs.by_id), "duplicates": recs.duplicates, "malformed": recs.malformed,
                              "expected": (run.get("openings") or {}).get("count")}
            if ended == "done":
                if not recs.by_id or len(recs.by_id) != res["records"]["expected"]:
                    raise ControlError("cannot archive incomplete evaluation records")
                res["records"]["packed_sha256"] = self.archive_eval(task, m)
        self.save_results(task, res)
        if task["kind"] == "eval" and ended == "done":
            (m / records.RECORDS).unlink()
        now = self.clock()
        res["lineage"] = L.lineage(self.ledger.read(), task["run"], now, self.cfg.rate_guess)
        self.save_results(task, res)
        try:
            self.drive.copy_file(rd / "results.json", f"reports/{task['run']}/results.json")
            if (rd / "curve.csv").exists():
                self.drive.copy_file(rd / "curve.csv", f"reports/{task['run']}/curve.csv")
        except RemoteError as e:
            log(f"{task['name']}: Drive: {e}")
        log(f"{task['name']}: {ended}; lineage {json.dumps(res['lineage'])}")


def probe_summary(mirror: Path, warmup: int) -> dict:
    """Throughput after the warm-up (environment steps per wall second, every update after `warmup` in the last
    segment), the mean rollout and learning seconds of those updates, and the peak GPU memory the driver saw."""
    prog = rf.progress_rows(mirror)
    last_seg = prog[-1]["segment"] if prog else None
    rows = [p for p in prog if p["segment"] == last_seg and p["update"] >= warmup]
    out = {"warmup_updates": warmup, "measured_updates": max(0, len(rows) - 1)}
    if len(rows) >= 2:
        a, b = rows[0], rows[-1]
        out["steps_per_second"] = round((b["steps"] - a["steps"]) / (b["time"] - a["time"]), 1)
        out["seconds_per_update"] = round((b["time"] - a["time"]) / (b["update"] - a["update"]), 3)
    try:
        logs = rf.log_rows((mirror / rf.LOG).read_text())
    except FileNotFoundError:
        logs = []
    sel = [r for r in logs if int(float(r["update"])) > warmup]
    for k in ("t_rollout", "t_learn"):
        vals = [float(r[k]) for r in sel if r.get(k) not in (None, "", "nan")]
        if vals:
            out[f"mean_{k}"] = round(sum(vals) / len(vals), 4)
    mems = [s.get("gpu_memory") for s in rf.read_jsonl(mirror / rf.SEGMENTS) if s.get("gpu_memory")]
    mems += [c.get("gpu_memory") for c in rf.read_jsonl(mirror / rf.CHECKPOINTS) if c.get("gpu_memory")]
    if mems:
        out["torch_allocated_peak_gib"] = round(max(m["allocated_peak"] for m in mems) / 2**30, 3)
        out["torch_reserved_peak_gib"] = round(max(m["reserved_peak"] for m in mems) / 2**30, 3)
    evals = rf.read_jsonl(mirror / rf.EVALS)
    if evals:
        out["evals"] = [{k: e.get(k) for k in ("update", "variant", "seconds", "games", "mean_actions",
                                                 "all_deck_win_rate")}
                        for e in evals]
    return out
