"""The vanilla side of an evaluation: a frozen agent plays on the vanilla game, run headless on Windows by
`jimbomind-parity bridge` (docs/parity.md), while this harness and the agent process run on the same machine
(WSL), exactly as in a simulator evaluation (`jimbomind.harness`).

Each game is one bridge server's game. At every decision point the bridge reads the vanilla state back into the
simulator (`load_state`) and sends what a wrapper started at that game writes for the agent (observation, selection
observation, legal mask, card-pick specs, hand context), the read-back's state dump and vanilla's legal action codes,
which the buttons of the vanilla interface allow. The harness projects the dump with the simulator-side projection
(`jimbomind.visible`, the operations the game allows taken from vanilla's legal codes), so the agent receives the same
three inputs as on the simulator and nothing else; the bridge and the game files stay on the harness's side of the
process boundary.

The bridge classifies what it sees (see `parity/src/bridge.rs`): an interface deviation stops the game with its
comparison unfinished (`harness.Unfinished`), rule deviations are kept in the record, and a failing vanilla command,
a simulator panic, a bridge that dies or does not answer in time is an environment fault, which the harness replays on
a new server.

Each record adds `vanilla`: the vanilla engine's own time for the game (starting the run and performing the commands;
not inference, not the read-back), the commands vanilla performed, the rule deviations, the interface deviation that
stopped the game if any, the decision points by kind, and a digest of the agent's inputs at each of them, which the
pairing with a simulator run compares (`jimbomind.pairing`).
"""
import base64
import hashlib
import json
import os
import select
import subprocess
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import versions, visible
from .harness import Unfinished
from .invariance import category
from .simenv import SimEnv

PROTOCOL = "vanilla-bridge-v1"
START_TIMEOUT = 120.0    # seconds for a new server to load the vanilla game and say hello
REPLY_TIMEOUT = 300.0    # seconds a reply may take before the bridge counts as stuck
# The bridge reads the game files from these variables, passed to the Windows process through WSLENV.
GAME_VARIABLES = ("BALATRO_LUA51", "BALATRO_SRC")


class BridgeFault(Exception):
    """An environment fault on the vanilla side: a command failed, the simulator panicked, or the bridge died, sent
    something malformed or did not answer in time."""


def input_digest(visible_state: bytes, rows) -> str:
    """A digest of what the agent receives at a decision point: the encoded visible state and the five arrays."""
    h = hashlib.sha256(visible_state)
    for a in rows:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:16]


@dataclass(frozen=True)
class BridgeConfig:
    exe: Path             # jimbomind-parity.exe, as a path this side can start
    lua51: str            # the frozen game copy's lua51.dll, as a Windows path
    scripts: str          # the extracted game scripts, as a Windows path
    inject: dict = field(default_factory=dict)   # {"wrong_action": k} or {"wrong_state": k}: fault injection


class Bridge:
    """One `jimbomind-parity bridge` process: JSON lines on its stdin and stdout."""

    def __init__(self, cfg: BridgeConfig):
        env = dict(os.environ, BALATRO_LUA51=cfg.lua51, BALATRO_SRC=cfg.scripts)
        wslenv = [v for v in env.get("WSLENV", "").split(":") if v]
        env["WSLENV"] = ":".join([*wslenv, *(v for v in GAME_VARIABLES if v not in wslenv)])
        exe = Path(cfg.exe).absolute()
        self.proc = subprocess.Popen([str(exe), "bridge"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     cwd=exe.parent, env=env)
        self._buf = b""
        try:
            hello = self._line(START_TIMEOUT)
        except BridgeFault:
            self.close()
            raise
        if hello.get("protocol") != PROTOCOL:
            self.close()
            raise BridgeFault(f"the bridge did not start: {hello}")
        self.identity = hello["identity"]

    def _line(self, timeout) -> dict:
        deadline = time.monotonic() + timeout
        fd = self.proc.stdout.fileno()
        while b"\n" not in self._buf:
            left = deadline - time.monotonic()
            if left <= 0 or not select.select([fd], [], [], left)[0]:
                raise BridgeFault(f"the bridge did not answer within {timeout:.0f} s")
            chunk = os.read(fd, 1 << 20)
            if not chunk:
                raise BridgeFault(f"the bridge exited (code {self.proc.poll()})")
            self._buf += chunk
        line, self._buf = self._buf.split(b"\n", 1)
        try:
            return json.loads(line)
        except json.JSONDecodeError as e:
            raise BridgeFault(f"the bridge sent a malformed line: {e}") from e

    def request(self, req: dict, timeout=REPLY_TIMEOUT) -> dict:
        try:
            self.proc.stdin.write(json.dumps(req).encode() + b"\n")
            self.proc.stdin.flush()
        except OSError as e:
            raise BridgeFault(f"cannot write to the bridge: {e}") from e
        return self._line(timeout)

    def close(self):
        if self.proc.poll() is None:
            try:
                self.proc.stdin.write(b'{"op":"quit"}\n')
                self.proc.stdin.close()
                self.proc.wait(10)
            except (OSError, subprocess.TimeoutExpired):
                self.proc.kill()
                self.proc.wait()
        self.proc.stdout.close()


def run_version(identity: dict) -> dict:
    """The run version a vanilla run binds: the vanilla game's files, the bridge build, and the simulator commit it
    reads states back into and encodes them with."""
    if identity["simulator"]["commit"] != versions.FORK_COMMIT:
        raise SystemExit(f"the bridge is built on simulator commit {identity['simulator']['commit']}, this harness on "
                         f"{versions.FORK_COMMIT}")
    return {"vanilla": identity["vanilla"], "bridge": identity["tool"],
            "simulator": {"source": identity["simulator"]["source"], "commit": identity["simulator"]["commit"]}}


class VanillaEnvs:
    """The harness's environment factory for vanilla games: every environment owns a bridge server, and their steps
    run in parallel. The server `identity()` starts is handed to the first environment."""
    concurrent_steps = True

    def __init__(self, cfg: BridgeConfig):
        self.cfg = cfg
        self._spare = None
        self._identity = None

    @staticmethod
    def dims():
        return SimEnv.dims()

    def identity(self) -> dict:
        if self._identity is None:
            self._spare = Bridge(self.cfg)
            self._identity = self._spare.identity
        return self._identity

    def server(self) -> Bridge:
        if self._spare is not None:
            b, self._spare = self._spare, None
            return b
        b = Bridge(self.cfg)
        if b.identity != self.identity():
            b.close()
            raise BridgeFault("a bridge server reports another build or game than the run's")
        return b

    def close(self):
        if self._spare is not None:
            self._spare.close()
            self._spare = None

    def __call__(self, settings):
        if settings.disable_softlocks:
            raise ValueError("vanilla games keep the game's own softlocks (disable_softlocks off)")
        return VanillaEnv(self, settings)


_ARRAYS = (("obs", np.float32), ("sel", np.float32), ("mask", np.uint8), ("specs", np.int32), ("hctx", np.int32))


class VanillaEnv:
    """The harness's environment interface (`reset`, `step`, `visible`) over a bridge server's games."""

    def __init__(self, envs: VanillaEnvs, settings):
        self._envs, self._settings = envs, settings
        self._bridge = None
        self._visible = None
        self._game = None

    def _ask(self, req) -> dict:
        try:
            if self._bridge is None:
                self._bridge = self._envs.server()
            reply = self._bridge.request(req)
        except BridgeFault:
            self.close()
            raise
        if not reply.get("ok"):
            self.close()
            f = reply.get("fault") or {}
            raise BridgeFault(f"{f.get('kind')}: {f.get('detail')}")
        return reply

    def _take(self, reply, rows):
        g = self._game
        g["time"], g["commands"], g["frame_offsets"] = reply["time"], reply["commands"], reply["frame_offsets"]
        g["history"].extend(reply["executed"])
        g["rule_deviations"].extend(reply["events"])
        stop = reply["stop"]
        if stop:
            g["stop"] = stop
            raise Unfinished(stop["kind"], f"{stop['kind']} at decision {stop['decision']}: {stop['detail']}")
        d = reply["decision"]
        self._visible = None
        if d is None or reply["illegal"]:   # the game is over, or ends as an agent fault: no new decision point
            return
        for dst, (key, dtype) in zip(rows, _ARRAYS):
            arr = np.frombuffer(base64.b64decode(d[key]), dtype=dtype)
            if arr.size != dst.size:
                self.close()
                raise BridgeFault(f"the bridge sent {arr.size} values of {key}, the agent reads {dst.size}")
            dst[...] = arr.reshape(dst.shape)
        state = json.loads(d["state"])
        self._visible = visible.encode(visible.project(state, d["legal"]))
        g["categories"][category(state) or "other"] += 1
        g["digests"].append(input_digest(self._visible, rows))

    def reset(self, deck: str, seed: str, rows) -> int:
        self._game = {"history": [f"start {seed} {deck} 8"], "rule_deviations": [], "stop": None,
                      "categories": Counter(), "digests": [], "time": {}, "commands": 0, "frame_offsets": 0}
        reply = self._ask({"op": "start", "deck": deck, "seed": seed, "reorder_mask": self._settings.reorder_mask,
                           "inject": self._envs.cfg.inject})
        self._take(reply, rows)
        return int(reply["ante"])

    def step(self, action: int, picks, rows) -> dict:
        reply = self._ask({"op": "step", "action": int(action), "picks": [int(p) for p in picks]})
        self._take(reply, rows)
        return {"ante": int(reply["ante"]), "blinds": int(reply["blinds"]), "terminated": reply["terminated"],
                "truncated": False, "illegal": reply["illegal"], "dead_end": reply["dead_end"],
                "softlock": reply["softlock"]}

    def visible(self) -> bytes:
        return self._visible

    def record_extra(self):
        """The record's `vanilla` field for the game just played (None if no game started)."""
        g, self._game = self._game, None
        if g is None:
            return None
        t = g["time"]
        return {"vanilla": {
            "engine_seconds": round(t.get("engine_s", 0.0), 6), "legal_seconds": round(t.get("legal_s", 0.0), 6),
            "bridge_seconds": round(t.get("bridge_s", 0.0), 6), "commands": g["commands"],
            "frame_offsets": g["frame_offsets"], "decisions": len(g["digests"]),
            "decision_categories": dict(g["categories"]), "rule_deviations": g["rule_deviations"],
            "interface_deviation": g["stop"], "input_digests": g["digests"], "history": g["history"]}}

    def close(self):
        if self._bridge is not None:
            self._bridge.close()
            self._bridge = None
