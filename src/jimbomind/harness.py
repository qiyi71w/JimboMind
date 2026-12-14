"""The evaluation harness: plays openings with an agent running in a separate process and records each game.

The harness owns the environments and the judge. The agent process (`jimbomind.protocol`) receives only network
observations and legal actions, plus a per-game seed for its own random numbers derived from the evaluation salt and
the opening's sequence number; it starts in an empty temporary directory with an allow-listed environment and no
argument besides those of its command.

Games run `batch` at a time; each step sends the decisions of every running game in one message. A game ends when the
judge sees the win (evaluation stops at the win), when the environment ends it, or on a fault:

- agent fault (an illegal action, the agent process failing or timing out, or reaching the action limit without the
  game ending): a loss, not replayed;
- environment fault (the simulator raising): the opening is replayed from the start, at most twice; a third failure
  is a loss listed as an environment fault, with every failure message kept for the defect register.

A softlock (no legal action left) is an ordinary loss, not replayed.
"""
import hashlib
import hmac
import json
import os
import secrets
import subprocess
import sys
import tempfile
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import protocol, records
from .judge import JUDGE_VERSION, Judge
from .simenv import EvalSettings, SimEnv

RUN_FILE = "run.json"
RUN_FORMAT = "run-v1"
MAX_REPLAYS = 2
# The only variables the agent process inherits: what Python and CUDA need to start.
AGENT_ENV = ("PATH", "HOME", "LANG", "LC_ALL", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES", "PYTHONPATH",
             "VIRTUAL_ENV", "TMPDIR")


class AgentFailure(Exception):
    """The agent process failed, closed its channel, sent a malformed reply or timed out."""


def agent_seed(salt: bytes, index: int) -> int:
    """The agent's random seed for the opening with sequence number `index`: HMAC-SHA256(salt, "agent/<index>")."""
    return int.from_bytes(hmac.new(salt, f"agent/{index}".encode(), hashlib.sha256).digest()[:8], "little")


def agent_command(checkpoint, device="auto", autocast="auto"):
    """The command of the pure-model agent process for an AnteZero 4475dad checkpoint."""
    return [sys.executable, "-m", "jimbomind.agent", "--checkpoint", str(Path(checkpoint).resolve()),
            "--device", device, "--autocast", autocast]


class AgentProcess:
    def __init__(self, cmd, hello_timeout=600.0, act_timeout=300.0):
        self.cmd, self.hello_timeout, self.act_timeout = list(cmd), hello_timeout, act_timeout
        self.proc = self.ch = self.hello = self._tmp = None

    def start(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="jimbomind-agent-")
        env = {k: os.environ[k] for k in AGENT_ENV if k in os.environ}
        self.proc = subprocess.Popen(self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=self._tmp.name,
                                     env=env, close_fds=True)
        # Writes wait under a deadline (Channel.send) instead of blocking on an agent that stopped reading.
        os.set_blocking(self.proc.stdin.fileno(), False)
        self.ch = protocol.Channel(self.proc.stdout.fileno(), self.proc.stdin.fileno())
        kind, body = self._recv(self.hello_timeout)
        if kind != protocol.HELLO:
            raise AgentFailure(f"expected HELLO from the agent, got {kind!r}")
        self.hello = json.loads(bytes(body))
        return self.hello

    def _recv(self, timeout):
        try:
            kind, body = self.ch.recv(timeout)
        except protocol.ProtocolError as e:
            raise AgentFailure(f"{e} (agent exit code {self.proc.poll()})") from e
        if kind == protocol.ERROR:
            raise AgentFailure(f"agent error: {bytes(body).decode(errors='replace')}")
        return kind, body

    def begin(self, slot, seed):
        try:
            protocol.send_begin(self.ch, slot, seed, timeout=self.act_timeout)
        except (OSError, protocol.ProtocolError) as e:
            raise AgentFailure(f"cannot write to the agent: {e}") from e

    def act(self, slots, obs, sel, mask, specs, hctx):
        try:
            protocol.send_act(self.ch, slots, obs, sel, mask, specs, hctx, timeout=self.act_timeout)
        except (OSError, protocol.ProtocolError) as e:
            raise AgentFailure(f"cannot write to the agent: {e}") from e
        kind, body = self._recv(self.act_timeout)
        if kind != protocol.REPLY:
            raise AgentFailure(f"expected REPLY from the agent, got {kind!r}")
        try:
            return protocol.decode_reply(body, len(slots))
        except protocol.ProtocolError as e:
            raise AgentFailure(str(e)) from e

    def close(self):
        if self.proc is None:
            return
        try:
            self.ch.send(protocol.QUIT, timeout=5.0)
            self.proc.stdin.close()
            self.proc.wait(10)
        except (OSError, protocol.ProtocolError, subprocess.TimeoutExpired):
            self.proc.kill()
            self.proc.wait()
        self.proc.stdout.close()
        self._tmp.cleanup()
        self.proc = None


@dataclass
class Game:
    opening: object
    env_faults: list = field(default_factory=list)   # messages of the failed attempts so far
    spent_decisions: int = 0                          # decisions of the failed attempts
    spent_seconds: float = 0.0                        # and their wall time
    judge: Judge = None
    actions: list = field(default_factory=list)
    t0: float = 0.0


def play_order(salt: bytes, openings):
    """The order games are started in: a permutation of the openings keyed by the evaluation salt, so the position
    of a game in the run tells nothing about which published opening it is."""
    return sorted(openings, key=lambda o: hmac.new(salt, f"order/{o.index}".encode(), hashlib.sha256).digest())


def _binding(panel, openings, settings, run_version, per_deck):
    ids = "\n".join(o.id for o in openings).encode()
    by_deck = {}
    for o in openings:
        by_deck[o.deck] = by_deck.get(o.deck, 0) + 1
    return {"run_format": RUN_FORMAT, "panel": {"name": panel.name, "sha256": panel.sha256},
            "openings": {"per_deck": per_deck, "count": len(openings), "by_deck": by_deck,
                         "ids_sha256": hashlib.sha256(ids).hexdigest()},
            "run_version": run_version, "action_layer": settings.action_layer(),
            "eval_settings": settings.eval_settings(), "judge": JUDGE_VERSION, "record_format": records.RECORD_FORMAT}


def _write_run(run_dir, run):
    (Path(run_dir) / RUN_FILE).write_text(json.dumps(run, indent=1) + "\n")


def _open_run(run_dir, binding, salt):
    """run.json: written on the first start; on a resume it must bind the same evaluation. Returns its content."""
    p = Path(run_dir) / RUN_FILE
    if p.exists():
        run = json.loads(p.read_text())
        diff = sorted(k for k in binding if run.get(k) != binding[k])
        if diff:
            raise SystemExit(f"{run_dir} holds another evaluation (differs in {', '.join(diff)}); use a new directory")
        if salt is not None and salt != run["salt"]:
            raise SystemExit(f"{run_dir} was started with another salt")
        return run
    run = {**binding, "salt": salt or secrets.token_hex(16), "agent": None}
    _write_run(run_dir, run)
    return run


def _check_agent(run_dir, run, hello):
    if run["agent"] is None:
        run["agent"] = hello["agent"]
        _write_run(run_dir, run)
    elif run["agent"] != hello["agent"]:
        raise SystemExit(f"{run_dir} was started with another agent (C4 identity differs); use a new directory")


def evaluate(run_dir, panel, openings, agent_cmd, settings: EvalSettings, run_version, *, per_deck=None, salt=None,
             batch=256, env_factory=SimEnv, hello_timeout=600.0, act_timeout=300.0, log=None):
    """Plays every opening of `openings` (from `panel`) without a record in `run_dir`, appending a record per game.
    The agent is started, and its identity checked against the run's, even when nothing is left to play. Returns the
    number of games recorded."""
    log = log or (lambda msg: print(msg, file=sys.stderr, flush=True))
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    run = _open_run(run_dir, _binding(panel, openings, settings, run_version, per_deck), salt)
    salt_b = bytes.fromhex(run["salt"])
    records.drop_partial_tail(run_dir)
    done = records.read(run_dir).by_id
    pending = deque(Game(o) for o in play_order(salt_b, openings) if o.id not in done)
    agent = AgentProcess(agent_cmd, hello_timeout, act_timeout)
    try:
        _check_agent(run_dir, run, agent.start())
        if not pending:
            log(f"{run_dir}: all {len(openings)} openings have a record")
            return 0
        return _play(run_dir, run, panel, pending, agent, settings, run_version, batch, env_factory, log)
    finally:
        agent.close()


_STOP = (KeyboardInterrupt, SystemExit)


def _play(run_dir, run, panel, pending, agent, settings, run_version, batch, env_factory, log):
    log(f"{run_dir}: {len(pending)} of {run['openings']['count']} openings to play")
    salt_b = bytes.fromhex(run["salt"])
    k = min(batch, len(pending))
    dims = env_factory.dims()
    obs = np.zeros((k, dims[0]), np.float32)
    sel = np.zeros((k, dims[1]), np.float32)
    mask = np.zeros((k, dims[2]), np.uint8)
    specs = np.zeros((k, dims[3], 3), np.int32)
    hctx = np.zeros((k, dims[4]), np.int32)
    rows = lambda s: (obs[s], sel[s], mask[s], specs[s], hctx[s])   # noqa: E731
    envs = [env_factory(settings) for _ in range(k)]
    slots = [None] * k
    played, t_start = 0, time.monotonic()

    def finish(s, ending, *, final_ante, won=False, softlock=False, fault=None):
        nonlocal played
        g = slots[s]
        slots[s] = None
        rec = {
            "record_format": records.RECORD_FORMAT,
            "opening": {"id": g.opening.id, "deck": g.opening.deck, "seed": g.opening.seed, "stake": 8,
                        "panel": panel.name, "index": g.opening.index},
            "won": won, "final_ante": final_ante, "judge": JUDGE_VERSION, "ending": ending, "softlock": softlock,
            "fault": fault, "replays": len(g.env_faults), "env_fault_messages": g.env_faults,
            "action_limit_exceeded": bool(fault and fault["kind"] == "action_limit"),
            "n_actions": len(g.actions), "actions": g.actions,
            # Pure model: one network forward per decision, outside any budget; the agent has no budgeted primitive.
            # `decisions` are the recorded game's; `all_attempts` adds those of attempts lost to environment faults.
            "compute": {"decisions": len(g.actions), "first_forwards": len(g.actions),
                        "budgeted": {"network_samples": 0, "simulator_calls": 0},
                        "all_attempts": {"decisions": g.spent_decisions + len(g.actions)}},
            "wall_seconds": round(g.spent_seconds + time.monotonic() - g.t0, 3),
            "agent": run["agent"], "gpu": agent.hello["device"] if agent.hello else None,
            "agent_seed": agent_seed(salt_b, g.opening.index),
            "run_version": run_version, "action_layer": settings.action_layer(),
            "eval_settings": settings.eval_settings(),
        }
        records.append(run_dir, rec)
        played += 1
        if played % 100 == 0:
            log(f"{played} games recorded ({time.monotonic() - t_start:.0f} s)")

    def env_fault(s, g, err, decided):
        """An attempt failed in the simulator (`decided`: after the agent chose an action): replay from the start, or
        record the loss after MAX_REPLAYS replays."""
        envs[s] = env_factory(settings)
        msg = f"{type(err).__name__}: {err}"
        if len(g.env_faults) < MAX_REPLAYS:
            slots[s] = None
            pending.appendleft(Game(g.opening, [*g.env_faults, msg], g.spent_decisions + len(g.actions) + decided,
                                    g.spent_seconds + time.monotonic() - g.t0))
        else:
            g.spent_decisions += decided
            finish(s, records.ENV_FAULT, final_ante=g.judge.ante if g.judge else 0,
                   fault={"class": "env", "kind": "simulator_error", "message": msg})

    while pending or any(slots):
        try:
            for s in range(k):
                while slots[s] is None and pending:
                    g = slots[s] = pending.popleft()
                    g.t0 = time.monotonic()
                    try:
                        g.judge = Judge(envs[s].reset(g.opening.deck, g.opening.seed, rows(s)))
                    except _STOP:
                        raise
                    except BaseException as e:   # noqa: BLE001 -- Rust panics arrive as PyO3's PanicException
                        env_fault(s, g, e, decided=False)
                        continue
                    agent.begin(s, agent_seed(salt_b, g.opening.index))
            live = [s for s in range(k) if slots[s] is not None]
            if not live:
                continue
            reply = agent.act(np.asarray(live), obs[live], sel[live], mask[live], specs[live], hctx[live])
        except AgentFailure as e:
            live = [s for s in range(k) if slots[s] is not None]
            log(f"agent failure: {e}; {len(live)} games in progress count as agent faults")
            for s in live:
                finish(s, records.AGENT_FAULT, final_ante=slots[s].judge.ante,
                       fault={"class": "agent", "kind": "agent_failure", "message": str(e)})
            agent.close()
            if pending:
                _check_agent(run_dir, run, agent.start())
            continue
        for s, row in zip(live, reply):
            g = slots[s]
            a = int(row[0])
            picks = []
            for p in row[1:]:
                if p < 0:
                    break
                picks.append(int(p))
            try:
                info = envs[s].step(a, picks, rows(s))
            except _STOP:
                raise
            except BaseException as e:   # noqa: BLE001 -- Rust panics arrive as PyO3's PanicException
                env_fault(s, g, e, decided=True)
                continue
            g.actions.append([a, *picks])
            ante = int(info["ante"])
            if info["illegal"]:
                finish(s, records.AGENT_FAULT, final_ante=ante,
                       fault={"class": "agent", "kind": "illegal_action", "message": f"action {[a, *picks]}"})
            elif g.judge.observe(ante, int(info["blinds"])):
                finish(s, records.WON, won=True, final_ante=ante)
            elif info["terminated"]:
                finish(s, records.LOST, final_ante=ante, softlock=bool(info["softlock"]))
            elif info["truncated"] or len(g.actions) >= settings.action_limit:
                finish(s, records.AGENT_FAULT, final_ante=ante,
                       fault={"class": "agent", "kind": "action_limit",
                              "message": f"not over after {len(g.actions)} actions"})
    log(f"{played} games recorded in {time.monotonic() - t_start:.0f} s")
    return played
