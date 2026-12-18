"""The evaluation harness: plays openings with an agent running in a separate process and records each game.

The harness owns the environments and the judge. The agent process (`jimbomind.protocol`) receives only the visible
state, network observation and legal actions of each decision, plus per game a seed for its own random numbers
derived from the evaluation salt and the opening's sequence number, and the game's computation budget (the agent's
declared budget, afresh for every game); it starts in an empty temporary directory with an allow-listed environment
and no argument besides those of its command. Each reply reports what the decisions used of the counting primitives
(`jimbomind.budget`): the record of a game sums it, counts the decisions whose wall time outside the primitives was
over the limit, and a game whose reported use goes over its budget ends as an agent fault.

Games run `batch` at a time; each step sends the decisions of every running game in one message, or one message per
decision (`per_decision`). A game ends when the judge sees the win (evaluation stops at the win), when the environment
ends it, or on a fault:

- agent fault (an illegal action, the agent process failing or timing out, reaching the action limit without the
  game ending, or reporting more use than the budget): a loss, not replayed;
- environment fault (the environment raising): the opening is replayed from the start, at most twice; a third failure
  is a loss listed as an environment fault, with every failure message kept for the defect register;
- interface deviation (an environment that mirrors another game, the vanilla bridge, raising `Unfinished`): the game
  stops, not replayed, recorded with its comparison unfinished.

A softlock (no legal action left) is an ordinary loss, not replayed.

With the reorder mask on, each game is followed by the mask's spot checks (`jimbomind.maskcheck`, from the
environment's `mask_check`), whose result goes into its record as `reorder_mask_check`.
"""
import hashlib
import hmac
import json
import multiprocessing
import os
import secrets
import signal
import subprocess
import sys
import tempfile
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import budget, protocol, records, visible
from .judge import JUDGE_VERSION, Judge
from .simenv import EvalSettings, SimEnv

RUN_FILE = "run.json"
RUN_FORMAT = "run-v2"
MAX_REPLAYS = 2
PER_DECISION = "per_decision"
# The only variables the agent process inherits: what Python and CUDA need to start.
AGENT_ENV = ("PATH", "HOME", "LANG", "LC_ALL", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES", "PYTHONPATH",
             "VIRTUAL_ENV", "TMPDIR")


class AgentFailure(Exception):
    """The agent process failed, closed its channel, sent a malformed reply or timed out."""


class Unfinished(Exception):
    """An interface deviation of the environment: what the agent was given, or what the game did, is not what the
    evaluated game holds. The game's comparison stays unfinished."""

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind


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

    def begin(self, slot, seed, units):
        try:
            protocol.send_begin(self.ch, slot, seed, units, timeout=self.act_timeout)
        except (OSError, protocol.ProtocolError) as e:
            raise AgentFailure(f"cannot write to the agent: {e}") from e

    def act(self, slots, obs, sel, mask, specs, hctx, visible_states):
        """(actions, usage) for the decisions of `slots`."""
        try:
            protocol.send_act(self.ch, slots, obs, sel, mask, specs, hctx, visible_states, timeout=self.act_timeout)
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
    spent_seconds: float = 0.0                        # and their wall time,
    spent_over_limit: int = 0                         # their decisions over the outside-primitive wall-time limit
    spent_max_outside: float = 0.0                    # and their longest time outside the primitives
    judge: Judge = None
    actions: list = field(default_factory=list)
    t0: float = 0.0
    decisions: int = 0                                # this attempt's decisions: the agent's replies
    usage: np.ndarray = field(default_factory=lambda: np.zeros(len(budget.USAGE)))   # this attempt's, summed
    over_limit: int = 0                               # decisions over the outside-primitive wall-time limit
    max_outside: float = 0.0


def agent_budget(identity) -> float:
    """The per-game budget (units) an agent identity declares; none declared is 0."""
    return float(identity.get("budget") or 0)


def compute_record(g: Game, units: float) -> dict:
    """The `compute` field of a game's record: its decisions and what they used of the counting primitives. A
    decision counts once the agent has replied, as its use does, whether or not its action was then taken."""
    u = dict(zip(budget.USAGE, g.usage.tolist()))
    return {"decisions": g.decisions, "first_forwards": int(u["first_forward"]), "budget": units,
            "budgeted": {"units": u["units"], "network_samples": u["network_samples"],
                         "other_network_units": u["other_network_units"],
                         "simulator_calls": int(u["simulator_calls"])},
            "refused_calls": int(u["refused"]),
            "primitive_seconds": round(u["primitive_seconds"], 6), "outside_seconds": round(u["outside_seconds"], 6),
            "outside_limit_seconds": budget.OUTSIDE_LIMIT_SECONDS, "decisions_over_outside_limit": g.over_limit,
            "max_outside_seconds": round(g.max_outside, 6),
            # The fields above are the recorded attempt's; `all_attempts` adds the attempts lost to environment faults.
            "all_attempts": {"decisions": g.spent_decisions + g.decisions,
                             "decisions_over_outside_limit": g.spent_over_limit + g.over_limit,
                             "max_outside_seconds": round(max(g.spent_max_outside, g.max_outside), 6)}}


def play_order(salt: bytes, openings):
    """The order games are started in: a permutation of the openings keyed by the evaluation salt, so the position
    of a game in the run tells nothing about which published opening it is."""
    return sorted(openings, key=lambda o: hmac.new(salt, f"order/{o.index}".encode(), hashlib.sha256).digest())


def _binding(panel, openings, settings, run_version, per_deck, per_decision=False, extra=None):
    ids = "\n".join(o.id for o in openings).encode()
    by_deck = {}
    for o in openings:
        by_deck[o.deck] = by_deck.get(o.deck, 0) + 1
    out = {"run_format": RUN_FORMAT, "panel": {"name": panel.name, "sha256": panel.sha256},
           "openings": {"per_deck": per_deck, "count": len(openings), "by_deck": by_deck,
                        "ids_sha256": hashlib.sha256(ids).hexdigest()},
           "run_version": run_version, "action_layer": settings.action_layer(), "visible_state": visible.FORMAT,
           "eval_settings": settings.eval_settings(), "judge": JUDGE_VERSION, "record_format": records.RECORD_FORMAT}
    if per_decision:
        out["agent_calls"] = PER_DECISION
    return {**out, **(extra or {})}


def _write_run(run_dir, run):
    """Writes run.json through a temporary file and a rename: an interrupted write leaves the old content whole."""
    p = Path(run_dir) / RUN_FILE
    tmp = p.with_name(f".{RUN_FILE}.tmp")
    with open(tmp, "w") as f:
        f.write(json.dumps(run, indent=1) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)


def _open_run(run_dir, binding, salt):
    """run.json: written on the first start; on a resume it must bind the same evaluation, every field of it: an
    optional field (such as `agent_calls` or a vanilla run's `inject`) that only one of the two holds differs too.
    Returns its content."""
    p = Path(run_dir) / RUN_FILE
    if p.exists():
        run = json.loads(p.read_text())
        diff = sorted(k for k in (set(binding) | set(run)) - {"salt", "agent"} if run.get(k) != binding.get(k))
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
             batch=256, env_factory=SimEnv, hello_timeout=600.0, act_timeout=300.0, log=None, per_decision=False,
             binding_extra=None, workers=1, expected_agent=None):
    """Plays every opening of `openings` (from `panel`) without a record in `run_dir`, appending a record per game.
    The agent is started, and its identity checked against the run's, even when nothing is left to play. Returns the
    number of games recorded.

    With `per_decision`, every message to the agent holds one decision, so its network sees the same batch of one
    whichever games run beside it: two runs of the same agent on the same openings then decide alike wherever their
    inputs are alike (pairing a vanilla run with a simulator run needs this). `binding_extra` adds fields the run
    binds, which a resume must match.

    With `workers` > 1 the games left are shared out among that many worker processes, each with its own agent
    process playing `batch` games at a time (every `workers`-th game in play order), all appending to the run's
    records. A game's agent seed, and so its play, does not depend on the worker it lands in. `env_factory` must then
    be picklable (a class such as `SimEnv`)."""
    log = log or (lambda msg: print(msg, file=sys.stderr, flush=True))
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    run = _open_run(run_dir, _binding(panel, openings, settings, run_version, per_deck, per_decision, binding_extra),
                    salt)
    salt_b = bytes.fromhex(run["salt"])
    records.drop_partial_tail(run_dir)
    done = records.read(run_dir).by_id
    pending = deque(Game(o) for o in play_order(salt_b, openings) if o.id not in done)
    agent = AgentProcess(agent_cmd, hello_timeout, act_timeout)
    try:
        hello = agent.start()
        if expected_agent is not None and hello["agent"] != expected_agent:
            raise SystemExit("the running agent differs from the frozen agent")
        _check_agent(run_dir, run, hello)
        if not pending:
            log(f"{run_dir}: all {len(openings)} openings have a record")
            return 0
        if workers > 1:
            agent.close()   # each worker starts its own, checked against the identity just recorded
            return _play_workers(run_dir, panel, [g.opening for g in pending], agent_cmd, settings, run_version,
                                 batch, env_factory, hello_timeout, act_timeout, per_decision, workers, log)
        return _play(run_dir, run, panel, pending, agent, settings, run_version, batch, env_factory, log,
                     per_decision)
    finally:
        agent.close()


def _play_workers(run_dir, panel, openings, agent_cmd, settings, run_version, batch, env_factory, hello_timeout,
                  act_timeout, per_decision, workers, log):
    """Plays `openings` (in play order) in `workers` processes; a SIGTERM stops them all. Returns the number of games
    recorded; a worker that fails is reported once the others are done."""
    ctx = multiprocessing.get_context("spawn")
    before = len(records.read(run_dir).by_id)
    workers = min(workers, len(openings))
    log(f"{run_dir}: {len(openings)} openings to play in {workers} workers")
    procs = [ctx.Process(target=_worker, args=(w, run_dir, panel, openings[w::workers], agent_cmd, settings,
                                               run_version, batch, env_factory, hello_timeout, act_timeout,
                                               per_decision))
             for w in range(workers)]

    def stop(signum, _frame):
        for p in procs:
            p.terminate()
        raise SystemExit(128 + signum)

    old = signal.signal(signal.SIGTERM, stop)
    try:
        for p in procs:
            p.start()
        for p in procs:
            p.join()
    finally:
        signal.signal(signal.SIGTERM, old)
        for p in procs:
            if p.is_alive():
                p.terminate()
                p.join()
    played = len(records.read(run_dir).by_id) - before
    failed = [(w, p.exitcode) for w, p in enumerate(procs) if p.exitcode]
    if failed:
        raise SystemExit(f"{run_dir}: worker(s) {', '.join(f'{w} (exit {c})' for w, c in failed)} failed after "
                         f"{played} games were recorded; run the command again to resume")
    log(f"{run_dir}: {played} games recorded by {workers} workers")
    return played


def _worker(w, run_dir, panel, openings, agent_cmd, settings, run_version, batch, env_factory, hello_timeout,
            act_timeout, per_decision):
    """One worker of `_play_workers`: its own agent process, checked against the run's identity, plays `openings`."""
    def log(msg):
        print(f"[worker {w}] {msg}", file=sys.stderr, flush=True)

    run = json.loads((Path(run_dir) / RUN_FILE).read_text())
    agent = AgentProcess(agent_cmd, hello_timeout, act_timeout)
    try:
        _check_agent(run_dir, run, agent.start())
        _play(Path(run_dir), run, panel, deque(Game(o) for o in openings), agent, settings, run_version, batch,
              env_factory, log, per_decision)
    finally:
        agent.close()


_STOP = (KeyboardInterrupt, SystemExit)


BUDGET_TOLERANCE = 1e-6
_UNITS, _OUTSIDE = budget.USAGE.index("units"), budget.USAGE.index("outside_seconds")


def _close(env):
    close = getattr(env, "close", None)
    if close is not None:
        close()


def _extra(env):
    """What an environment adds to the record of the game it played (`record_extra`), if anything."""
    extra = getattr(env, "record_extra", None)
    return extra() if extra is not None else None


def _step_all(envs, moves, rows, concurrent):
    """Takes each (slot, action, picks) of `moves` in its slot's environment: [(slot, info or None, error or None)].
    Environments whose factory sets `concurrent_steps` (each step waits on another process) step in parallel."""
    def one(m):
        s, a, picks = m
        try:
            return s, envs[s].step(a, picks, rows(s)), None
        except BaseException as e:   # noqa: BLE001 -- sorted out by the caller; Rust panics arrive as PanicException
            return s, None, e

    if concurrent and len(moves) > 1:
        with ThreadPoolExecutor(max_workers=len(moves)) as pool:
            return list(pool.map(one, moves))
    return [one(m) for m in moves]


def _play(run_dir, run, panel, pending, agent, settings, run_version, batch, env_factory, log, per_decision):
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
    concurrent = bool(getattr(env_factory, "concurrent_steps", False))
    envs = [env_factory(settings) for _ in range(k)]
    # The reorder mask's spot checks (`jimbomind.maskcheck`), one per slot, where the environment has them.
    checks = [getattr(env_factory, "mask_check", lambda _: None)(settings) for _ in range(k)]
    slots = [None] * k
    seen = [None] * k   # the encoded visible state of each slot's game
    played, t_start = 0, time.monotonic()

    def finish(s, ending, *, final_ante, won=False, softlock=False, fault=None, extra=None):
        """Records slot s's game; `extra` is what its environment adds to the record (default: the slot's current
        environment's `record_extra`)."""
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
            "compute": compute_record(g, agent_budget(run["agent"])),
            "wall_seconds": round(g.spent_seconds + time.monotonic() - g.t0, 3),
            "agent": run["agent"], "gpu": agent.hello["device"] if agent.hello else None,
            "agent_seed": agent_seed(salt_b, g.opening.index),
            "run_version": run_version, "action_layer": settings.action_layer(), "visible_state": visible.FORMAT,
            "eval_settings": settings.eval_settings(),
        }
        if checks[s] is not None:
            rec["reorder_mask_check"] = checks[s].summary()
        if extra is None:
            extra = _extra(envs[s])
        if extra is not None:
            rec.update(extra)
        records.append(run_dir, rec)
        played += 1
        if played % 100 == 0:
            log(f"{played} games recorded ({time.monotonic() - t_start:.0f} s)")

    def unfinished(s, g, err):
        """An interface deviation: the game stops with its comparison unfinished; it is not replayed."""
        finish(s, records.INTERFACE, final_ante=g.judge.ante if g.judge else 0,
               fault={"class": "interface", "kind": err.kind, "message": str(err)})

    def env_fault(s, g, err):
        """An attempt failed in the environment: replay from the start, or record the loss after MAX_REPLAYS
        replays."""
        # What the failed attempt's environment adds to the record, taken before it is replaced: a final failure
        # records it (a vanilla game's `vanilla` field of its last attempt).
        extra = _extra(envs[s])
        _close(envs[s])
        envs[s] = env_factory(settings)
        msg = f"{type(err).__name__}: {err}"
        if len(g.env_faults) < MAX_REPLAYS:
            slots[s] = None
            pending.appendleft(Game(g.opening, [*g.env_faults, msg], g.spent_decisions + g.decisions,
                                    g.spent_seconds + time.monotonic() - g.t0,
                                    g.spent_over_limit + g.over_limit, max(g.spent_max_outside, g.max_outside)))
        else:
            finish(s, records.ENV_FAULT, final_ante=g.judge.ante if g.judge else 0,
                   fault={"class": "env", "kind": "simulator_error", "message": msg}, extra=extra)

    def charge(s, used):
        """Counts a reply of the agent's to slot s's game: the decision, its use and its time outside the
        primitives."""
        g = slots[s]
        g.decisions += 1
        g.usage += used
        g.over_limit += bool(used[_OUTSIDE] > budget.OUTSIDE_LIMIT_SECONDS)
        g.max_outside = max(g.max_outside, float(used[_OUTSIDE]))

    def ask(live):
        """The agent's (actions, usage) for the games of `live`: one message for all, or one per decision. When one
        of the per-decision calls fails, the replies already received count (`charge`) before the failure is raised;
        their actions are not taken."""
        if not per_decision:
            return agent.act(np.asarray(live), obs[live], sel[live], mask[live], specs[live], hctx[live],
                             [seen[s] for s in live])
        parts = []
        try:
            for s in live:
                parts.append(agent.act(np.asarray([s]), obs[[s]], sel[[s]], mask[[s]], specs[[s]], hctx[[s]],
                                       [seen[s]]))
        except AgentFailure:
            for s, (_, used) in zip(live, parts):
                charge(s, used[0])
            raise
        return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])

    try:
        while pending or any(slots):
            try:
                for s in range(k):
                    while slots[s] is None and pending:
                        g = slots[s] = pending.popleft()
                        g.t0 = time.monotonic()
                        if checks[s] is not None:   # every attempt's record carries that attempt's checks
                            checks[s].reset(g.opening.deck, g.opening.seed, g.opening.id)
                        try:
                            g.judge = Judge(envs[s].reset(g.opening.deck, g.opening.seed, rows(s)))
                            seen[s] = envs[s].visible()
                        except _STOP:
                            raise
                        except Unfinished as e:
                            unfinished(s, g, e)
                            continue
                        except BaseException as e:   # noqa: BLE001 -- Rust panics arrive as PyO3's PanicException
                            env_fault(s, g, e)
                            continue
                        agent.begin(s, agent_seed(salt_b, g.opening.index), agent_budget(run["agent"]))
                live = [s for s in range(k) if slots[s] is not None]
                if not live:
                    continue
                reply, usage = ask(live)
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
            units = agent_budget(run["agent"])
            moves = []
            for s, row, used in zip(live, reply, usage):
                g = slots[s]
                charge(s, used)
                a = int(row[0])
                picks = []
                for p in row[1:]:
                    if p < 0:
                        break
                    picks.append(int(p))
                if g.usage[_UNITS] > units + BUDGET_TOLERANCE:
                    finish(s, records.AGENT_FAULT, final_ante=g.judge.ante,
                           fault={"class": "agent", "kind": "budget_exceeded",
                                  "message": f"used {g.usage[_UNITS]:.6g} units of a {units:.6g}-unit budget"})
                    continue
                if checks[s] is not None:
                    checks[s].decide(mask[s], a, picks)   # before the step: the decision's legal actions
                moves.append((s, a, picks))
            for (s, info, err), (_, a, picks) in zip(_step_all(envs, moves, rows, concurrent), moves):
                g = slots[s]
                if err is not None:
                    if isinstance(err, _STOP):
                        raise err
                    if isinstance(err, Unfinished):
                        g.actions.append([a, *picks])
                        unfinished(s, g, err)
                    else:
                        env_fault(s, g, err)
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
                else:
                    try:
                        seen[s] = envs[s].visible()
                    except _STOP:
                        raise
                    except BaseException as e:   # noqa: BLE001 -- Rust panics arrive as PyO3's PanicException
                        env_fault(s, g, e)
    finally:
        for env in envs:
            _close(env)
    log(f"{played} games recorded in {time.monotonic() - t_start:.0f} s")
    return played
