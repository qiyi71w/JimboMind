"""Measuring the conversion factor between the two counting primitives on the reference machine.

    jimbomind measure-conversion --checkpoint CKPT --sim-wheel WHEEL [--games 30] [--repeats 9] [--forwards 1000]

The positions are the decisions of development-panel games (the first `games` openings, taking the decks in turn),
played under the evaluation settings by the invariance check's driver, which reaches shops, packs and later antes.

- An internal simulator call is timed as what the counting primitive charges for: one base-engine action
  (`Game.step`) on a copy of the game at every decision of those games, replayed from their openings. The action is
  one of the game's legal action codes drawn at random (in a round mostly plays and discards, so it includes the
  scoring of a hand); the copy is made before the timing starts.
- A shared-network forward is timed as the pure-model agent's forward (`GreedyPolicy`) on one sample (batch 1),
  host-to-device copy and the result's copy back included, over the same decisions in turn, after a warm-up. For
  reference it is also timed per sample in batches of 256.

Each repeat takes the median of each timing and their ratio; the factor is the median of the repeats' ratios.
"""
import platform
import statistics
import time

import numpy as np

from .invariance import probe_game
from .simenv import EvalSettings, SimEnv

BATCH = 256


def _rows():
    d = SimEnv.dims()
    return (np.zeros(d[0], np.float32), np.zeros(d[1], np.float32), np.zeros(d[2], np.uint8),
            np.zeros((d[3], 3), np.int32), np.zeros(d[4], np.int32))


def driver_games(panel, games, seed=0):
    """[(opening, actions)] of the first `games` openings, decks in turn, played by the invariance check's driver."""
    by_deck = {}
    for o in panel.openings:
        by_deck.setdefault(o.deck, []).append(o)
    order = [o for group in zip(*by_deck.values()) for o in group][:games]
    rng = np.random.default_rng(seed)
    return [(o, probe_game(o, EvalSettings(), rng, lambda actions, dump: None)) for o in order]


def decisions(games, seed=0) -> list:
    """(arrays, game, code) at each decision of `games`, replayed from their openings: the agent's inputs, a copy of
    the full game and one of its legal action codes drawn at random."""
    rng = np.random.default_rng(seed)
    out = []
    for opening, actions in games:
        env, rows = SimEnv(EvalSettings()), _rows()
        env.reset(opening.deck, opening.seed, rows)
        for a, *picks in actions:
            game = env.game()
            codes = game.legal_codes()
            out.append((tuple(r.copy() for r in rows), game, codes[rng.integers(len(codes))]))
            env.step(a, picks, rows)
    return out


def time_simulator_calls(points) -> list:
    """Seconds of one internal simulator call at each of `points` (from `decisions`): a clone of its game, made before
    the timing starts, takes its action."""
    out = []
    for _, game, code in points:
        g = game.clone()
        t0 = time.perf_counter_ns()
        g.step(code)
        out.append((time.perf_counter_ns() - t0) / 1e9)
    return out


def time_forwards(policy, positions, n, batch=1, warmup=50) -> list:
    """Seconds per sample of `n` forwards of `batch` samples each, positions taken in turn."""
    stacked = [np.stack([p[k] for p in positions]) for k in range(5)]
    m = len(positions)

    def one(i):
        idx = [(i * batch + j) % m for j in range(batch)]
        return policy._forward(*(s[idx] for s in stacked))

    for i in range(warmup):
        one(i)
    out = []
    for i in range(n):
        t0 = time.perf_counter_ns()
        one(i)
        out.append((time.perf_counter_ns() - t0) / 1e9 / batch)
    return out


def _cpu():
    try:
        with open("/proc/cpuinfo") as f:
            return next(line.split(":", 1)[1].strip() for line in f if line.startswith("model name"))
    except (OSError, StopIteration):
        return platform.processor()


def measure(panel, checkpoint, run_version, *, games=30, repeats=9, forwards=1000, device="auto", autocast="auto",
            seed=0, log=lambda m: None) -> dict:
    import torch

    from .agent import GreedyPolicy

    policy = GreedyPolicy(checkpoint, device, autocast)
    played = driver_games(panel, games, seed)
    points = decisions(played, seed)
    positions = [p[0] for p in points]
    log(f"{len(played)} games, {len(positions)} decisions")
    runs = []
    for r in range(repeats):
        sim = time_simulator_calls(points)
        fwd = time_forwards(policy, positions, forwards)
        fwd_batched = time_forwards(policy, positions, max(forwards // 10, 10), batch=BATCH)
        run = {"simulator_call_median_s": statistics.median(sim), "simulator_calls": len(sim),
               "forward_batch1_median_s": statistics.median(fwd), "forwards": len(fwd),
               f"forward_per_sample_batch{BATCH}_median_s": statistics.median(fwd_batched)}
        run["ratio"] = run["simulator_call_median_s"] / run["forward_batch1_median_s"]
        runs.append(run)
        log(f"repeat {r + 1}: simulator call {1e6 * run['simulator_call_median_s']:.1f} us, forward "
            f"{1e3 * run['forward_batch1_median_s']:.3f} ms, ratio {run['ratio']:.5f}")
    identity = policy.identity()
    return {
        "simulator_call_units": statistics.median(r["ratio"] for r in runs),
        "method": {"games": games, "decisions": len(positions), "repeats": repeats, "forwards": forwards,
                   "seed": seed, "statistic": "median over repeats of (median simulator call / median forward)",
                   "simulator_call": "one base-engine action (Game.step, a random legal code) on a copy of the "
                                     "game at each decision of the driver's dev-panel games",
                   "forward": "pure-model GreedyPolicy forward, batch 1, host copies included"},
        "repeats": runs,
        "environment": {"device": identity["device"], "autocast": identity["agent"]["inference"]["autocast"],
                        "torch": torch.__version__, "cuda": torch.version.cuda, "python": platform.python_version(),
                        "numpy": np.__version__, "cpu": _cpu(), "platform": platform.platform(),
                        "run_version": run_version, "weights_sha256": identity["agent"]["weights_sha256"]},
    }
