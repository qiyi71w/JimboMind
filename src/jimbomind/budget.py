"""The counting primitives and the per-game computation budget, on the agent's side of the process boundary.

The budget is counted in units of one shared-network sample, whatever the hardware:

- a forward of the shared network costs 1 per sample, except the first sample of each decision, which is free (the
  pure model's one forward);
- a forward of another network costs its FLOPs per sample relative to the shared network's;
- an internal simulator call (one action on a rebuilt position, or one scoring of a play) costs
  `SIMULATOR_CALL_UNITS`, the conversion factor measured on the reference machine and frozen.

Every game starts with the agent's declared budget, the same for all 15 decks; what a game leaves unspent is lost.
Once a game's budget cannot pay for a call, the primitive refuses it (`BudgetExhausted`, the call does not run) and
the decision keeps the pure model's greedy action (`with_fallback`). Code outside the primitives (rules, orchestration,
observation features) is not counted, but its wall time per decision is measured; above `OUTSIDE_LIMIT_SECONDS` the
harness reports the decision.

`jimbomind.protocol.serve` gives a policy a `Primitives` for each request: the meters of the request's games, and the
calls that charge them.
"""
import inspect
import time
from contextlib import contextmanager

import numpy as np

# Measured on the reference machine (C10) by `jimbomind measure-conversion`, then frozen: an internal simulator call
# costs this many shared-network samples. See docs/evaluation.md for the method and the measurement.
CONVERSION = {
    "version": "conversion-v1",
    "simulator_call_units": 1.09e-4,
    "measured": "2026-12-13, reference machine: NVIDIA GeForce RTX 5070 Ti Laptop GPU (bf16 autocast), "
                "AMD Ryzen 9 9955HX3D; simulator: AnteZero fork 1edc584 (wheel sha256 d60d462b...), compatibility "
                "checkpoint weights 21ce835d...; median of 9 repeats' ratios; repeat medians 1.17 us per simulator call "
                "(Game.step on a game copy), 11.3 ms per batch-1 forward",
}
SIMULATOR_CALL_UNITS = CONVERSION["simulator_call_units"]
# Wall time per decision allowed outside the primitives, on the reference machine.
OUTSIDE_LIMIT_SECONDS = 0.010

# The usage columns a decision reports (protocol REPLY), in order.
USAGE = ("first_forward", "network_samples", "other_network_units", "simulator_calls", "units", "refused",
         "primitive_seconds", "outside_seconds")
_FIRST, _NET, _OTHER, _SIM, _UNITS, _REFUSED, _PRIM, _OUT = range(len(USAGE))
_EPS = 1e-9


class BudgetExhausted(Exception):
    """A primitive call refused: the games in `slots` cannot pay for it. The call did not run."""

    def __init__(self, slots):
        super().__init__(f"no budget left in slot(s) {sorted(slots)}")
        self.slots = frozenset(slots)


class Meter:
    """One game's budget: units left of what it started with."""

    def __init__(self, units: float):
        if not units >= 0:
            raise ValueError(f"a budget is a number of units >= 0, not {units!r}")
        self.units = float(units)
        self.spent = 0.0

    @property
    def remaining(self) -> float:
        return self.units - self.spent


class Primitives:
    """The counting primitives of one request: decisions for the games `slots`, charged to their `meters`.

    A primitive runs `fn(*args, **kwargs)` and returns its result once the games it serves can pay; a slot listed in
    a call is the game the work is for. Primitives do not nest."""

    def __init__(self, slots, meters):
        self.slots = [int(s) for s in slots]
        self._row = {s: i for i, s in enumerate(self.slots)}
        self._meters = [meters[s] for s in self.slots]
        self._u = np.zeros((len(self.slots), len(USAGE)))
        self._own_outside = np.zeros(len(self.slots))
        self._in_primitive = False
        self._decision = None   # (row, start, primitive seconds at start)
        self._prim_total = 0.0

    def remaining(self, slot) -> float:
        return self._meters[self._row[int(slot)]].remaining

    def forward(self, samples, fn, *args, **kwargs):
        """A forward of the shared network over `len(samples)` samples, `samples[k]` the slot of sample k. Each
        decision's first sample is free, every other costs 1."""
        rows = [self._row[int(s)] for s in samples]
        cost = {}
        for r in rows:
            cost[r] = cost.get(r, 0.0) + 1.0
        free = [r for r in cost if not self._u[r, _FIRST]]
        for r in free:
            cost[r] -= 1.0
        return self._run(cost, fn, args, kwargs, on_charge=lambda r, c: self._charge_forward(r, c, r in free))

    def _charge_forward(self, r, units, first):
        self._u[r, _FIRST] = 1 if first else self._u[r, _FIRST]
        self._u[r, _NET] += units

    def network(self, samples, flops_ratio, fn, *args, **kwargs):
        """A forward of another network over `len(samples)` samples, each costing `flops_ratio` (its FLOPs per sample
        over the shared network's)."""
        if not flops_ratio > 0:
            raise ValueError(f"flops_ratio must be > 0, not {flops_ratio!r}")
        cost = {}
        for s in samples:
            r = self._row[int(s)]
            cost[r] = cost.get(r, 0.0) + flops_ratio
        return self._run(cost, fn, args, kwargs, on_charge=lambda r, c: self._add(r, _OTHER, c))

    def simulate(self, slot, fn, *args, calls=1, **kwargs):
        """`calls` internal simulator calls for the game `slot`: actions on a rebuilt position or scorings of a play."""
        r = self._row[int(slot)]
        return self._run({r: calls * SIMULATOR_CALL_UNITS}, fn, args, kwargs,
                         on_charge=lambda r, c: self._add(r, _SIM, calls))

    def _add(self, r, col, x):
        self._u[r, col] += x

    def _run(self, cost, fn, args, kwargs, on_charge):
        if self._in_primitive:
            raise RuntimeError("primitives do not nest")
        short = [self.slots[r] for r, c in cost.items() if c > self._meters[r].remaining + _EPS]
        if short:
            for s in short:
                self._u[self._row[s], _REFUSED] += 1
            raise BudgetExhausted(short)
        for r, c in cost.items():
            self._meters[r].spent += c
            self._u[r, _UNITS] += c
            on_charge(r, c)
        self._in_primitive = True
        t0 = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            dt = time.perf_counter() - t0
            self._in_primitive = False
            self._prim_total += dt
            for r in cost:
                self._u[r, _PRIM] += dt / len(cost)

    @contextmanager
    def decision(self, slot):
        """Work for the decision of game `slot` alone: its time outside the primitives counts for that decision. Time
        spent outside any `decision` block is shared evenly by the request's decisions."""
        if self._decision is not None:
            raise RuntimeError("decision blocks do not nest")
        self._decision = (self._row[int(slot)], time.perf_counter(), self._prim_total)
        try:
            yield
        finally:
            r, t0, p0 = self._decision
            self._decision = None
            self._own_outside[r] += (time.perf_counter() - t0) - (self._prim_total - p0)

    def usage(self, seconds) -> np.ndarray:
        """float64 [n, len(USAGE)]: what each decision used, the request having taken `seconds` in all."""
        u = self._u.copy()
        shared = max(seconds - self._prim_total - self._own_outside.sum(), 0.0)
        u[:, _OUT] = self._own_outside + (shared / len(self.slots) if self.slots else 0.0)
        return u


def with_fallback(greedy, slots, prims, aid, run=None):
    """The actions of a policy with inference aids: `greedy[i]` is the pure model's action row for `slots[i]`, and
    `aid(i, slot)` returns another row or None, spending its game's budget through `prims`. A decision whose game has
    no budget left, or whose aid is refused a primitive, keeps the greedy row. Each aid runs in its `decision` block.

    With `run`, an aid may instead return a generator that yields requests for primitive work and returns the row (or
    None). The aids of all the decisions advance together: each round, `run(requests)` serves every pending request at
    once (for example one forward of the shared network over all their samples, each charged to its game) and returns
    their results in order, which go back into the generators, each step of a generator in its decision's block. A
    round that some games cannot pay for is refused before anything runs (`BudgetExhausted`): those decisions keep
    their greedy rows, and the others' requests are served again."""
    out = np.array(greedy, copy=True)
    waiting = []   # (row index, slot, generator, its pending request)

    def advance(i, s, gen, value):
        try:
            with prims.decision(s):
                request = gen.send(value)
        except StopIteration as done:
            if done.value is not None:
                out[i] = done.value
        except BudgetExhausted:
            pass
        else:
            waiting.append((i, s, gen, request))

    for i, s in enumerate(slots):
        if prims.remaining(s) <= _EPS:
            continue
        try:
            with prims.decision(s):
                row = aid(i, s)
        except BudgetExhausted:
            continue
        if inspect.isgenerator(row):
            if run is None:
                raise TypeError("an aid that yields requests needs `run` to serve them")
            advance(i, s, row, None)
        elif row is not None:
            out[i] = row
    while waiting:
        batch = waiting[:]
        waiting.clear()
        try:
            results = run([request for *_, request in batch])
        except BudgetExhausted as e:
            for x in batch:
                if x[1] in e.slots:
                    x[2].close()
                else:
                    waiting.append(x)
            continue
        for (i, s, gen, _), result in zip(batch, results):
            advance(i, s, gen, result)
    return out
