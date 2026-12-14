"""The wire protocol between the evaluation harness and the agent process (its stdin and stdout).

Every message is a frame: a little-endian u32 payload length, then the payload, whose first byte is the message kind.

Harness to agent:
- BEGIN  `B` u32 slot, u64 agent_seed, f64 budget: a new game starts in `slot`; agent_seed seeds the agent's own
         random numbers for that game (derived from the evaluation salt and the opening's sequence number, never from
         the game), and the game's computation budget starts at `budget` units (`jimbomind.budget`).
- ACT    `A` u32 n, u32 obs_dim, u32 sel_dim, u32 mask_dim, u32 verbs, u32 hctx_dim, then u32 slots[n], f32 obs[n,
         obs_dim], f32 sel[n, sel_dim], u8 mask[n, mask_dim], i32 specs[n, verbs, 3], i32 hctx[n, hctx_dim], u32
         visible_len[n], then the n visible states (`jimbomind.visible` JSON) one after the other: one decision for
         each listed slot: the visible state, the network observation and the legal actions (mask, card-pick specs,
         hand context).
- QUIT   `Q`.

Agent to harness:
- HELLO  `H` UTF-8 JSON: the agent's identity, once at start.
- REPLY  `R` i32 [n, 1 + MAX_PICKS], then f64 [n, len(budget.USAGE)]: for each slot of the ACT, the action and its
         card picks (-1 padded), and what the decision used of the counting primitives and its wall time.
- ERROR  `E` UTF-8 text: the agent failed; it exits after sending it.

Nothing else crosses the boundary: no seed, environment handle or environment random state.
"""
import json
import os
import select
import struct
import time

import numpy as np

from . import budget

BEGIN, ACT, QUIT, HELLO, REPLY, ERROR = b"B", b"A", b"Q", b"H", b"R", b"E"
MAX_PICKS = 5
_LEN = struct.Struct("<I")
_BEGIN = struct.Struct("<IQd")
_ACT = struct.Struct("<6I")
_ACTION_WIDTH = 1 + MAX_PICKS


class ProtocolError(Exception):
    """The peer closed the channel, timed out or sent a malformed frame."""


class Channel:
    """Frames over two raw file descriptors. With a `timeout`, a send or receive raises ProtocolError once that many
    seconds pass; a side that sends with a timeout makes its write descriptor non-blocking, so that a peer that stops
    reading cannot hold a large write."""

    def __init__(self, rfd: int, wfd: int):
        self.rfd, self.wfd = rfd, wfd

    def send(self, kind: bytes, *parts, timeout=None):
        deadline = None if timeout is None else time.monotonic() + timeout
        size = len(kind) + sum(memoryview(p).nbytes for p in parts)
        self._write(_LEN.pack(size) + kind, deadline)
        for p in parts:
            self._write(memoryview(p).cast("B"), deadline)

    def _write(self, buf, deadline):
        view = memoryview(buf)
        while view:
            if deadline is not None:
                left = deadline - time.monotonic()
                if left <= 0 or not select.select([], [self.wfd], [], left)[1]:
                    raise ProtocolError("timed out writing to the peer")
            try:
                n = os.write(self.wfd, view)
            except BlockingIOError:
                continue
            view = view[n:]

    def recv(self, timeout=None):
        """(kind, payload body as a memoryview). Raises ProtocolError on EOF or when `timeout` seconds pass."""
        deadline = None if timeout is None else time.monotonic() + timeout
        (size,) = _LEN.unpack(self._read(_LEN.size, deadline))
        if size < 1:
            raise ProtocolError("empty frame")
        body = self._read(size, deadline)
        return bytes(body[:1]), memoryview(body)[1:]

    def _read(self, n, deadline):
        buf = bytearray(n)
        view, got = memoryview(buf), 0
        while got < n:
            if deadline is not None:
                left = deadline - time.monotonic()
                if left <= 0 or not select.select([self.rfd], [], [], left)[0]:
                    raise ProtocolError("timed out waiting for the peer")
            k = os.readv(self.rfd, [view[got:]])
            if k == 0:
                raise ProtocolError("the peer closed the channel")
            got += k
        return buf


def send_begin(ch: Channel, slot: int, agent_seed: int, units: float, timeout=None):
    ch.send(BEGIN, _BEGIN.pack(slot, agent_seed, units), timeout=timeout)


def send_act(ch: Channel, slots, obs, sel, mask, specs, hctx, visible, timeout=None):
    """`visible`: the encoded visible state of each slot's game."""
    n = len(slots)
    header = _ACT.pack(n, obs.shape[1], sel.shape[1], mask.shape[1], specs.shape[1], hctx.shape[1])
    ch.send(ACT, header, np.ascontiguousarray(slots, dtype=np.uint32), np.ascontiguousarray(obs, dtype=np.float32),
            np.ascontiguousarray(sel, dtype=np.float32), np.ascontiguousarray(mask, dtype=np.uint8),
            np.ascontiguousarray(specs, dtype=np.int32), np.ascontiguousarray(hctx, dtype=np.int32),
            np.array([len(v) for v in visible], dtype=np.uint32), b"".join(visible), timeout=timeout)


def decode_begin(body):
    """(slot, agent_seed, budget units)."""
    return _BEGIN.unpack(body)


def decode_act(body):
    """(slots, obs, sel, mask, specs, hctx) as arrays viewing `body`, then the list of encoded visible states."""
    n, d_obs, d_sel, d_mask, verbs, d_hctx = _ACT.unpack(body[:_ACT.size])
    off = _ACT.size
    out = []
    for dtype, shape in ((np.uint32, (n,)), (np.float32, (n, d_obs)), (np.float32, (n, d_sel)),
                         (np.uint8, (n, d_mask)), (np.int32, (n, verbs, 3)), (np.int32, (n, d_hctx)),
                         (np.uint32, (n,))):
        count = int(np.prod(shape))
        end = off + count * np.dtype(dtype).itemsize
        if end > len(body):
            raise ProtocolError("ACT frame is shorter than its header says")
        out.append(np.frombuffer(body, dtype=dtype, count=count, offset=off).reshape(shape))
        off = end
    visible = []
    for size in out.pop().tolist():
        visible.append(bytes(body[off:off + size]))
        off += size
    if off != len(body):
        raise ProtocolError(f"ACT frame has {len(body) - off} bytes more or fewer than its header says")
    return (*out, visible)


def send_reply(ch: Channel, actions, usage):
    ch.send(REPLY, np.ascontiguousarray(actions, dtype=np.int32), np.ascontiguousarray(usage, dtype=np.float64))


def decode_reply(body, n):
    """(actions int32 [n, 1 + MAX_PICKS], usage float64 [n, len(budget.USAGE)]). The length is checked before any
    decoding, so every malformed reply raises ProtocolError."""
    width = len(budget.USAGE)
    actions_size = n * _ACTION_WIDTH * 4
    expected = actions_size + n * width * 8
    if len(body) != expected:
        raise ProtocolError(f"REPLY has {len(body)} bytes, expected {expected} for {n} slots")
    actions = np.frombuffer(body, dtype=np.int32, count=n * _ACTION_WIDTH).reshape(n, _ACTION_WIDTH)
    usage = np.frombuffer(body, dtype=np.float64, count=n * width, offset=actions_size).reshape(n, width)
    return actions, usage


def send_hello(ch: Channel, identity: dict):
    ch.send(HELLO, json.dumps(identity, sort_keys=True).encode())


def serve(policy, rfd=0, wfd=None):
    """The agent side: say HELLO with `policy.identity()`, then answer frames until QUIT or EOF. `policy` has
    `identity() -> dict`, `begin(slot, agent_seed)` and `act(slots, obs, sel, mask, specs, hctx, visible, prims) ->
    int32 [n, 6]`: `visible` holds the encoded visible states, and `prims` (`budget.Primitives`) the counting
    primitives, charged to the budgets the BEGINs started. Each BEGIN starts its game's budget afresh.

    The protocol keeps the process's original stdout; file descriptor 1 is pointed at stderr so that stray prints of
    imported code cannot corrupt the channel."""
    if wfd is None:
        wfd = os.dup(1)
        os.dup2(2, 1)
    ch = Channel(rfd, wfd)
    meters = {}
    try:
        send_hello(ch, policy.identity())
        while True:
            try:
                kind, body = ch.recv()
            except ProtocolError:
                return
            if kind == QUIT:
                return
            if kind == BEGIN:
                slot, agent_seed, units = decode_begin(body)
                meters[slot] = budget.Meter(units)
                policy.begin(slot, agent_seed)
            elif kind == ACT:
                slots, obs, sel, mask, specs, hctx, visible = decode_act(body)
                prims = budget.Primitives(slots, meters)
                t0 = time.perf_counter()
                actions = policy.act(slots, obs, sel, mask, specs, hctx, visible, prims)
                send_reply(ch, actions, prims.usage(time.perf_counter() - t0))
            else:
                raise ProtocolError(f"unknown message kind {kind!r}")
    except Exception as e:
        try:
            ch.send(ERROR, f"{type(e).__name__}: {e}".encode())
        except OSError:
            pass
        raise
