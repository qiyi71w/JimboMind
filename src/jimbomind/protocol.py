"""The wire protocol between the evaluation harness and the agent process (its stdin and stdout).

Every message is a frame: a little-endian u32 payload length, then the payload, whose first byte is the message kind.

Harness to agent:
- BEGIN  `B` u32 slot, u64 agent_seed: a new game starts in `slot`; agent_seed seeds the agent's own random numbers
         for that game (derived from the evaluation salt and the opening's sequence number, never from the game).
- ACT    `A` u32 n, u32 obs_dim, u32 sel_dim, u32 mask_dim, u32 verbs, u32 hctx_dim, then u32 slots[n], f32 obs[n,
         obs_dim], f32 sel[n, sel_dim], u8 mask[n, mask_dim], i32 specs[n, verbs, 3], i32 hctx[n, hctx_dim]: one
         decision for each listed slot: the network observation and the legal actions (mask, card-pick specs, hand
         context).
- QUIT   `Q`.

Agent to harness:
- HELLO  `H` UTF-8 JSON: the agent's identity, once at start.
- REPLY  `R` i32 [n, 1 + MAX_PICKS]: for each slot of the ACT, the action and its card picks (-1 padded).
- ERROR  `E` UTF-8 text: the agent failed; it exits after sending it.

Nothing else crosses the boundary: no seed, environment handle or environment random state.
"""
import json
import os
import select
import struct
import time

import numpy as np

BEGIN, ACT, QUIT, HELLO, REPLY, ERROR = b"B", b"A", b"Q", b"H", b"R", b"E"
MAX_PICKS = 5
_LEN = struct.Struct("<I")
_BEGIN = struct.Struct("<IQ")
_ACT = struct.Struct("<6I")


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


def send_begin(ch: Channel, slot: int, agent_seed: int, timeout=None):
    ch.send(BEGIN, _BEGIN.pack(slot, agent_seed), timeout=timeout)


def send_act(ch: Channel, slots, obs, sel, mask, specs, hctx, timeout=None):
    n = len(slots)
    header = _ACT.pack(n, obs.shape[1], sel.shape[1], mask.shape[1], specs.shape[1], hctx.shape[1])
    ch.send(ACT, header, np.ascontiguousarray(slots, dtype=np.uint32), np.ascontiguousarray(obs, dtype=np.float32),
            np.ascontiguousarray(sel, dtype=np.float32), np.ascontiguousarray(mask, dtype=np.uint8),
            np.ascontiguousarray(specs, dtype=np.int32), np.ascontiguousarray(hctx, dtype=np.int32),
            timeout=timeout)


def decode_begin(body):
    return _BEGIN.unpack(body)


def decode_act(body):
    """(slots, obs, sel, mask, specs, hctx) as arrays viewing `body`."""
    n, d_obs, d_sel, d_mask, verbs, d_hctx = _ACT.unpack(body[:_ACT.size])
    off = _ACT.size
    out = []
    for dtype, shape in ((np.uint32, (n,)), (np.float32, (n, d_obs)), (np.float32, (n, d_sel)),
                         (np.uint8, (n, d_mask)), (np.int32, (n, verbs, 3)), (np.int32, (n, d_hctx))):
        count = int(np.prod(shape))
        out.append(np.frombuffer(body, dtype=dtype, count=count, offset=off).reshape(shape))
        off += count * np.dtype(dtype).itemsize
    if off != len(body):
        raise ProtocolError(f"ACT frame has {len(body) - off} unexpected trailing bytes")
    return tuple(out)


def send_reply(ch: Channel, actions):
    ch.send(REPLY, np.ascontiguousarray(actions, dtype=np.int32))


def decode_reply(body, n):
    a = np.frombuffer(body, dtype=np.int32)
    if a.size != n * (1 + MAX_PICKS):
        raise ProtocolError(f"REPLY has {a.size} values, expected {n * (1 + MAX_PICKS)}")
    return a.reshape(n, 1 + MAX_PICKS)


def send_hello(ch: Channel, identity: dict):
    ch.send(HELLO, json.dumps(identity, sort_keys=True).encode())


def serve(policy, rfd=0, wfd=None):
    """The agent side: say HELLO with `policy.identity()`, then answer frames until QUIT or EOF. `policy` has
    `identity() -> dict`, `begin(slot, agent_seed)` and `act(slots, obs, sel, mask, specs, hctx) -> int32 [n, 6]`.

    The protocol keeps the process's original stdout; file descriptor 1 is pointed at stderr so that stray prints of
    imported code cannot corrupt the channel."""
    if wfd is None:
        wfd = os.dup(1)
        os.dup2(2, 1)
    ch = Channel(rfd, wfd)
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
                policy.begin(*decode_begin(body))
            elif kind == ACT:
                slots, obs, sel, mask, specs, hctx = decode_act(body)
                send_reply(ch, policy.act(slots, obs, sel, mask, specs, hctx))
            else:
                raise ProtocolError(f"unknown message kind {kind!r}")
    except Exception as e:
        try:
            ch.send(ERROR, f"{type(e).__name__}: {e}".encode())
        except OSError:
            pass
        raise
