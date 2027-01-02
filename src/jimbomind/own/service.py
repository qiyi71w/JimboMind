"""The agent as a local process: one JSON object a line on stdin and stdout, see docs/service.md. A package has this file at its
root and starts it with its own interpreter. It knows no game, keeps nothing on disk and acts on nothing."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import threading
from time import perf_counter as monotonic

ROOT = Path(__file__).resolve().parent
PROTOCOL = 1
CAPS = ["visible-v2", "counts-v1", "targets", "immediate", "rollout", "cancel", "chances-v1"]
ZONES = ("hand", "jokers", "consumables", "shop_jokers", "shop_vouchers", "shop_booster", "pack_cards")
OBJECT = {"sell_joker": "jokers", "sell_consumable": "consumables", "use": "consumables",
          "buy": "shop_jokers", "buy_use": "shop_jokers", "open": "shop_booster", "redeem": "shop_vouchers", "pick": "pack_cards"}
BUTTONS = {"select", "skip", "reroll_boss", "reroll", "end_shop", "cash_out", "skip_pack"}
SAMPLE = 42  # which deals a thought is held on; never anything of the player's game
STAGES = [8, 8, 8]
LEAST = 0.001  # actions the network likes less than this are not told of
# The weights only ever played the highest stake and think too little of the lower ones. By stake, what makes of their chance to
# win what came of it there, fitted to these very weights; stakes that are not here need nothing.
FITTED = {1: (1.18, 2.93), 2: (1.18, 2.93), 3: (1.18, 2.93), 4: (1.15, 1.39), 5: (1.15, 1.39)}
LOCK = threading.RLock()


def emit(event, **fields):
    with LOCK:
        print(json.dumps(dict(v=PROTOCOL, event=event, **fields), ensure_ascii=False, allow_nan=False, separators=(",", ":")), flush=True)


def require(condition, reason="invalid"):
    if not condition:
        raise ValueError(reason)


def start(threads):
    global torch, np, J, thought, pages
    sys.path[:0] = [str(ROOT), str(ROOT / "site")]
    os.environ.update(OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads), RAYON_NUM_THREADS=str(threads))
    manifest = json.loads((ROOT / "manifest.json").read_bytes())
    weights = ROOT / manifest["weights"]
    with weights.open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == manifest["sha256"], "weights_corrupt")
    import numpy as np
    import torch
    import jimbomind_native as J
    from jimbomind.own import pages, thought
    from jimbomind.own.net import ENGINE, Net, Shape, load
    require(manifest["engine"] == J.DIGEST and manifest["inputs"] == J.INPUTS, "engine_mismatch")
    require(torch.__version__ == manifest["torch"], "runtime_mismatch")
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    try:
        kept = load(weights, torch.device("cpu"))
    except ValueError as e:
        raise ValueError("inputs_mismatch") from e
    model = Net(Shape(**kept["shape"])).requires_grad_(False).eval()
    model.load_state_dict(kept["net_average"])
    details = dict(manifest, threads=torch.get_num_threads(), trained_with=kept.get("engine"), runtime=ENGINE,
                   loaded=Path(J.__file__).name, capabilities=CAPS)
    return (model, kept["estimate"].numpy(), threads), details


def plan(candidate, targets):
    # Resolve masks AFTER each move, never reusing a slot as the identity of the moved card.
    order = dict(targets)
    steps = []
    for code in candidate["steps"]:
        kind, *args = code.split()
        nums = list(map(int, args))
        if kind in ("move_hand", "move_joker"):
            zone = "hand" if kind == "move_hand" else "jokers"
            a, b = nums
            row = order[zone] = order[zone].copy()
            obj, anchor = row[a], row[b]
            row.insert(b, row.pop(a))
            steps.append(dict(op="move", zone=zone, ref=obj, anchor=anchor, side="before" if b < a else "after"))
            continue
        step = dict(op=kind)
        if kind in OBJECT:
            zone = OBJECT[kind]
            step.update(zone=zone, ref=order[zone][nums.pop(0)])
        else:
            require(kind in BUTTONS or kind in ("play", "discard"), "unsupported_action")
        if nums:
            mask, = nums
            require(mask >> len(order["hand"]) == 0, "invalid_mask")
            step["cards"] = [ref for i, ref in enumerate(order["hand"]) if mask & (1 << i)]
        steps.append(step)
    require(steps, "no_action")
    return dict(steps=steps, reread=True, sale_prefix=bool(candidate.get("reread")))


def fitted(p, stake):
    if stake not in FITTED:
        return p
    a, b = FITTED[stake]
    p = min(max(p, 0.0001), 0.9999)
    return 1 / (1 + math.exp(-a * math.log(p / (1 - p)) - b))


def chances(logits, reached, stake, plans):
    """What the network says of a decision before any thought: the chance to win, and how much it likes each action."""
    scores, odds = logits.tolist(), logits.softmax(-1).tolist()
    likes = [dict(p=round(odds[i], 6), steps=plans[i]["steps"]) for i in sorted(plans, key=lambda i: (-scores[i], i)) if odds[i] >= LEAST]
    return dict(win=round(fitted(float(reached[-1]), stake), 6), likes=likes)


def identifier(s):
    return isinstance(s, str) and 0 < len(s) <= 96 and s.isprintable()


def address(req, op):
    """What an answer to the message names, if all of it can be named."""
    names, least = (("game", "n"), 0) if op == "page" else (("game", "point", "id"), 1)
    key = {k: req[k] for k in names}
    *words, number = key.values()
    require(all(map(identifier, words)) and type(number) is int and least <= number < 2**53)
    return key


def validate(req, view):
    require(set(req) <= {"v", "op", "game", "point", "id", "page", "previous", "targets", "ready", "think", "budget_ms"})
    require(req["ready"] is True, "not_ready")
    require(type(req["think"]) is bool)
    if "budget_ms" in req:
        require(type(req["budget_ms"]) is int and 0 <= req["budget_ms"] <= 60000)
    prev = req["previous"]
    if prev is not None:
        require(identifier(prev))
        kind, *args = prev.split()
        require(kind in BUTTONS | set(OBJECT) | {"play", "discard", "move_hand", "move_joker", "sort"})
        require(all(n.isascii() and n.isdecimal() for n in args))
    targets = req["targets"]
    require(isinstance(targets, dict) and set(targets) == set(ZONES), "stale_target")
    refs = []
    for zone in ZONES:
        row = targets[zone]
        require(type(row) is list and len(row) == len(view[zone]) and all(map(identifier, row)), "stale_target")
        refs.extend(row)
    require(len(set(refs)) == len(refs), "stale_target")


class Stopped(Exception):
    pass


class Job:
    def __init__(self, req, identity, page):
        self.req, self.identity, self.view, self.table = req, identity, page.view, page.table
        self.start = monotonic()
        self.stage = 0
        self.closed = self.triggered = False
        self.deadline = self.timer = self.action = None

    def elapsed(self):
        return round(1000 * (monotonic() - self.start), 3)

    def end(self, reason):
        with LOCK:
            if not self.closed:
                self.closed = True
                if self.timer:
                    self.timer.cancel()
                advice = None if reason in ("cancelled", "superseded", "shutdown") else self.action
                emit("end", **self.identity, reason=reason, stage=self.stage, triggered=self.triggered, action=advice, ms=self.elapsed())

    def check(self):
        with LOCK:
            if not self.triggered and not self.closed:
                self.triggered = True
                emit("thinking", **self.identity, ms=self.elapsed())
            if self.deadline is not None and monotonic() >= self.deadline:
                self.end("deadline")
            if self.closed:
                raise Stopped

    def completed(self, chosen):
        with LOCK:
            self.check()
            self.action = self.plans[int(chosen[0])]
            self.stage += 1
            emit("update", **self.identity, stage=self.stage, action=self.action, ms=self.elapsed())

    def run(self, model, estimate, threads):
        if self.closed:
            return
        try:
            with torch.inference_mode():
                self.decide(model, estimate, threads)
        except Stopped:
            return
        except (KeyError, TypeError, ValueError, IndexError, OverflowError, RuntimeError, RecursionError) as e:
            with LOCK:
                if not self.closed:
                    self.closed = True
                    if self.timer:
                        self.timer.cancel()
                    code = str(e).partition(":")[0]
                    if code not in ("terminal", "not_ready", "stale_target", "unsupported_action", "no_action"):
                        code = "missing" if isinstance(e, KeyError) else "invalid"
                    emit("error", **self.identity, code=code, ms=self.elapsed())
                    print("decision rejected:", type(e).__name__, code, file=sys.stderr, flush=True)

    def decide(self, model, estimate, threads):
        req = self.req
        begun = monotonic()
        validate(req, self.view)
        try:
            table, text = J.Table.live(self.table, estimate, threads, req["previous"], SAMPLE)
        except ValueError as exc:
            print("restore:", exc, file=sys.stderr, flush=True)
            raise
        info = json.loads(text)
        restored = (monotonic() - begun) * 1000
        self.plans = {c["index"]: plan(c, req["targets"]) for c in info["candidates"]}
        require(self.plans, "no_action")
        forced = len(self.plans) == 1
        rows = np.array([0], dtype=np.int64)
        if forced:
            # The network never learnt what such a state is worth: nothing is told of it.
            best, told = next(iter(self.plans)), {}
        else:
            view = table.observe()
            require(set(np.flatnonzero(view["offered"][0])) == self.plans.keys(), "invalid_candidates")
            logits, reached = thought.ask(model, view, rows)
            best, told = int(logits.argmax()), chances(logits[0], reached[0], self.view["stake"], self.plans)
        with LOCK:
            if self.closed:
                return
            self.action = self.plans[best]
            emit("immediate", **self.identity, action=self.action, phase=info["phase"], history=info["history"],
                 restore_ms=round(restored, 3), ms=self.elapsed(), **told)
            if not req["think"] or forced:
                return self.end("forced" if forced else "off")
            if "budget_ms" in req:
                seconds = req["budget_ms"] / 1000
                self.deadline = monotonic() + seconds
                self.timer = threading.Timer(seconds, self.end, args=("deadline",))
                self.timer.daemon = True
                self.timer.start()
        thought.think(model, table, rows, logits, reached[:, -1], STAGES, progress=self)
        self.end("complete" if self.triggered else "not_triggered")


def worker_done(future):
    if future.exception() is not None:
        # The worker is no longer trustworthy after an unexpected native or Python failure.
        print("worker failed:", type(future.exception()).__name__, file=sys.stderr, flush=True)
        os._exit(3)


def register(last, req, key):
    """The page now at hand, or None: a page that is not taken leaves none."""
    try:
        page = pages.register(last, req)
    except pages.Refused as e:
        print("page refused:", e.code, repr(e.__cause__), file=sys.stderr, flush=True)
        emit("page-error", **key, code=e.code)
        return None
    emit("page", **key, counts=page.counts.kept())
    return page


def serve(runtime, details):
    active, page, high, agreed = None, None, 0, False
    with ThreadPoolExecutor(max_workers=1) as pool:
        for raw in sys.stdin.buffer:
            key = {}
            try:
                require(len(raw) <= 1048576)
                req = json.loads(raw)
                require(type(req) is dict)
                op = req["op"]
                if op == "page":
                    # Whatever is wrong with it, the one before is no longer at hand.
                    if active:
                        active.end("superseded")
                    last, page = page, None
                if op in ("ask", "cancel", "page"):
                    key = address(req, op)
                require(type(req["v"]) is int and req["v"] == PROTOCOL, "protocol")
                if op == "hello":
                    require(not agreed, "already_negotiated")
                    require(isinstance(req["need"], list) and all(x in CAPS for x in req["need"]), "capability")
                    agreed = True
                    emit("ready", **details)
                    continue
                require(agreed, "handshake_required")
                if op == "page":
                    page = register(last, req, key)
                    continue
                with LOCK:
                    if op == "quit":
                        break
                    if op == "cancel":
                        require(active and active.identity == key and not active.closed, "stale")
                        active.end("cancelled")
                    else:
                        require(op == "ask")
                        require(key["id"] > high, "stale")
                        at = req["page"]
                        require(page and page.game == key["game"] and type(at) is int and at == page.n, "stale")
                        high = key["id"]
                        if active:
                            active.end("superseded")
                        active = Job(req, key, page)
                        pool.submit(active.run, *runtime).add_done_callback(worker_done)
            except (KeyError, ValueError, TypeError, RecursionError) as e:
                code = str(e) if str(e) in ("protocol", "capability", "handshake_required", "already_negotiated", "stale") else "invalid"
                emit("page-error" if "n" in key and code == "invalid" else "reject", **key, code=code)
        if active:
            active.end("shutdown")
    emit("bye")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="strict", newline="\n")
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, choices=range(1, 65), default=4)
    try:
        loaded = start(parser.parse_args().threads)
    except (ImportError, OSError, ValueError, RuntimeError, KeyError) as e:
        code = str(e) if str(e) in ("inputs_mismatch", "runtime_mismatch", "weights_corrupt", "engine_mismatch") else "startup_failed"
        if isinstance(e, FileNotFoundError):
            code = "missing_file"
        emit("fatal", code=code)
        sys.exit(2)
    serve(*loaded)
