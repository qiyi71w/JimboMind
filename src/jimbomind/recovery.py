"""Offline continuation audit and single-controller recovery drill. No trainer or runtime access."""
import io
import json
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path

from . import runfiles as rf
from .versions import ADMITTED_WHEEL_SHA256, FORK_COMMIT, FORK_REPO

SOURCE = "236f5e349fd076cb0149e54a91da1185a9227efbc29b71a8aacad5348420680b"
BASE = 20_000
CURSOR = 1_310_724_096
BATCH = 1024
UPDATE = BATCH * 64
# Quarantine the entire historical prefix, including the old seed=1 and seed=2 blocks.
HISTORY_END = 3_000_000_000
STAGES = ("probe", "screen", "validation1", "validation2", "validation3")


def audit_source(checkpoint, run_json, wheel):
    """Cross-check the full archive against its final evaluation (which hashes tensors only)."""
    data = Path(checkpoint).read_bytes()
    if sha256(data).hexdigest() != SOURCE:
        raise ValueError("not the full final checkpoint")
    run = json.loads(Path(run_json).read_text())
    version = {"simulator": "antezero", "source": FORK_REPO, "commit": FORK_COMMIT,
               "fork": True, "wheel_sha256": ADMITTED_WHEEL_SHA256}
    if (run["run_version"] != version or rf.sha256_file(wheel) != ADMITTED_WHEEL_SHA256
            or run["action_layer"]["reorder_mask"] is not True):
        raise ValueError("simulator or reorder mask mismatch")

    import torch
    from .agent import weights_sha256

    ck = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    weights = weights_sha256(ck["model"])
    if (run["agent"]["weights_sha256"] != weights
            or run["agent"]["model_config"] != json.loads(json.dumps(ck["config"]))):
        raise ValueError("network mismatch")
    state = ck["state"]
    groups = [g for opt in ck["opt"] for g in opt["param_groups"]]
    rates = [g["lr"] for g in groups]
    slots = [len(opt["state"]) for opt in ck["opt"]]
    curriculum = {k: len(v) for k, v in ck["combos"].items()}
    if ((state["update"], state["steps"], state["games"], state["next_seed"])
            != (BASE, BASE * UPDATE, 6_301_175, CURSOR)
            or state["kl_ctl"] != {"m": 0.36598832426848926, "ema": 0.0013247937119893385}
            or rates != [1.8299416213424463e-5] * 3 or slots != [35, 84]
            or [len(g["params"]) for g in groups] != [35, 78, 7]
            or curriculum != dict.fromkeys(("unlocked", "passed", "combo_games", "combo_wins", "combo_recent"), 15)
            or len(ck["completion"][8]) != 150):
        raise ValueError("inconsistent continuation state")
    return dict(sha256=SOURCE, weights=weights, simulator=version, reorder_mask=True, state=state,
                model_tensors=len(ck["model"]), optimizer_slots=slots, rates=rates, curriculum=curriculum,
                completion=len(ck["completion"][8]), excluded=[0, HISTORY_END])


def _count(n, minimum=0):
    if type(n) is not int or n < minimum:
        raise ValueError(f"expected integer >= {minimum}")
    return n


@dataclass(frozen=True)
class Limits:
    updates: int
    losses: tuple[int, ...]  # one allowance per restart, including exact restarts
    budget: int             # integer billing units throughout a drill

    def size(self):
        _count(self.budget, 1)
        return UPDATE * _count(self.updates, 1) + BATCH * (1 + len(self.losses)) + sum(map(_count, self.losses))


@dataclass(frozen=True)
class Group:
    start: int
    streams: tuple[int, ...]
    control: Limits
    candidate: Limits

    @property
    def end(self):
        return self.start + max(self.control.size(), self.candidate.size())


def _check_plan(groups):
    streams = set()
    end = HISTORY_END
    if not groups or not groups.keys() <= set(STAGES):
        raise ValueError("unknown or empty stage plan")
    for group in sorted(groups.values(), key=lambda g: g.start):
        if not all(isinstance(seq, tuple) for seq in (group.streams, group.control.losses, group.candidate.losses)):
            raise ValueError("streams and losses must be immutable tuples")
        if _count(group.start) < end:
            raise ValueError("historical or cross-group overlap")
        end = group.end
        if len(group.streams) != 1 + max(len(group.control.losses), len(group.candidate.losses)):
            raise ValueError("missing or excess streams")
        for seed in group.streams:
            if _count(seed) in streams:
                raise ValueError("reused stream")
            streams.add(seed)


class Drill:
    """Simulate resets, saves and lost mirrors. The controller survives trainer disconnects.

    A fresh directory holds the plan, pre-use receipts and simulated checkpoint bytes. Keep the
    controller's receipt hashes outside the rollback domain: missing or stale records stop the drill.
    """
    def __init__(self, directory, groups):
        _check_plan(groups)
        self.directory = Path(directory)
        self.directory.mkdir()
        self._groups = dict(groups)
        self._receipts = {}
        self._write("plan.json", {k: {**asdict(g), "end": g.end} for k, g in groups.items()})

    def _write(self, name, value):
        path = self.directory / name
        rf.write_json_atomic(path, value)
        self._receipts[name] = rf.sha256_file(path)

    def _read(self, name):
        path = self.directory / name
        if not path.is_file() or rf.sha256_file(path) != self._receipts[name]:
            raise ValueError(f"lost or stale recovery record: {name}")
        return json.loads(path.read_text())

    def report(self, stage, arm):
        self._read("plan.json")
        if arm not in ("control", "candidate") or stage not in self._groups:
            raise ValueError("unknown arm or stage")
        name = f"{stage}-{arm}.json"
        if name not in self._receipts:
            return dict(segments=[], effective=[], spent=0, void=[])
        return self._read(name)

    def run(self, stage, arm, *, mirror, updates, quote, charge, disconnect=False, completed=None):
        """Request `updates` updates; simulate a disconnect after `completed` saves (possibly zero).
        `mirror` is the digest of an effective save, or SOURCE. Only a clean stop proves exact use.
        """
        completed = updates if completed is None else completed
        if type(disconnect) is not bool or _count(completed) > _count(updates, 1) or (not disconnect and not completed):
            raise ValueError("invalid interruption")
        _count(charge)  # simulated bill, known only at settlement; it can exceed the quote
        receipt = self._reserve(stage, arm, mirror, updates, quote)
        n, saved, seed = receipt['segment'], receipt['update'], receipt['start'] + BATCH
        saves = []
        for u in range(saved + 1, saved + completed + 1):
            seed += UPDATE
            path = self.directory / f"{stage}-{arm}-{n}-{u}.json"
            row = dict(segment=n, update=u, steps=u * UPDATE, next_seed=seed, stream=receipt['stream'], arm=arm)
            rf.write_json_atomic(path, row)
            saves.append(dict(row, file=path.name, sha256=rf.sha256_file(path)))
        return self._settle(stage, arm, saves, disconnect, charge)

    def _reserve(self, stage, arm, mirror, updates, quote):
        _count(updates, 1)
        book = self.report(stage, arm)
        history, log = book["segments"], book["effective"]
        n = len(history)
        group = self._groups[stage]
        limits = getattr(group, arm)
        if book["spent"] + _count(quote, 1) > limits.budget:
            raise ValueError("insufficient budget")
        if n > len(limits.losses):
            raise ValueError("restart limit")
        if mirror == SOURCE:
            saved, cursor = BASE, CURSOR
        else:
            ck = next((row for row in log if row["sha256"] == mirror), None)
            if ck is None or rf.sha256_file(self.directory / ck["file"]) != mirror:
                raise ValueError("unknown or damaged mirror")
            saved, cursor = ck["update"], ck["next_seed"]
        if saved + updates > BASE + limits.updates:
            raise ValueError("update limit")

        # Treat the original checkpoint as position S, even if the very first save was lost.
        position = group.start if saved == BASE else cursor
        start = position
        if n:
            previous = history[-1]
            if "used" not in previous:
                raise ValueError("unsettled segment")
            if previous["disconnect"] or position != previous["used"][1]:
                start = previous["upper"]
                # Resets have their own allowance. Earlier lost work was charged on earlier restarts;
                # only the discarded effective updates and the latest uncertain suffix are new.
                loss = (len(log) - (saved - BASE)) * UPDATE + start - previous["used"][1]
                if loss > limits.losses[n - 1]:
                    raise ValueError("rollback loss limit")
        upper = start + BATCH + UPDATE * updates
        if upper > group.end:
            raise ValueError("insufficient reservation")

        del log[saved - BASE:]
        segment = dict(segment=n, sha256=mirror, update=saved, steps=saved * UPDATE, next_seed=cursor,
                       start=start, upper=upper, stream=group.streams[n], quote=quote)
        history.append(segment)
        if position < start:
            segment["abandoned"] = [position, start]
            book["void"] = [[a, b] for a, b in book["void"] if b <= position] + [[position, start]]
        name = f"{stage}-{arm}.json"
        self._write(name, book)  # before even the reset
        return self.report(stage, arm)["segments"][-1]

    def _settle(self, stage, arm, saves, disconnect, charge):
        name = f"{stage}-{arm}.json"
        book = self.report(stage, arm)
        segment, log = book['segments'][-1], book['effective']
        seed = segment['start'] + BATCH
        for u, row in enumerate(saves, segment['update'] + 1):
            seed += UPDATE
            if (seed > segment['upper'] or row['next_seed'] != seed or row['steps'] != u * UPDATE
                    or row['update'] != u or row['arm'] != arm or row['stream'] != segment['stream']
                    or row['segment'] != segment['segment'] or rf.sha256_file(self.directory / row['file']) != row['sha256']):
                raise ValueError('invalid checkpoint sequence')
        segment.update(used=[segment['start'], seed], disconnect=disconnect, saves=saves, charge=charge)
        log.extend(saves)
        book["spent"] += charge
        self._write(name, book)
        return segment
