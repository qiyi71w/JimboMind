"""Replaying a record on the simulator: its opening and its actions alone, under the record's settings.

A naturally ended game (won, lost, softlock) replays to the same ending, final ante and judge result. Faulted games
are not replayable by contract (a crash or the action limit leaves no natural end).
"""
import numpy as np

from . import records
from .judge import Judge
from .simenv import EvalSettings, SimEnv


def replay(rec, env_factory=SimEnv, *, observe=None) -> dict:
    """{"won", "final_ante", "ending", "softlock", "n_actions"} of the record's actions replayed from its opening."""
    if rec["ending"] not in records.NATURAL:
        raise ValueError(f"{rec['opening']['id']} ended in {rec['ending']}, which is not replayable")
    settings = EvalSettings.from_record(rec)
    d = env_factory.dims()
    rows = (np.zeros(d[0], np.float32), np.zeros(d[1], np.float32), np.zeros(d[2], np.uint8),
            np.zeros((d[3], 3), np.int32), np.zeros(d[4], np.int32))
    env = env_factory(settings)
    judge = Judge(env.reset(rec["opening"]["deck"], rec["opening"]["seed"], rows))
    out = {"won": False, "final_ante": judge.ante, "ending": None, "softlock": False, "n_actions": 0}
    for i, (a, *picks) in enumerate(rec["actions"], 1):
        if observe is not None:
            # The step overwrites the action layer's rows in place. Snapshot only the public inputs we need.
            state, legal, specs = env.visible(), rows[2].nonzero()[0].tolist(), rows[3].copy()
        info = env.step(a, picks, rows)
        if observe is not None:
            observe(state, legal, specs, [a, *picks], int(info["blinds"]))
        out["n_actions"], out["final_ante"] = i, int(info["ante"])
        if info["illegal"]:
            out["ending"] = "illegal"
            break
        if judge.observe(int(info["ante"]), int(info["blinds"])):
            out["won"], out["ending"] = True, records.WON
            break
        if info["terminated"]:
            out["ending"], out["softlock"] = records.LOST, bool(info["softlock"])
            break
    return out


def matches(rec, result) -> bool:
    return (result["ending"] == rec["ending"] and result["won"] == rec["won"]
            and result["final_ante"] == rec["final_ante"] and result["softlock"] == rec["softlock"]
            and result["n_actions"] == rec["n_actions"])
