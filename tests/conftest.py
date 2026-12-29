import signal
import sys
import time
from collections import Counter
from pathlib import Path

import pytest

from jimbomind.panel import DECKS, Opening, Panel

AGENTS = Path(__file__).parent / "agents" / "scripted.py"


def agent_cmd(*args):
    return [sys.executable, str(AGENTS), *args]


def make_panel(seeds, deck="b_red"):
    openings = tuple(Opening(deck, s, i, i) for i, s in enumerate(seeds))
    return Panel("test-panel", "0" * 64, openings)


def make_deck_panel(per_deck):
    """per_deck openings for each of the 15 decks, seeds "<deck index>-<i>", in panel order (deck-major)."""
    openings = tuple(Opening(d, f"{k:02d}-{i}", i, k * per_deck + i)
                     for k, d in enumerate(DECKS) for i in range(per_deck))
    return Panel("test-panel", "0" * 64, openings)


class PanicException(BaseException):
    """Stands in for PyO3's PanicException (a Rust panic), which derives from BaseException."""


def fake_env_factory(scenarios, obs_width=4):
    """An environment class whose game for seed S follows scenarios[S], a dict:
    - "end": "win" (the round ending ante 8's boss), "loss" (game over at ante 8 with the env's win flag set),
      "softlock" (the wrapper has no legal action left) or "never";
    - "length": the step that ends it;
    - "crash_attempts": how many first attempts raise at step 3 (a simulator error); "panic": True makes that a
      Rust-style panic;
    - "reset_delay": seconds each start takes;
    - "interrupt": raise KeyboardInterrupt when the game starts (the evaluation process being stopped).
    Action 0 is always legal, action 2 never is."""
    attempts = Counter()

    class FakeEnv:
        def __init__(self, settings):
            self.settings = settings

        @staticmethod
        def dims():
            return obs_width, 2, 3, 1, 1

        def reset(self, deck, seed, rows):
            sc = scenarios[seed]
            if sc.get("interrupt"):
                raise KeyboardInterrupt
            self.sc, self.n = sc, 0
            time.sleep(sc.get("reset_delay", 0))
            self.attempt = attempts[seed]
            attempts[seed] += 1
            rows[2][:] = (1, 1, 0)
            return 8

        def step(self, action, picks, rows):
            info = {"ante": 8, "blinds": 0, "terminated": False, "truncated": False, "illegal": False,
                    "dead_end": False, "won": False, "softlock": False}
            if rows[2][action] == 0:
                info["illegal"] = True
                return info
            self.n += 1
            if self.n == 3 and self.attempt < self.sc.get("crash_attempts", 0):
                if self.sc.get("panic"):
                    raise PanicException("called `Option::unwrap()` on a `None` value")
                raise RuntimeError(f"unimplemented mechanic in {self.sc['end']} game")
            if self.n == self.sc.get("length"):
                end = self.sc["end"]
                if end == "win":
                    info.update(ante=9, blinds=1, terminated=True, won=True)
                elif end == "loss":
                    info.update(terminated=True, won=True)
                elif end == "softlock":
                    info.update(terminated=True, dead_end=True, softlock=True)
            if self.n >= self.settings.action_limit and not info["terminated"]:
                info["truncated"] = True
            return info

        def visible(self):
            return b'{"format":"fake","step":%d}' % self.n

    FakeEnv.attempts = attempts
    return FakeEnv


@pytest.fixture
def trains():
    """For a test that trains in its own process: what training sets for all of that is put back afterwards."""
    torch = pytest.importorskip("torch")
    tf32, stop = torch.backends.cuda.matmul.allow_tf32, signal.getsignal(signal.SIGTERM)
    yield
    torch.backends.cuda.matmul.allow_tf32 = tf32
    signal.signal(signal.SIGTERM, stop)


@pytest.fixture
def run_dir(tmp_path):
    return tmp_path / "run"
