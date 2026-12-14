"""The independent judge: whether a game is a Gold-stake win, read from its trajectory alone.

A trajectory is the game's starting ante and, for every step, the ante after the step and how many rounds the step
ended without a game over (the environment's `ante` and `blinds`). The game is won when a step ends the boss round of
ante 8 without a game over: that step ends a round and raises the ante from 8 to 9, since the game raises the ante
by exactly one when, and only when, a boss round ends without a game over (`end_round`, `ease_ante(1)`). Mr. Bones'
save ends the round without a game over, so it counts; a loss to the final boss ends no round and raises no ante, so
it does not, whatever the environment's win flags say; what happens after the win (Endless Mode) does not matter.
No win flag of any environment is read.
"""
from dataclasses import dataclass

JUDGE_VERSION = "judge-v1"
WIN_ANTE = 8


@dataclass
class Judge:
    """Fed one step at a time (`observe`), so the harness can stop a game at its win."""
    ante: int                 # the ante before the next step
    won: bool = False
    win_step: int = -1        # 1-based index of the step that won, -1 if none
    steps: int = 0

    def observe(self, ante_after: int, rounds_ended: int) -> bool:
        """One step: the ante after it and the rounds it ended. Returns whether the game is won (so far)."""
        self.steps += 1
        if (not self.won and rounds_ended > 0 and self.ante == WIN_ANTE
                and ante_after == WIN_ANTE + 1):
            self.won, self.win_step = True, self.steps
        self.ante = ante_after
        return self.won


def judge(start_ante: int, steps) -> bool:
    """Whether the trajectory (start ante, steps as mappings with "ante" and "blinds") is a Gold-stake win."""
    j = Judge(start_ante)
    for s in steps:
        j.observe(int(s["ante"]), int(s["blinds"]))
    return j.won
