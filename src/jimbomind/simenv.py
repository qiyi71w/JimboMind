"""The simulator side of an evaluation: AnteZero's wrapper environment (`antezero_sim.BalatroCoreEnv`, the one the
trainer uses) under the evaluation settings, and the visible state of its game (`jimbomind.visible`).

Evaluation games are Gold stake, stop at the win (Endless Mode off), always hide face-down cards, and by default keep
the game's own softlocks (`disable_softlocks` off): a game the wrapper leaves without a legal action is an ordinary
loss.
"""
import json
from dataclasses import dataclass

from . import visible
from .panel import GOLD

DEV_ACTION_LIMIT = 3000


@dataclass(frozen=True)
class EvalSettings:
    action_limit: int = DEV_ACTION_LIMIT   # a game not over after this many actions is an agent fault
    disable_softlocks: bool = False
    reorder_mask: bool = False             # AnteZero's mask of joker reorders that cannot change the next action

    def eval_settings(self) -> dict:
        """The evaluation settings every record binds."""
        return {"stake": GOLD, "disable_softlocks": self.disable_softlocks, "action_limit": self.action_limit,
                "stop_at_win": True, "obs_hide_face_down": True}

    def action_layer(self) -> dict:
        """The action layer configuration every record binds."""
        return {"env": "antezero_sim.BalatroCoreEnv", "reorder_mask": self.reorder_mask}

    @classmethod
    def from_record(cls, rec):
        es, al = rec["eval_settings"], rec["action_layer"]
        if es["stake"] != GOLD or not es["obs_hide_face_down"] or not es["stop_at_win"]:
            raise ValueError(f"unsupported evaluation settings {es}")
        return cls(action_limit=es["action_limit"], disable_softlocks=es["disable_softlocks"],
                   reorder_mask=al["reorder_mask"])


class SimEnv:
    """One game at a time, writing the agent's inputs into row views of the harness's batch arrays: `rows` is
    (obs, sel, mask, specs, hctx) for one game."""

    def __init__(self, settings: EvalSettings):
        import antezero_sim

        groups, _ = antezero_sim.balatro_obs_layout()
        counts = next(off for name, off, _, _ in groups if name == "counts")
        self._pack_col = counts + 6   # COUNT_NAMES[6]: the cards of the open pack
        self._core = antezero_sim.BalatroCoreEnv(**self.options(settings))

    @staticmethod
    def options(settings: EvalSettings) -> dict:
        """The wrapper's options under `settings`."""
        return {"max_steps": settings.action_limit, "endless_ante": 8, "disable_softlocks": settings.disable_softlocks,
                "obs_hide_face_down": True, "reorder_mask": settings.reorder_mask}

    @classmethod
    def mask_check(cls, settings: EvalSettings):
        """The spot checks of the reorder mask (`jimbomind.maskcheck`) for one game slot; None with the mask off."""
        if not settings.reorder_mask:
            return None
        from .maskcheck import MaskCheck

        return MaskCheck(cls.options(settings), cls.dims(), GOLD)

    @staticmethod
    def dims():
        """(obs, sel, mask, verbs, hctx) widths of the arrays."""
        import antezero_sim

        return antezero_sim.balatro_obs_layout()[1], 44, 152, 32, 32

    def reset(self, deck: str, seed: str, rows) -> int:
        """Starts the opening (deck, seed) at Gold stake; returns its starting ante."""
        self._core.set_deck(deck, GOLD)
        self._core.reset_into(None, seed, *rows)
        return int(self._core.deck_stats()["ante"])

    def reset_game(self, game, rows, *, jokers_reordered=False):
        """Starts an episode in a copy of `game` (an `antezero_sim.Game` at a decision point, such as a skeleton from
        `jimbomind.skeleton`), as if the game had been played to it: `jokers_reordered` says the last action was a
        joker reorder, which leaves no second one legal."""
        self._core.reset_game_into(game, *rows, jokers_reordered=jokers_reordered)

    def clone(self):
        """An independent copy of this environment at the same point of the same episode."""
        twin = object.__new__(SimEnv)
        twin._pack_col, twin._core = self._pack_col, self._core.clone()
        return twin

    def step(self, action: int, picks, rows) -> dict:
        """One action with its card picks. The info has the wrapper's keys (`ante`, `blinds`, `terminated`,
        `truncated`, `illegal`, `dead_end`, ...) and `softlock`: the game ended with no legal action, either at the
        wrapper (`dead_end`) or inside an open pack the game cannot leave (the game's own softlock)."""
        info = self._core.step_into(int(action), list(picks), *rows)
        info["softlock"] = bool(info["dead_end"] or (info["terminated"] and rows[0][self._pack_col] > 0))
        return info

    def game(self):
        """A copy of the full game (`antezero_sim.Game`), hidden state included: for the harness's own use, never
        for the agent."""
        return self._core.game()

    def visible(self) -> bytes:
        """The visible state of the game as it is now, encoded (`jimbomind.visible`)."""
        game = self._core.game()
        return visible.encode(visible.project(json.loads(game.state_json()), game.legal_codes()))

    def resample_hidden(self, seed: str, rows):
        """Resamples what the player cannot know of the game (`Game.resample_hidden`) and rewrites `rows`."""
        self._core.resample_hidden_into(seed, *rows)
