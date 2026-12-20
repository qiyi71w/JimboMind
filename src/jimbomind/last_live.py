"""Development agent: last or penultimate hand, on player-visible evidence only."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from . import budget, lasthand as lh, protocol, rescue, skeleton, visible
from .play_policy import PlayPolicy
from .search import _picks, _row
from .simenv import EvalSettings, SimEnv

UNITS = 1012.18
# Any possible random contribution to scoring precludes the stronger classification.
CHANCE = {lh.MISPRINT, "j_bloodstone", "j_space", "j_reserved_parking", "j_business"}


def _draw(game, state, rng, rows, reordered):
    drawn = skeleton.draw(game, state["available"], rng)
    if drawn is None:
        return None
    layer = SimEnv(EvalSettings(reorder_mask=True))
    scratch = lh._rows()
    layer.reset_game(drawn, scratch, jokers_reordered=reordered)
    return drawn if all(np.array_equal(x, y) for x, y in zip(rows, scratch)) else None


def _lower(game):
    bounded = lh._load(lh.lower_bound(json.loads(game.state_json())))
    layer, scratch = SimEnv(EvalSettings(reorder_mask=True)), lh._rows()
    layer.reset_game(bounded, scratch)
    return bounded, layer, scratch


def evidence(state, rows, played, reordered, simulate, event):
    """A real failure witness suffices for risk, not for the replacement's guarantee."""
    hand = state["hand"]
    forced = tuple(i for i, c in enumerate(hand) if c.get("forced_selection"))
    play = (*forced, *played[1:])
    reasons = rescue.proof_exclusions(state, play)
    if reasons:
        return {}, reasons[0]
    jokers = {j["key"] for j in state["jokers"]}
    chance = bool(jokers & CHANCE) or any(c["key"] == "m_lucky" for c in hand)
    rng = np.random.default_rng(0)
    game = simulate(1, skeleton.skeleton, state, rows[0], rng=rng)
    codes = lh.steps(play, len(hand))
    event.update(draws=0, filtered=0)
    for _ in range(16 if chance else 1):
        drawn = simulate(1, _draw, game, state, rng, rows, reordered)
        event["draws"] += 1
        if drawn is None:
            event["filtered"] += 1
            continue
        if not simulate(1, lh._play_result, drawn, codes).passed:
            break
    else:
        return {}, "roundtrip" if event["draws"] == event["filtered"] else "no_failure"

    event["risk"] = "possible" if chance else "certain"
    bounded, layer, scratch = simulate(1, _lower, game)
    verbs = [v for v in lh.PLAY_ACTIONS if rows[2][v]]
    scores, skipped = rescue.alternatives(state, played, bounded, layer, scratch, verbs, simulate)
    if skipped:
        return {}, skipped[0]
    if not scores:
        return {}, "no_proof"
    event.update(candidates=len(scores), need=state["blind"]["chips"] - state["chips"])
    return scores, None


def _audit(event):
    # One short write so workers can share a redirected stderr. No return channel to the agent.
    os.write(2, ("last-live " + json.dumps(event) + "\n").encode())


class LastHandPolicy(PlayPolicy):
    penultimate = False

    def __init__(self, checkpoint, *, penultimate=False):
        super().__init__(checkpoint, device="cuda", autocast="none")
        agent = self.identity()["agent"]
        self.penultimate = penultimate
        agent.update(kind="penultimate-live-v1" if penultimate else "last-live-v1", budget=UNITS)
        agent["inference"].update(policy="pure_model_plus_aids", aids=["penultimate" if penultimate else "last_hand"])
        for name in ("last_live", "play_policy", "rescue", "lasthand", "simenv"):
            agent["code"][name] = hashlib.sha256(Path(__file__).with_name(name + ".py").read_bytes()).hexdigest()
        self.games = {}

    def begin(self, slot, agent_seed):
        self.games[slot] = (agent_seed, 0, False)
        _audit({"game": agent_seed, "begin": True})

    def _best_play(self, rows, scores):
        candidates = sorted(scores)
        return candidates[np.argmax(self.log_probs(rows, candidates))]

    def act(self, slots, obs, sel, mask, specs, hctx, states, prims):
        actions = super().act(slots, obs, sel, mask, specs, hctx, states, prims)
        for i, slot in enumerate(slots):
            game, step, reordered = self.games[slot]
            verb = int(actions[i, 0])
            self.games[slot] = (game, step + 1, verb == skeleton.REORDER_JOKERS)
            if verb not in lh.PLAY_ACTIONS:
                continue
            with prims.decision(slot):
                state = visible.decode(states[i])
                if state["hands_left"] != (2 if self.penultimate else 1):
                    continue
                rows = tuple(x[i] for x in (obs, sel, mask, specs, hctx))
                original = [verb, *_picks(actions[i])]
                event = {"game": game, "step": step, "original": original}

                def simulate(n, fn, *args, **kwargs):
                    return prims.simulate(slot, fn, *args, calls=n, **kwargs)

                try:
                    reason = "exhausted"
                    if prims.remaining(slot) > 0:
                        scores, reason = evidence(state, rows, original, reordered, simulate, event)
                        if scores:
                            # The free forward is spent. Even with meter rounding, this prefix
                            # alone forces refusal if truncated. Only full batches can run.
                            samples = min(len(scores), int(prims.remaining(slot)) + 2)
                            best = prims.forward([slot] * samples, self._best_play, rows, scores)
                            event.update(choice=best, lower=scores[best])
                            reason = "changed"
                except budget.BudgetExhausted:
                    reason = "budget"
                except skeleton.DecodeError:
                    reason = "decode"
                except lh.Unreplayable:
                    reason = "score_mismatch"
                if reason == "changed":
                    a, *picks = event["choice"]
                    actions[i] = _row(a, picks)
                _audit(dict(event, result=reason, remaining=prims.remaining(slot)))
        return actions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--penultimate", action="store_true")
    args = parser.parse_args()
    protocol.serve(LastHandPolicy(args.checkpoint, penultimate=args.penultimate))
