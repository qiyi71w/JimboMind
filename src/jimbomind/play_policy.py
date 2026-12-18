"""Frozen FP32 policy for offline continuations, with teacher-forced likelihoods of complete legal plays."""
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager

import numpy as np

from .agent import GreedyPolicy
from .search import _picks, _row


class PlayPolicy(GreedyPolicy):
    def greedy(self, rows):
        actions, _, _ = self.forward(*(x[None] for x in rows))
        return [int(actions[0, 0]), *_picks(actions[0])]

    def log_probs(self, rows, actions):
        """One shared encoding. Score each declaration and ordered pick sequence, including its stop."""
        torch, model = self.torch, self.model
        with torch.inference_mode():
            obs, sel, mask, specs, ctx = (torch.as_tensor(x, device=self.dev) for x in rows)
            out = model(torch.cat((obs, sel))[None], extra=True)
            logp, _ = model.action_dist(out[0], out[3], mask.bool()[None])
            scores = []
            for i in range(0, len(actions), 512):
                batch = np.stack([_row(a, p) for a, *p in actions[i:i + 512]])
                chosen = torch.as_tensor(batch, dtype=torch.long, device=self.dev)
                verb = model.sel_vmap[chosen[:, 0]]
                lo, hi, eligible = specs[verb].long().unbind(1)
                picks = chosen[:, 1:]
                pmask = self._pick_masks(ctx, model.sel_ht[verb], picks)

                def repeat(t):
                    return t.expand(len(batch), *t.shape[1:])

                _, pick_lp, _ = model.pick_cards(repeat(out[2]), repeat(out[3]), verb, lo, hi, eligible,
                                                  picks=picks, hand_info=tuple(map(repeat, out[4])), pmask=pmask,
                                                  joker_h=repeat(out[5]))
                scores.append(logp[0, chosen[:, 0]] + pick_lp)
            result = torch.cat(scores).cpu().numpy()
        if (result <= -1e9).any():
            raise ValueError("policy rejects a wrapper-legal play")
        return result

    def _pick_masks(self, ctx, target, picks):
        # The spec's first-card bitmap is insufficient: a declared hand must remain achievable after each pick.
        torch, hs = self.torch, self.hand_select
        masker = hs.HandMasker(ctx.expand(len(picks), -1), target, boss=True)
        slots = torch.arange(hs.MAX_HAND, device=self.dev)
        selected = torch.zeros((len(picks), hs.MAX_HAND), dtype=torch.bool, device=self.dev)
        masks = []
        for card in picks.unbind(1):
            allowed, stop = masker.card_stop(selected)
            masks.append(hs.pack_allow(torch.cat((allowed, (stop | ~allowed.any(1))[:, None]), 1)))
            selected |= slots == card[:, None]
        return torch.stack(masks, 1)


def _load(checkpoint):
    global _policy
    _policy = PlayPolicy(checkpoint, device="cuda", autocast="none")
    return _policy.identity()


def _choose(rows, actions=None):
    return _policy.greedy(rows) if actions is None else _policy.log_probs(rows, actions)


@contextmanager
def frozen(checkpoint, expected):
    """Spawn without inheriting the evaluator's game state. Only send decision rows and visible candidates."""
    with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as worker:
        identity = worker.submit(_load, checkpoint).result()
        if identity["agent"] != expected:
            raise ValueError("policy identity mismatch")

        class Remote:
            device = identity["device"]

            def greedy(self, rows):
                return worker.submit(_choose, rows).result()

            def log_probs(self, rows, actions):
                return worker.submit(_choose, rows, actions).result()

        yield Remote()
