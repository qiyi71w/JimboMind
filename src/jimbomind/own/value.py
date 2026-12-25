"""The survival critic. Milestone j is "the run gets past blind j at some time from now on". Getting past a later blind
takes getting past the earlier ones, so the chance to win is the product of the chances q_j to pass each blind once it
is reached, whatever antes a run repeats.

A blind may be played several times over, the run going on from one of the plays that cleared it. The share of those
that did is an unbiased estimate of the chance to clear it, and the product of the shares from a decision on one of the
chance to get as far. So a run teaches the chances of later blinds even where it would mostly have died before.

All arrays are [time, seat] with a last axis of blinds where one is named; `T` decisions per seat, then the state the
rollout stops in. `share` is 1 where a step played no blind and 0 where the run was lost."""

import torch
from torch import Tensor
from torch.nn import functional as F


def reach(q: Tensor, place: Tensor) -> Tensor:
    """The chance to get past every blind j from a state that faces blind `place`, by the chances to pass each one."""
    return torch.where(torch.arange(q.shape[-1], device=q.device) >= place[..., None], q, 1.0).cumprod(-1)


def trust(share: Tensor, plays: Tensor, chance: Tensor, word: float) -> tuple[Tensor, Tensor]:
    """How well a blind went is mostly luck, which the decisions before it need not learn from: `word` of it is replaced by
    the `chance` the critic gave the blind when it was about to be played. Returns the share that passes each step and the
    weight of the run that goes on after it, which makes up for the runs lost in all their plays."""
    fair = chance / (1 - (1 - chance) ** plays.clamp_min(1)).clamp_min(1e-6)
    passes = torch.where(plays > 0, word * chance + (1 - word) * share, share)
    return passes, torch.where((plays > 0) & (share > 0), word * fair + (1 - word) * share, share)


def survival(
    place: Tensor, share: Tensor, over: Tensor, passes: Tensor, goes: Tensor, after: tuple[Tensor, Tensor], said: Tensor,
    trace: Tensor, luck: Tensor | None = None,
) -> tuple[Tensor, Tensor, tuple[Tensor, Tensor]]:
    """For every decision and blind j, the part of its run that gets past j, and the part that goes on from there. `after`
    is the same for the state the rollout stops in, from what followed or from the critic. What comes after a state counts
    by its `trace` as it went and else as the critic said of the state, its chances to get past every blind being `said`.
    `luck` is how far those chances were better where a decision led than they are there on average; it is left out.
    Also returns what the decision before the first one goes by."""
    past, on = after
    j = torch.arange(past.shape[-1], device=place.device)
    out = past.new_empty(2, *place.shape, len(j))
    for t in reversed(range(len(place))):
        # A run that is over here has won, or its share is 0.
        ended, here, ahead = over[t][:, None], j == place[t][:, None], j > place[t][:, None]
        if luck is not None:
            past, on = past - luck[t], on - luck[t]
        past, on = torch.where(ended, 1.0, past), torch.where(ended, 1.0, on)
        on = torch.where(here | ahead, goes[t][:, None] * on, 1.0)
        later = torch.where(ahead, goes[t][:, None] * past, 1.0)
        # The decision a blind is played with learns how that went.
        out[0, t], out[1, t] = torch.where(here, share[t][:, None] * past, later), on
        past = torch.where(here, passes[t][:, None] * past, later)
        kept = trace[t][:, None]
        past, on = (kept * x + (1 - kept) * said[t] for x in (past, on))
    return out[0], out[1], (past, on)


def labels(past: Tensor, on: Tensor, place: Tensor) -> tuple[Tensor, Tensor]:
    """What teaches the passing chances: the part of a run that got to every blind and the part that got past it, nothing
    for the blinds behind."""
    j = torch.arange(past.shape[-1], device=place.device)
    got = torch.cat([torch.ones_like(on[..., :1]), on[..., :-1]], -1)
    got, ahead = torch.where(j == place[..., None], 1.0, got), j >= place[..., None]
    return got * ahead, past * ahead


def worth(q: Tensor, place: Tensor, best: Tensor, prize: Tensor) -> Tensor:
    """What a state is worth when getting past blind j for the first time pays `prize[j]`: `best` is the furthest blind
    the run has faced so far."""
    j = torch.arange(q.shape[-1], device=q.device)
    return torch.where(j >= best[..., None], prize * reach(q, place), 0.0).sum(-1)


def furthest(place: Tensor, over: Tensor, last: Tensor, start: Tensor) -> Tensor:
    """The furthest blind each run has faced at every decision and, one row more, when the rollout stops, given that at
    its `start`."""
    out = [torch.maximum(start, place[0])]
    for t in range(len(place)):
        there = place[t + 1] if t + 1 < len(place) else last
        out.append(torch.maximum(torch.where(over[t], 0, out[-1]), there))
    return torch.stack(out)


def paid(best: Tensor, prize: Tensor) -> Tensor:
    """What a run has been paid that has got as far as blind `best`."""
    return torch.cat([prize.new_zeros(1), prize.cumsum(0)])[best]


def advantages(
    share: Tensor, goes: Tensor, over: Tensor, had: Tensor, v: Tensor, then: Tensor, prize: Tensor, keep: Tensor,
) -> Tensor:
    """Generalised advantages for the prizes, undiscounted: the decisions before a step see `keep` of what it brings, the
    run that goes on after it counting by `goes` (see [`trust`]) there. At every decision a run `had` been paid so much and
    was worth `v` beyond it; `then` is the sum of both in the state after it, best the mean over all that chance might have
    brought there: so what it did bring stays out of the advantages."""
    out = torch.empty_like(v)
    trace = torch.zeros_like(v[0])
    for t in reversed(range(len(v))):
        # What the plays that cleared the blind lead to; a run that ends with one of them has won.
        there = torch.where(over[t], prize.sum(), then[t] + trace) - had[t]
        out[t] = share[t] * there - v[t]
        trace = keep[t] * (goes[t] * there - v[t])
    return out


def passing_loss(logits: Tensor, got: Tensor, past: Tensor) -> Tensor:
    """The cross-entropy of the passing chances, of the part of every run that got to the blind, summed over the blinds and
    averaged over the decisions. Being linear in both, it does not mind parts that only on average lie between 0 and 1."""
    return (got * F.softplus(logits) - past * logits).sum(-1).mean()
