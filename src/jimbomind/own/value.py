"""What states are worth, by the chances to survive. Milestone j is "the run gets past blind j at some time from now on".
Getting past a later blind takes getting past the earlier ones, so the chance to win is the product of the chances q_j to
pass each blind once it is reached, whatever antes a run repeats.

All arrays are [time, seat] with a last axis of blinds where one is named; `T` decisions per seat, then the state the
rollout stops in. `lost` is where a step ended its run with a blind not cleared."""

import torch
from torch import Tensor
from torch.nn import functional as F


def reach(q: Tensor, place: Tensor) -> Tensor:
    """The chance to get past every blind j from a state that faces blind `place`, by the chances to pass each one."""
    return torch.where(torch.arange(q.shape[-1], device=q.device) >= place[..., None], q, 1.0).cumprod(-1)


def survival(place: Tensor, lost: Tensor, over: Tensor, said: Tensor, trace: float | Tensor, luck: Tensor | None = None) -> Tensor:
    """For every decision and blind j, whether its run gets past j. `said` are the chances to get past every blind the
    network gave each state and, one row more, the one the rollout stops in. What comes after a state counts by `trace` as it
    went and else as said of the state. `luck` is how far the chances were better where a decision led than they are there
    on average; it is left out."""
    past = said[-1]
    trace = torch.as_tensor(trace, dtype=past.dtype, device=past.device).expand(place.shape)[..., None]
    j, out = torch.arange(past.shape[-1], device=place.device), past.new_empty(*place.shape, past.shape[-1])
    for t in reversed(range(len(place))):
        if luck is not None:
            past = past - luck[t]
        # A run that is over here has won, or is lost.
        past = torch.where(over[t][:, None], (~lost[t][:, None]).to(past.dtype), past)
        out[t] = past = torch.where(j >= place[t][:, None], past, 1.0)
        past = trace[t] * past + (1 - trace[t]) * said[t]
    return out


def labels(past: Tensor, place: Tensor) -> tuple[Tensor, Tensor]:
    """What teaches the passing chances: the part of a run that got to every blind and the part that got past it, nothing
    for the blinds behind."""
    j = torch.arange(past.shape[-1], device=place.device)
    got = torch.cat([torch.ones_like(past[..., :1]), past[..., :-1]], -1)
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


def advantages(lost: Tensor, over: Tensor, had: Tensor, v: Tensor, then: Tensor, prize: Tensor, keep: float | Tensor) -> Tensor:
    """Generalised advantages for the prizes, undiscounted: the decisions before a step see `keep` of what it brings. At
    every decision a run `had` been paid so much and was worth `v` beyond it; `then` is the sum of both in the state after
    it, best the mean over all that chance might have brought there: so what it did bring stays out of the advantages."""
    out, keep = torch.empty_like(v), torch.as_tensor(keep, dtype=v.dtype, device=v.device).expand(v.shape)
    trace = torch.zeros_like(v[0])
    for t in reversed(range(len(v))):
        # A run that ends otherwise than by losing has won.
        there = torch.where(over[t], prize.sum(), then[t] + trace) - had[t]
        out[t] = torch.where(lost[t], 0.0, there) - v[t]
        trace = keep[t] * out[t]
    return out


def passing_loss(logits: Tensor, got: Tensor, past: Tensor) -> Tensor:
    """The cross-entropy of the passing chances, of the part of every run that got to the blind, summed over the blinds and
    averaged over the decisions. Being linear in both, it does not mind parts that only on average lie between 0 and 1."""
    return (got * F.softplus(logits) - past * logits).sum(-1).mean()
