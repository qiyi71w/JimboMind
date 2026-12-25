"""The survival critic. Milestone j is "the run gets past blind j at some time from now on". Getting past a later blind
takes getting past the earlier ones, so the chance to win is the product of the chances q_j to pass each blind once it
is reached, whatever antes a run repeats. A run that dies early still teaches the chances of the blinds it saw.

All arrays are [time, seat] with a last axis of blinds where one is named; `T` decisions per seat, then the state the
rollout stops in."""

import torch
from torch import Tensor
from torch.nn import functional as F


def progress(place: Tensor, last: Tensor, over: Tensor, end: Tensor) -> tuple[Tensor, Tensor]:
    """How far each run gets from every decision on: the furthest blind it faces, one past the last if it wins; and
    whether that is final, the run having ended within the rollout. `end` is where a run that is over ended."""
    furthest, closed = torch.empty_like(place), torch.empty_like(over)
    ahead, done = last, torch.zeros_like(over[0])
    for t in reversed(range(len(place))):
        ahead = torch.maximum(torch.where(over[t], end[t], ahead), place[t])
        done = done | over[t]
        furthest[t], closed[t] = ahead, done
    return furthest, closed


def labels(place: Tensor, furthest: Tensor, closed: Tensor, last: Tensor, q_last: Tensor) -> tuple[Tensor, Tensor]:
    """The target and weight of every passing chance: 1 for the blinds passed, 0 for the one that ended the run, and
    past an open run's furthest blind what the critic says of the state it stopped in, weighted by its chance to get
    there."""
    blinds = q_last.shape[-1]
    j = torch.arange(blinds, device=place.device)
    from_last = torch.where(j >= last[:, None], q_last, 1.0).cumprod(-1)  # chance to get past j from the last state
    before = torch.cat([torch.ones_like(from_last[:, :1]), from_last[:, :-1]], -1)
    at, far = place[..., None], furthest[..., None]
    passed, stopped = j < far, j == far
    # An open run that fell back behind its furthest blind has to pass the blinds between again.
    target = torch.where(stopped, from_last, q_last)
    weight = torch.where(stopped, 1.0, before)
    target = torch.where(closed[..., None], 0.0, target)
    weight = torch.where(closed[..., None], stopped.float(), weight)
    return torch.where(passed, 1.0, target), torch.where(j < at, 0.0, torch.where(passed, 1.0, weight))


def worth(q: Tensor, place: Tensor, best: Tensor, prize: Tensor) -> Tensor:
    """What a state is worth when getting past blind j for the first time pays `prize[j]`: `best` is the furthest blind
    the run has faced so far."""
    j = torch.arange(q.shape[-1], device=q.device)
    reach = torch.where(j >= place[..., None], q, 1.0).cumprod(-1)
    return torch.where(j >= best[..., None], prize * reach, 0.0).sum(-1)


def advantages(
    place: Tensor, last: Tensor, over: Tensor, end: Tensor, start_best: Tensor, q: Tensor, q_last: Tensor, prize: Tensor,
    keep: float,
) -> tuple[Tensor, Tensor]:
    """Generalised advantages for the prizes, undiscounted, with trace `keep`. Also returns the furthest blind each run
    has faced when the rollout stops, to go on with."""
    paid = torch.cat([prize.new_zeros(1), prize.cumsum(0)])  # what passing the first k blinds has paid
    best = torch.empty_like(place)
    so_far = start_best
    for t in range(len(place)):
        so_far = torch.maximum(so_far, place[t])
        best[t] = so_far
        so_far = torch.where(over[t], 0, so_far)
    best_last = torch.maximum(so_far, last)
    v, v_last = worth(q, place, best, prize), worth(q_last, last, best_last, prize)
    out = torch.empty_like(v)
    trace = torch.zeros_like(v_last)
    for t in reversed(range(len(place))):
        next_v, next_best = (v[t + 1], best[t + 1]) if t + 1 < len(place) else (v_last, best_last)
        after = torch.where(over[t], torch.maximum(best[t], end[t]), next_best)
        gain = paid[after] - paid[best[t]] + torch.where(over[t], 0.0, next_v) - v[t]
        trace = gain + keep * torch.where(over[t], 0.0, trace)
        out[t] = trace
    return out, best_last


def passing_loss(logits: Tensor, target: Tensor, weight: Tensor) -> Tensor:
    """Summed over the blinds, averaged over the decisions."""
    return (F.binary_cross_entropy_with_logits(logits, target, reduction="none") * weight).sum(-1).mean()
