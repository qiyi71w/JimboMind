"""Plays the round at hand out in thought before a move is made: the moves the policy likes best are made on copies of the run,
with all that is hidden dealt anew, alike for all of them, and the policy plays the copies on to the end of the round. A run
lost there is worth nothing; of the others the network says what their chances to win are."""

import numpy as np
import torch
from torch import Tensor

import jimbomind_native as J
from jimbomind.own import value
from jimbomind.own.net import Batch, Net

SURE = 0.97  # a move the policy is as sure of as this is made at once
LEAST = 0.002  # moves it likes less than this are not tried
ERRORS = 1.0  # by how many of its errors another move has to be better than the policy's own


def stages(told: str) -> list[tuple[int, int]]:
    """From "8:6,24:3": on how many deals to try how many moves, one stage after another."""
    out = [(int(deals), int(moves)) for deals, moves in (part.split(":") for part in told.split(","))]
    if min(min(s) for s in out) < 1 or max(moves for _, moves in out) > J.ACTIONS or sum(deals for deals, _ in out) < 2:
        raise ValueError(told)
    return out


@torch.no_grad()
def ask(net: Net, view: dict, rows: np.ndarray) -> tuple[Tensor, Tensor]:
    """The scores of all actions for the decisions `rows` of a view, and the chances to get past every blind from there."""
    b = Batch.of(view, next(net.parameters()).device).take(torch.from_numpy(rows))
    with torch.autocast("cuda", torch.bfloat16):
        logits, passing = net(b)
    return logits, value.reach(passing.float().sigmoid(), b.place)


def play_out(net: Net, table: "J.Table", seats: np.ndarray, actions: np.ndarray, deals: np.ndarray) -> np.ndarray:
    """The chances to win of copies of the runs in `seats`, each after one of the `actions` and on one of its `deals`, when the
    policy has played them on to the end of the round."""
    ahead, ends = table.branch(seats, actions, deals)
    worth = np.full(len(seats), np.nan, np.float32)
    while True:
        over = ends["over"] & np.isnan(worth)
        worth[over] = ends["won"][over]
        going = np.flatnonzero(np.isnan(worth))
        if not len(going):
            return worth
        logits, reached = ask(net, ahead.observe(), going)
        fought = ends["fought"][going]
        worth[going[fought]] = reached[:, -1].cpu().numpy()[fought]
        actions = np.zeros(len(seats), np.int64)
        actions[going] = np.where(fought, 0, logits.argmax(-1).cpu().numpy())
        ends = ahead.step(actions)


def outcomes(net: Net, table: "J.Table", seats: np.ndarray, moves: np.ndarray, deals: np.ndarray) -> np.ndarray:
    """The same for every one of the `moves` [seat, move] on every one of the `deals`: [seat, move, deal], with nothing (NaN)
    where a move is -1."""
    out = np.full((*moves.shape, len(deals)), np.nan, np.float32)
    i, j, k = np.nonzero(np.broadcast_to((moves >= 0)[..., None], out.shape))
    out[i, j, k] = play_out(net, table, seats[i], moves[i, j], deals[k])
    return out


def think(net: Net, table: "J.Table", view: dict, live: np.ndarray, logits: Tensor, stages: list[tuple[int, int]]) -> np.ndarray:
    """The actions for the seats `live`, which the policy scores with `logits`: its own choice, but for moves of a round it is
    not sure of. These are tried in `stages`: so many deals for so many moves, first those it likes best, then the best of these
    and its own. Its own is made unless another one is better beyond doubt."""
    own = logits.argmax(-1, keepdim=True)
    # Its own comes first, also where another one is scored alike.
    likes = logits.scatter(-1, own, torch.inf).topk(stages[0][1])[1]
    chances, moves = (x.cpu().numpy() for x in (logits.softmax(-1).gather(-1, likes), likes))
    chosen = moves[:, 0].copy()
    unsure = (view["global"][live, J.SPARE] > 0) & (chances[:, 0] < SURE) & (chances[:, 1:] > LEAST).any(1)
    at = np.flatnonzero(unsure)
    if not len(at):
        return chosen
    moves = tried = np.where(chances[at] > LEAST, moves[at], -1)
    worth = np.empty((*moves.shape, 0), np.float32)
    for deals, some in stages:
        seen = worth.shape[2]
        if seen:
            mean = np.nan_to_num(worth.mean(2), nan=-1.0)
            mean[:, 0] = np.inf  # its own stays
            tried = np.where((-mean).argsort(1).argsort(1) < some, tried, -1)
        worth = np.concatenate([worth, outcomes(net, table, live[at], tried, np.arange(seen, seen + deals))], 2)
    gain = worth - worth[:, :1]
    mean, error = gain.mean(2), gain.std(2, ddof=1) / gain.shape[2] ** 0.5
    best = np.where(mean > ERRORS * error, mean, 0.0).argmax(1)
    chosen[at] = moves[np.arange(len(at)), best]
    return chosen
