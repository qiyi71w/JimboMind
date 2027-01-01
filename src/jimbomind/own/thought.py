"""Plays on in thought before a choice the policy is not sure of: what it likes best is done on copies of the run, with all that
is hidden dealt anew, alike for all of them, and the policy plays the copies on to the end of the round, or of the next one if
none is at play. A run lost there is worth nothing; of the others the network says what their chances to win are."""

import numpy as np
import torch
from torch import Tensor

import jimbomind_native as J
from jimbomind.own import value
from jimbomind.own.net import Batch, Net

MOVES = 8  # are tried at most, the policy's own among them: those it likes best
SURE = 0.998  # a move the policy is as sure of as this is made at once
WON = 0.98  # so is any where the run is won so likely: what little is left to gain is not worth the copies
LEAST = 0.0005  # moves it likes no more than this are not tried


def stages(told: str) -> list[int]:
    """From "8,8,8": how many deals the moves are tried on, one stage after another."""
    out = [int(deals) for deals in told.split(",")]
    if min(out) < 1:
        raise ValueError(told)
    return out


@torch.no_grad()
def ask(net: Net, view: dict, rows: np.ndarray) -> tuple[Tensor, Tensor]:
    """The scores of all actions for the decisions `rows` of a view, and the chances to get past every blind from there."""
    device = next(net.parameters()).device
    b = Batch.of(view, device).take(torch.from_numpy(rows))
    with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
        logits, passing = net(b)
    return logits, value.reach(passing.float().sigmoid(), b.place)


def play_out(net: Net, table: "J.Table", seats: np.ndarray, actions: np.ndarray, deals: np.ndarray, *, check=None) -> np.ndarray:
    """The chances to win of copies of the runs in `seats`, each after one of the `actions` and on one of its `deals`, when the
    policy has played them on to the end of the round, or of the next one."""
    ahead, ends = table.branch(seats, actions, deals)
    worth = np.full(len(seats), np.nan, np.float32)
    while True:
        if check is not None:
            check()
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
        if check is not None:
            check()
        ends = ahead.step(actions)


def outcomes(net: Net, table: "J.Table", seats: np.ndarray, moves: np.ndarray, deals: np.ndarray, *, check=None) -> np.ndarray:
    """The same for every one of the `moves` [seat, move] on every one of the `deals`: [seat, move, deal], with nothing (NaN)
    where a move is -1."""
    out = np.full((*moves.shape, len(deals)), np.nan, np.float32)
    i, j, k = np.nonzero(np.broadcast_to((moves >= 0)[..., None], out.shape))
    out[i, j, k] = play_out(net, table, seats[i], moves[i, j], deals[k], check=check)
    return out


def think(net: Net, table: "J.Table", live: np.ndarray, logits: Tensor, win: Tensor, stages: list[int], *, progress=None) -> np.ndarray:
    """The actions for the seats `live`, which the policy scores with `logits` and `win` so likely: its own choice where it is sure
    of it. Elsewhere others race against its own, stage by stage, on so many more deals each: what is not ahead of it after a
    stage is out. Of those that stay ahead to the end the best is made."""
    own = logits.argmax(-1, keepdim=True)
    # Its own comes first, also where another one is scored alike.
    likes = logits.scatter(-1, own, torch.inf).topk(MOVES)[1]
    chances, moves = (x.cpu().numpy() for x in (logits.softmax(-1).gather(-1, likes), likes))
    chosen = moves[:, 0].copy()
    rivals = np.where(chances > LEAST, moves, -1)
    rivals[(chances[:, 0] >= SURE) | (win.cpu().numpy() >= WON), 1:] = -1
    lead, seen = np.zeros(moves.shape), 0  # how much better than its own a move has been, over all deals so far
    for deals in stages:
        at = np.flatnonzero((rivals[:, 1:] >= 0).any(1))
        if not len(at):
            break
        args = net, table, live[at], rivals[at], np.arange(seen, seen + deals)
        if progress is None:
            worth = outcomes(*args)
        else:
            progress.check()
            worth = outcomes(*args, check=progress.check)
            progress.check()
        lead[at] += (worth - worth[:, :1]).sum(2)
        seen += deals
        rivals[:, 1:] = np.where(lead[:, 1:] > 0, rivals[:, 1:], -1)
        if progress is not None:
            progress.completed(_winner(moves, chosen, rivals, lead))
    return _winner(moves, chosen, rivals, lead)


def _winner(moves, chosen, rivals, lead):
    ahead = (rivals[:, 1:] >= 0).any(1)
    best = np.where(rivals[:, 1:] >= 0, lead[:, 1:], 0.0).argmax(1) + 1
    return np.where(ahead, moves[np.arange(len(moves)), best], chosen)
