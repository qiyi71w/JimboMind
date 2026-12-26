"""What a checkpoint wins: python -m jimbomind.own.exam CHECKPOINT --first SEED [--games 12000]

Plays fixed games on Gold Stake, as many on every deck, always by the best-rated action. The games are those of the seed
indices from `first` on; which of them a checkpoint may be judged by is for the caller to say. One line of JSON comes out."""

import argparse
import json
import math
import time
from pathlib import Path

import torch

from jimbomind.own import train
from jimbomind.own.net import Net, Shape

Z = 1.96  # both bounds are those of a 95% interval


def least(wins: int, games: int) -> float:
    """The lower end of the Wilson interval."""
    p, w = wins / games, Z * Z / games
    return (p + w / 2 - Z * math.sqrt(p * (1 - p) / games + w / games / 4)) / (1 + w)


def report(wins: list[int], games: int) -> dict:
    """The mean of the decks' win rates with its error and lower bound, and the same bound for every deck, all of which played
    `games`."""
    rates = [w / games for w in wins]
    win = sum(rates) / len(rates)
    error = math.sqrt(sum(p * (1 - p) / games for p in rates)) / len(rates)
    decks = {d: {"wins": w, "win": p, "low": least(w, games)} for d, w, p in zip(train.DECKS, wins, rates)}
    return {"win": win, "error": error, "low": win - Z * error, "decks": decks}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--first", type=int, required=True, help="seed index of the first game")
    p.add_argument("--games", type=int, default=12000)
    p.add_argument("--weights", default="net_average", choices=["net_average", "net"], help="the averaged weights, or the last ones")
    args = p.parse_args()
    if args.games <= 0 or args.games % len(train.DECKS):
        p.error(f"--games takes a multiple of {len(train.DECKS)}: as many games on every deck")
    device, begun = torch.device("cuda"), time.time()
    kept = torch.load(args.checkpoint, map_location=device, weights_only=True)
    net = Net(Shape(**kept["shape"])).to(device).requires_grad_(False)
    net.load_state_dict(kept[args.weights])
    r = train.check(net, kept["estimate"].cpu().numpy(), args.games, device, first=args.first)
    told = {"checkpoint": args.checkpoint.name, "trained": kept["done"]["games"], "first": args.first, "games": args.games}
    print(json.dumps(told | report(r["wins"], args.games // len(train.DECKS)) | {"blinds": r["blinds"], "seconds": time.time() - begun}))


if __name__ == "__main__":
    main()
