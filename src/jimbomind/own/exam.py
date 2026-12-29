"""What a checkpoint wins: python -m jimbomind.own.exam CHECKPOINT --first SEED [--games 12000]

Plays fixed games on Gold Stake, as many on every deck, always by the best-rated action. The games are those of the seed
indices from `first` on, which training never uses; which of them a checkpoint may be judged by is for the caller to say. One
line of JSON comes out."""

import argparse
import json
import math
import time
from pathlib import Path

import torch

from jimbomind.own import thought, train
from jimbomind.own.net import ENGINE, Net, Shape, load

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
    # One win and one loss more on every deck: a deck that won or lost everything is not beyond doubt.
    spread = ((w + 1) * (games - w + 1) / (games + 2) ** 2 for w in wins)
    error = math.sqrt(sum(spread) / games) / len(rates)
    decks = {d: {"wins": w, "win": p, "low": least(w, games)} for d, w, p in zip(train.DECKS, wins, rates)}
    return {"win": win, "error": error, "low": win - Z * error, "decks": decks}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--first", type=int, required=True, help="seed index of the first game")
    p.add_argument("--games", type=int, default=12000)
    p.add_argument("--weights", default="net_average", choices=["net_average", "net"], help="the averaged weights, or the last ones")
    p.add_argument("--deals", type=int, default=0,
                   help="deals of what is hidden on which the moves of a round are followed up, those far behind on a quarter of them, four at least")
    p.add_argument("--think", type=thought.stages, metavar="8,8,8",
                   help="plays on in thought before every choice the policy is not sure of, on so many deals in every stage: what falls behind is out")
    args = p.parse_args()
    if args.games <= 0 or args.games % len(train.DECKS):
        p.error(f"--games takes a multiple of {len(train.DECKS)}: as many games on every deck")
    if args.first < 0 or args.first + args.games > train.TRAIN_SEEDS:
        p.error(f"--first must leave its games below seed {train.TRAIN_SEEDS}: from there on they may have been trained on")
    device, begun = torch.device("cuda"), time.time()
    kept = load(args.checkpoint, device)
    net = Net(Shape(**kept["shape"])).to(device).requires_grad_(False)
    net.load_state_dict(kept[args.weights])
    r = train.check(net, kept["estimate"].cpu().numpy(), args.games, device, first=args.first, deals=args.deals, think=args.think)
    told = {"checkpoint": args.checkpoint.name, "trained": kept["done"]["games"], "first": args.first, "games": args.games}
    told |= {"weights": args.weights, "deals": args.deals, "think": args.think}
    told |= {"engine": ENGINE, "trained_with": kept.get("engine")}
    print(json.dumps(told | report(r["wins"], args.games // len(train.DECKS)) | {"blinds": r["blinds"], "seconds": time.time() - begun}))


if __name__ == "__main__":
    main()
