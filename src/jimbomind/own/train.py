"""Trains the strategist from nothing but its own games: python -m jimbomind.own.train RUN_DIR --odds ESTIMATE.npz

Each update plays `steps` decisions in every seat, teaches the survival critic how far the runs got, and moves the
policy by clipped policy gradients towards what paid off. The prize is the win; early in training a share of it is
spread over the blinds on the way."""

import argparse
import copy
import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

import jimbomind_native as J
from jimbomind.own import odds, value
from jimbomind.own.net import Batch, Net, Shape, load, save

DECKS = ["b_red", "b_blue", "b_yellow", "b_green", "b_black", "b_magic", "b_nebula", "b_ghost", "b_abandoned",
         "b_checkered", "b_zodiac", "b_painted", "b_anaglyph", "b_plasma", "b_erratic"]
# Seed indices: all of them start training seeds; games to train on and games to measure on never meet.
TRAIN_SEEDS = 8_000_000_000_000
CHECK_SEEDS = 7_300_000_000_000


@dataclass
class Plan:
    seats: int = 2048
    steps: int = 64
    epochs: int = 2
    minibatch: int = 8192
    lr: float = 4e-4
    lr_end: float = 5e-5
    warm: int = 10  # updates until the full learning rate
    keep: float = 0.97  # trace of the advantages
    clip: float = 0.2
    entropy: float = 0.01
    entropy_end: float = 0.002
    critic: float = 0.25
    grad: float = 1.0
    drift: float = 0.03  # KL at which an update stops early
    way: float = 0.6  # share of the prize spread over the blinds on the way, at the start
    way_until: float = 0.5  # share of the updates after which only the win pays
    average: float = 0.998  # decay of the averaged weights, per minibatch
    updates: int = 1000
    check: int = 25  # updates between measurements
    check_games: int = 3000
    odds_every: int = 0  # updates between new in-round estimates; 0 leaves the estimate alone
    record: float = 0.25  # share of the runs whose blinds teach it
    made: int = 4096  # made-up blinds per update that teach it too
    seed: int = 0


def prize(plan: Plan, update: int, device: torch.device) -> Tensor:
    share = plan.way * max(0.0, 1.0 - update / max(1.0, plan.way_until * plan.updates))
    p = torch.full((J.PLACES,), share / J.PLACES, device=device)
    p[-1] += 1.0 - share
    return p


class Side:
    """Half of the seats: while its games play on, the network looks at the other half."""

    def __init__(self, table: "J.Table", device: torch.device, pool: ThreadPoolExecutor) -> None:
        self.table, self.device, self.pool = table, device, pool
        self.seen = Batch.of(table.observe(), device)
        self.best = self.seen.place.clone()
        self.next = None
        self.clear()

    def clear(self) -> None:
        self.batches, self.actions, self.logps, self.ends = [], [], [], []

    def play(self, actions: np.ndarray) -> None:
        def run():
            ends = self.table.step(actions)
            return ends, self.table.observe()

        self.next = self.pool.submit(run)

    def catch_up(self) -> None:
        if self.next is not None:
            ends, view = self.next.result()
            self.ends.append(ends)
            self.seen, self.next = Batch.of(view, self.device), None


@torch.no_grad()
def collect(net: Net, sides: list[Side], steps: int) -> None:
    for s in sides:
        s.clear()
    for _ in range(steps):
        for s in sides:
            s.catch_up()
            with torch.autocast("cuda", torch.bfloat16):
                logits, _ = net(s.seen)
            a = (logits - torch.empty_like(logits).exponential_().log()).argmax(-1)
            s.batches.append(s.seen)
            s.actions.append(a)
            s.logps.append(logits.log_softmax(-1).gather(1, a[:, None])[:, 0])
            s.play(a.cpu().numpy())
    for s in sides:
        s.catch_up()


class Lesson:
    """What one side's rollout teaches: every decision with its advantage and the critic's targets."""

    def __init__(self, s: Side, net: Net, prizes: Tensor, keep: float) -> None:
        t, n = len(s.batches), len(s.seen)
        put = lambda k, dtype: torch.from_numpy(np.stack([e[k] for e in s.ends])).to(s.device, dtype)
        over, end = put("over", torch.bool), put("place", torch.int64)
        self.batch = Batch.cat(s.batches)
        place = self.batch.place.view(t, n)
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            passing = torch.cat([net(self.batch.take(i))[1] for i in torch.arange(t * n, device=s.device).split(32768)])
            last = net(s.seen)[1]
        q, q_last = passing.sigmoid().view(t, n, -1), last.sigmoid()
        furthest, closed = value.progress(place, s.seen.place, over, end)
        target, weight = value.labels(place, furthest, closed, s.seen.place, q_last)
        advantage, s.best = value.advantages(place, s.seen.place, over, end, s.best, q, q_last, prizes, keep)
        self.target, self.weight = target.flatten(0, 1), weight.flatten(0, 1)
        self.advantage = advantage.flatten()
        self.action, self.logp = torch.cat(s.actions), torch.cat(s.logps)
        self.win = torch.where(torch.arange(J.PLACES, device=s.device) >= place[..., None], q, 1.0).prod(-1).flatten()
        self.won = (furthest == J.PLACES).float().flatten()
        self.closed = closed.flatten()


def cat(lessons: list[Lesson]) -> dict:
    out = {k: torch.cat([getattr(v, k) for v in lessons]) for k in vars(lessons[0]) if k != "batch"}
    out["batch"] = Batch.cat([v.batch for v in lessons])
    return out


def learn(net: Net, average: Net, opt: torch.optim.Optimizer, d: dict, plan: Plan, entropy: float) -> dict:
    n = len(d["action"])
    adv = d["advantage"]
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    sums, seen = torch.zeros(6, device=adv.device), 0
    params = [p for p in net.parameters()]
    drifted = False
    for _ in range(plan.epochs):
        for i in torch.randperm(n, device=adv.device).split(plan.minibatch):
            if len(i) < plan.minibatch // 2:
                continue
            with torch.autocast("cuda", torch.bfloat16):
                logits, passing = net(d["batch"].take(i))
            logp_all = logits.log_softmax(-1)
            logp = logp_all.gather(1, d["action"][i, None])[:, 0]
            change = logp - d["logp"][i]
            ratio = change.exp()
            a = adv[i]
            policy = -torch.minimum(ratio * a, ratio.clamp(1 - plan.clip, 1 + plan.clip) * a).mean()
            spread = -(logp_all.exp() * logp_all.clamp_min(-1e4)).sum(-1).mean()
            critic = value.passing_loss(passing, d["target"][i], d["weight"][i])
            loss = policy + plan.critic * critic - entropy * spread
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(params, plan.grad)
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(list(average.parameters()), params, 1 - plan.average)
                kl = (ratio - 1 - change).mean()
                sums += torch.stack([policy, critic, spread, kl, ((ratio - 1).abs() > plan.clip).float().mean(), norm])
            seen += 1
            if kl > plan.drift:
                drifted = True
                break
        if drifted:
            break
    names = ["policy", "critic", "entropy", "kl", "clipped", "grad"]
    return {**dict(zip(names, (sums / max(seen, 1)).tolist())), "minibatches": seen}


@torch.no_grad()
def check(net: Net, estimate: np.ndarray, games: int, device: torch.device, first: int = CHECK_SEEDS, seats: int = 1500) -> dict:
    """Plays fixed games by the best-rated action: wins and games per deck, and the mean blind reached."""
    table = J.Table(min(seats, games), estimate, first, DECKS, games=games)
    wins, played, places = np.zeros(len(DECKS), int), np.zeros(len(DECKS), int), []
    left = games
    while left:
        view = table.observe()
        live = np.flatnonzero(view["counts"] > 0)
        b = Batch.of(view, device)
        actions = np.zeros(len(view["counts"]), np.int64)
        with torch.autocast("cuda", torch.bfloat16):
            logits, _ = net(b.take(torch.from_numpy(live).to(device)))
        actions[live] = logits.argmax(-1).cpu().numpy()
        r = table.step(actions)
        over = r["over"]
        deck = r["game"][over] % len(DECKS)
        np.add.at(wins, deck, r["won"][over])
        np.add.at(played, deck, 1)
        places += r["place"][over].tolist()
        left -= int(over.sum())
    return {"wins": wins.tolist(), "played": played.tolist(), "win": float(wins.sum() / played.sum()), "blinds": float(np.mean(places))}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--odds", type=Path, help="the in-round estimate to begin with; the checkpoint's own if not given")
    p.add_argument("--start", type=Path, help="go on from this checkpoint")
    for f in fields(Plan):
        p.add_argument(f"--{f.name.replace('_', '-')}", type=type(f.default), default=f.default)
    for f in fields(Shape):
        p.add_argument(f"--{f.name}", type=int, default=f.default)
    args = p.parse_args()
    plan = Plan(**{f.name: getattr(args, f.name) for f in fields(Plan)})
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.manual_seed(plan.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    estimate = np.load(args.odds)["w"] if args.odds else None
    net = Net(Shape(**{f.name: getattr(args, f.name) for f in fields(Shape)})).to(device)
    average = copy.deepcopy(net).requires_grad_(False)
    done = {"update": 0, "games": 0, "decisions": 0}
    opt = torch.optim.AdamW(net.parameters(), lr=plan.lr, betas=(0.9, 0.99), eps=1e-6, weight_decay=1e-3)
    if args.start:
        net, kept = load(args.start, device)
        average.load_state_dict(kept["average"])
        opt = torch.optim.AdamW(net.parameters(), lr=plan.lr, betas=(0.9, 0.99), eps=1e-6, weight_decay=1e-3)
        opt.load_state_dict(kept["opt"])
        done = kept["done"]
        if not args.odds:
            estimate = kept["estimate"].numpy()
    learner = odds.Learner(estimate, device, keep=120) if plan.odds_every else None
    made = J.Blinds()
    log = (args.out / "log.jsonl").open("a")

    def note(kind: str, **what) -> None:
        log.write(json.dumps({"kind": kind, "time": time.time(), **what}) + "\n")
        log.flush()

    note("plan", plan=asdict(plan), shape=asdict(net.shape), parameters=sum(p.numel() for p in net.parameters()), done=done)
    pool = ThreadPoolExecutor(1)
    # A resumed run plays games no earlier part has seen.
    first = TRAIN_SEEDS + plan.seed * 10_000_000_000 + done["games"] * 2
    sides = [
        Side(J.Table(plan.seats // 2, estimate, first + k * 5_000_000_000, DECKS, record=plan.record if learner else 0.0), device, pool)
        for k in range(2)
    ]
    while done["update"] < plan.updates:
        u = done["update"]
        progress = u / plan.updates
        lr = (plan.lr_end + (plan.lr - plan.lr_end) * (1 - progress)) * min(1.0, (u + 1) / plan.warm)
        for g in opt.param_groups:
            g["lr"] = lr
        t0 = time.time()
        collect(net, sides, plan.steps)
        t1 = time.time()
        prizes = prize(plan, u, device)
        d = cat([Lesson(s, net, prizes, plan.keep) for s in sides])
        t2 = time.time()
        stats = learn(net, average, opt, d, plan, plan.entropy + (plan.entropy_end - plan.entropy) * progress)
        ends = [e for s in sides for e in s.ends]
        over = np.concatenate([e["over"] for e in ends])
        won = np.concatenate([e["won"] for e in ends])[over]
        deck = np.concatenate([e["game"] for e in ends])[over] % len(DECKS)
        blinds = np.concatenate([e["place"] for e in ends])[over]
        done = {"update": u + 1, "games": done["games"] + int(over.sum()), "decisions": done["decisions"] + len(d["action"])}
        closed = d["closed"]
        if learner:
            for s in sides:
                r = s.table.rounds()
                learner.add(r["x"], r["cleared"], r["hands"])
            made.clear()
            made.synthesize(plan.made, ((plan.seed + 1) << 40) + u * plan.made)
            learner.practise(made, len(made), u)
            stats["odds"] = learner.fit(20, 1e-4)
            if (u + 1) % plan.odds_every == 0:
                estimate = learner.weights()
                for s in sides:
                    s.table.set_estimate(estimate)
        note(
            "update", **done, lr=lr, ended=int(over.sum()), win=float(won.mean()) if len(won) else 0.0,
            blinds=float(blinds.mean()) if len(blinds) else 0.0,
            black=float(won[deck == DECKS.index("b_black")].mean()) if (deck == DECKS.index("b_black")).any() else 0.0,
            forecast=float(d["win"][closed].mean()), truth=float(d["won"][closed].mean()),
            play=t1 - t0, prepare=t2 - t1, learn=time.time() - t2, **stats,
        )
        if (u + 1) % plan.check == 0 or u + 1 == plan.updates:
            t3 = time.time()
            r = check(average, estimate, plan.check_games, device)
            note("check", **done, **r, seconds=time.time() - t3)
            print(f"update {u + 1}  games {done['games']}  win {100 * r['win']:.2f}%  black {100 * r['wins'][4] / r['played'][4]:.1f}%"
                  f"  blinds {r['blinds']:.2f}", flush=True)
            save(args.out / "last.pt", net, average=average.state_dict(), opt=opt.state_dict(), done=done,
                 estimate=torch.from_numpy(estimate))
            if (u + 1) % (4 * plan.check) == 0:
                save(args.out / f"at-{u + 1}.pt", average, done=done, estimate=torch.from_numpy(estimate))


if __name__ == "__main__":
    main()
