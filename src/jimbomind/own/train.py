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
    steps: int = 32
    epochs: int = 2
    minibatch: int = 4096
    lr: float = 2.5e-4
    lr_end: float = 3e-5
    warm: int = 20  # updates until the full learning rate
    keep: float = 0.7  # trace of the advantages
    clip: float = 0.2
    entropy: float = 0.015
    entropy_end: float = 0.003
    critic: float = 0.25
    grad: float = 1.0
    drift: float = 0.012  # how far an update may take the policy from where it began, as a KL divergence
    way: float = 0.6  # share of the prize spread over the blinds on the way, at the start
    way_until: float = 0.5  # share of the updates after which only the win pays
    average: float = 0.998  # decay of the averaged weights, per minibatch
    updates: int = 1000
    check: int = 25  # updates between measurements
    check_games: int = 3000
    odds_every: int = 0  # updates between new in-round estimates; 0 leaves the estimate alone
    record: float = 0.25  # share of the runs whose blinds teach it
    made: int = 2048  # made-up blinds per update that teach it too
    seed: int = 0


def prize(plan: Plan, update: int, device: torch.device) -> Tensor:
    share = plan.way * max(0.0, 1.0 - update / max(1.0, plan.way_until * plan.updates))
    p = torch.full((J.PLACES,), share / J.PLACES, device=device)
    p[-1] += 1.0 - share
    return p


@dataclass
class Rollout:
    """What one side played: the decisions of all seats step by step, how games ended, and the state it stopped in."""

    batch: Batch
    action: Tensor
    logp: Tensor
    ends: list[dict]
    last: Batch


class Side:
    """Half of the seats: while its games play on, the network looks at the other half."""

    def __init__(self, table: "J.Table", device: torch.device, pool: ThreadPoolExecutor) -> None:
        self.table, self.device, self.pool = table, device, pool
        self.seen = Batch.of(table.observe(), device)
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

    def take(self) -> Rollout:
        self.catch_up()
        out = Rollout(Batch.cat(self.batches), torch.cat(self.actions), torch.cat(self.logps), self.ends, self.seen)
        self.clear()
        return out


@torch.no_grad()
def collect(net: Net, sides: list[Side], steps: int) -> list[Rollout]:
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
    return [s.take() for s in sides]


class Lesson:
    """What one side's rollout teaches: every decision with its advantage and the critic's targets. `best` is the
    furthest blind each seat's run had faced when the rollout began, and in the end when it stopped."""

    def __init__(self, r: Rollout, best: Tensor, net: Net, prizes: Tensor, keep: float) -> None:
        n, device = len(r.last), best.device
        t = len(r.action) // n
        put = lambda k, dtype: torch.from_numpy(np.stack([e[k] for e in r.ends])).to(device, dtype)
        over, end = put("over", torch.bool), put("place", torch.int64)
        self.batch = r.batch
        place = r.batch.place.view(t, n)
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            now = [net(r.batch.take(i)) for i in torch.arange(t * n, device=device).split(32768)]
            last = net(r.last)[1]
        q, q_last = torch.cat([p for _, p in now]).sigmoid().view(t, n, -1), last.sigmoid()
        furthest, closed = value.progress(place, r.last.place, over, end)
        target, weight = value.labels(place, furthest, closed, r.last.place, q_last)
        advantage, self.best = value.advantages(place, r.last.place, over, end, best, q, q_last, prizes, keep)
        self.target, self.weight = target.flatten(0, 1), weight.flatten(0, 1)
        self.advantage = advantage.flatten()
        self.action, self.logp = r.action, r.logp
        # The policy has moved on since it played this: what it now thinks of all actions.
        self.start = torch.cat([a for a, _ in now]).log_softmax(-1)
        self.win = torch.where(torch.arange(J.PLACES, device=device) >= place[..., None], q, 1.0).prod(-1).flatten()
        self.won = (furthest == J.PLACES).float().flatten()
        self.closed = closed.flatten()


def cat(lessons: list[Lesson]) -> dict:
    out = {k: torch.cat([getattr(v, k) for v in lessons]) for k in vars(lessons[0]) if k != "batch"}
    out["batch"] = Batch.cat([v.batch for v in lessons])
    return out


def learn(net: Net, average: Net, opt: torch.optim.Optimizer, d: dict, plan: Plan, entropy: float, hold: float) -> tuple[dict, float]:
    """`hold` is the weight that keeps the policy near its start; also returns the one to go on with."""
    n = len(d["action"])
    adv = d["advantage"]
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    sums, drifts = torch.zeros(6, device=adv.device), []
    params = [p for p in net.parameters()]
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
            start = d["start"][i]
            kl = (start.exp() * (start - logp_all).nan_to_num(0.0)).sum(-1).mean()
            loss = policy + plan.critic * critic - entropy * spread + hold * kl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(params, plan.grad)
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(list(average.parameters()), params, 1 - plan.average)
                sums += torch.stack([policy, critic, spread, kl, ((ratio - 1).abs() > plan.clip).float().mean(), norm])
            drifts.append(kl.detach())
    drift = float(torch.stack(drifts[-4:]).mean())
    if drift > 1.3 * plan.drift:
        hold = min(hold * 1.5, 100.0)
    elif drift < plan.drift / 1.3:
        hold = max(hold / 1.5, 0.01)
    names = ["policy", "critic", "entropy", "kl", "clipped", "grad"]
    return {**dict(zip(names, (sums / len(drifts)).tolist())), "drift": drift, "hold": hold}, hold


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
            estimate = kept["estimate"].cpu().numpy()
    learner = odds.Learner(estimate, device, keep=120) if plan.odds_every else None
    made = J.Blinds()
    log = (args.out / "log.jsonl").open("a")

    def note(kind: str, **what) -> None:
        log.write(json.dumps({"kind": kind, "time": time.time(), **what}) + "\n")
        log.flush()

    note("plan", plan=asdict(plan), shape=asdict(net.shape), parameters=sum(p.numel() for p in net.parameters()), done=done)
    pool, player = ThreadPoolExecutor(1), ThreadPoolExecutor(1)
    # A resumed run plays games no earlier part has seen.
    first = TRAIN_SEEDS + plan.seed * 10_000_000_000 + done["games"] * 2
    sides = [
        Side(J.Table(plan.seats // 2, estimate, first + k * 5_000_000_000, DECKS, record=plan.record if learner else 0.0), device, pool)
        for k in range(2)
    ]
    best = [s.seen.place.clone() for s in sides]
    # While the network learns from one round of play, a copy of it plays the next, on a stream of its own.
    actor = copy.deepcopy(net).requires_grad_(False)
    stream = torch.cuda.Stream()

    def play() -> tuple[list[Rollout], float]:
        t = time.time()
        with torch.cuda.stream(stream):
            rollouts = collect(actor, sides, plan.steps)
            stream.synchronize()
        return rollouts, time.time() - t

    hold = 1.0
    ahead = player.submit(play)
    while done["update"] < plan.updates:
        u = done["update"]
        progress = u / plan.updates
        lr = (plan.lr_end + (plan.lr - plan.lr_end) * (1 - progress)) * min(1.0, (u + 1) / plan.warm)
        for g in opt.param_groups:
            g["lr"] = lr
        t0 = time.time()
        rollouts, played = ahead.result()
        t1 = time.time()
        if learner:
            for s in sides:
                r = s.table.rounds()
                learner.add(r["x"], r["cleared"], r["hands"])
                if u % plan.odds_every == 0:
                    s.table.set_estimate(estimate)
        with torch.no_grad():
            torch._foreach_copy_(list(actor.parameters()), list(net.parameters()))
        torch.cuda.current_stream().synchronize()
        ahead = player.submit(play) if u + 1 < plan.updates else None
        prizes = prize(plan, u, device)
        d = cat([Lesson(r, b, net, prizes, plan.keep) for r, b in zip(rollouts, best)])
        best = d.pop("best").split([len(b) for b in best])
        ends = [e for r in rollouts for e in r.ends]
        # The rollouts' memory goes back to the other stream: nothing here may still read it.
        torch.cuda.current_stream().synchronize()
        del rollouts
        t2 = time.time()
        stats, hold = learn(net, average, opt, d, plan, plan.entropy + (plan.entropy_end - plan.entropy) * progress, hold)
        over = np.concatenate([e["over"] for e in ends])
        won = np.concatenate([e["won"] for e in ends])[over]
        deck = np.concatenate([e["game"] for e in ends])[over] % len(DECKS)
        blinds = np.concatenate([e["place"] for e in ends])[over]
        done = {"update": u + 1, "games": done["games"] + int(over.sum()), "decisions": done["decisions"] + len(d["action"])}
        closed = d["closed"]
        if learner:
            made.clear()
            made.synthesize(plan.made, ((plan.seed + 1) << 40) + u * plan.made)
            learner.practise(made, len(made), u)
            stats["odds"] = learner.fit(20, 1e-4)
            estimate = learner.weights()
        note(
            "update", **done, lr=lr, ended=int(over.sum()), win=float(won.mean()) if len(won) else 0.0,
            blinds=float(blinds.mean()) if len(blinds) else 0.0,
            black=float(won[deck == DECKS.index("b_black")].mean()) if (deck == DECKS.index("b_black")).any() else 0.0,
            forecast=float(d["win"][closed].mean()), truth=float(d["won"][closed].mean()),
            play=played, wait=t1 - t0, prepare=t2 - t1, learn=time.time() - t2, **stats,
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
