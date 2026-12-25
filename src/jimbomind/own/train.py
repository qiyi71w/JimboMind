"""Trains the strategist from nothing but its own games: python -m jimbomind.own.train RUN_DIR --odds ESTIMATE.npz

Each update plays `steps` decisions in every seat and moves the policy by clipped policy gradients towards what paid off.
What states are worth comes from critics of their own, which learn from the runs of the last updates: one purchase moves
the chance to win by a hundredth of it, so what counts is that they tell such differences apart. The prize is the win;
early in training it is spread over the bosses on the way."""

import argparse
import copy
import json
import math
import os
import queue
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

import jimbomind_native as J
from jimbomind.own import odds, value
from jimbomind.own.muon import Optimizer
from jimbomind.own.net import Batch, Block, Critics, Net, Shape, save, send

DECKS = ["b_red", "b_blue", "b_yellow", "b_green", "b_black", "b_magic", "b_nebula", "b_ghost", "b_abandoned",
         "b_checkered", "b_zodiac", "b_painted", "b_anaglyph", "b_plasma", "b_erratic"]
# Seed indices: all of them start training seeds; games to train on and games to measure on never meet.
TRAIN_SEEDS = 8_000_000_000_000
CHECK_SEEDS = 7_300_000_000_000


@dataclass
class Plan:
    seats: int = 4096
    steps: int = 8
    minibatch: int = 4096
    lr: float = 5e-4  # at the start; then what moves the policy as far as `drift` says
    drift: float = 0.01  # how far an update takes the policy, as a KL divergence, at the start
    drift_end: float = 0.0015  # the same later on: ever more games decide on ever smaller steps
    drift_fall: float = 300.0  # updates in which it falls to a third
    keep: float = 0.8  # trace of the advantages
    luck: float = 0.2  # the same for the step in which a blind is played: how it went is mostly luck
    looks: float = 0.05  # share of the decisions of which every action is tried, for the critics to say where it leads
    deals: int = 2  # how often one is tried that puts unseen cards on the table
    lead: float = 1.0  # weight of what those looks teach
    heat: float = 0.01  # share of all prizes an action has to promise more for the looks to ask for it e times as often
    clip: float = 0.2
    entropy: float = 0.015
    entropy_end: float = 0.003
    grad: float = 1.0
    critics: int = 4
    critic_width: int = 96  # small: they have only some ten thousand runs at a time to learn from
    critic_layers: int = 2
    critic_heads: int = 4
    critic_lr: float = 3e-4
    critic_lr_end: float = 1e-4
    critic_steps: int = 5  # minibatches every critic learns from per update
    critic_average: float = 0.99  # decay of their averaged weights: they have to keep up with the policy
    word: float = 0.75  # how far they take their own word for the chance to clear a blind, not the plays, before the blind
    trace: float = 0.95  # share of what came after a state that they take from the run, not from their word, every step
    memory: int = 64  # updates whose runs they learn from, early on only the last quarter of all
    remember: float = 0.5  # share of the decisions kept for that
    way: float = 0.6  # share of the prize spread over the bosses on the way, at the start
    way_until: float = 0.5  # share of the updates after which only the win pays
    tries: int = 4  # plays of each blind at most, more the less certain it is
    late: float = 0.2  # share of the games that begin at a later ante with a made-up build
    easy: float = 0.5  # share of the others that ask for fewer chips
    halvings: float = 4.0  # how often those halve the chips at most, at the start; then as often as they win `won`
    won: float = 0.5
    average: float = 0.998  # decay of the averaged weights, per minibatch
    skip_after: float = 0.0  # share of the updates after which blinds may be skipped
    updates: int = 1000
    check: int = 100  # updates between measurements
    check_games: int = 3000
    odds_every: int = 20  # updates between new in-round estimates; 0 leaves the estimate alone
    record: float = 0.25  # share of the runs whose blinds teach it
    made: int = 2048  # made-up blinds per update that teach it too
    seed: int = 0


def prize(plan: Plan, update: int, device: torch.device) -> Tensor:
    """What getting past each blind pays: the win, and on the way there the bosses. A small or big blind pays nothing,
    or skipping it would be the easiest money in the game."""
    share = plan.way * max(0.0, 1.0 - update / max(1.0, plan.way_until * plan.updates))
    p = torch.zeros(J.PLACES, device=device)
    p[2::3] = share / (J.PLACES // 3)
    p[-1] += 1.0 - share
    return p


@dataclass
class Rollout:
    """What one side played, on the CPU: what every decision saw (the arrays of `Table.observe`, one step after another),
    what it chose, what came of it by [step, seat], and what the side saw when it stopped. `looked` is what it would have
    seen after every action of some decisions, those `at` step * seats + seat."""

    seen: dict[str, Tensor]
    action: Tensor
    logp: Tensor
    ends: dict[str, Tensor]
    last: dict[str, Tensor]
    looked: dict[str, Tensor] | None


class Side:
    """Half of the seats: while its games play on, the network looks at the other half."""

    def __init__(self, table: "J.Table", pool: ThreadPoolExecutor) -> None:
        self.table, self.pool = table, pool
        self.view = table.observe()
        self.next = None
        self.clear()

    def clear(self) -> None:
        self.views, self.actions, self.logps, self.ends, self.looked = [], [], [], [], []

    def play(self, actions: np.ndarray, looks: float, deals: int, dice: np.random.Generator) -> None:
        """Takes the actions, after a look at all actions of `looks` of the decisions in shops and packs."""
        v, step = self.view, len(self.ends)
        choices = np.flatnonzero((v["global"][:, 1:3].sum(1) > 0) & (v["offered"].sum(1) > 1)) if looks else []
        seats = dice.choice(choices, min(len(choices), round(looks * len(actions))), replace=False).tolist() if len(choices) else []
        seed = int(dice.integers(1 << 62))

        def run():
            if seats:
                looked = self.table.peek(seats, seed, deals)
                self.looked.append(looked | {"at": step * len(actions) + looked.pop("seat")})
            ends = self.table.step(actions)
            return ends, self.table.observe()

        self.next = self.pool.submit(run)

    def catch_up(self) -> None:
        if self.next is not None:
            ends, self.view = self.next.result()
            self.ends.append(ends)
            self.next = None

    def take(self) -> Rollout:
        self.catch_up()
        join = lambda parts, how: {k: torch.from_numpy(how([p[k] for p in parts])) for k in parts[0]}
        out = Rollout(
            join(self.views, np.concatenate), torch.cat(self.actions).cpu(), torch.cat(self.logps).cpu(),
            join(self.ends, np.stack), {k: torch.from_numpy(v) for k, v in self.view.items()},
            join(self.looked, np.concatenate) if self.looked else None,
        )
        self.clear()
        return out


@torch.no_grad()
def collect(
    net: Net, sides: list[Side], steps: int, device: torch.device, looks: float = 0.0, deals: int = 1,
    dice: np.random.Generator | None = None,
) -> list[Rollout]:
    for _ in range(steps):
        for s in sides:
            s.catch_up()
            with torch.autocast("cuda", torch.bfloat16):
                logits = net(Batch.of(s.view, device))
            a = (logits - torch.empty_like(logits).exponential_().log()).argmax(-1)
            s.views.append(s.view)
            s.actions.append(a)
            s.logps.append(logits.log_softmax(-1).gather(1, a[:, None])[:, 0])
            s.play(a.cpu().numpy(), looks, deals, dice)
    return [s.take() for s in sides]


def tables(plan: Plan, estimate: np.ndarray, first: int, record: float, halvings: float, skips: bool) -> list["J.Table"]:
    return [
        J.Table(
            plan.seats // 2, estimate, first + k * 5_000_000_000, DECKS, record=record, skips=skips, pause=True, tries=plan.tries,
            ease=(plan.easy, halvings), late=plan.late,
        )
        for k in range(2)
    ]


def player(orders, rounds, plan: Plan, shape: Shape, estimate: np.ndarray, first: int, record: float, halvings: float, skips: bool) -> None:
    """The player's process: plays a round with every order it gets, which holds the weights to play with, and hands it
    over with the in-round estimates it kept and the number of games begun on either side."""
    os.nice(10)  # its threads take every core; the learner's single one should not have to queue
    device = torch.device("cuda")
    torch.manual_seed(plan.seed + 1000 + first % 997)
    torch.backends.cuda.matmul.allow_tf32 = True
    net = Net(shape).to(device).requires_grad_(False)
    for m in net.blocks:
        m.compile(dynamic=True)
    sides = [Side(t, ThreadPoolExecutor(1)) for t in tables(plan, estimate, first, record, halvings, skips)]
    dice = np.random.default_rng(first)
    while (order := orders.get()) is not None:
        t = time.time()
        net.load_state_dict(order["net"])
        for s in sides:
            s.table.set_skips(order["skips"])
            s.table.set_ease(plan.easy, order["halvings"])
            if order["estimate"] is not None:
                s.table.set_estimate(order["estimate"].numpy())
        played = collect(net, sides, plan.steps, device, plan.looks, plan.deals, dice)
        kept = [{k: torch.from_numpy(v) for k, v in s.table.rounds().items()} for s in sides] if record else []
        rounds.put((played, kept, max(s.table.dealt() for s in sides), time.time() - t))


@torch.no_grad()
def judge(critics: Critics, b: Batch) -> Tensor:
    """The chances to pass each blind from every decision of `b`."""
    with torch.autocast("cuda", torch.bfloat16):
        return torch.cat([critics(b.take(i)) for i in torch.arange(len(b)).split(16384)])


class Lesson:
    """What one side's rollout teaches the policy: every decision with its advantage. `best` is the furthest blind each
    seat's run had faced when the rollout began, and in the end when it stopped. `critics` say what states are worth."""

    def __init__(self, r: Rollout, best: Tensor, critics: Critics, prizes: Tensor, keep: float, luck: float) -> None:
        device = best.device
        over, share, played = (send(r.ends[k], device) for k in ("over", "share", "fought"))
        t, n = over.shape
        self.batch, end = Batch.of(r.seen, device), Batch.of(r.last, device)
        place = self.batch.place.view(t, n)
        q, self.q_last = judge(critics, self.batch).view(t, n, -1), judge(critics, end)
        trace = torch.where(played, luck, keep)
        advantage, faced, self.best = value.advantages(place, share, over, end.place, best, q, self.q_last, prizes, trace)
        self.advantage = advantage.flatten()
        # What every action leads to beyond the mean of those offered, where that was looked at.
        self.lead = torch.zeros(t * n, J.ACTIONS, device=device)
        if r.looked:
            after, at, action = Batch.of(r.looked, device), send(r.looked["at"], device), send(r.looked["action"], device)
            faced = torch.maximum(faced.flatten()[at], after.place)
            paid = torch.cat([prizes.new_zeros(1), prizes.cumsum(0)])
            came_to = (paid[faced] + value.worth(judge(critics, after), after.place, faced, prizes)).float()
            tries = torch.zeros_like(self.lead).index_put_((at, action), torch.ones_like(came_to), accumulate=True)
            self.lead.index_put_((at, action), came_to, accumulate=True).div_(tries.clamp_min(1))
            offered = self.batch.offered & torch.zeros(t * n, dtype=torch.bool, device=device).index_fill_(0, at, True)[:, None]
            self.lead = torch.where(offered, self.lead - self.lead.sum(-1, keepdim=True) / offered.sum(-1, keepdim=True).clamp_min(1), 0.0)
        self.action, self.logp = send(r.action, device), send(r.logp, device)
        self.said = value.reach(q, place)
        self.chance = q.gather(-1, place[..., None])[..., 0]


class Memory:
    """The runs of the last updates: what a share of their decisions saw, and how far each run got after every one."""

    def __init__(self, device: torch.device, share: float, trace: float) -> None:
        self.device, self.share, self.trace = device, share, trace
        self.parts: deque[list[dict]] = deque()  # by update, then by side

    def ready(self) -> list[dict]:
        """What there is to learn from."""
        return [p for part in self.parts for p in part if "target" in p and len(p["views"])]

    def add(self, rollouts: list[Rollout], lessons: list[Lesson], word: float, keep: int) -> None:
        part = []
        for r, lesson in zip(rollouts, lessons):
            share, plays, over = (send(r.ends[k], self.device) for k in ("share", "plays", "over"))
            passes, goes = value.trust(share, plays, lesson.chance, word)
            # Decisions of one run tell the critics much the same: a share of them will do.
            some = torch.nonzero(torch.rand(len(lesson.batch)) < self.share)[:, 0]
            part.append({
                "views": lesson.batch.take(some).small(), "at": send(some, self.device), "place": lesson.batch.place.view(share.shape),
                "said": lesson.said.half(), "last": send(r.last["place"], self.device),
                "share": share, "passes": passes, "goes": goes, "over": over,
            })
        self.parts.append(part)
        while len(self.parts) > keep:
            self.parts.popleft()

    def label(self, q_last: list[Tensor]) -> None:
        """Works out all targets from how the runs went on; runs that still go on, from what the critics say of their
        newest state."""
        for k, q in enumerate(q_last):
            after = None
            for part in reversed(self.parts):
                p = part[k]
                if after is None:
                    after = (value.reach(q, p["last"]),) * 2
                past, on, after = value.survival(
                    p["place"], p["share"], p["over"], p["passes"], p["goes"], after, p["said"].float(), self.trace,
                )
                target, weight = value.labels(past, on, p["place"])
                p["target"], p["weight"] = (x.flatten(0, 1)[p["at"]].half() for x in (target, weight))

    def sample(self, n: int, parts: int = 8) -> tuple[Batch, Tensor, Tensor]:
        """`n` decisions from `parts` places in memory, with the critics' targets and weights."""
        ready, got = self.ready(), []
        for k in torch.randint(len(ready), (parts,)).tolist():
            p = ready[k]
            i = torch.randint(len(p["views"]), (n // parts,))
            at = send(i, self.device)
            got.append((p["views"].take(i), p["target"][at], p["weight"][at]))
        return Batch.cat([g[0] for g in got]), torch.cat([g[1] for g in got]).float(), torch.cat([g[2] for g in got]).float()


def cat(lessons: list[Lesson]) -> dict:
    out = {k: torch.cat([getattr(v, k) for v in lessons]) for k in ("advantage", "action", "logp", "lead")}
    out["batch"] = Batch.cat([v.batch for v in lessons])
    return out


def step(net: nn.Module, average: nn.Module, opt: Optimizer, loss: Tensor, limit: float, keep: float) -> Tensor:
    opt.zero_grad()
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), limit)
    opt.step()
    with torch.no_grad():
        torch._foreach_lerp_(list(average.parameters()), list(net.parameters()), 1 - keep)
    return norm


def improve(net: Net, average: Net, opt: Optimizer, d: dict, plan: Plan, entropy: float) -> dict:
    """One pass of the policy over the newest decisions."""
    n = len(d["action"])
    free = d["batch"].offered.sum(-1) > 1  # not where a run only stops
    mean = lambda x: (x * free).sum() / free.sum().clamp_min(1)
    adv = d["advantage"] - mean(d["advantage"])
    adv = adv / (mean(adv.square()).sqrt() + 1e-8)
    lead = d["lead"] / plan.heat
    looked = (lead != 0).any(-1)
    share = looked.float().mean().clamp_min(1 / n)
    size = min(plan.minibatch, n)
    sums, kls = torch.zeros(6, device=adv.device), []
    for some in torch.randperm(n).split(size):
        if len(some) < size // 2:
            continue
        i = send(some, adv.device)
        with torch.autocast("cuda", torch.bfloat16):
            logits = net(d["batch"].take(some))
        logp_all = logits.log_softmax(-1)
        change = logp_all.gather(1, d["action"][i, None])[:, 0] - d["logp"][i]
        ratio, a = change.exp(), adv[i]
        w = free[i] / free[i].sum().clamp_min(1)
        policy = -(torch.minimum(ratio * a, ratio.clamp(1 - plan.clip, 1 + plan.clip) * a) * w).sum()
        spread = -((logp_all.exp() * logp_all.clamp_min(-1e4)).sum(-1) * w).sum()
        # Where every action was looked at, the policy goes some way towards itself tilted by what they lead to.
        beyond = lead[i] - (logp_all.detach().exp() * lead[i]).sum(-1, keepdim=True)
        tilted = (logits.detach() + beyond.clamp(-5, 5)).log_softmax(-1)
        led = ((tilted.exp() * (tilted - logp_all).nan_to_num(0.0)).sum(-1) * looked[i]).sum() / (share * len(some))
        norm = step(net, average, opt, policy - entropy * spread + plan.lead * led, plan.grad, plan.average)
        with torch.no_grad():
            kl = ((ratio - 1 - change) * w).sum()  # from the policy that played this, an update ago
            sums += torch.stack([policy, spread, kl, (((ratio - 1).abs() > plan.clip) * w).sum(), norm, led])
        kls.append(kl)
    return dict(zip(["policy", "entropy", "kl_mean", "clipped", "grad", "led"], (sums / len(kls)).tolist())) | {"kl": float(torch.stack(kls[-4:]).mean())}


def study(critics: Critics, average: Critics, opt: Optimizer, memory: Memory, plan: Plan) -> dict:
    """Every critic learns from other decisions of the runs in memory."""
    total = torch.zeros((), device=memory.device)
    for _ in range(plan.critic_steps if memory.ready() else 0):
        loss = 0.0
        for critic in critics.members:
            b, target, weight = memory.sample(plan.minibatch)
            with torch.autocast("cuda", torch.bfloat16):
                passing = critic(b)
            loss = loss + value.passing_loss(passing, target, weight)
        step(critics, average, opt, loss, plan.grad * len(critics.members) ** 0.5, plan.critic_average)
        total += loss.detach()
    return {"critic": float(total) / plan.critic_steps / len(critics.members)}


@torch.no_grad()
def check(
    net: Net, estimate: np.ndarray, games: int, device: torch.device, first: int = CHECK_SEEDS, seats: int = 1500, skips: bool = True,
) -> dict:
    """Plays fixed games by the best-rated action, as many on every deck: wins and games per deck, the mean of the decks'
    win rates, and the mean blind reached."""
    table = J.Table(min(seats, games), estimate, first, DECKS, games=games, skips=skips)
    wins, played, places = np.zeros(len(DECKS), int), np.zeros(len(DECKS), int), []
    left = games
    while left:
        view = table.observe()
        live = np.flatnonzero(view["counts"] > 0)
        b = Batch.of(view, device)
        actions = np.zeros(len(view["counts"]), np.int64)
        with torch.autocast("cuda", torch.bfloat16):
            logits = net(b.take(torch.from_numpy(live)))
        actions[live] = logits.argmax(-1).cpu().numpy()
        r = table.step(actions)
        over = r["over"]
        deck = r["game"][over] % len(DECKS)
        np.add.at(wins, deck, r["won"][over])
        np.add.at(played, deck, 1)
        places += r["place"][over].tolist()
        left -= int(over.sum())
    return {"wins": wins.tolist(), "played": played.tolist(), "win": float((wins / played).mean()), "blinds": float(np.mean(places))}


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
    if not (args.odds or args.start):
        p.error("--odds or --start is needed")
    if not 0 <= plan.seed < 1000:
        p.error("--seed goes from 0 to 999")
    if plan.check_games <= 0 or plan.check_games % len(DECKS):
        p.error(f"--check-games takes a multiple of {len(DECKS)}: as many games on every deck")
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.manual_seed(plan.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    estimate = np.load(args.odds)["w"] if args.odds else None
    done = {"update": 0, "games": 0, "decisions": 0, "dealt": 0, "halvings": plan.halvings, "lr": plan.lr}
    shape, critics = Shape(**{f.name: getattr(args, f.name) for f in fields(Shape)}), plan.critics
    critic_shape = Shape(plan.critic_width, plan.critic_layers, plan.critic_heads, shape.spread)
    kept = torch.load(args.start, map_location=device, weights_only=True) if args.start else {}
    if kept:
        shape, critic_shape, done = Shape(**kept["shape"]), Shape(**kept["critic_shape"]), kept["done"]
        critics = len({name.split(".")[1] for name in kept["critic"]})
        if not args.odds:
            estimate = kept["estimate"].cpu().numpy()
    # Policy and critics, each with its average, which plays the measured games and says what states are worth.
    nets = {"net": Net(shape).to(device), "critic": Critics(critic_shape, critics).to(device)}
    nets |= {f"{k}_average": copy.deepcopy(v).requires_grad_(False) for k, v in nets.items()}
    opts = {"net_opt": Optimizer(nets["net"], plan.lr), "critic_opt": Optimizer(nets["critic"], plan.critic_lr)}
    for k, v in (nets | opts).items():
        if k in kept:
            v.load_state_dict(kept[k])
    net, average, critic, critic_average = (nets[k] for k in ("net", "net_average", "critic", "critic_average"))
    begun_at = -20 if "net_opt" in kept else done["update"]  # new optimizers begin with small steps
    memory = Memory(device, plan.remember, plan.trace)
    learner = odds.Learner(estimate, device, keep=120) if plan.odds_every else None
    made = J.Blinds()
    log = (args.out / "log.jsonl").open("a")

    def note(kind: str, **what) -> None:
        log.write(json.dumps({"kind": kind, "time": time.time(), **what}) + "\n")
        log.flush()

    sizes = {k: {**asdict(s), "parameters": sum(p.numel() for p in nets[k].parameters())} for k, s in (("net", shape), ("critic", critic_shape))}
    note("plan", plan=asdict(plan), sizes=sizes, done=done)
    # While the network learns from one round of play, a process of its own plays the next with a copy of the weights.
    # A resumed run plays games no earlier part has seen: `dealt` of them have begun on either side.
    dealt = done["dealt"]
    first = TRAIN_SEEDS + plan.seed * 10_000_000_000 + dealt
    mp = torch.multiprocessing.get_context("spawn")
    orders, rounds = mp.Queue(), mp.Queue()
    worker = mp.Process(
        target=player, daemon=True,
        args=(orders, rounds, plan, shape, estimate, first, plan.record if learner else 0.0, done["halvings"], plan.skip_after <= 0),
    )
    worker.start()

    def play_on(u: int) -> None:
        renew = learner and u % plan.odds_every == 0
        orders.put({
            "net": {k: v.cpu() for k, v in net.state_dict().items()}, "estimate": torch.from_numpy(estimate) if renew else None,
            "halvings": done["halvings"], "skips": u >= plan.skip_after * plan.updates,
        })

    def next_round() -> tuple:
        while True:
            try:
                return rounds.get(timeout=10)
            except queue.Empty:
                if not worker.is_alive():
                    raise SystemExit("the player's process has stopped")

    best = [torch.zeros(plan.seats // 2, dtype=torch.long, device=device) for _ in range(2)]
    for m in nets.values():
        for block in (b for b in m.modules() if isinstance(b, Block)):
            block.compile(dynamic=True)
    play_on(done["update"])
    while done["update"] < plan.updates:
        u = done["update"]
        progress = u / plan.updates
        fall = (plan.critic_lr_end / plan.critic_lr) ** progress
        warm = min(1.0, (u + 1 - begun_at) / 20)
        opts["net_opt"].set_lr(done["lr"] * warm)
        opts["critic_opt"].set_lr(plan.critic_lr * fall * warm)
        t0 = time.time()
        rollouts, blinds_played, begun, played = next_round()
        t1 = time.time()
        done["dealt"] = dealt + begun
        for r in blinds_played:
            learner.add(r["x"].numpy(), r["cleared"].numpy(), r["hands"].numpy())
        if u + 1 < plan.updates:
            play_on(u + 1)
        prizes = prize(plan, u, device)
        lessons = [Lesson(r, b, critic_average, prizes, plan.keep, plan.luck) for r, b in zip(rollouts, best)]
        best = [v.best for v in lessons]
        # Where a blind may be skipped, the chance to get past it is not the chance to clear it.
        word = plan.word if u < plan.skip_after * plan.updates else 0.0
        memory.add(rollouts, lessons, word, min(plan.memory, max(8, u // 4)))
        if u % 4 == 0 or len(memory.parts) == 1:
            memory.label([v.q_last for v in lessons])
        d = cat(lessons)
        ends = {k: np.concatenate([r.ends[k].numpy().ravel() for r in rollouts]) for k in rollouts[0].ends}
        t2 = time.time()
        stats = improve(net, average, opts["net_opt"], d, plan, plan.entropy + (plan.entropy_end - plan.entropy) * progress)
        drift = max(plan.drift_end, plan.drift * math.exp(-u / plan.drift_fall))
        done["lr"] = min(max(done["lr"] * min(max((drift / max(stats["kl"], 1e-6)) ** 0.25, 0.8), 1.15), 1e-5), 2e-3)
        stats |= study(critic, critic_average, opts["critic_opt"], memory, plan)
        t3 = time.time()
        over = ends["over"]
        # By the runs' chances to have come as far.
        won, blinds, halved, late, deck = (ends[k][over] for k in ("weight", "passed", "halvings", "late", "game"))
        easiest, hard = halved > 0.75 * done["halvings"], (halved == 0) & ~late
        if easiest.any():
            more = 0.5 * float(plan.won - won[easiest].mean())
            done["halvings"] = min(max(done["halvings"] + min(max(more, -0.05), 0.05), 0.0), 6.0)
        black = hard & (deck % len(DECKS) == DECKS.index("b_black"))
        done["update"] = u + 1
        done["games"] += int(over.sum())
        done["decisions"] += len(d["action"])
        if learner:
            made.clear()
            made.synthesize(plan.made, ((plan.seed + 1) << 40) + u * plan.made)
            learner.practise(made, len(made), u)
            stats["odds"] = learner.fit(20, 1e-4)
            estimate = learner.weights()
        note(
            "update", **done, drift=drift, ended=int(hard.sum()), win=float(won[hard].mean()) if hard.any() else 0.0,
            blinds=float(blinds[hard].mean()) if hard.any() else 0.0, black=float(won[black].mean()) if black.any() else 0.0,
            easiest=float(won[easiest].mean()) if easiest.any() else 0.0, late=float(won[late].mean()) if late.any() else 0.0,
            forecast=float(torch.stack([v.said[..., -1].mean() for v in lessons]).mean()),
            play=played, wait=t1 - t0, prepare=t2 - t1, learn=t3 - t2, estimate=time.time() - t3, **stats,
        )
        if (u + 1) % plan.check == 0 or u + 1 == plan.updates:
            t4 = time.time()
            r = check(average, estimate, plan.check_games, device, skips=u >= plan.skip_after * plan.updates)
            note("check", **done, **r, seconds=time.time() - t4)
            print(f"update {u + 1}  games {done['games']}  win {100 * r['win']:.2f}%  black {100 * r['wins'][4] / r['played'][4]:.1f}%"
                  f"  blinds {r['blinds']:.2f}", flush=True)
            state = {k: v.state_dict() for k, v in (nets | opts).items() if k != "net"}
            # The player is a round ahead: in that, a seat begins one game a step at most.
            state["done"] = done | {"dealt": done["dealt"] + plan.steps * (plan.seats // 2)}
            save(args.out / "last.pt", net, **state, critic_shape=asdict(critic_shape), estimate=torch.from_numpy(estimate))
            if (u + 1) % (4 * plan.check) == 0:
                save(args.out / f"at-{u + 1}.pt", net, **state, critic_shape=asdict(critic_shape), estimate=torch.from_numpy(estimate))


if __name__ == "__main__":
    main()
