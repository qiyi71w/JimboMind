"""Trains the strategist from nothing but its own games: python -m jimbomind.own.train RUN_DIR --odds ESTIMATE.npz

The network decides everything: blinds, shops, packs, consumables, and what to play and discard among the moves the engine
finds worth a look. Each update plays `steps` decisions in every seat and moves the policy by clipped policy gradients
towards what paid off. The same network learns the chances to get past every blind, and so what states are worth. That leaves
out of what paid off what was luck: how a blind went, and which shop or pack came up. Every boss passed pays, later ones
more: in the end hardly anything but the last."""

import argparse
import atexit
import copy
import json
import math
import os
import queue
import signal
import threading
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
from jimbomind.own.net import Batch, Block, Net, Shape, save, send

DECKS = ["b_red", "b_blue", "b_yellow", "b_green", "b_black", "b_magic", "b_nebula", "b_ghost", "b_abandoned",
         "b_checkered", "b_zodiac", "b_painted", "b_anaglyph", "b_plasma", "b_erratic"]
# Seed indices: all of them start training seeds; games to train on and games to measure on never meet.
TRAIN_SEEDS = 8_000_000_000_000
CHECK_SEEDS = 7_300_000_000_000
SEED_SPAN = 10_000_000_000  # what a run may use of them, by its own seed


@dataclass
class Plan:
    seats: int = 4096
    players: int = 2  # processes that share the seats: a single one cannot keep all cores and the GPU busy
    sides: int = 4  # groups of a player's seats that take turns: the network looks at one while the games of others play on
    steps: int = 16
    minibatch: int = 8192
    lr: float = 6e-4  # at the start; then what moves the policy as far as `drift` says
    drift: float = 0.03  # how far an update takes the policy, as a KL divergence, at the start
    drift_end: float = 0.002  # the same later on: ever more games decide on ever smaller steps
    drift_fall: float = 1000.0  # updates in which it falls to a third
    settle_from: float = 0.0  # from so many games on the steps shrink, evenly, to nothing at `settle_by`: small steps
    settle_by: float = 0.0  # take away what the noise of the larger ones costs; 0 for no such end
    least: float = 1e-6  # the smallest step size
    clip: float = 0.2  # share by which an update makes what paid off likelier at most
    passes: float = 1.0  # how often it learns from every decision between the rounds; from the moves of a round once
    sure: float = 0.95  # where the policy did what it was as sure of as this, there is little to learn: such decisions
    few: float = 0.125  # are learned from only this often, each for all of its kind that are not
    keep: float = 0.8  # trace of the advantages: the share of what follows a decision that is taken from the run
    trace: float = 0.95  # the same for the chances; the rest is what the network says of the next state, every step
    cut: float = 0.5  # the share of how a round went that the decisions before it see; the rest is the word of the network
    fate: float = 0.5  # weight of learning the chances
    redeals: int = 2  # how often what a step brings is dealt again: the mean worth of these deals leaves out its luck
    entropy: float = 0.01
    entropy_end: float = 0.004
    grad: float = 1.0
    momentum: float = 0.95
    rise: float = 40.0  # the boss of ante k pays k to this power as much as the first one
    ground: float = 350_000.0  # games in which it is 1 at first: wins are too rare then to learn from them alone
    climb: float = 200_000.0  # games over which it rises after that
    scales: int = 16  # groups of decisions, by what their runs had left to hope for, whose advantages are put on one scale each
    skip_from: float = 0.0  # games from which on it learns when to skip a blind; the chances have to know first what comes of it
    average: float = 0.1  # share of the updates so far that the averaged weights reach back over, 20 updates at least
    updates: int = 1000
    check: int = 500  # updates between measurements
    check_games: int = 1500
    odds_every: int = 20  # updates between new in-round estimates; 0 leaves the estimate alone
    record: float = 0.25  # share of the runs whose blinds teach it
    made: int = 1024  # made-up blinds per update that teach it too
    seed: int = 0
    extra: str = ""  # decks dealt once more whenever all of them have been, for every time they are named: b_black,b_black

    def decks(self) -> list[str]:
        return DECKS + [d for d in self.extra.split(",") if d]


def prize(rise: float, device: torch.device) -> Tensor:
    """What getting past each blind pays, 1 in all: the bosses, the later ones more."""
    p = torch.zeros(J.PLACES, device=device)
    p[2::3] = torch.arange(1, J.PLACES // 3 + 1, device=device) ** rise
    return p / p.sum()


@dataclass
class Rollout:
    """What one side played, on the CPU: what every decision saw (the arrays of `Table.observe`, one step after another),
    what it chose, the log-probability the policy gave that, what came of it by [step, seat], and what the side saw when it
    stopped. `chances` are the chances to pass every blind the network gave all of that, [step, seat, blind] and one row
    more. `dealt` tells where other deals would have led some decisions, those `at` step * seats + seat: the `place` and the
    `chances` there."""

    seen: dict[str, Tensor]
    action: Tensor
    logp: Tensor
    ends: dict[str, Tensor]
    last: dict[str, Tensor]
    chances: Tensor
    dealt: dict[str, Tensor] | None


class Side:
    """A group of a player's seats: while its games play on, the network looks at the next one."""

    def __init__(self, table: "J.Table", net: Net) -> None:
        self.table, self.net, self.pool, self.coming = table, net, ThreadPoolExecutor(1), None
        self.device = next(net.parameters()).device
        self.arrive(table.observe())
        self.clear()

    def arrive(self, view: dict) -> None:
        self.view, self.batch = view, Batch.of(view, self.device)

    def clear(self) -> None:
        self.views, self.chosen, self.ends, self.dealt = [], [], [], []

    def choose(self) -> np.ndarray:
        """Draws an action for every decision at hand."""
        with torch.autocast("cuda", torch.bfloat16):
            logits, passing = self.net(self.batch)
        a = (logits - torch.empty_like(logits).exponential_().log()).argmax(-1)
        self.views.append(self.view)
        self.chosen.append((a, logits.log_softmax(-1).gather(1, a[:, None])[:, 0], passing.sigmoid().half()))
        return a.cpu().numpy()

    def play(self, actions: np.ndarray) -> None:
        self.coming = self.pool.submit(lambda: (self.table.step(actions), self.table.observe(), self.table.others()))

    def catch_up(self) -> None:
        if self.coming is None:
            return
        ends, view, others = self.coming.result()
        self.coming = None
        if len(others["seat"]):
            # A run that is over gets past nothing more.
            over = send(torch.from_numpy(others["over"]), self.device)[:, None]
            self.dealt.append({
                "at": torch.from_numpy(len(self.ends) * len(view["counts"]) + others["seat"]),
                "place": torch.from_numpy(others["place"]),
                "chances": judge(self.net, Batch.of(others, self.device)).half().masked_fill(over, 0.0),
            })
        self.arrive(view)
        self.ends.append(ends)

    def take(self) -> Rollout:
        self.catch_up()
        join = lambda parts, how: {k: torch.from_numpy(how([p[k] for p in parts])) for k in parts[0]}
        action, logp, chances = zip(*self.chosen)
        out = Rollout(
            join(self.views, np.concatenate), torch.cat(action).cpu(), torch.cat(logp).cpu(), join(self.ends, np.stack),
            {k: torch.from_numpy(v) for k, v in self.view.items()},
            torch.stack([*chances, judge(self.net, self.batch).half()]).cpu(),
            {k: torch.cat([p[k] for p in self.dealt]).cpu() for k in self.dealt[0]} if self.dealt else None,
        )
        self.clear()
        return out


def quicken(*nets: Net) -> None:
    for block in (b for net in nets for b in net.modules() if isinstance(b, Block)):
        block.compile(dynamic=True)


@torch.no_grad()
def collect(sides: list[Side], steps: int) -> list[Rollout]:
    for _ in range(steps):
        for s in sides:
            s.catch_up()
            s.play(s.choose())
    return [s.take() for s in sides]


def tables(plan: Plan, estimate: np.ndarray, first: int, record: float) -> list["J.Table"]:
    """The seats of one player, as many on each side."""
    seats, apart = plan.seats // plan.players // plan.sides, SEED_SPAN // plan.players // plan.sides
    deal = lambda k: J.Table(seats, estimate, first + k * apart, plan.decks(), record=record, pause=True, redeals=plan.redeals)
    return [deal(k) for k in range(plan.sides)]


def player(which: int, orders, rounds, plan: Plan, shape: Shape, estimate: np.ndarray, first: int, record: float) -> None:
    """The process of a player: plays a round with every order it gets, which holds the weights to play with, and hands it over
    with the in-round estimates it kept and the number of games begun on any side."""
    first += which * (SEED_SPAN // plan.players)
    os.nice(10)  # its threads take every core; the learner's single one should not have to queue
    signal.signal(signal.SIGTERM, signal.SIG_IGN)  # the learner is asked to stop, and still needs the round at hand
    # Where MPS limits the learner's share of the GPU, that is to keep it from holding up the players.
    os.environ.pop("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE", None)
    device = torch.device("cuda")
    torch.manual_seed(plan.seed + 1000 + first % 997)
    torch.backends.cuda.matmul.allow_tf32 = True
    net = Net(shape).to(device).requires_grad_(False)
    quicken(net)
    sides = [Side(t, net) for t in tables(plan, estimate, first, record)]
    while (order := orders.get()) is not None:
        t = time.time()
        net.load_state_dict(order["net"])
        for s in sides:
            if order["estimate"] is not None:
                s.table.set_estimate(order["estimate"].numpy())
        played = collect(sides, plan.steps)
        kept = [{k: torch.from_numpy(v) for k, v in s.table.rounds().items()} for s in sides] if record else []
        rounds.put((which, played, kept, max(s.table.dealt() for s in sides), time.time() - t))


def next_round(rounds, early: list[deque], alive) -> tuple:
    """What all players played, in their order. One can be a round ahead of another: what it brings waits in `early`."""
    while not all(early):
        try:
            which, *round_ = rounds.get(timeout=10)
            early[which].append(round_)
        except queue.Empty:
            if not alive():
                raise SystemExit("a player's process has stopped")
    played, kept, begun, seconds = zip(*(q.popleft() for q in early))
    return sum(played, []), sum(kept, []), max(begun), max(seconds)


@torch.no_grad()
def judge(net: Net, b: Batch) -> Tensor:
    """The chances to pass each blind from every decision of `b`."""
    with torch.autocast("cuda", torch.bfloat16):
        return net.foretell(b).sigmoid()


class Lesson:
    """What one side's rollout teaches the policy: every decision with its advantage. `best` is the furthest blind each
    seat's run had faced when the rollout began, and in the end when it stopped."""

    def __init__(self, r: Rollout, best: Tensor, prizes: Tensor, plan: Plan) -> None:
        device = best.device
        over, won = (send(r.ends[k], device) for k in ("over", "won"))
        lost, (t, n) = over & ~won, over.shape
        self.batch = Batch.of(r.seen, device)
        places = torch.cat([self.batch.place, send(r.last["place"], device)]).view(t + 1, n)
        place, chances = places[:-1], send(r.chances, device).float()
        # A round takes some moves more, which are not to shorten what a decision sees of the run after it. How the round went
        # is mostly luck to those before its first move.
        playing, first = (self.batch.world[:, J.SPARE + k].view(t, n) > 0 for k in (0, 6))
        first = first & ~torch.cat([torch.zeros_like(playing[:1]), playing[:-1]])
        keep, trace = (torch.where(first, plan.cut * x, torch.where(playing, x**0.25, x)) for x in (plan.keep, plan.trace))
        faced = value.furthest(place, over, places[-1], best)
        self.best = faced[-1]
        had, v = value.paid(faced, prizes), value.worth(chances, places, faced, prizes)
        then, deals = (had + v)[1:].flatten(), torch.ones(t * n, device=device)
        said = value.reach(chances, places)
        luck = torch.zeros_like(said[1:])
        if r.dealt:
            # What a step brought, beyond the mean of all it might have brought, was luck.
            at, there, hopes = (send(r.dealt[k], device) for k in ("at", "place", "chances"))
            hopes, reached = hopes.float(), torch.maximum(faced[:-1].flatten()[at], there)
            others = value.paid(reached, prizes) + value.worth(hopes, there, reached, prizes)
            deals = deals.index_add(0, at, torch.ones_like(others))
            then = then.index_add(0, at, others) / deals
            mean = said[1:].flatten(0, 1).index_add(0, at, value.reach(hopes, there)) / deals[:, None]
            luck = said[1:] - mean.view_as(luck)
        self.forecast, self.hope = said[:-1, :, -1].mean(), v[:-1].flatten()
        self.advantage = value.advantages(lost, over, had[:-1], v[:-1], then.view(t, n), prizes, keep).flatten()
        # What the decisions teach about the chances to pass, as far as the runs have gone by now.
        self.got, self.past = (x.flatten(0, 1) for x in value.labels(value.survival(place, lost, over, said, trace, luck), place))
        self.action, self.logp = send(r.action, device), send(r.logp, device)


def cat(lessons: list[Lesson]) -> dict:
    out = {k: torch.cat([getattr(v, k) for v in lessons]) for k in ("advantage", "hope", "action", "logp", "got", "past")}
    out["batch"] = Batch.cat([v.batch for v in lessons])
    return out


def step(net: nn.Module, opt: Optimizer, loss: Tensor, limit: float) -> Tensor:
    opt.zero_grad()
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), limit)
    opt.step()
    return norm


def sample(logp: Tensor, plan: Plan) -> tuple[Tensor, Tensor]:
    """Which of the decisions made with the log-probabilities `logp` to learn from, in any order, on the CPU, and for how many
    of its kind each one stands."""
    stands = torch.where(logp > math.log(plan.sure), 1 / plan.few, 1.0)
    kept = torch.nonzero(torch.rand_like(stands) * stands < 1).flatten().cpu()
    return kept[torch.randperm(len(kept))], stands


def improve(net: Net, opt: Optimizer, d: dict, plan: Plan, entropy: float) -> dict:
    """Learns from the newest decisions."""
    free = (d["batch"].offered.sum(-1) > 1).float()  # not where a run only stops
    playing = d["batch"].world[:, J.SPARE] > 0
    adv = torch.zeros_like(d["advantage"])
    # The more hope a run has left, the more it wins or loses by any decision. So decisions share a scale only with those of
    # like hopes, or the few that come late would drown the many before them; so do moves of a round among themselves.
    for who in (playing, ~playing):
        rows = torch.nonzero(who * free).flatten()
        for some in rows[d["hope"][rows].argsort()].chunk(plan.scales):
            x = d["advantage"][some]
            adv[some] = (x - x.mean()) / (x.std(correction=0) + 1e-8)
    kept, stands = sample(d["logp"], plan)
    count = free * stands

    @torch.no_grad()
    def policy_now(some: Tensor, exact: bool = False) -> Tensor:
        with torch.autocast("cuda", torch.bfloat16, enabled=not exact):
            return net(d["batch"].take(some))[0].log_softmax(-1)

    before, size, probe = policy_now(kept), min(plan.minibatch, len(kept)), kept[:2048]
    # Rounded, a policy is 4e-4 away from itself, further than the smallest steps take it.
    begun = policy_now(probe, exact=True)
    shops = torch.nonzero(~playing.cpu()[kept]).flatten()
    more = [shops[torch.randperm(len(shops))] for _ in range(math.ceil(plan.passes) - 1)]
    turns = torch.cat([torch.arange(len(kept)), *more])[: len(kept) + int((plan.passes - 1) * len(shops))]
    turns = turns[torch.randperm(len(turns))]
    sums, steps = torch.zeros(5, device=adv.device), 0
    for first in range(0, len(turns) - size // 2, size):
        turn = turns[first : first + size]
        some = kept[turn]
        i = send(some, adv.device)
        with torch.autocast("cuda", torch.bfloat16):
            logits, passing = net(d["batch"].take(some))
        logp_all = logits.log_softmax(-1)
        logp, was = (x.gather(1, d["action"][i, None])[:, 0] for x in (logp_all, before[send(turn, adv.device)]))
        w = count[i] / count[i].sum().clamp_min(1e-6)
        # The policy that played this is an update behind. Steps are measured from the policy at hand, or every update would
        # take back some of the last one; what was done counts by how much more or less likely it has become since.
        since = was - d["logp"][i]
        a = adv[i] * since.exp().clamp_max(2.0) * w
        # An action that has become likely enough is pushed no further, but one that went the other way is brought back. So the
        # layers learn by large steps, and what the policy does still changes little by little.
        moved = (logp - was).exp()
        policy = -torch.minimum(moved * a, moved.clamp(1 - plan.clip, 1 + plan.clip) * a).sum()
        spread = -((logp_all.exp() * logp_all.clamp_min(-1e4)).sum(-1) * w).sum()
        # Weighing the few for many would make the chances noisier by a third: they are learned alike everywhere.
        fate = value.passing_loss(passing, d["got"][i], d["past"][i]).mean()
        norm = step(net, opt, policy - entropy * spread + plan.fate * fate, plan.grad)
        sums += torch.stack([policy, spread, ((since.exp() - 1 - since) * w).sum(), norm, fate]).detach()
        steps += 1
    there = count[send(probe, adv.device)]
    kl = (begun.exp() * (begun - policy_now(probe, exact=True)).nan_to_num(0.0)).sum(-1)
    kl = (kl * there).sum() / there.sum().clamp_min(1)
    return dict(zip(("policy", "entropy", "behind", "grad", "fate"), (sums / steps).tolist())) | {"kl": float(kl)}


@torch.no_grad()
def check(
    net: Net, estimate: np.ndarray, games: int, device: torch.device, first: int = CHECK_SEEDS, seats: int = 1500, deals: int = 0
) -> dict:
    """Plays fixed games by the best-rated action, as many on every deck: wins and games per deck, the mean of the decks'
    win rates, and the mean blind reached. With `deals`, the moves of a round that may be the best are followed up on that many."""
    table = J.Table(min(seats, games), estimate, first, DECKS, games=games, deals=deals)
    wins, played, places = np.zeros(len(DECKS), int), np.zeros(len(DECKS), int), []
    left = games
    while left:
        view = table.observe()
        live = np.flatnonzero(view["counts"] > 0)
        actions = np.zeros(len(view["counts"]), np.int64)
        with torch.autocast("cuda", torch.bfloat16):
            logits, _ = net(Batch.of(view, device).take(torch.from_numpy(live)))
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
    if min(plan.players, plan.sides) < 1 or plan.seats % (plan.players * plan.sides):
        p.error("--seats takes a multiple of --players times --sides")
    if unknown := set(plan.decks()) - set(DECKS):
        p.error(f"--extra names no decks: {', '.join(sorted(unknown))}")
    if plan.check_games <= 0 or plan.check_games % len(DECKS):
        p.error(f"--check-games takes a multiple of {len(DECKS)}: as many games on every deck")
    if plan.passes < 1:
        p.error("--passes goes from 1: every decision is learned from once")
    if not (0 < plan.sure <= 1 and 0 < plan.few <= 1):
        p.error("--sure and --few are shares above 0")
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.manual_seed(plan.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    estimate = np.load(args.odds)["w"] if args.odds else None
    done = {"update": 0, "games": 0, "decisions": 0, "dealt": 0, "lr": plan.lr}
    shape = Shape(**{f.name: getattr(args, f.name) for f in fields(Shape)})
    kept = torch.load(args.start, map_location=device, weights_only=True) if args.start else {}
    if kept:
        shape, done = Shape(**kept["shape"]), {k: kept["done"][k] for k in done}
        if not args.odds:
            estimate = kept["estimate"].cpu().numpy()
    net = Net(shape).to(device)
    # The average of its weights plays the measured games.
    average, opt = copy.deepcopy(net).requires_grad_(False), Optimizer(net, plan.lr, momentum=plan.momentum)
    parts = {"net": net, "net_average": average, "net_opt": opt}
    for k, v in parts.items():
        if k in kept:
            v.load_state_dict(kept[k])
    learner = odds.Learner(estimate, device, keep=plan.sides * plan.players * plan.odds_every) if plan.odds_every else None
    made = J.Blinds()
    log = (args.out / "log.jsonl").open("a")

    def note(kind: str, **what) -> None:
        log.write(json.dumps({"kind": kind, "time": time.time(), **what}) + "\n")
        log.flush()

    note("plan", plan=asdict(plan), shape=asdict(shape), parameters=sum(p.numel() for p in net.parameters()), done=done)
    # While the network learns from one round of play, processes of their own play the next with a copy of the weights.
    # A resumed run plays games no earlier part has seen: `dealt` of them have begun on any side of every player.
    dealt, side = done["dealt"], plan.seats // plan.players // plan.sides
    first = TRAIN_SEEDS + plan.seed * SEED_SPAN + dealt
    mp = torch.multiprocessing.get_context("spawn")
    orders, rounds = [mp.Queue() for _ in range(plan.players)], mp.Queue()
    told = (plan, shape, estimate, first, plan.record if learner else 0.0)
    workers = [mp.Process(target=player, daemon=True, args=(k, q, rounds, *told)) for k, q in enumerate(orders)]
    for w in workers:
        w.start()
        atexit.register(w.kill)

    def play_on(u: int) -> None:
        renew = learner and u % plan.odds_every == 0
        order = {"net": {k: v.cpu() for k, v in net.state_dict().items()}, "estimate": torch.from_numpy(estimate) if renew else None}
        for q in orders:
            q.put(order)

    early = [deque() for _ in range(plan.players)]

    def keep(*names: str) -> None:
        # The players are up to two rounds ahead: in each, a seat begins one game a step at most.
        ahead = done | {"dealt": done["dealt"] + 2 * plan.steps * side}
        state = {k: v.state_dict() for k, v in parts.items()} | {"done": ahead, "estimate": torch.from_numpy(estimate)}
        for name in names:
            save(args.out / name, shape, state)

    # Asked to stop, it finishes the update at hand and keeps what it has.
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    best = [torch.zeros(side, dtype=torch.long, device=device) for _ in range(plan.sides * plan.players)]
    quicken(net, average)
    # They have the next order before they are done with the last, so they never stand still: they play with weights an update old.
    play_on(done["update"])
    play_on(done["update"] + 1)
    while done["update"] < plan.updates and not stop.is_set():
        u = done["update"]
        # A new optimizer begins with small steps.
        opt.set_lr(done["lr"] * min(1.0, (u + 1) / 20))
        t0 = time.time()
        rollouts, blinds_played, begun, played = next_round(rounds, early, lambda: all(w.is_alive() for w in workers))
        t1 = time.time()
        done["dealt"] = dealt + begun
        for r in blinds_played:
            learner.add(r["x"].numpy(), r["cleared"].numpy(), r["hands"].numpy())
        climbed = min(max((done["games"] - plan.ground) / max(plan.climb, 1.0), 0.0), 1.0)
        prizes = prize(1 + (plan.rise - 1) * climbed, device)
        lessons = [Lesson(r, b, prizes, plan) for r, b in zip(rollouts, best)]
        best = [v.best for v in lessons]
        d = cat(lessons)
        ends = {k: np.concatenate([r.ends[k].numpy().ravel() for r in rollouts]) for k in rollouts[0].ends}
        t2 = time.time()
        net.skip.requires_grad_(done["games"] >= plan.skip_from)
        stats = improve(net, opt, d, plan, plan.entropy + (plan.entropy_end - plan.entropy) * u / plan.updates)
        with torch.no_grad():
            torch._foreach_lerp_(list(average.parameters()), list(net.parameters()), 1 / max(20.0, plan.average * u))
        left = (plan.settle_by - done["games"]) / max(plan.settle_by - plan.settle_from, 1.0) if plan.settle_by else 1.0
        # The way a step goes grows with its square.
        drift = max(plan.drift_end, plan.drift * math.exp(-u / plan.drift_fall)) * min(max(left, 0.02), 1.0) ** 2
        done["lr"] = min(max(done["lr"] * min(max((drift / max(stats["kl"], 1e-6)) ** 0.25, 0.8), 1.15), plan.least), 2e-3)
        t3 = time.time()
        over = ends["over"]
        won, place = ends["won"][over], ends["place"][over]
        done["update"] = u + 1
        done["games"] += int(over.sum())
        done["decisions"] += len(d["action"])
        if learner and u % plan.odds_every == 0:
            made.clear()
            made.synthesize(plan.made, ((plan.seed + 1) << 40) + u * plan.made)
            learner.practise(made, len(made), u)
            stats["odds"] = learner.fit(100, 1e-4)
            estimate = learner.weights()
        play_on(u + 2)
        note(
            "update", **done, drift=drift, ended=len(won), win=float(won.mean()) if len(won) else 0.0, blinds=float(place.mean()) if len(won) else 0.0,
            forecast=float(sum(v.forecast for v in lessons) / len(lessons)),
            play=played, wait=t1 - t0, prepare=t2 - t1, learn=t3 - t2, estimate=time.time() - t3, **stats,
        )
        if (u + 1) % plan.check == 0 or u + 1 == plan.updates:
            t4 = time.time()
            r = check(average, estimate, plan.check_games, device)
            note("check", **done, **r, seconds=time.time() - t4)
            print(f"update {u + 1}  games {done['games']}  win {100 * r['win']:.2f}%  blinds {r['blinds']:.2f}", flush=True)
            keep("last.pt", *([f"at-{u + 1}.pt"] if (u + 1) % (4 * plan.check) == 0 else []))
    if stop.is_set():
        keep("last.pt")
    # The players end by themselves: one cut off at work could take others on the same GPU down with it.
    for q in orders:
        q.put(None)
    until = time.time() + 60
    while any(w.is_alive() for w in workers) and time.time() < until:
        try:
            rounds.get(timeout=1)
        except queue.Empty:
            pass


if __name__ == "__main__":
    main()
