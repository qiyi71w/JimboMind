"""Trains the strategist from nothing but its own games: python -m jimbomind.own.train RUN_DIR --odds ESTIMATE.npz

Each update plays `steps` decisions in every seat and moves the policy by clipped policy gradients towards what paid off.
The same network learns the chances to get past every blind, and so what states are worth. That leaves out of what paid off
what was luck: how a blind went, and which shop or pack came up. Every boss passed pays, later ones more."""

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
from collections.abc import Sequence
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
    seats: int = 2048
    players: int = 1  # processes that share the seats: more than one where a single one cannot keep all cores busy
    steps: int = 16
    minibatch: int = 2048
    passes: int = 1  # over every rollout
    lr: float = 6e-4  # at the start; then what moves the policy as far as `drift` says
    drift: float = 0.03  # how far an update takes the policy, as a KL divergence, at the start
    drift_end: float = 0.01  # the same later on: ever more games decide on ever smaller steps
    drift_fall: float = 1000.0  # updates in which it falls to a third
    keep: float = 0.95  # trace of the advantages: the share of what follows a decision that is taken from the run
    trace: float = 0.95  # the same for the chances; the rest is what the network says of the next state, every step
    word: float = 0.75  # how far its word for the chance to clear a blind is taken, not the plays, before the blind
    fate: float = 0.5  # weight of learning the chances
    strength: float = 0.0  # weight of learning how strong the build will be when it gets to each blind
    again: int = 0  # minibatches more an update, of the last `memory` rollouts: they teach the chances, not the policy
    memory: int = 8
    redeals: int = 4  # how often what a step brings is dealt again: the mean worth of these deals leaves out its luck
    looks: float = 0.0  # share of the decisions of which every action is tried, to see where it leads
    deals: int = 2  # how often one is tried that puts unseen cards on the table
    lead: float = 1.0  # weight of what those looks teach
    heat: float = 0.02  # share of all prizes an action has to promise more for the looks to ask for it e times as often
    foresee: int = 0  # how often what puts unseen cards on the table is tried before every choice, to heed where actions lead; or not
    clip: float = 0.2
    entropy: float = 0.01
    entropy_end: float = 0.004
    grad: float = 1.0
    momentum: float = 0.95
    rise: float = 1.0  # the boss of ante k pays k to this power as much as the first one
    tries: int = 4  # plays of each blind at most, more the less certain it is
    late: float = 0.4  # share of the games that begin at a later ante
    relive: float = 0.75  # share of those that go on from where an earlier run stood, not with a made-up build
    easy: float = 0.5  # share of the others that ask for fewer chips
    halvings: float = 4.0  # how often those halve the chips at most, at the start; then as often as they win `won`
    won: float = 0.5
    average: float = 0.95  # decay of the averaged weights, per update
    skip_after: float = 1.0  # share of the updates after which blinds may be skipped
    updates: int = 1000
    check: int = 100  # updates between measurements
    check_games: int = 3000
    odds_every: int = 20  # updates between new in-round estimates; 0 leaves the estimate alone
    record: float = 0.25  # share of the runs whose blinds teach it
    made: int = 2048  # made-up blinds per update that teach it too
    seed: int = 0


def prize(rise: float, device: torch.device) -> Tensor:
    """What getting past each blind pays, 1 in all: the bosses, the later ones more. A small or big blind pays nothing,
    or skipping it would be the easiest money in the game."""
    p = torch.zeros(J.PLACES, device=device)
    p[2::3] = torch.arange(1, J.PLACES // 3 + 1, device=device) ** rise
    return p / p.sum()


@dataclass
class Rollout:
    """What one side played, on the CPU: what every decision saw (the arrays of `Table.observe`, one step after another),
    what it chose, the log-probability the policy gave that, what came of it by [step, seat], and what the side saw when it
    stopped. `chances` are the chances to pass every blind the network gave all of that, [step, seat, blind] and one row
    more. `looked` tells where every `action` of some decisions leads, those `at` step * seats + seat: the `place` and the
    `chances` there; `dealt` the same of what other deals would have led to. `hint` holds one row for each decision (see
    [`hint`])."""

    seen: dict[str, Tensor]
    action: Tensor
    logp: Tensor
    ends: dict[str, Tensor]
    last: dict[str, Tensor]
    chances: Tensor
    looked: dict[str, Tensor] | None
    dealt: dict[str, Tensor] | None
    hint: Tensor | None


def choices(view: dict) -> np.ndarray:
    """The seats that have a choice in a shop or a pack."""
    return np.flatnonzero((view["global"][:, 1:3].sum(1) > 0) & (view["offered"].sum(1) > 1))


def hint(b: Batch, ahead: dict, chances: Tensor, prizes: Tensor, heat: float) -> Tensor:
    """By action, how much more a run is worth where it leads than after the others offered, `heat` of all prizes as 1. `ahead`
    are the decisions the actions of those in `b` lead to (see `Table.peek`), `chances` what the network says of them."""
    seat, action, place, over = (send(torch.from_numpy(ahead[k]), prizes.device) for k in ("seat", "action", "place", "over"))
    best = torch.maximum(b.place[seat], place)
    worth = value.paid(best, prizes) + value.worth(chances.float().masked_fill(over[:, None], 0.0), place, best, prizes)
    total = torch.zeros(len(b), J.ACTIONS, device=prizes.device).index_put_((seat, action), worth, accumulate=True)
    tries = torch.zeros_like(total).index_put_((seat, action), torch.ones_like(worth), accumulate=True)
    mean, tried = total / tries.clamp_min(1), tries > 0
    middle = mean.sum(-1, keepdim=True) / tried.sum(-1, keepdim=True).clamp_min(1)
    return ((mean - middle) * tried / heat).clamp(-20, 20).half()


class Side:
    """Half of a player's seats: while its games play on, the network looks at the other half."""

    def __init__(self, table: "J.Table", net: Net, plan: Plan, seed: int) -> None:
        self.table, self.net, self.plan = table, net, plan
        self.pool, self.dice = ThreadPoolExecutor(1), np.random.default_rng(seed)
        self.device = next(net.parameters()).device
        self.prizes, self.next = prize(plan.rise, self.device), None
        self.arrive(table.observe())
        self.clear()

    def arrive(self, view: dict, ahead: dict | None = None, chances: Tensor | None = None) -> None:
        self.view, self.batch = view, Batch.of(view, self.device)
        if ahead:
            self.batch.hint = hint(self.batch, ahead, chances, self.prizes, self.plan.heat)
        elif self.plan.foresee:
            self.batch.hint = torch.zeros(len(self.batch), J.ACTIONS, dtype=torch.half, device=self.device)

    def clear(self) -> None:
        self.views, self.chosen, self.ends, self.looked, self.dealt, self.hints = [], [], [], [], [], []

    def choose(self) -> np.ndarray:
        """Draws an action for every decision at hand."""
        with torch.autocast("cuda", torch.bfloat16):
            logits, passing, _ = self.net(self.batch)
        a = (logits - torch.empty_like(logits).exponential_().log()).argmax(-1)
        self.views.append(self.view)
        self.chosen.append((a, logits.log_softmax(-1).gather(1, a[:, None])[:, 0], passing.sigmoid().half()))
        if self.plan.foresee:
            self.hints.append(self.batch.hint)
        return a.cpu().numpy()

    def peek(self, view: dict, share: float, deals: int) -> dict | None:
        """Where all actions lead, for `share` of the seats, out of those that have a choice in a shop or a pack."""
        seats = choices(view)
        if share < 1:
            seats = self.dice.choice(seats, min(len(seats), round(share * len(view["counts"]))), replace=False)
        return self.table.peek(seats.tolist(), int(self.dice.integers(1 << 62)), deals) if len(seats) else None

    def play(self, actions: np.ndarray) -> None:
        """Takes the actions, after a look at where all actions of some decisions lead."""

        def run() -> tuple:
            looked = self.peek(self.view, self.plan.looks, self.plan.deals)
            ends, view = self.table.step(actions), self.table.observe()
            return ends, view, looked, self.table.others(), self.peek(view, 1.0, self.plan.foresee) if self.plan.foresee else None

        self.next = self.pool.submit(run)

    def catch_up(self) -> None:
        if self.next is None:
            return
        ends, view, *asked = self.next.result()
        self.next = None
        asked = [x if x and len(x["seat"]) else None for x in asked]
        there = [x for x in asked if x]
        told = judge(self.net, Batch.cat([Batch.of(x, self.device) for x in there])).half().split([len(x["seat"]) for x in there]) if there else ()
        told = iter(told)
        looked, dealt, ahead = ((x, next(told)) if x else None for x in asked)
        for got, to in ((looked, self.looked), (dealt, self.dealt)):
            if got:
                x, chances = got
                at = len(self.ends) * len(view["counts"]) + x["seat"]
                # A run that is over gets past nothing more.
                chances = chances.masked_fill(send(torch.from_numpy(x["over"]), self.device)[:, None], 0.0)
                to.append({k: torch.from_numpy(x[k]) for k in ("action", "place") if k in x} | {"at": torch.from_numpy(at), "chances": chances})
        self.arrive(view, *(ahead or ()))
        self.ends.append(ends)

    def take(self) -> Rollout:
        self.catch_up()
        join = lambda parts, how: {k: torch.from_numpy(how([p[k] for p in parts])) for k in parts[0]}
        joined = lambda parts: {k: torch.cat([p[k] for p in parts]).cpu() for k in parts[0]} if parts else None
        action, logp, chances = zip(*self.chosen)
        out = Rollout(
            join(self.views, np.concatenate), torch.cat(action).cpu(), torch.cat(logp).cpu(), join(self.ends, np.stack),
            {k: torch.from_numpy(v) for k, v in self.view.items()},
            torch.stack([*chances, judge(self.net, self.batch).half()]).cpu(), joined(self.looked), joined(self.dealt),
            torch.cat(self.hints).cpu() if self.hints else None,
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


def tables(plan: Plan, estimate: np.ndarray, first: int, record: float, halvings: float, skips: bool) -> list["J.Table"]:
    """The seats of one player, half on each side."""
    return [
        J.Table(
            plan.seats // plan.players // 2, estimate, first + k * (SEED_SPAN // plan.players // 2), DECKS, record=record, skips=skips,
            pause=True, tries=plan.tries, redeals=plan.redeals, ease=(plan.easy, halvings), late=plan.late, relive=plan.relive,
        )
        for k in range(2)
    ]


def player(
    which: int, orders, rounds, plan: Plan, shape: Shape, estimate: np.ndarray, first: int, record: float, halvings: float, skips: bool,
) -> None:
    """The process of a player: plays a round with every order it gets, which holds the weights to play with, and hands it over
    with the in-round estimates it kept and the number of games begun on either side."""
    first += which * (SEED_SPAN // plan.players)
    os.nice(10)  # its threads take every core; the learner's single one should not have to queue
    signal.signal(signal.SIGTERM, signal.SIG_IGN)  # the learner is asked to stop, and still needs the round at hand
    device = torch.device("cuda")
    torch.manual_seed(plan.seed + 1000 + first % 997)
    torch.backends.cuda.matmul.allow_tf32 = True
    net = Net(shape).to(device).requires_grad_(False)
    quicken(net)
    sides = [Side(t, net, plan, first + k) for k, t in enumerate(tables(plan, estimate, first, record, halvings, skips))]
    while (order := orders.get()) is not None:
        t = time.time()
        net.load_state_dict(order["net"])
        for s in sides:
            s.table.set_skips(order["skips"])
            s.table.set_ease(plan.easy, order["halvings"])
            if order["estimate"] is not None:
                s.table.set_estimate(order["estimate"].numpy())
        played = collect(sides, plan.steps)
        kept = [{k: torch.from_numpy(v) for k, v in s.table.rounds().items()} for s in sides] if record else []
        rounds.put((which, played, kept, max(s.table.dealt() for s in sides), time.time() - t))


@torch.no_grad()
def judge(net: Net, b: Batch) -> Tensor:
    """The chances to pass each blind from every decision of `b`."""
    with torch.autocast("cuda", torch.bfloat16):
        return net.foretell(b).sigmoid()


class Lesson:
    """What one side's rollout teaches the policy: every decision with its advantage. `best` is the furthest blind each
    seat's run had faced when the rollout began, and in the end when it stopped."""

    def __init__(self, r: Rollout, best: Tensor, prizes: Tensor, plan: Plan, word: float) -> None:
        device = best.device
        over, share, plays = (send(r.ends[k], device) for k in ("over", "share", "plays"))
        t, n = over.shape
        self.batch = Batch.of(r.seen, device)
        if r.hint is not None:
            self.batch.hint = send(r.hint, device)
        places = torch.cat([self.batch.place, send(r.last["place"], device)]).view(t + 1, n)
        place, chances = places[:-1], send(r.chances, device).float()
        # How well a blind went is mostly luck, which the decisions before it need not learn from.
        passes, goes = value.trust(share, plays, chances[:-1].gather(-1, place[..., None])[..., 0], word)
        faced = value.furthest(place, over, places[-1], best)
        self.best = faced[-1]
        had, v = value.paid(faced, prizes), value.worth(chances, places, faced, prizes)
        then, deals = (had + v)[1:].flatten(), torch.ones(t * n, device=device)

        def come_to(x: dict) -> tuple[Tensor, Tensor]:
            """Which decisions `x` tells of, and what the runs come to in all where it says they lead."""
            at, there = send(x["at"], device), send(x["place"], device)
            reached = torch.maximum(faced[:-1].flatten()[at], there)
            return at, value.paid(reached, prizes) + value.worth(send(x["chances"], device).float(), there, reached, prizes)

        said = value.reach(chances, places)
        luck = torch.zeros_like(said[1:])
        if r.dealt:
            # What a step brought, beyond the mean of all it might have brought, was luck.
            at, others = come_to(r.dealt)
            deals = deals.index_add(0, at, torch.ones_like(others))
            then = then.index_add(0, at, others) / deals
            there = value.reach(send(r.dealt["chances"], device).float(), send(r.dealt["place"], device))
            mean = said[1:].flatten(0, 1).index_add(0, at, there) / deals[:, None]
            luck = said[1:] - mean.view_as(luck)
        self.forecast = said[:-1, :, -1].mean()
        self.advantage = value.advantages(share, goes, over, had[:-1], v[:-1], then.view(t, n), prizes, plan.keep).flatten()
        # What the decisions teach about the chances to pass, as far as the runs have gone by now.
        past, on = value.survival(place, share, over, passes, goes, said, plan.trace, luck)
        self.got, self.past = (x.flatten(0, 1) for x in value.labels(past, on, place))
        # The log-odds worked out for each blind when a run stood before it; nothing where that is not known yet.
        known = self.batch.world[:, J.LIKELY].view(t, n)
        stands = self.batch.world[:, 0].view(t, n) > 0
        ahead = torch.full((n, J.PLACES), torch.nan, device=device)
        self.strong = torch.empty(t, n, J.PLACES, device=device)
        j = torch.arange(J.PLACES, device=device)
        for k in reversed(range(t)):
            ahead = torch.where(over[k][:, None], torch.nan, ahead)
            ahead = torch.where(j == place[k][:, None], torch.where(stands[k][:, None], known[k][:, None], ahead), torch.where(j < place[k][:, None], torch.nan, ahead))
            self.strong[k] = ahead
        self.strong = self.strong.flatten(0, 1)
        # What every action leads to beyond the mean of those offered, where that was looked at.
        self.lead = torch.zeros(t * n, J.ACTIONS, device=device)
        if r.looked:
            (at, came_to), action = come_to(r.looked), send(r.looked["action"], device)
            tries = torch.zeros_like(self.lead).index_put_((at, action), torch.ones_like(came_to), accumulate=True)
            self.lead.index_put_((at, action), came_to, accumulate=True).div_(tries.clamp_min(1))
            offered = self.batch.offered & torch.zeros(t * n, dtype=torch.bool, device=device).index_fill_(0, at, True)[:, None]
            self.lead = torch.where(offered, self.lead - self.lead.sum(-1, keepdim=True) / offered.sum(-1, keepdim=True).clamp_min(1), 0.0)
        self.action, self.logp = send(r.action, device), send(r.logp, device)


def cat(lessons: list[Lesson]) -> dict:
    out = {k: torch.cat([getattr(v, k) for v in lessons]) for k in ("advantage", "action", "logp", "lead", "got", "past", "strong")}
    out["batch"] = Batch.cat([v.batch for v in lessons])
    return out


def step(net: nn.Module, opt: Optimizer, loss: Tensor, limit: float) -> Tensor:
    opt.zero_grad()
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), limit)
    opt.step()
    return norm


def improve(net: Net, opt: Optimizer, d: dict, plan: Plan, entropy: float) -> dict:
    """Learns from the newest decisions."""
    n = len(d["action"])
    free = (d["batch"].offered.sum(-1) > 1).float()  # not where a run only stops
    mean = lambda x: (x * free).sum() / free.sum().clamp_min(1)
    adv = d["advantage"] - mean(d["advantage"])
    adv = adv / (mean(adv.square()).sqrt() + 1e-8)
    lead = d["lead"] / plan.heat
    looked = (lead != 0).any(-1)
    share = looked.float().mean().clamp_min(1 / n)
    size = min(plan.minibatch, n)
    sums, kls = torch.zeros(8, device=adv.device), []
    for some in (x for _ in range(plan.passes) for x in torch.randperm(n).split(size)):
        if len(some) < size // 2:
            continue
        i = send(some, adv.device)
        with torch.autocast("cuda", torch.bfloat16):
            logits, passing, strong = net(d["batch"].take(some))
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
        fate = value.passing_loss(passing, d["got"][i], d["past"][i])
        there = d["strong"][i]
        off = nn.functional.smooth_l1_loss(strong, there.nan_to_num(0.0), reduction="none", beta=0.1) * ~there.isnan()
        off = off.sum() / len(some)
        loss = policy - entropy * spread + plan.lead * led + plan.fate * fate + plan.strength * off
        norm = step(net, opt, loss, plan.grad)
        with torch.no_grad():
            kl = ((ratio - 1 - change) * w).sum()  # from the policy that played this, an update ago
            sums += torch.stack([policy, spread, kl, (((ratio - 1).abs() > plan.clip) * w).sum(), norm, led, fate, off])
        kls.append(kl)
    names = ["policy", "entropy", "kl_mean", "clipped", "grad", "led", "fate", "off"]
    return dict(zip(names, (sums / len(kls)).tolist())) | {"kl": float(torch.stack(kls[-4:]).mean())}


def recall(net: Net, anchor: Net, opt: Optimizer, memory: Sequence[dict], plan: Plan) -> dict:
    """Learns the chances from the decisions of earlier rollouts too, with the policy held to what it is now: `anchor`."""
    anchor.load_state_dict(net.state_dict())
    sums = torch.zeros(2, device=memory[0]["got"].device)
    for _ in range(plan.again):
        d = memory[int(torch.randint(len(memory), ()))]
        some = torch.randint(len(d["got"]), (plan.minibatch,))
        i, part = send(some, sums.device), d["batch"].take(some)
        with torch.autocast("cuda", torch.bfloat16):
            with torch.no_grad():
                was = anchor(part)[0].log_softmax(-1)
            logits, passing, _ = net(part)
        moved = (was.exp() * (was - logits.log_softmax(-1)).nan_to_num(0.0)).sum(-1).mean()
        fate = value.passing_loss(passing, d["got"][i], d["past"][i])
        step(net, opt, plan.fate * fate + moved, plan.grad)
        sums += torch.stack([fate, moved]).detach()
    return dict(zip(("recalled", "moved"), (sums / plan.again).tolist()))


@torch.no_grad()
def check(
    net: Net, estimate: np.ndarray, games: int, device: torch.device, first: int = CHECK_SEEDS, seats: int = 1500, skips: bool = True,
    plan: Plan | None = None,
) -> dict:
    """Plays fixed games by the best-rated action, as many on every deck: wins and games per deck, the mean of the decks'
    win rates, and the mean blind reached."""
    plan = plan or Plan()
    prizes = prize(plan.rise, device)
    table = J.Table(min(seats, games), estimate, first, DECKS, games=games, skips=skips, pause=plan.foresee > 0)
    wins, played, places = np.zeros(len(DECKS), int), np.zeros(len(DECKS), int), []
    left, turn = games, 0
    while left:
        view, turn = table.observe(), turn + 1
        live = np.flatnonzero(view["counts"] > 0)
        b = Batch.of(view, device)
        if plan.foresee and len(seats_ := choices(view)):
            ahead = table.peek(seats_.tolist(), turn, plan.foresee)
            b.hint = hint(b, ahead, judge(net, Batch.of(ahead, device)), prizes, plan.heat)
        actions = np.zeros(len(view["counts"]), np.int64)
        with torch.autocast("cuda", torch.bfloat16):
            logits, *_ = net(b.take(torch.from_numpy(live)))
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
    if plan.players < 1 or plan.seats % (2 * plan.players):
        p.error("--seats takes a multiple of twice the --players")
    if plan.check_games <= 0 or plan.check_games % len(DECKS):
        p.error(f"--check-games takes a multiple of {len(DECKS)}: as many games on every deck")
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.manual_seed(plan.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    estimate = np.load(args.odds)["w"] if args.odds else None
    done = {"update": 0, "games": 0, "decisions": 0, "dealt": 0, "halvings": plan.halvings, "lr": plan.lr}
    shape = Shape(**{f.name: getattr(args, f.name) for f in fields(Shape)})
    kept = torch.load(args.start, map_location=device, weights_only=True) if args.start else {}
    if kept:
        shape, done = Shape(**kept["shape"]), kept["done"]
        if not args.odds:
            estimate = kept["estimate"].cpu().numpy()
    net = Net(shape).to(device)
    # The average of its weights plays the measured games.
    average, opt = copy.deepcopy(net).requires_grad_(False), Optimizer(net, plan.lr, momentum=plan.momentum)
    anchor, memory = copy.deepcopy(average) if plan.again else None, deque(maxlen=plan.memory)
    parts = {"net": net, "net_average": average, "net_opt": opt}
    for k, v in parts.items():
        if k in kept:
            v.load_state_dict(kept[k])
    learner = odds.Learner(estimate, device, keep=120) if plan.odds_every else None
    made = J.Blinds()
    log = (args.out / "log.jsonl").open("a")

    def note(kind: str, **what) -> None:
        log.write(json.dumps({"kind": kind, "time": time.time(), **what}) + "\n")
        log.flush()

    note("plan", plan=asdict(plan), shape=asdict(shape), parameters=sum(p.numel() for p in net.parameters()), done=done)
    # While the network learns from one round of play, processes of their own play the next with a copy of the weights.
    # A resumed run plays games no earlier part has seen: `dealt` of them have begun on either side of every player.
    dealt, side = done["dealt"], plan.seats // plan.players // 2
    first = TRAIN_SEEDS + plan.seed * SEED_SPAN + dealt
    mp = torch.multiprocessing.get_context("spawn")
    orders, rounds = [mp.Queue() for _ in range(plan.players)], mp.Queue()
    told = (plan, shape, estimate, first, plan.record if learner else 0.0, done["halvings"], plan.skip_after <= 0)
    workers = [mp.Process(target=player, daemon=True, args=(k, q, rounds, *told)) for k, q in enumerate(orders)]
    for w in workers:
        w.start()
        atexit.register(w.kill)

    def play_on(u: int) -> None:
        renew = learner and u % plan.odds_every == 0
        order = {
            "net": {k: v.cpu() for k, v in net.state_dict().items()}, "estimate": torch.from_numpy(estimate) if renew else None,
            "halvings": done["halvings"], "skips": u >= plan.skip_after * plan.updates,
        }
        for q in orders:
            q.put(order)

    def next_round() -> tuple:
        """What all players played, in their order."""
        got = {}
        while len(got) < plan.players:
            try:
                which, *round_ = rounds.get(timeout=10)
                got[which] = round_
            except queue.Empty:
                if not all(w.is_alive() for w in workers):
                    raise SystemExit("a player's process has stopped")
        played, kept, begun, seconds = zip(*(got[k] for k in range(plan.players)))
        return sum(played, []), sum(kept, []), max(begun), max(seconds)

    def keep(*names: str) -> None:
        # The players are a round ahead: in that, a seat begins one game a step at most.
        ahead = done | {"dealt": done["dealt"] + plan.steps * side}
        state = {k: v.state_dict() for k, v in parts.items()} | {"done": ahead, "estimate": torch.from_numpy(estimate)}
        for name in names:
            save(args.out / name, shape, state)

    # Asked to stop, it finishes the update at hand and keeps what it has.
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    best = [torch.zeros(side, dtype=torch.long, device=device) for _ in range(2 * plan.players)]
    prizes = prize(plan.rise, device)
    quicken(net, average, *([anchor] if anchor else []))
    play_on(done["update"])
    while done["update"] < plan.updates and not stop.is_set():
        u = done["update"]
        # A new optimizer begins with small steps.
        opt.set_lr(done["lr"] * min(1.0, (u + 1) / 20))
        t0 = time.time()
        rollouts, blinds_played, begun, played = next_round()
        t1 = time.time()
        done["dealt"] = dealt + begun
        for r in blinds_played:
            learner.add(r["x"].numpy(), r["cleared"].numpy(), r["hands"].numpy())
        if u + 1 < plan.updates:
            play_on(u + 1)
        # Where a blind may be skipped, the chance to get past it is not the chance to clear it.
        word = plan.word if u < plan.skip_after * plan.updates else 0.0
        lessons = [Lesson(r, b, prizes, plan, word) for r, b in zip(rollouts, best)]
        best = [v.best for v in lessons]
        d = cat(lessons)
        ends = {k: np.concatenate([r.ends[k].numpy().ravel() for r in rollouts]) for k in rollouts[0].ends}
        t2 = time.time()
        stats = improve(net, opt, d, plan, plan.entropy + (plan.entropy_end - plan.entropy) * u / plan.updates)
        if anchor:
            memory.append({k: d[k] for k in ("batch", "got", "past")})
            stats |= recall(net, anchor, opt, memory, plan)
        with torch.no_grad():
            torch._foreach_lerp_(list(average.parameters()), list(net.parameters()), 1 - plan.average)
        drift = max(plan.drift_end, plan.drift * math.exp(-u / plan.drift_fall))
        done["lr"] = min(max(done["lr"] * min(max((drift / max(stats["kl"], 1e-6)) ** 0.25, 0.8), 1.15), 1e-5), 2e-3)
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
            forecast=float(sum(v.forecast for v in lessons) / len(lessons)),
            play=played, wait=t1 - t0, prepare=t2 - t1, learn=t3 - t2, estimate=time.time() - t3, **stats,
        )
        if (u + 1) % plan.check == 0 or u + 1 == plan.updates:
            t4 = time.time()
            r = check(average, estimate, plan.check_games, device, skips=u >= plan.skip_after * plan.updates, plan=plan)
            note("check", **done, **r, seconds=time.time() - t4)
            print(f"update {u + 1}  games {done['games']}  win {100 * r['win']:.2f}%  black {100 * r['wins'][4] / r['played'][4]:.1f}%"
                  f"  blinds {r['blinds']:.2f}", flush=True)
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
