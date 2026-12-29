"""Trains the strategist from nothing but its own games: python -m jimbomind.own.train RUN_DIR --odds ESTIMATE.npz

The network decides everything: blinds, shops, packs, consumables, and what to play and discard among the moves the engine
finds worth a look. Each update plays `steps` decisions in every seat and moves the policy one step along their gradient
towards what paid off. The same network learns the chances to get past every blind, and so what states are worth. That leaves
out of what paid off most of what was luck: which cards, shops and packs came up, and how a blind went. It is the average of
its weights that tells what states are worth: the latest ones hold little more than what the last few hundred updates taught,
and what they have wrong they have wrong for all games of these. Every boss passed pays, later ones more: in the end hardly
anything but the last."""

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
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

import jimbomind_native as J
from jimbomind.own import odds, thought, value
from jimbomind.own.muon import Optimizer
from jimbomind.own.net import ENGINE, Batch, Block, Net, Shape, load, mixed, save, send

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
    chunk: int = 8192  # decisions learned from at once, on the way to one step an update: more would only take memory
    lr: float = 6e-4  # at the start; then what moves the policy as far as `drift` says
    drift: float = 0.03  # how far an update takes the policy, as a KL divergence, at the start
    drift_end: float = 0.002  # the same later on: ever more games decide on ever smaller steps
    drift_fall: float = 1000.0  # updates in which it falls to a third
    least: float = 1e-6  # the smallest step size
    sure: float = 0.95  # where the policy did what it was as sure of as this, there is little to learn: such decisions
    few: float = 0.125  # are learned from only this often, each for all of its kind that are not
    keep: float = 0.8  # trace of the advantages: the share of what follows a decision that is taken from the run
    near: float = 0.64  # the same for a move and what follows it in its round; decisions between rounds see more of that
    trace: float = 0.95  # the same for the chances; the rest is what the network says of the next state, every step
    cut: float = 0.5  # the share of how a round went that the decisions before it see; the rest is the word of the network
    fate: float = 0.5  # weight of learning the chances
    again: float = 16.0  # sets how often what chance brings is dealt again (see `redeals`): the mean of all leaves out its luck
    entropy: float = 0.01
    entropy_end: float = 0.004
    grad: float = 1.0
    momentum: float = 0.8
    rise: float = 40.0  # the boss of ante k pays k to this power as much as the first one
    ground: float = 350_000.0  # games in which it is 1 at first: wins are too rare then to learn from them alone
    climb: float = 200_000.0  # games over which it rises after that
    scales: int = 16  # groups of decisions, by what their runs had left to hope for, whose advantages are put on one scale each
    skip_from: float = 0.0  # games from which on it learns when to skip a blind; the chances have to know first what comes of it
    average: float = 0.05  # share of the updates so far that the averaged weights reach back over, 20 updates at least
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
    p[2::3] = (rise * torch.arange(1, J.PLACES // 3 + 1, device=device).log()).softmax(0)
    return p


@dataclass
class Rollout:
    """What a player's sides played, on the CPU: what every decision saw, one step after another and in each one side after
    another, what it chose, the log-probability the policy gave that, what came of it by [step, seat], and the blinds the
    seats faced when they stopped. `chances` are the chances to pass every blind the averaged weights gave all of that,
    [step, seat, blind] and one row more, `latest` those by the weights that played. `dealt` tells where other deals would have
    led some decisions, those `at` step * seats + seat: the `place` and the `chances` there, and the `share` of each in the mean
    of all deals."""

    seen: Batch
    action: Tensor
    logp: Tensor
    ends: dict[str, Tensor]
    last: Tensor
    chances: Tensor
    latest: Tensor
    dealt: dict[str, Tensor]

    def to(self, device: torch.device) -> "Rollout":
        """The same on the GPU, but for what came of the decisions."""
        rest = {k: send(getattr(self, k), device) for k in ("action", "logp", "last", "chances", "latest")}
        return replace(self, seen=self.seen.to(device), dealt={k: send(v, device) for k, v in self.dealt.items()}, **rest)


MOST = 7  # other deals of a kind, cards or shops, in one step


def redeals(passing: Tensor, place: Tensor, again: float) -> Tensor:
    """How often to deal again what chance brings after decisions with these chances `passing` the blinds, as logits: of the
    cards of a round, and of shops and packs, a row each. The more a run can still win or lose by them the more often, which is
    next to nothing in most rounds, and wherever a run is all but won or lost."""
    reached = value.reach(passing.float().sigmoid(), place)
    here, win = reached.gather(1, place[:, None])[:, 0].clamp_min(1e-6), reached[:, -1]
    hangs = torch.stack([win / here * (here * (1 - here)).sqrt(), (win * (1 - win)).sqrt()])
    return (again * hangs - 1 + torch.rand_like(hangs)).floor().clamp(0, MOST).long()


class Side:
    """A group of a player's seats: while its games play on, the network looks at the next one."""

    def __init__(self, table: "J.Table", net: Net, again: float) -> None:
        self.table, self.net, self.again, self.pool = table, net, again, ThreadPoolExecutor(1)
        self.device = next(net.parameters()).device
        self.view = table.observe()
        self.batch = Batch.of(self.view, self.device)

    def play(self) -> tuple[Tensor, Tensor, Tensor]:
        """Draws an action for every decision at hand and has the games play on. Returns the actions, their log-probabilities,
        and the chances to pass the blinds."""
        with mixed(self.net):
            logits, passing = self.net(self.batch)
        a = (logits - torch.empty_like(logits).exponential_().log()).argmax(-1)
        # It is the games that wait for the actions: meanwhile the next side can have its turn.
        orders = torch.cat([a[None], redeals(passing, self.batch.place, self.again)])
        orders, drawn = orders.to("cpu", non_blocking=True), torch.cuda.Event(blocking=True)
        drawn.record()

        def games() -> tuple[dict, dict, dict, Batch]:
            drawn.synchronize()
            ends, view = self.table.step(orders[0].numpy(), orders[1:].numpy()), self.table.observe()
            return ends, self.table.others(), view, Batch.of(view, self.device)

        self.coming = self.pool.submit(games)
        return a, logits.log_softmax(-1).gather(1, a[:, None])[:, 0], passing.sigmoid().half()

    def catch_up(self) -> tuple[dict, dict]:
        """Waits for the games: what came of the actions, and what other deals would have shown."""
        ends, others, self.view, self.batch = self.coming.result()
        return ends, others


def quicken(*nets: Net) -> None:
    for block in (b for net in nets for b in net.modules() if isinstance(b, Block)):
        block.compile(dynamic=True)


def join(views: list[dict]) -> dict[str, Tensor]:
    """Their arrays, one view after another."""
    return {k: torch.from_numpy(np.concatenate([v[k] for v in views])) for k in views[0]}


@torch.no_grad()
def collect(sides: list[Side], steps: int) -> Callable[[Net], Rollout]:
    """Plays `steps` decisions in every seat of all sides, which have as many each. What it returns tells of them once it gets a
    network with the averaged weights, to say what the states are worth. The sides may well play on by then."""
    seen, boards, chosen, came = [], [], [], []
    for t in range(steps):
        for s in sides:
            if t:
                came.append(s.catch_up())
            seen.append(s.view)
            boards.append(s.batch.table())
            chosen.append(s.play())
    came += [s.catch_up() for s in sides]
    device, seats = sides[0].device, len(sides[0].view["counts"])
    last = Batch.cat([s.batch.table() for s in sides])
    action, logp, latest = (torch.cat(x) for x in zip(*chosen))
    latest = torch.cat([latest, judge(sides[0].net, last).half()])

    @torch.no_grad()
    def told(steady: Net) -> Rollout:
        ends, others = zip(*came)
        other, dealt = join(others), {}
        if len(other["seat"]):
            at = np.concatenate([k * seats + o["seat"] for k, o in enumerate(others)])
            # A run that is over has got past everything, or gets past nothing more.
            over, won = (send(other[k], device)[:, None] for k in ("over", "won"))
            hopes = judge(steady, Batch.of(other, device)).masked_fill(over, 0.0).masked_fill(won, 1.0).half()
            dealt = {"at": torch.from_numpy(at), "place": other["place"], "share": other["share"], "chances": hopes.cpu()}
        chances = judge(steady, Batch.cat([*boards, last])).half()
        return Rollout(
            Batch.of(join(seen)), action.cpu(), logp.cpu(), {k: v.view(steps, -1) for k, v in join(ends).items()},
            last.place.cpu(), *(x.view(steps + 1, -1, J.PLACES).cpu() for x in (chances, latest)), dealt,
        )

    return told


def tables(plan: Plan, estimate: np.ndarray, first: int, record: float) -> list["J.Table"]:
    """The seats of one player, as many on each side."""
    seats, apart = plan.seats // plan.players // plan.sides, SEED_SPAN // plan.players // plan.sides
    deal = lambda k: J.Table(seats, estimate, first + k * apart, plan.decks(), record=record, pause=True)
    return [deal(k) for k in range(plan.sides)]


def player(which: int, orders, rounds, plan: Plan, shape: Shape, estimate: np.ndarray, first: int, record: float) -> None:
    """The process of a player: plays a round with every order it gets, which holds the weights to play with, and hands it over
    with the in-round estimates it kept and the number of games begun on any side. What the round's states are worth is worked
    out while the next one is at play."""
    first += which * (SEED_SPAN // plan.players)
    os.nice(10)  # its threads take every core; the learner's single one should not have to queue
    signal.signal(signal.SIGTERM, signal.SIG_IGN)  # the learner is asked to stop, and still needs the round at hand
    # Where MPS limits the learner's share of the GPU, that is to keep it from holding up the players.
    os.environ.pop("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE", None)
    device = torch.device("cuda")
    torch.manual_seed(plan.seed + 1000 + first % 997)
    torch.backends.cuda.matmul.allow_tf32 = True
    # Held in half precision they take half the time, and are no further from what the learner has than a hundredth of a step.
    net, steady = (Net(shape).to(device).half().requires_grad_(False) for _ in range(2))
    quicken(net, steady)
    sides = [Side(t, net, plan.again) for t in tables(plan, estimate, first, record)]
    teller, stream = ThreadPoolExecutor(1), torch.cuda.Stream()

    def hand_over(told: Callable[[Net], Rollout], weights: dict, *rest) -> None:
        # On a stream of its own, or the moves of the next round would wait for all of it.
        with torch.cuda.stream(stream):
            stream.wait_stream(torch.cuda.default_stream())
            steady.load_state_dict(weights)
            rounds.put((which, told(steady), *rest))

    late = None
    for turn, order in enumerate(iter(orders.get, None)):
        t = time.time()
        net.load_state_dict(order["net"])
        for s in sides:
            if order["estimate"] is not None:
                s.table.set_estimate(order["estimate"].numpy())
        told = collect(sides, plan.steps)
        kept = [{k: torch.from_numpy(v) for k, v in s.table.rounds().items()} for s in sides] if record else []
        if late:
            late.result()
        late = teller.submit(hand_over, told, order["steady"], kept, max(s.table.dealt() for s in sides), time.time() - t)
        if turn < 2:
            late.result()  # the networks are compiled as they first run: one after the other
    if late:
        late.result()


def fetch(rounds, early: list[queue.Queue], device: torch.device) -> None:
    """Takes what the players hand over to the GPU as it comes, while the learner is at work, into the queue of each."""
    while True:
        which, played, *rest = rounds.get()
        early[which].put((played.to(device), *rest))


def next_round(early: list[queue.Queue], alive) -> tuple:
    """What all players played, in their order. One can be a round ahead of another."""
    round_ = []
    while len(round_) < len(early):
        try:
            round_.append(early[len(round_)].get(timeout=10))
        except queue.Empty:
            if not alive():
                raise SystemExit("no more rounds come from the players")
    played, kept, begun, seconds = zip(*round_)
    return played, sum(kept, []), max(begun), max(seconds)


@torch.no_grad()
def judge(net: Net, b: Batch) -> Tensor:
    """The chances to pass each blind from every decision of `b`."""
    with mixed(net):
        return net.foretell(b).sigmoid()


class Lesson:
    """What a rollout teaches the policy: every decision with its advantage. `best` is the furthest blind each seat's run had
    faced when the rollout began, and in the end when it stopped."""

    def __init__(self, r: Rollout, best: Tensor, prizes: Tensor, plan: Plan) -> None:
        device = best.device
        (over, end), (t, n) = (send(r.ends[k], device) for k in ("over", "place")), r.ends["over"].shape
        self.batch = r.seen
        places = torch.cat([self.batch.place, r.last]).view(t + 1, n)
        place, chances = places[:-1], r.chances.float()
        # A round takes some moves more, which are not to shorten what a decision sees of the run after it. How the round went
        # is mostly luck to those before its first move. What the chances are to learn is near, in a round as well.
        playing, first = (self.batch.world[:, J.SPARE + k].view(t, n) > 0 for k in (0, 6))
        first = first & ~torch.cat([torch.zeros_like(playing[:1]), playing[:-1]])
        keep = torch.where(first, plan.cut * plan.keep, torch.where(playing, plan.keep**0.25, plan.keep))
        trace = torch.where(first, plan.cut * plan.trace, plan.trace)
        faced = value.furthest(place, over, places[-1], best)
        self.best = faced[-1]
        had, v = value.paid(faced, prizes), value.worth(chances, places, faced, prizes)
        said, luck = value.reach(chances, places), None
        # What came of every step: a run that is over has been paid all it ever will be.
        then = torch.where(over, value.paid(torch.maximum(faced[:-1], end), prizes), (had + v)[1:])
        if r.dealt:
            # Beyond the mean of all it might have brought, what a step brought was luck.
            at, there, share, hopes = (r.dealt[k] for k in ("at", "place", "share", "chances"))
            hopes, reached = hopes.float(), torch.maximum(faced[:-1].flatten()[at], there)
            real = torch.ones(t * n, device=device).index_add(0, at, -share)
            others = value.paid(reached, prizes) + value.worth(hopes, there, reached, prizes)
            then = (then.flatten() * real).index_add(0, at, others * share).view(t, n)
            past = torch.where(over[..., None], value.passed(end, J.PLACES).to(said.dtype), said[1:])
            mean = (past.flatten(0, 1) * real[:, None]).index_add(0, at, value.reach(hopes, there) * share[:, None])
            luck = past - mean.view_as(past)
        self.forecast, self.hope = said[:-1, :, -1].mean(), v[:-1].flatten()
        # To a move, how the rest of its round goes is mostly luck, too.
        near = torch.where(playing & ~first, plan.near, keep)
        moves, others = (value.advantages(over, had[:-1], v[:-1], then, k) for k in (near, keep))
        self.advantage = torch.where(playing, moves, others).flatten()
        # What the decisions teach about the chances to pass, as far as the runs have gone by now. From there on it is the latest
        # weights that say how they go on: word of what is new would take the averaged ones too long to get back to the first antes.
        latest = value.reach(r.latest.float(), places)
        self.got, self.past = (x.flatten(0, 1) for x in value.labels(value.survival(place, over, end, latest, trace, luck), place))
        self.action, self.logp = r.action, r.logp


def cat(lessons: list[Lesson]) -> dict:
    out = {k: torch.cat([getattr(v, k) for v in lessons]) for k in ("advantage", "hope", "action", "logp", "got", "past")}
    out["batch"] = Batch.cat([v.batch for v in lessons])
    return out


def sample(logp: Tensor, plan: Plan) -> tuple[Tensor, Tensor]:
    """Which of the decisions made with the log-probabilities `logp` to learn from, in any order, on the CPU, and for how many
    of its kind each one stands."""
    stands = torch.where(logp > math.log(plan.sure), 1 / plan.few, 1.0)
    kept = torch.nonzero(torch.rand_like(stands) * stands < 1).flatten().cpu()
    return kept[torch.randperm(len(kept))], stands


def improve(net: Net, opt: Optimizer, d: dict, plan: Plan, entropy: float) -> dict:
    """Learns from the newest decisions, by one step for all of them."""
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
    # On average over the draws, those kept come to the mean of all decisions.
    weight, probe = free * stands / free.sum().clamp_min(1), kept[:2048]
    seen = d["batch"].take(probe)

    @torch.no_grad()
    def policy_now() -> Tensor:
        # Not in half precision: there a policy is 4e-4 away from itself, further than the smallest steps take it.
        return net(seen)[0].log_softmax(-1)

    before, sums = policy_now(), torch.zeros(3, device=adv.device)
    opt.zero_grad()
    for some in kept.split(plan.chunk):
        i = send(some, adv.device)
        with torch.autocast("cuda", torch.bfloat16):
            logits, passing = net(d["batch"].take(some))
        logp_all, w = logits.log_softmax(-1), weight[i]
        logp = logp_all.gather(1, d["action"][i, None])[:, 0]
        # The policy that played this is an update behind: what was done counts by how much more or less likely it is now.
        since = logp.detach() - d["logp"][i]
        policy = -(logp * adv[i] * since.exp().clamp_max(2.0) * w).sum()
        spread = -((logp_all.exp() * logp_all.clamp_min(-1e4)).sum(-1) * w).sum()
        # Weighing the few for many would make the chances noisier by a third: they are learned alike everywhere.
        fate = value.passing_loss(passing, d["got"][i], d["past"][i]).sum() / len(kept)
        (policy - entropy * spread + plan.fate * fate).backward()
        sums += torch.stack([spread, ((since.exp() - 1 - since) * w).sum(), fate]).detach()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), plan.grad)
    opt.step()
    far = (before.exp() * (before - policy_now()).nan_to_num(0.0)).sum(-1)
    kl = (far * weight[send(probe, adv.device)]).sum() * len(kept) / len(probe)
    return dict(zip(("entropy", "behind", "fate", "grad", "kl"), torch.stack([*sums, norm, kl]).tolist()))


@torch.no_grad()
def check(
    net: Net, estimate: np.ndarray, games: int, device: torch.device, first: int = CHECK_SEEDS, seats: int = 1500, deals: int = 0,
    think: list[int] | None = None,
) -> dict:
    """Plays fixed games by the best-rated action, as many on every deck: wins and games per deck, the mean of the decks'
    win rates, and the mean blind reached. With `deals`, the moves of a round that may be the best are followed up on that many,
    and with `think` what the policy is not sure of is chosen in thought, on so many deals in every stage (see `thought.think`)."""
    table = J.Table(min(seats, games), estimate, first, DECKS, games=games, deals=deals)
    wins, played, places = np.zeros(len(DECKS), int), np.zeros(len(DECKS), int), []
    left = games
    while left:
        view = table.observe()
        live = np.flatnonzero(view["counts"] > 0)
        actions = np.zeros(len(view["counts"]), np.int64)
        logits, reached = thought.ask(net, view, live)
        if think:
            actions[live] = thought.think(net, table, live, logits, reached[:, -1], think)
        else:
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
    if not (0 < plan.sure <= 1 and 0 < plan.few <= 1):
        p.error("--sure and --few are shares above 0")
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.manual_seed(plan.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    estimate = odds.load(args.odds) if args.odds else None
    done = {"update": 0, "games": 0, "decisions": 0, "dealt": 0, "lr": plan.lr}
    shape = Shape(**{f.name: getattr(args, f.name) for f in fields(Shape)})
    kept = load(args.start, device) if args.start else {}
    # Until this engine has trained them the weights are those of the one before.
    engine = kept.get("engine") if kept else ENGINE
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
        weights = {k: {name: v.cpu() for name, v in x.state_dict().items()} for k, x in (("net", net), ("steady", average))}
        order = weights | {"estimate": torch.from_numpy(estimate) if renew else None}
        for q in orders:
            q.put(order)

    # What they play goes to the GPU while the learner is still at the round before.
    early = [queue.Queue() for _ in range(plan.players)]
    loader = threading.Thread(target=fetch, args=(rounds, early, device), daemon=True)
    loader.start()

    def keep(*names: str) -> None:
        # The players are up to two rounds ahead: in each, a seat begins one game a step at most.
        ahead = done | {"dealt": done["dealt"] + 2 * plan.steps * side}
        state = {k: v.state_dict() for k, v in parts.items()} | {"done": ahead, "estimate": torch.from_numpy(estimate)}
        for name in names:
            save(args.out / name, shape, engine, state)

    # Asked to stop, it finishes the update at hand and keeps what it has.
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    best = [torch.zeros(plan.sides * side, dtype=torch.long, device=device) for _ in range(plan.players)]
    quicken(net, average)
    # They have the next order before they are done with the last, so they never stand still: they play with weights an update old.
    play_on(done["update"])
    play_on(done["update"] + 1)
    while done["update"] < plan.updates and not stop.is_set():
        u = done["update"]
        # A new optimizer begins with small steps.
        opt.set_lr(done["lr"] * min(1.0, (u + 1) / 20))
        t0 = time.time()
        rollouts, blinds_played, begun, played = next_round(early, lambda: loader.is_alive() and all(w.is_alive() for w in workers))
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
        drift = max(plan.drift_end, plan.drift * math.exp(-u / plan.drift_fall))
        done["lr"] = min(max(done["lr"] * min(max((drift / max(stats["kl"], 1e-6)) ** 0.25, 0.8), 1.15), plan.least), 2e-3)
        t3 = time.time()
        over = ends["over"]
        won, place = ends["won"][over], ends["place"][over]
        done["update"], engine = u + 1, ENGINE
        done["games"] += int(over.sum())
        done["decisions"] += len(d["action"])
        if learner and u % plan.odds_every == 0:
            made.clear()
            made.synthesize(plan.made, ((plan.seed + 1) << 40) + u * plan.made)
            learner.practise(made, len(made), u)
            stats["odds"] = learner.fit(100, 1e-4)
            estimate = learner.weights()
        if not stop.is_set():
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
    for w in workers:
        w.join(max(until - time.time(), 0))


if __name__ == "__main__":
    main()
