"""The way from the games to what the policy learns from them."""

import copy
import queue
import signal
from dataclasses import replace

import numpy as np
import pytest

J = pytest.importorskip("jimbomind_native")
torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("training needs a GPU", allow_module_level=True)

from jimbomind.own import train  # noqa: E402
from jimbomind.own.muon import Optimizer  # noqa: E402
from jimbomind.own.net import ENGINE, Batch, Net, Shape, load, mixed, save  # noqa: E402

GPU = torch.device("cuda")


def weights():
    """An in-round estimate that knows nothing."""
    layers = [J.FEATURES, *J.HIDDEN, 2]
    return np.random.default_rng(0).normal(0, 0.03, sum((a + 1) * b for a, b in zip(layers, layers[1:]))).astype(np.float32)


def networks(n):
    """Small ones, all with other weights."""
    nets = [Net(Shape(width=32, layers=1, heads=2)).to(GPU).requires_grad_(False) for _ in range(n)]
    # Some weights are nothing at first, and would hide what comes before them.
    for p in (w for n in nets for w in (n.passing.weight, n.blocks[0].out.weight, n.blocks[0].down.weight)):
        torch.nn.init.normal_(p, std=0.3)
    return nets


def begin(plan, net):
    """Two sides that play by `net`, at the first decisions of their games."""
    return [train.Side(t, net, plan) for t in train.tables(plan, weights(), 1000, 0.0)]


@pytest.fixture(scope="module")
def played():
    """A small network, another one with the averaged weights, two sides that play by the first, and what they have played."""
    # Games that go on long enough for some to be lost, and to change blinds every few steps.
    torch.manual_seed(2)
    # Such a network takes every run for lost: only a large number deals its steps again.
    plan = train.Plan(seats=64, players=1, sides=2, steps=24, again=1e4)
    net, steady = networks(2)
    sides = begin(plan, net)
    train.collect(sides, 3)
    return plan, net, steady, sides, train.collect(sides, plan.steps)(steady)


def lesson(plan, r):
    return train.Lesson(r.to(GPU), torch.zeros(plan.seats, dtype=torch.long, device=GPU), train.prize(1.0, GPU), plan)


@pytest.mark.parametrize("rise", [1.0, 40.0, 60.0])
def test_a_prize_is_shared_out_however_steeply_it_rises(rise):
    p = train.prize(rise, GPU)
    assert p.isfinite().all() and p.sum().item() == pytest.approx(1)
    assert (p[-4] / p[-1]).item() == pytest.approx((7 / 8) ** rise, rel=1e-4)


def test_the_learner_works_with_the_policy_that_played(played):
    """Before anything is learned, what was done is as likely to the learner as it was to the player."""
    plan, net, _, sides, r = played

    def likely(b: Batch, action: torch.Tensor) -> torch.Tensor:
        with torch.autocast("cuda", torch.bfloat16):
            return net(b)[0].log_softmax(-1).gather(1, action[:, None])[:, 0]

    assert torch.equal(r.last, torch.cat([torch.from_numpy(s.table.observe()["place"]) for s in sides]))
    v = lesson(plan, r)
    assert torch.allclose(likely(v.batch, v.action), v.logp, atol=0.03)
    # Both kinds of decisions are among them: moves of a round, and the others.
    playing = v.batch.world[:, J.SPARE] > 0
    assert playing.any() and not playing.all()


def test_the_averaged_weights_say_what_states_are_worth(played):
    """The latest ones say how the chances go on that they learn from, and nothing else."""
    plan, net, steady, sides, r = played
    last = Batch.cat([s.batch for s in sides])
    for told, by in ((r.chances, steady), (r.latest, net)):
        said = torch.cat([train.judge(by, r.seen.to(GPU)), train.judge(by, last)])
        assert torch.allclose(told.flatten(0, 1).float(), said.cpu(), atol=0.02)
    assert (r.chances - r.latest).abs().max() > 0.1
    # Sums on the GPU are only alike up to rounding.
    v, alike = lesson(plan, r), lambda a, b: torch.allclose(a, b, atol=1e-5)
    for k, same in (("latest", True), ("chances", False)):
        other = lesson(plan, replace(r, **{k: getattr(r, k).flip(1)}))
        assert alike(other.advantage, v.advantage) == alike(other.hope, v.hope) == same
        assert not alike(other.past, v.past)


def test_the_averaged_weights_say_what_other_deals_are_worth(played):
    plan, net, steady, *_ = played
    alike = copy.deepcopy(steady)
    for p in (alike.passing.weight, alike.trust.weight, alike.follow):
        torch.nn.init.zeros_(p)
    torch.nn.init.constant_(alike.passing.bias, 2.0)
    told = train.collect(begin(plan, net), 4)(alike).dealt["chances"]
    # Whatever the state, these weights give the same chances. A deal that ends the run leaves none, or all.
    open_ = ~((told == 0).all(1) | (told == 1).all(1))
    assert open_.sum() > 100 and torch.allclose(told[open_].float(), torch.tensor(2.0).sigmoid(), atol=1e-3)


@pytest.fixture
def playing(monkeypatch):
    """Runs a player to the end of its orders, a round for every pair of networks: those that play and those that tell."""
    monkeypatch.setattr(train.os, "nice", lambda _: None)
    monkeypatch.setattr(train.signal, "signal", lambda *_: None)
    monkeypatch.setattr(train, "quicken", lambda *_: None)
    plan = train.Plan(seats=64, players=1, sides=2, steps=6, again=1e4)
    torch.manual_seed(1)
    nets = networks(10)

    def run():
        orders, rounds = queue.Queue(), queue.Queue()
        for pair in zip(nets[::2], nets[1::2]):
            loads = ({name: v.cpu() for name, v in n.state_dict().items()} for n in pair)
            orders.put(dict(zip(("net", "steady"), loads), estimate=None))
        orders.put(None)
        train.player(0, orders, rounds, plan, nets[0].shape, weights(), 1000, 0.0)
        return [rounds.get() for _ in range(rounds.qsize())]

    return plan, nets, run


def test_a_player_tells_every_round_by_the_weights_that_came_with_it(playing):
    """Though it does so while the next one is at play."""
    plan, nets, run = playing
    rounds = run()
    assert len(rounds) == 5
    net = networks(1)[0].half()
    torch.manual_seed(plan.seed + 1000 + 1000 % 997)
    sides = begin(plan, net)
    for now, steady, (which, told, kept, *_) in zip(nets[::2], nets[1::2], rounds):
        net.load_state_dict(now.state_dict())
        r = train.collect(sides, plan.steps)(copy.deepcopy(steady).half())
        assert which == 0 and not kept and all(torch.equal(getattr(told, k), getattr(r, k)) for k in ("action", "last"))
        assert torch.equal(told.dealt["at"], r.dealt["at"])
        for a, b in ((told.chances, r.chances), (told.latest, r.latest), (told.dealt["chances"], r.dealt["chances"])):
            assert torch.allclose(a.float(), b.float(), atol=2e-3)


@pytest.mark.parametrize("updates", [0, 1])
def test_a_checkpoint_names_the_engine_that_trained_it_last(tmp_path, monkeypatch, trains, updates):
    """One stopped before its first update holds the weights it began with, and those are still of the engine before."""
    net, before = networks(1)[0], {"commit": "before", "digest": "before"}
    done = {"update": 5, "games": 0, "decisions": 0, "dealt": 0, "lr": 1e-4}
    state = {"net": net.state_dict(), "net_average": net.state_dict(), "estimate": torch.from_numpy(weights()), "done": done}
    save(tmp_path / "start.pt", net.shape, before, state)
    if not updates:
        monkeypatch.setattr(train, "quicken", lambda *_: signal.raise_signal(signal.SIGTERM))
    told = "--updates 6 --seats 16 --players 1 --sides 1 --steps 4 --odds-every 0 --check 1 --check-games 15".split()
    monkeypatch.setattr("sys.argv", ["", str(tmp_path / "run"), "--start", str(tmp_path / "start.pt"), *told])
    train.main()
    kept = load(tmp_path / "run" / "last.pt", "cpu")
    assert kept["done"]["update"] == 5 + updates and kept["engine"] == (ENGINE if updates else before)


def test_a_network_in_half_precision_says_the_same(played):
    _, net, *_, r = played
    half, seen = copy.deepcopy(net).half(), r.seen.to(GPU)
    with torch.no_grad():
        (logits, passing), full = net(seen), torch.float32
        with mixed(half):
            scores, chances = half(seen)
    assert logits.dtype == scores.dtype == full and torch.equal(logits.isinf(), scores.isinf()) and not scores.isnan().any()
    sure = logits.log_softmax(-1)
    off = (sure.exp() * (sure - scores.log_softmax(-1)).nan_to_num(0.0)).sum(-1)
    assert off.max() < 1e-3 and torch.allclose(passing.sigmoid(), chances.sigmoid(), atol=5e-3)


def test_a_player_stops_when_a_round_cannot_be_told(playing, monkeypatch):
    *_, run = playing
    whole, calls = train.Rollout, []

    def rollout(*a):
        calls.append(a)
        if len(calls) == 4:
            raise MemoryError("no room")
        return whole(*a)

    monkeypatch.setattr(train, "Rollout", rollout)
    with pytest.raises(MemoryError):
        run()


def test_other_deals_stand_with_the_decision_that_led_to_them(played):
    """They face the blind that the run faces after that very decision, but for a few rounds that luck decides."""
    plan, *_, r = played
    after = torch.cat([r.seen.place, r.last]).view(plan.steps + 1, -1)[1:].flatten()
    # Where a run is over, its seat has begun the next one.
    on = ~r.ends["over"].flatten()[r.dealt["at"]]
    at, there = r.dealt["at"][on], r.dealt["place"][on]
    alike = lambda off: (after[(at + off) % len(after)] == there).float().mean().item()
    assert len(at) > 1000 and alike(0) > 0.98
    # Those of the next seat, the other side or the next step do not.
    assert max(alike(off) for off in (1, plan.seats // plan.sides, plan.seats)) < 0.95
    # What really came has a part in every mean, too.
    parts = torch.zeros(len(after)).index_add(0, r.dealt["at"], r.dealt["share"])
    assert (parts < 1).all() and parts.max() > 0.5
    # Where a deal loses the run, nothing is left to hope for.
    lost = (r.dealt["chances"] == 0).all(1)
    assert 0.01 < lost.float().mean() < 0.9


def test_a_decision_brings_the_mean_of_all_its_deals():
    """By their shares, whether the runs go on, are lost or are won."""
    weights = np.zeros(sum((a + 1) * b for a, b in zip([J.FEATURES, *J.HIDDEN], [*J.HIDDEN, 2])), np.float32)
    seen = Batch.of(J.Table(3, weights, 1000, train.DECKS, pause=True).observe())
    nowhere, hope = torch.zeros(3, dtype=torch.long), lambda p: [p] + [1.0] * (J.PLACES - 1)
    lost, won = [0.0] * J.PLACES, [1.0] * J.PLACES
    dealt = {
        "at": torch.tensor([0, 0, 1, 1, 2]), "place": torch.zeros(5, dtype=torch.long),
        "share": torch.tensor([1 / 3, 1 / 3, 1 / 2, 1 / 4, 1 / 2]), "chances": torch.tensor([lost, won, hope(0.6), hope(0.2), lost]),
    }
    # One run is lost, one goes on, one is won.
    ends = {"over": torch.tensor([[True, False, True]]), "place": torch.tensor([[0, 0, J.PLACES]]), "left": torch.zeros(1, 3, dtype=torch.bool)}
    chances = torch.tensor([[hope(0.5)] * 3, [hope(0.9), hope(0.4), hope(0.9)]])
    r = train.Rollout(seen, nowhere, torch.zeros(3), ends, nowhere, chances, chances, dealt)
    v = lesson(train.Plan(seats=3, keep=0.0), r)
    brought = [1 / 3, 0.4 / 4 + 0.6 / 2 + 0.2 / 4, 1 / 2]
    assert (v.advantage + 0.5).tolist() == pytest.approx(brought, abs=1e-5)
    # So do the chances to get past the blind at hand.
    assert (v.past[:, 0] / v.got[:, 0]).tolist() == pytest.approx(brought, abs=1e-5)


@pytest.mark.parametrize("others", [0, 1])
def test_a_blind_that_the_last_step_of_a_run_passes_is_passed(others):
    """As one is that is skipped before a boss that leaves no move to choose, whether or not the run ends so on other deals."""
    seen = Batch.of(J.Table(1, weights(), 1000, train.DECKS, pause=True).observe())
    lost = torch.zeros(others, J.PLACES)
    dealt = {
        "at": torch.zeros(others, dtype=torch.long), "place": torch.full((others,), 2), "share": torch.full((others,), 0.5), "chances": lost,
    }
    chances = torch.full((2, 1, J.PLACES), 0.9)
    ends, one = {"over": torch.tensor([[True]]), "place": torch.tensor([[2]]), "left": torch.tensor([[False]])}, torch.ones(1, dtype=torch.long)
    r = train.Rollout(replace(seen, place=one), one, torch.zeros(1), ends, 0 * one, chances, chances, dealt if others else {})
    prizes = torch.full((J.PLACES,), 1 / J.PLACES, device=GPU)
    v = train.Lesson(r.to(GPU), torch.zeros(1, dtype=torch.long, device=GPU), prizes, train.Plan(seats=1))
    assert v.got[0, :4].tolist() == [0, 1, 1, 0] and v.past[0, :4].tolist() == [0, 1, 0, 0]
    # It was paid for that blind, and nothing beyond.
    assert v.advantage.item() == pytest.approx((1 - sum(0.9**k for k in range(1, J.PLACES))) / J.PLACES, abs=1e-5)


def test_a_move_sees_less_of_its_round_than_decisions_between_rounds_do(played):
    """How the rest of a round goes is mostly luck to it."""
    plan, *_, r = played
    far, near, alone = (lesson(replace(plan, near=x), r).advantage.view(plan.steps, -1) for x in (plan.keep**0.25, 0.5, 0.0))
    playing = (r.seen.world[:, J.SPARE] > 0).view(plan.steps, -1).to(GPU)
    # Sums on the GPU are only alike up to rounding.
    alike = lambda a, b: torch.allclose(a, b, atol=1e-5)
    assert alike(far[~playing], near[~playing]) and alike(far[~playing], alone[~playing])
    # Moves that others of the same round follow: they see so much of those.
    go_on = playing[:-1] & playing[1:] & ~r.ends["over"].to(GPU)[:-1]
    assert go_on.sum() > 100
    for seen, share in ((far, plan.keep**0.25), (near, 0.5)):
        assert alike(seen[:-1][go_on], alone[:-1][go_on] + share * seen[1:][go_on])
    assert not torch.allclose(near[:-1][go_on], far[:-1][go_on], atol=1e-3)


def test_what_hangs_on_a_step_says_how_often_it_is_dealt_again():
    sure = [1.0] * J.PLACES
    even, later, late = [0.5, *sure[1:]], [1.0, 0.5, *sure[2:]], [0.5, 0.1, *sure[2:]]
    passing = torch.tensor([sure, even, later, late]).logit().clamp(-30, 30).repeat(20_000, 1)
    n = train.redeals(passing, torch.zeros(len(passing), dtype=torch.long), 16.0).view(2, -1, 4).float()
    # The cards of a round decide on the blind at hand, a shop on all that are left.
    assert n[:, :, :3].amin(1).tolist() == n[:, :, :3].amax(1).tolist() == [[0, 7, 0], [0, 7, 7]]
    assert n[0, :, 3].max() == 0 and n[1, :, 3].mean().item() == pytest.approx(16 * (0.05 * 0.95) ** 0.5 - 1, abs=0.02)


def test_an_update_is_one_step_however_it_is_cut_up(played):
    """That the decisions are learned from a few at a time only takes less memory: the step is that of all of them."""
    plan, net, *_, r = played
    taught, d = [], train.cat([lesson(plan, r)])
    for chunk in (plan.chunk, 100):
        torch.manual_seed(1)
        learner = copy.deepcopy(net).requires_grad_(True)
        opt = Optimizer(learner, 1e-4)
        stats = train.improve(learner, opt, d, replace(plan, chunk=chunk, few=0.5), 0.01)
        assert {int(s["step"]) for s in opt.parts[1].state.values()} == {1}
        taught.append(torch.cat([p.grad.flatten() for p in learner.parameters()]) * max(stats["grad"], plan.grad))
    assert (taught[0] - taught[1]).norm() < 0.02 * taught[0].norm()


def test_decisions_teach_together_what_each_one_does_alone(played):
    """They stand in rows as long as the longest of their group, of which nothing may show."""
    _, net, *_, r = played
    b = r.seen.to(GPU).take(r.seen.counts.argsort()[torch.linspace(0, len(r.seen) - 1, 90).long()])
    assert len(b.counts.unique()) > 15
    learner = copy.deepcopy(net).requires_grad_(True)
    weigh = torch.randn(len(b), J.ACTIONS + J.PLACES, device=GPU)

    def taught(rows: torch.Tensor) -> torch.Tensor:
        logits, passing = learner(b.take(rows))
        told = torch.cat([logits.masked_fill(~b.offered[rows.to(GPU)], 0.0), passing], -1)
        return torch.cat([g.flatten() for g in torch.autograd.grad((told * weigh[rows.to(GPU)]).sum(), list(learner.parameters()))])

    every = torch.arange(len(b))
    whole, parts = taught(every), sum(taught(i) for i in every.split(1))
    assert whole.norm() > 1 and (whole - parts).norm() < 1e-3 * whole.norm()


def test_a_few_of_the_sure_decisions_stand_for_all_of_them():
    torch.manual_seed(0)
    logp = torch.cat([torch.full((40_000,), 0.95), torch.full((10_000,), 0.5)]).log().to(GPU)
    kept, stands = train.sample(logp, train.Plan(sure=0.9, few=0.25))
    assert len(kept.unique()) == len(kept) == pytest.approx(20_000, rel=0.02)
    assert (kept >= 40_000).sum() == 10_000
    assert stands[kept.to(GPU)].sum().item() == pytest.approx(50_000, rel=0.02)


def test_what_is_learned_from_a_few_is_on_average_what_all_would_teach(played, monkeypatch):
    """Of two decisions, one is learned from only every eighth time, but then for eight."""
    plan, net, *_, r = played
    d = train.cat([lesson(plan, r)])
    with torch.no_grad():
        logp = net(d["batch"])[0].log_softmax(-1)
    spread = -(logp.exp() * logp.clamp_min(-1e4)).sum(-1)
    two = torch.stack([spread.argmax(), torch.where(spread > 0.1, spread, torch.inf).argmin()])
    pair = {k: v[two] for k, v in d.items() if k != "batch"} | {"batch": d["batch"].take(two.cpu())}

    def taught(kept: list[int], stands: list[float]) -> float:
        monkeypatch.setattr(train, "sample", lambda *_: (torch.tensor(kept), torch.tensor(stands, device=GPU)))
        learner = copy.deepcopy(net).requires_grad_(True)
        return train.improve(learner, Optimizer(learner, 1e-4), pair, plan, 0.01)["entropy"]

    both, all_but = taught([0, 1], [8.0, 1.0]), taught([1], [8.0, 1.0])
    assert both / 8 + all_but * 7 / 8 == pytest.approx(taught([0, 1], [1.0, 1.0]), rel=0.01)
