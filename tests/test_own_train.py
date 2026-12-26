"""The way from the games to what the policy learns from them."""

import copy
from dataclasses import replace

import numpy as np
import pytest

J = pytest.importorskip("jimbomind_native")
torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("training needs a GPU", allow_module_level=True)

from jimbomind.own import train  # noqa: E402
from jimbomind.own.muon import Optimizer  # noqa: E402
from jimbomind.own.net import Batch, Net, Shape  # noqa: E402

GPU = torch.device("cuda")


@pytest.fixture(scope="module")
def played():
    """A small network, two sides that play by it, and what they have played."""
    torch.manual_seed(0)
    layers = [J.FEATURES, *J.HIDDEN, 2]
    weights = np.random.default_rng(0).normal(0, 0.03, sum((a + 1) * b for a, b in zip(layers, layers[1:]))).astype(np.float32)
    # Such a network takes every run for lost: only a large number deals its steps again.
    plan = train.Plan(seats=64, players=1, sides=2, steps=24, again=1e4)
    net = Net(Shape(width=32, layers=1, heads=2)).to(GPU).requires_grad_(False)
    # Some weights are nothing at first, and would hide what comes before them.
    for p in (net.passing.weight, net.blocks[0].out.weight, net.blocks[0].down.weight):
        torch.nn.init.normal_(p, std=0.3)
    sides = [train.Side(t, net, plan.again) for t in train.tables(plan, weights, 1000, 0.0)]
    train.collect(sides, 3)
    return plan, net, sides, train.collect(sides, plan.steps)


def lesson(plan, r):
    return train.Lesson(r.to(GPU), torch.zeros(plan.seats, dtype=torch.long, device=GPU), train.prize(1.0, GPU), plan)


def test_the_learner_works_with_the_policy_that_played(played):
    """Before anything is learned, what was done is as likely to the learner as it was to the player."""
    plan, net, sides, r = played

    def likely(b: Batch, action: torch.Tensor) -> torch.Tensor:
        with torch.autocast("cuda", torch.bfloat16):
            return net(b)[0].log_softmax(-1).gather(1, action[:, None])[:, 0]

    assert torch.equal(r.last, torch.cat([torch.from_numpy(s.table.observe()["place"]) for s in sides]))
    v = lesson(plan, r)
    assert torch.allclose(likely(v.batch, v.action), v.logp, atol=0.03)
    # Both kinds of decisions are among them: moves of a round, and the others.
    playing = v.batch.world[:, J.SPARE] > 0
    assert playing.any() and not playing.all()


def test_other_deals_stand_with_the_decision_that_led_to_them(played):
    """They face the blind that the run faces after that very decision, but for a few rounds that luck decides."""
    plan, _, _, r = played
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


def test_an_update_is_one_step_however_it_is_cut_up(played):
    """That the decisions are learned from a few at a time only takes less memory: the step is that of all of them."""
    plan, net, _, r = played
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
    _, net, _, r = played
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
    plan, net, _, r = played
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
