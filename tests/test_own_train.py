"""The way from the games to what the policy learns from them."""

import numpy as np
import pytest

J = pytest.importorskip("jimbomind_native")
torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("training needs a GPU", allow_module_level=True)

from jimbomind.own import train  # noqa: E402
from jimbomind.own.net import Batch, Net, Shape  # noqa: E402

GPU = torch.device("cuda")


def test_the_learner_works_with_the_policy_that_played():
    """Before anything is learned, what was done is as likely to the learner as it was to the player."""
    torch.manual_seed(0)
    layers = [J.FEATURES, *J.HIDDEN, 2]
    weights = np.random.default_rng(0).normal(0, 0.03, sum((a + 1) * b for a, b in zip(layers, layers[1:]))).astype(np.float32)
    plan = train.Plan(seats=64, players=1, sides=2, steps=6)
    net = Net(Shape(width=32, layers=1, heads=2)).to(GPU).requires_grad_(False)
    torch.nn.init.normal_(net.passing.weight, std=0.3)
    sides = [train.Side(t, net) for t in train.tables(plan, weights, 1000, 0.0)]
    train.collect(sides, 3)

    def likely(b: Batch, action: torch.Tensor) -> torch.Tensor:
        with torch.autocast("cuda", torch.bfloat16):
            return net(b)[0].log_softmax(-1).gather(1, action[:, None])[:, 0]

    r = train.collect(sides, plan.steps)
    assert torch.equal(r.last, torch.cat([torch.from_numpy(s.table.observe()["place"]) for s in sides]))
    lesson = train.Lesson(r.to(GPU), torch.zeros(64, dtype=torch.long, device=GPU), train.prize(1.0, GPU), plan)
    assert torch.allclose(likely(lesson.batch, lesson.action), lesson.logp, atol=0.03)
    # Both kinds of decisions are among them: moves of a round, and the others.
    playing = lesson.batch.world[:, J.SPARE] > 0
    assert playing.any() and not playing.all()


def test_a_few_of_the_sure_decisions_stand_for_all_of_them():
    torch.manual_seed(0)
    logp = torch.cat([torch.full((40_000,), 0.95), torch.full((10_000,), 0.5)]).log().to(GPU)
    kept, stands = train.sample(logp, train.Plan(sure=0.9, few=0.25))
    assert len(kept.unique()) == len(kept) == pytest.approx(20_000, rel=0.02)
    assert (kept >= 40_000).sum() == 10_000
    assert stands[kept.to(GPU)].sum().item() == pytest.approx(50_000, rel=0.02)
