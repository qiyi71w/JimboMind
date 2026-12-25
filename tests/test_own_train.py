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


@pytest.mark.parametrize("foresee", [0, 2])
def test_the_learner_works_with_the_policy_that_played(foresee):
    """Before anything is learned, what was done is as likely to the learner as it was to the player."""
    torch.manual_seed(0)
    layers = [J.FEATURES, *J.HIDDEN, 2]
    weights = np.random.default_rng(0).normal(0, 0.03, sum((a + 1) * b for a, b in zip(layers, layers[1:]))).astype(np.float32)
    plan = train.Plan(seats=64, steps=6, foresee=foresee, heat=0.002)
    net = Net(Shape(width=32, layers=1, heads=2)).to(GPU).requires_grad_(False)
    torch.nn.init.normal_(net.passing.weight, std=0.3)
    sides = [train.Side(t, net, plan, k) for k, t in enumerate(train.tables(plan, weights, 1000, 0.0, 0.0, False))]
    train.collect(sides, 3)

    def likely(b: Batch, action: torch.Tensor) -> torch.Tensor:
        with torch.autocast("cuda", torch.bfloat16):
            return net(b)[0].log_softmax(-1).gather(1, action[:, None])[:, 0]

    for r in train.collect(sides, plan.steps):
        lesson = train.Lesson(r, torch.zeros(32, dtype=torch.long, device=GPU), train.prize(1.0, GPU), plan, 0.5)
        assert torch.allclose(likely(lesson.batch, lesson.action), lesson.logp, atol=0.03)
        if foresee:
            lesson.batch.hint = None
            assert not torch.allclose(likely(lesson.batch, lesson.action), lesson.logp, atol=0.3)


def test_a_hint_compares_what_the_actions_lead_to():
    prizes, heat = train.prize(1.0, GPU), 0.01
    place = [4, 7, 1]  # nobody asked about the last one
    b = Batch(None, None, None, None, torch.ones(3, dtype=torch.long), None, torch.tensor(place, device=GPU), None)
    asked = [(0, 0, 0.5), (0, 3, 0.6), (0, 3, 0.8), (1, 0, 0.9), (1, 5, 0.7), (1, 8, 0.99)]
    ahead = {k: np.array([x[i] for x in asked]) for i, k in enumerate(("seat", "action"))}
    ahead |= {"place": np.array([place[s] for s, *_ in asked]), "over": np.array([False] * 5 + [True])}
    chances = torch.tensor([[c] * J.PLACES for *_, c in asked], device=GPU)

    def worth(place: int, c: float) -> float:
        return sum(float(prizes[j]) * c ** (j - place + 1) for j in range(place, J.PLACES))

    got = train.hint(b, ahead, chances, prizes, heat)
    first = [worth(4, 0.5), (worth(4, 0.6) + worth(4, 0.8)) / 2]
    second = [worth(7, 0.9), worth(7, 0.7), 0.0]  # a run that is over hopes for nothing
    want = torch.zeros(3, J.ACTIONS, device=GPU)
    want[0, [0, 3]] = torch.tensor([(w - sum(first) / 2) / heat for w in first], device=GPU)
    want[1, [0, 5, 8]] = torch.tensor([(w - sum(second) / 3) / heat for w in second], device=GPU)
    assert torch.allclose(got.float(), want.clamp(-20, 20), atol=0.02, rtol=0.002)
