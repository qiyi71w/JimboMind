"""Playing rounds out in thought before a move."""

import numpy as np
import pytest

J = pytest.importorskip("jimbomind_native")
torch = pytest.importorskip("torch")

from jimbomind.own import thought, train  # noqa: E402
from jimbomind.own.net import Net, Shape  # noqa: E402

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="the network is asked on a GPU")


def weights() -> np.ndarray:
    layers = [J.FEATURES, *J.HIDDEN, 2]
    return np.random.default_rng(0).normal(0, 0.03, sum((a + 1) * b for a, b in zip(layers, layers[1:]))).astype(np.float32)


def network() -> Net:
    torch.manual_seed(0)
    net = Net(Shape(width=32, layers=1, heads=2)).cuda().requires_grad_(False)
    for p in (net.passing.weight, net.blocks[0].out.weight, net.blocks[0].down.weight):
        torch.nn.init.normal_(p, std=0.3)
    return net


@pytest.mark.parametrize("told", ["8", "8:6,3", "0:6,8:3", "1:6", "8:x"])
def test_stages_say_how_many_deals_and_moves(told):
    assert thought.stages("8:6,24:3") == [(8, 6), (24, 3)]
    with pytest.raises(ValueError):
        thought.stages(told)


def test_another_move_is_made_only_if_it_is_better_beyond_doubt(monkeypatch):
    # The policy likes the actions 3, 5, 7 and 9 in this order. The last seat is in no round, the one before sure of its move.
    logits = torch.full((5, J.ACTIONS), -torch.inf)
    logits[:, [3, 5, 7, 9]] = torch.tensor([0.5, 0.3, 0.1, 0.0999]).log()
    logits[3, 3] = 5.0
    view = {"global": np.zeros((9, J.GLOBAL), np.float32)}
    live = np.array([0, 2, 4, 6, 8])
    view["global"][live[:4], J.SPARE] = 1
    # What a move is worth by seat and action, and how much that moves from deal to deal.
    worth = {0: {3: 0.5, 5: 0.4, 7: 0.7, 9: 0.6}, 2: {3: 0.5, 5: 0.51, 7: 0.5, 9: 0.4}, 4: {3: 0.5, 5: 0.52, 7: 0.1, 9: 0.1}}
    scatter, asked = {0: 0.01, 2: 0.2, 4: 0.01}, []

    def outcomes(net, table, seats, moves, deals):
        asked.append((seats.tolist(), moves.tolist(), deals.tolist()))
        one = lambda s, a, k: np.nan if a < 0 else worth[s][a] + (scatter[s] * (-1) ** k if a != 3 else 0)
        return np.array([[[one(s, a, k) for k in deals] for a in row] for s, row in zip(seats, moves)], np.float32)

    monkeypatch.setattr(thought, "outcomes", outcomes)
    chosen = thought.think(None, None, view, live, logits, [(2, 4), (4, 2)])
    # Better by far; better, but by less than it scatters; a little better every time.
    assert chosen.tolist() == [7, 3, 5, 3, 3]
    first, second = asked
    assert first == ([0, 2, 4], [[3, 5, 7, 9]] * 3, [0, 1])
    # Then on other deals, for its own move and the best of the rest.
    assert second == ([0, 2, 4], [[3, -1, 7, -1], [3, 5, -1, -1], [3, 5, -1, -1]], [2, 3, 4, 5])


def test_moves_the_policy_hardly_likes_are_not_tried(monkeypatch):
    logits = torch.full((1, J.ACTIONS), -torch.inf)
    logits[0, [3, 5, 7]] = torch.tensor([0.6, 0.399, 0.001]).log()
    view, asked = {"global": np.ones((1, J.GLOBAL), np.float32)}, []
    monkeypatch.setattr(thought, "outcomes", lambda n, t, s, moves, deals: asked.append(moves.tolist()) or np.zeros((*moves.shape, len(deals))))
    assert thought.think(None, None, view, np.arange(1), logits, [(2, 4)]).tolist() == [3]
    assert asked == [[[3, 5, -1, -1]]]


@gpu
def test_a_move_is_worth_what_the_policy_makes_of_it():
    """All copies together come to what each of them comes to alone."""
    net, table = network(), J.Table(24, weights(), 9000, train.DECKS)
    for _ in range(4):
        table.step(thought.ask(net, table.observe(), np.arange(24))[0].argmax(-1).numpy())
    view = table.observe()
    seats = np.flatnonzero(view["global"][:, J.SPARE] > 0)
    moves = thought.ask(net, view, seats)[0].topk(3)[1].numpy()
    moves[0, 2] = -1
    told = thought.outcomes(net, table, seats, moves, np.arange(2))
    alone = np.full_like(told, np.nan)
    for i, j, k in zip(*np.nonzero(np.broadcast_to((moves >= 0)[..., None], told.shape))):
        copy, ends = table.branch(seats[i : i + 1], moves[i, j : j + 1], np.array([k]))
        while not (ends["over"][0] or ends["fought"][0]):
            ends = copy.step(thought.ask(net, copy.observe(), np.arange(1))[0].argmax(-1).numpy())
        alone[i, j, k] = ends["won"][0] if ends["over"][0] else thought.ask(net, copy.observe(), np.arange(1))[1][0, -1]
    assert len(seats) > 5 and np.isnan(told[0, 2]).all() and np.isfinite(told).sum() == told.size - 2
    # Which of two moves scored alike is the best can hang on what stands beside them.
    assert np.isclose(told, alone, atol=0.02, equal_nan=True).mean() > 0.95
    assert (told == 0).any() and (told > 0).any()


@gpu
def test_an_exam_can_think(monkeypatch):
    net, asked, think = network(), [], thought.think
    monkeypatch.setattr(thought, "think", lambda *a: asked.append(1) or think(*a))
    plain, first, again = (train.check(net, weights(), 15, torch.device("cuda"), first=9500, think=t) for t in (None, [(2, 2)], [(2, 2)]))
    assert first == again and sum(first["played"]) == sum(plain["played"]) == 15 and asked
