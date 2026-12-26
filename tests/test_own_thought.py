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


@pytest.mark.parametrize("told", ["", "8,", "0,8", "8:6", "x"])
def test_stages_say_on_how_many_deals_to_try_the_moves(told):
    assert thought.stages("4,4,16") == [4, 4, 16]
    with pytest.raises(ValueError):
        thought.stages(told)


def test_moves_race_against_the_policys_own(monkeypatch):
    # The policy likes the actions 3, 5, 7 and 9 in this order. The last seat is in no round, the one before sure of its move.
    logits = torch.full((5, J.ACTIONS), -torch.inf)
    logits[:, [3, 5, 7, 9]] = torch.tensor([0.5, 0.3, 0.1, 0.0999]).log()
    logits[3, 3] = 5.0
    view = {"global": np.zeros((9, J.GLOBAL), np.float32)}
    live = np.array([0, 2, 4, 6, 8])
    view["global"][live[:4], J.SPARE] = 1
    # What a move is worth by seat and action, on the first two deals and on the later ones.
    worth = {
        0: {3: (0.5, 0.5), 5: (0.4, 0.9), 7: (0.6, 0.7), 9: (0.95, 0.6)},  # one falls behind, two stay ahead
        2: {3: (0.5, 0.5), 5: (0.6, 0.4), 7: (0.5, 0.9), 9: (0.4, 0.9)},  # the only one ahead falls behind later
        4: {3: (0.5, 0.5), 5: (0.4, 0.9), 7: (0.3, 0.9), 9: (0.2, 0.9)},  # none is ahead
    }
    asked = []

    def outcomes(net, table, seats, moves, deals):
        asked.append((seats.tolist(), moves.tolist(), deals.tolist()))
        one = lambda s, a, k: np.nan if a < 0 else worth[s][a][int(k > 1)]
        return np.array([[[one(s, a, k) for k in deals] for a in row] for s, row in zip(seats, moves)], np.float32)

    monkeypatch.setattr(thought, "outcomes", outcomes)
    chosen = thought.think(None, None, view, live, logits, [2, 4, 1])
    none = [-1, -1]
    first, second, third = asked
    assert first == ([0, 2, 4], [[3, 5, 7, 9, *none]] * 3, [0, 1])
    # Then on other deals, for its own move and those ahead of it. Where none is, there is no more to think about.
    assert second == ([0, 2], [[3, -1, 7, 9, *none], [3, 5, -1, -1, *none]], [2, 3, 4, 5])
    assert third == ([0], [[3, -1, 7, 9, *none]], [6])
    # All deals count: 9 leads by 2 x 0.45 + 5 x 0.1, 7 by 2 x 0.1 + 5 x 0.2.
    assert chosen.tolist() == [9, 3, 3, 3, 3]


def test_what_the_policy_would_do_stands_where_nothing_speaks_for_another_move(monkeypatch):
    """Also where it scores two actions alike, in a round or outside."""
    logits = torch.full((40, J.ACTIONS), -torch.inf)
    rng = np.random.default_rng(0)
    for row in logits:
        row[rng.choice(J.ACTIONS, 6, replace=False)] = torch.tensor([1.0, 1.0, 1.0, 0.5, 0.5, 0.0])
    view = {"global": np.zeros((40, J.GLOBAL), np.float32)}
    view["global"][::2, J.SPARE] = 1
    monkeypatch.setattr(thought, "outcomes", lambda n, t, s, moves, deals: np.where(moves[..., None] < 0, np.nan, np.full((*moves.shape, len(deals)), 0.5)))
    assert thought.think(None, None, view, np.arange(40), logits, [2, 2]).tolist() == logits.argmax(-1).tolist()


def test_moves_the_policy_hardly_likes_are_not_tried(monkeypatch):
    logits = torch.full((1, J.ACTIONS), -torch.inf)
    logits[0, [3, 5, 7]] = torch.tensor([0.6, 0.399, 0.001]).log()
    view, asked = {"global": np.ones((1, J.GLOBAL), np.float32)}, []
    monkeypatch.setattr(thought, "outcomes", lambda n, t, s, moves, deals: asked.append(moves.tolist()) or np.zeros((*moves.shape, len(deals))))
    assert thought.think(None, None, view, np.arange(1), logits, [2]).tolist() == [3]
    assert asked == [[[3, 5, -1, -1, -1, -1]]]


@gpu
def test_a_move_is_worth_what_the_policy_makes_of_it():
    """All copies together come to what each of them comes to alone."""
    net, table = network(), J.Table(24, weights(), 9000, train.DECKS)
    for _ in range(4):
        table.step(thought.ask(net, table.observe(), np.arange(24))[0].argmax(-1).cpu().numpy())
    view = table.observe()
    seats = np.flatnonzero(view["global"][:, J.SPARE] > 0)
    moves = thought.ask(net, view, seats)[0].topk(3)[1].cpu().numpy()
    moves[0, 2] = -1
    told = thought.outcomes(net, table, seats, moves, np.arange(2))
    alone = np.full_like(told, np.nan)
    for i, j, k in zip(*np.nonzero(np.broadcast_to((moves >= 0)[..., None], told.shape))):
        copy, ends = table.branch(seats[i : i + 1], moves[i, j : j + 1], np.array([k]))
        while not (ends["over"][0] or ends["fought"][0]):
            ends = copy.step(thought.ask(net, copy.observe(), np.arange(1))[0].argmax(-1).cpu().numpy())
        alone[i, j, k] = ends["won"][0] if ends["over"][0] else thought.ask(net, copy.observe(), np.arange(1))[1][0, -1].item()
    assert len(seats) > 5 and np.isnan(told[0, 2]).all() and np.isfinite(told).sum() == told.size - 2
    # Which of two moves scored alike is the best can hang on what stands beside them.
    assert np.isclose(told, alone, atol=0.02, equal_nan=True).mean() > 0.95
    assert (told == 0).any() and (told > 0).any()


@gpu
def test_an_exam_plays_what_it_thought_of(monkeypatch):
    """Without thinking it plays what the policy likes best."""
    net, taken = network(), []

    class Table:
        """Notes what is played."""

        def __init__(self, *a, **k):
            self.table = J_Table(*a, **k)
            self.observe, self.branch = self.table.observe, self.table.branch

        def step(self, actions):
            taken.append(actions.copy())
            return self.table.step(actions)

    J_Table, exam = J.Table, lambda stages: train.check(net, weights(), 15, torch.device("cuda"), first=9500, think=stages)
    first, again = exam([2, 2]), exam([2, 2])
    assert first == again and sum(first["played"]) == 15
    # Whatever comes out of it is what is done: here the last action there is instead of the best.
    last = lambda view, live: np.array([np.flatnonzero(view["offered"][i])[-1] for i in live])
    best = lambda view, live: thought.ask(net, view, live)[0].argmax(-1).cpu().numpy()
    monkeypatch.setattr(J, "Table", Table)
    monkeypatch.setattr(thought, "think", lambda net, table, view, live, *_: last(view, live))
    for stages, rule in (([2, 2], last), (None, best)):
        taken.clear()
        told = exam(stages)
        plain = J_Table(15, weights(), 9500, train.DECKS, games=15)
        for actions in taken:
            view, expected = plain.observe(), np.zeros(15, np.int64)
            live = np.flatnonzero(view["counts"] > 0)
            expected[live] = rule(view, live)
            assert actions.tolist() == expected.tolist()
            plain.step(actions)
        assert sum(told["played"]) == 15 and len(taken) > 10
