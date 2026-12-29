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
    # The policy likes the actions 3, 5, 7 and 9 in this order. The last seat has won for all but certain, and in the one before
    # that the policy is sure of its move.
    logits = torch.full((5, J.ACTIONS), -torch.inf)
    logits[:, [3, 5, 7, 9]] = torch.tensor([0.5, 0.3, 0.1, 0.0999]).log()
    logits[3, 3] = 8.0
    win, live = torch.tensor([0.5, 0.9, 0.0, 0.5, 0.99]), np.array([0, 2, 4, 6, 8])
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
    chosen = thought.think(None, None, live, logits, win, [2, 4, 1])
    none = [-1] * (thought.MOVES - 4)
    first, second, third = asked
    assert first == ([0, 2, 4], [[3, 5, 7, 9, *none]] * 3, [0, 1])
    # Then on other deals, for its own move and those ahead of it. Where none is, there is no more to think about.
    assert second == ([0, 2], [[3, -1, 7, 9, *none], [3, 5, -1, -1, *none]], [2, 3, 4, 5])
    assert third == ([0], [[3, -1, 7, 9, *none]], [6])
    # All deals count: 9 leads by 2 x 0.45 + 5 x 0.1, 7 by 2 x 0.1 + 5 x 0.2.
    assert chosen.tolist() == [9, 3, 3, 3, 3]


def test_what_the_policy_would_do_stands_where_nothing_speaks_for_another_move(monkeypatch):
    """Also where it scores two actions alike."""
    logits = torch.full((40, J.ACTIONS), -torch.inf)
    rng = np.random.default_rng(0)
    for row in logits:
        row[rng.choice(J.ACTIONS, 6, replace=False)] = torch.tensor([1.0, 1.0, 1.0, 0.5, 0.5, 0.0])
    monkeypatch.setattr(thought, "outcomes", lambda n, t, s, moves, deals: np.where(moves[..., None] < 0, np.nan, np.full((*moves.shape, len(deals)), 0.5)))
    assert thought.think(None, None, np.arange(40), logits, torch.zeros(40), [2, 2]).tolist() == logits.argmax(-1).tolist()


def test_moves_the_policy_hardly_likes_are_not_tried(monkeypatch):
    logits = torch.full((1, J.ACTIONS), -torch.inf)
    logits[0, [3, 5, 7]] = torch.tensor([0.6, 0.3999, 0.0001]).log()
    asked = []
    monkeypatch.setattr(thought, "outcomes", lambda n, t, s, moves, deals: asked.append(moves.tolist()) or np.zeros((*moves.shape, len(deals))))
    assert thought.think(None, None, np.arange(1), logits, torch.zeros(1), [2]).tolist() == [3]
    assert asked == [[[3, 5, *[-1] * (thought.MOVES - 2)]]]


@gpu
def test_a_move_is_worth_what_the_policy_makes_of_it():
    """All copies together come to what each of them comes to alone, whether a round is at play or the next one is played out."""
    net, table = network(), J.Table(45, weights(), 9000, train.DECKS)
    for _ in range(60):
        table.step(thought.ask(net, table.observe(), np.arange(45))[0].argmax(-1).cpu().numpy())
        view = table.observe()
        seats = np.flatnonzero(view["offered"].sum(1) > 2)
        playing = view["global"][seats, J.SPARE] > 0
        if min(playing.sum(), (~playing).sum()) > 3:
            break
    assert playing.sum() > 3 and (~playing).sum() > 3
    moves = thought.ask(net, view, seats)[0].topk(3)[1].cpu().numpy()
    moves[0, 2] = -1
    told = thought.outcomes(net, table, seats, moves, np.arange(2))
    alone = np.full_like(told, np.nan)
    for i, j, k in zip(*np.nonzero(np.broadcast_to((moves >= 0)[..., None], told.shape))):
        copy, ends = table.branch(seats[i : i + 1], moves[i, j : j + 1], np.array([k]))
        while not (ends["over"][0] or ends["fought"][0]):
            ends = copy.step(thought.ask(net, copy.observe(), np.arange(1))[0].argmax(-1).cpu().numpy())
        alone[i, j, k] = ends["won"][0] if ends["over"][0] else thought.ask(net, copy.observe(), np.arange(1))[1][0, -1].item()
    assert np.isnan(told[0, 2]).all() and np.isfinite(told).sum() == told.size - 2
    # Which of two moves scored alike is the best can hang on what stands beside them.
    assert np.isclose(told, alone, atol=0.02, equal_nan=True).mean() > 0.95
    assert (told == 0).any() and (told > 0).any()


@gpu
def test_an_exam_plays_what_it_thought_of(monkeypatch):
    """Without thinking that is what the policy likes best, with it now and then something else, in rounds and between them."""
    net, taken = network(), []

    class Table:
        """Notes what is played."""

        def __init__(self, *a, **k):
            self.table = J_Table(*a, **k)
            self.observe, self.branch = self.table.observe, self.table.branch

        def step(self, actions):
            taken.append(actions.copy())
            return self.table.step(actions)

    J_Table = J.Table
    monkeypatch.setattr(J, "Table", Table)

    def exam(stages):
        taken.clear()
        told = train.check(net, weights(), 15, torch.device("cuda"), first=9500, think=stages)
        assert sum(told["played"]) == 15 and len(taken) > 10
        return told

    def played():
        """The decisions of the last exam, with what was done."""
        plain = J_Table(15, weights(), 9500, train.DECKS, games=15)
        for actions in taken:
            view = plain.observe()
            live = np.flatnonzero(view["counts"] > 0)
            yield view, live, actions[live]
            plain.step(actions)

    best = lambda view, live: thought.ask(net, view, live)[0].argmax(-1).cpu().numpy()
    exam(None)
    assert all((actions == best(view, live)).all() for view, live, actions in played())
    first, other = exam([2, 2]), np.zeros(2, int)
    for view, live, actions in played():
        np.add.at(other, (view["global"][live, J.SPARE] > 0).astype(int), actions != best(view, live))
    done = [actions.tolist() for actions in taken]
    assert (other > 0).all() and exam([2, 2]) == first and [actions.tolist() for actions in taken] == done
    # Whatever comes out of it is what is done: here the last action there is.
    last = lambda view, live: np.array([np.flatnonzero(view["offered"][i])[-1] for i in live])
    monkeypatch.setattr(thought, "think", lambda net, table, live, *_: last(table.observe(), live))
    exam([2, 2])
    assert all((actions == last(view, live)).all() for view, live, actions in played())
