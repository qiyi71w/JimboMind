import json

import numpy as np
import pytest

from jimbomind import budget, lasthand, last_live
from jimbomind.search import _row
from jimbomind.simenv import EvalSettings, SimEnv

pytest.importorskip("antezero_sim")
from test_lasthand import FOUR_ACES, MISPRINT, position


class Script(last_live.LastHandPolicy):
    def __init__(self):
        self.games = {}
        self.scored = []

    card = 4

    def forward(self, *args):
        return np.array([_row(a, [self.card]) for a in self.verbs]), None, None

    def log_probs(self, rows, actions):
        self.scored.append(len(actions))
        return np.zeros(len(actions))


def decide(policy, meters, verbs, *, jokers=(), face_down=(), hands=1, cards=FOUR_ACES[:5], target=300):
    env, rows = SimEnv(EvalSettings(reorder_mask=True)), lasthand._rows()
    game = position(cards, target, jokers, face_down)
    env.reset_game(lasthand._load(dict(json.loads(game.state_json()), hands_left=hands)), rows)
    slots = list(meters)
    prims = budget.Primitives(slots, meters)
    policy.verbs = verbs
    for s in slots:
        if s not in policy.games:
            policy.begin(s, s)
    return policy.act(slots, *(np.stack([r] * len(slots)) for r in rows), [env.visible()] * len(slots), prims)


def test_full_ordered_ranking_and_per_game_refusal():
    policy = Script()
    meters = {0: budget.Meter(0), 1: budget.Meter(1), 2: budget.Meter(1012.18)}
    out = decide(policy, meters, [0, 0, 0])
    assert out[:2].tolist() == [_row(0, [4]).tolist()] * 2
    assert out[2].tolist() == _row(0, [0, 1, 2, 3]).tolist()
    assert len(policy.scored) == 1 and policy.scored[0] >= 24
    assert meters[0].spent == 0 < meters[1].spent < 1
    assert meters[2].spent == pytest.approx(policy.scored[0] + meters[1].spent)
    assert decide(policy, meters, [0, 0, 0])[2].tolist() == _row(0, [4]).tolist()
    policy.card = 0
    later = decide(policy, meters, [0, 0, 0], cards=FOUR_ACES[:3], target=180)
    assert later[2].tolist() == _row(0, [0, 1, 2]).tolist()


@pytest.mark.parametrize('hands', [1, 2])
def test_unaffordable_batch_falls_back_before_sorting(monkeypatch, capfd, hands):
    class LargeBatch:
        def __len__(self):
            return 64_052

        def __iter__(self):
            pytest.fail('enumerated an unaffordable batch')

    monkeypatch.setattr(last_live, 'evidence', lambda *args: (LargeBatch(), None))
    policy = Script()
    policy.penultimate = hands == 2
    meter = budget.Meter(988.086422)
    out = decide(policy, {0: meter}, [0], hands=hands)
    assert out[0].tolist() == _row(0, [4]).tolist()
    assert not policy.scored and meter.spent == 0
    assert capfd.readouterr().err.count('"result": "budget"') == 1


def test_last_play_only_and_evidence_required():
    policy = Script()
    meters = {s: budget.Meter(1012.18) for s in range(2)}
    for verbs, kw in [([1, 71], {}), ([0, 0], {"hands": 2}), ([0, 0], {"face_down": (3,)})]:
        assert decide(policy, meters, verbs, **kw).tolist() == [_row(a, [4]).tolist() for a in verbs]
    assert all(m.spent == 0 for m in meters.values())
    assert decide(policy, meters, [0, 1], jokers=(MISPRINT,))[0].tolist() != _row(0, [4]).tolist()


@pytest.mark.parametrize('jokers,risk', [((), 'certain'), ((MISPRINT,), 'possible')])
def test_penultimate_changes_only_at_two_and_can_repeat_in_later_blinds(capfd, jokers, risk):
    policy = Script()
    policy.penultimate = True
    policy.card = 0
    meters = {s: budget.Meter(u) for s, u in enumerate((0, budget.SIMULATOR_CALL_UNITS, 1012.18))}
    pure = _row(0, [0]).tolist()
    for hands in (3, 2, 1, 2):
        out = decide(policy, meters, [0] * 3, hands=hands, cards=FOUR_ACES[:3], target=180, jokers=jokers)
        expected = _row(0, [0, 1, 2]).tolist() if hands == 2 else pure
        assert out.tolist() == [pure, pure, expected]
    assert meters[0].spent == meters[1].remaining == 0
    events = [json.loads(line.removeprefix('last-live ')) for line in capfd.readouterr().err.splitlines()]
    changes = [(e['step'], e['risk']) for e in events if e.get('result') == 'changed']
    assert changes == [(1, risk), (3, risk)]


@pytest.mark.parametrize('hands', [1, 2])
def test_loyalty_display_does_not_guarantee_a_fourfold_score(hands):
    from jimbomind import rescue, skeleton, visible

    # Fresh Loyalty shows five remaining. Four aces score 728, not 2,912.
    policy = Script()
    policy.penultimate = hands == 2
    meters = {0: budget.Meter(1012.18)}
    loyalty = ('inject_joker 24 0 0',)
    out = decide(policy, meters, [0], hands=hands, target=1000, jokers=loyalty)
    assert out[0].tolist() == _row(0, [4]).tolist()
    assert meters[0].spent == 0
    game = position(FOUR_ACES[:5], 1000, loyalty)
    env, rows = SimEnv(EvalSettings(reorder_mask=True)), lasthand._rows()
    env.reset_game(game, rows)
    state = visible.decode(env.visible())
    assert state['jokers'][0]['loyalty_remaining'] == 5
    assert rescue.prove(state, rows, [0, 4]) == ({}, ['loyalty_countdown'])
    twin = skeleton.skeleton(state, rows[0], rng=np.random.default_rng(0))
    layer, scratch = SimEnv(EvalSettings(reorder_mask=True)), lasthand._rows()
    layer.reset_game(twin, scratch)
    assert layer.step(0, [0, 1, 2, 3], scratch)['hand_score'] == 728
    assert env.step(0, [0, 1, 2, 3], rows)['hand_score'] == 728


def test_exhaustion_persists_and_new_game_starts_fresh():
    policy = Script()
    meters = {0: budget.Meter(budget.SIMULATOR_CALL_UNITS)}
    for _ in range(2):
        assert decide(policy, meters, [0])[0].tolist() == _row(0, [4]).tolist()
        assert meters[0].remaining == 0
    policy.begin(0, 42)
    assert decide(policy, {0: budget.Meter(1012.18)}, [0])[0].tolist() != _row(0, [4]).tolist()


def test_query_prepaid_and_score_disagreement_keeps_batch(monkeypatch):
    policy = Script()
    policy.card = 0
    small = dict(cards=FOUR_ACES[:3], target=180)
    with monkeypatch.context() as patch:
        patch.setattr(lasthand, 'legal_sets', lambda game: pytest.fail('unpaid legal query'))
        out = decide(policy, {0: budget.Meter(4 * budget.SIMULATOR_CALL_UNITS)}, [0], **small)
        assert out[0].tolist() == _row(0, [0]).tolist()
    step = SimEnv.step

    def inconsistent(*args):
        return dict(step(*args), hand_score=-1)

    monkeypatch.setattr(SimEnv, 'step', inconsistent)
    out = decide(policy, {0: budget.Meter(1012.18), 1: budget.Meter(1012.18)}, [0, 1], **small)
    assert out.tolist() == [_row(0, [0]).tolist(), _row(1, [0]).tolist()]


@pytest.mark.parametrize('forced, ordered', [(False, 14), (True, 4)])
def test_charged_scores_and_wrapper_declarations(forced, ordered):
    from jimbomind import rescue, visible

    # Three aces: 3+6+6 orders, or 1+2+2 with the first ace forced. Exclude the original single.
    game = position(FOUR_ACES[:3], 180)
    env, rows = SimEnv(EvalSettings(reorder_mask=True)), lasthand._rows()
    env.reset_game(game, rows)
    state = visible.decode(env.visible())
    state['hand'][0]['forced_selection'] = forced
    calls = []

    def simulate(n, fn, *args):
        calls.append(n)
        return fn(*args)

    class Layer:
        def clone(self):
            return self

        def step(self, verb, picks, scratch):
            return dict(illegal=False, blinds=1, hand_score=189)

    # Only triples pass. Each is checked under two declarations.
    scores, _ = rescue.alternatives(state, [0] if forced else [0, 0], game, Layer(), rows, [0, 141], simulate)
    assert calls == [1, ordered, 4 if forced else 12]
    assert len(scores) == calls[-1]
