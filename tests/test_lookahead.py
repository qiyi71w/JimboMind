import json

import numpy as np
import pytest

from jimbomind import budget, lookahead, search, visible


class Script(lookahead.LocalPolicy):
    def __init__(self, mode='direct'):
        self.mode = mode
        self.games = {}

    def forward(self, obs, sel, mask, specs, hctx, actions=None):
        if actions is None:
            actions = np.where(mask, obs, -np.inf).argmax(axis=1)
        return np.stack([search._row(a, [3 if a == 1 else 2]) for a in actions]), obs, np.zeros(len(obs))


def decide(policy, meters, probs=(.52, .48), **updates):
    state = dict(state='SELECTING_HAND', hands_left=2, jokers=[], ante=1,
                 blind_on_deck='Big', blind_states={'Small': 'Defeated'})
    slots = list(meters)
    prims = budget.Primitives(slots, meters)
    obs = np.tile(np.log(probs), (len(slots), 1))
    masks = np.ones_like(obs, dtype=np.uint8)
    rows = policy.act(slots, obs, obs, masks, masks, masks, [visible.encode(state | updates)] * len(slots), prims)
    return rows[:, :2].tolist(), prims.usage(0)[:, :6]


def test_strict_gap_and_one_forced_pick_per_game():
    p = Script()
    meters = {0: budget.Meter(0), 1: budget.Meter(.9), 2: budget.Meter(1)}
    for s in meters:
        p.begin(s, s)
    for probs, hands in [((.55, .45), 2), ((.52, .48), 1), ((.4, .21, .39), 2)]:
        assert decide(p, meters, probs, hands_left=hands)[0] == [[0, 2]] * 3
    rows, usage = decide(p, meters)
    assert rows == [[0, 2], [0, 2], [1, 3]]
    assert usage.tolist() == [[1, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 1], [1, 1, 0, 0, 1, 0]]
    assert decide(p, meters)[0] == [[0, 2]] * 3
    p.begin(2, 88)
    assert decide(p, {2: budget.Meter(1)})[0] == [[1, 3]]


def test_pending_skips_only_since_the_previous_clear():
    assert lookahead.pending({'blind_on_deck': 'Boss', 'blind_states': {'Small': 'Skipped', 'Big': 'Defeated'}}) == 0
    assert lookahead.pending({'blind_on_deck': 'Boss', 'blind_states': {'Small': 'Skipped', 'Big': 'Skipped'}}) == 2


def test_skip_reward_survives_visible_reconstruction():
    pytest.importorskip('antezero_sim')
    from jimbomind import lasthand, skeleton

    env = search.search_env(True)
    rows = lasthand._rows()
    env.set_deck('b_checkered', 8)
    env.reset_into(None, 'TEST0042', *rows)
    for action in (3, 2):
        env.step_into(action, [], *rows)
    game = env.game()
    state = visible.project(json.loads(game.state_json()), game.legal_codes())
    rng = np.random.default_rng(17)
    base = skeleton.skeleton(state, rows[0], rng=rng)
    world = lookahead.draw(base, state, rng, rows, False)
    picks = [0, 1, 2, 3, 4]
    actual = env.step_into(0, picks, *rows)
    restored = world.step(search._row(0, picks))
    assert actual['blinds'] == restored['blinds'] == 1
    assert actual['reward'] == restored['reward'] == 2


class Outcome:
    def __init__(self, result):
        self.result = result

    def clone(self):
        return Outcome(self.result)

    def step(self, row):
        return dict(illegal=False, truncated=self.result is None, terminated=True,
                    blinds=int(row[0] == self.result), reward=100 if row[0] == 0 else 0)


def test_refused_first_steps_do_not_clone_worlds():
    class Unpaid(Outcome):
        def clone(self):
            pytest.fail('branched a world before paying for the first steps')

    class Paired(Script):
        def worlds(self, decision, event):
            return [Unpaid(1) for _ in range(8)]

    p = Paired('local')
    p.begin(0, 42)
    rows, usage = decide(p, {0: budget.Meter(1)})
    assert rows == [[0, 2]]
    assert usage.tolist() == [[1, 1, 0, 0, 1, 1]]


def test_exact_gap_keeps_the_first_opportunity_available(monkeypatch):
    p = Script()
    p.begin(0, 42)
    meters = {0: budget.Meter(1)}
    monkeypatch.setattr(lookahead, '_gap', lambda *_: .10)
    rows, usage = decide(p, meters)
    assert rows == [[0, 2]] and usage[0, 4] == 0
    monkeypatch.setattr(lookahead, '_gap', lambda *_: np.nextafter(.10, 0))
    assert decide(p, meters)[0] == [[1, 3]]


@pytest.mark.parametrize('results, reason', [([1] * 8, 'changed'), ([1] * 4 + [0] * 4, 'split'),
                                             ([1] * 6 + [0] * 2, 'tie'), ([1] * 7 + [None], 'unfinished'),
                                             ([1] * 7, 'insufficient')])
def test_only_two_strict_batch_wins_change_the_action(results, reason, capfd):
    class Paired(Script):
        def worlds(self, decision, event):
            return [Outcome(r) for r in results]

    p = Paired('local')
    p.begin(0, 42)
    meters = {0: budget.Meter(1012.18)}
    rows, usage = decide(p, meters)
    assert rows == ([[1, 3]] if reason == 'changed' else [[0, 2]])
    assert usage[0, 3] == (16 if len(results) == 8 else 0)
    assert json.loads(capfd.readouterr().err.splitlines()[-1].split(' ', 1)[1])['result'] == reason
    assert decide(p, meters)[1][0, 4] == 0


@pytest.mark.parametrize('joker', [dict(key='j_loyalty_card', loyalty_remaining=5),
                                   dict(key='j_loyalty_card', debuff=True), dict(facing='back')])
def test_uncertain_countdown_refuses_prediction(joker):
    p = Script('local')
    p.begin(0, 1)
    rows, usage = decide(p, {0: budget.Meter(1012.18)}, jokers=[joker])
    assert rows == [[0, 2]] and usage[0, 4] == 0


def test_wide_only_removes_gap_and_charges_discarded_draws(monkeypatch, capfd):
    p = Script('wide')
    p.begin(0, 42)
    meters = {0: budget.Meter(1012.18)}
    monkeypatch.setattr(lookahead.skeleton, 'skeleton', lambda *args, **kwargs: object())
    draws = iter([None] * 51 + [Outcome(1)] * 7)
    monkeypatch.setattr(lookahead, 'draw', lambda *args: next(draws))
    assert decide(p, meters, (.9, .1), hands_left=1)[1][0, 4] == 0
    rows, usage = decide(p, meters, (.9, .1))
    assert rows == [[0, 2]] and usage[0, 3] == 59 and usage[0, 4] == pytest.approx(59 * .000109)
    event = json.loads(capfd.readouterr().err.splitlines()[-1].split(' ', 1)[1])
    assert (event['draws'], event['filtered'], event['result']) == (58, 51, 'insufficient')


def test_continuations_pay_per_live_line_and_stop_on_the_clear():
    class TwoSteps:
        def __init__(self):
            self.rows = [np.array([1, 0])] * 2 + [np.ones(2, np.uint8)] * 3
            self.arm = None

        def clone(self):
            return TwoSteps()

        def step(self, row):
            if self.arm is None:
                self.arm = int(row[0])
                return dict(illegal=False, truncated=False, terminated=False, blinds=0)
            assert row[:2].tolist() == [0, 2]
            return dict(illegal=False, truncated=False, terminated=not self.arm, blinds=self.arm)

    class Paired(Script):
        def worlds(self, decision, event):
            return [TwoSteps() for _ in range(8)]

    p = Paired('local')
    p.begin(0, 42)
    p.begin(1, 43)
    meters = {0: budget.Meter(17), 1: budget.Meter(18)}
    rows, usage = decide(p, meters)
    assert rows == [[0, 2], [1, 3]]
    assert usage[:, [1, 3, 5]].tolist() == [[1, 16, 1], [17, 32, 0]]


def test_offline_pair_checks_the_entire_original_suffix():
    pytest.importorskip('antezero_sim')
    from jimbomind import lasthand, local_replay
    from jimbomind.simenv import EvalSettings

    settings = EvalSettings(reorder_mask=True)
    actions = [[2], [147, 2, 3, 1, 4, 6], [6], [2], [0, 0], [0, 0], [0, 0]]
    rec = dict(opening=dict(deck='b_black', seed='GTATZSZK'), actions=actions, agent_seed=42,
               eval_settings=settings.eval_settings(), action_layer=settings.action_layer(),
               ending='lost', won=False, final_ante=1, softlock=False, n_actions=len(actions))
    event = dict(step=4, original=[0, 0], choice=[1, 0])

    class Greedy:
        def greedy(self, rows):
            return [0, 0]

    pair = local_replay.pair(rec, event, Greedy())
    assert pair['original']['actions'] == actions[4:]
    assert pair['changed']['actions'] == [[1, 0], *actions[4:]]
    with pytest.raises(lasthand.Unreplayable, match='trajectory'):
        local_replay.pair(dict(rec, actions=actions[:-1] + [[0, 1]]), event, Greedy())
