import numpy as np
import pytest

from jimbomind import budget, shop, visible
from jimbomind.search import _row


class Script(shop.ShopPolicy):
    def __init__(self):
        self.games = {}

    def forward(self, obs, sel, mask, specs, hctx):
        actions = np.where(mask, obs, -np.inf).argmax(axis=1)
        return np.stack([_row(a, []) for a in actions]), obs, None


def decide(policy, meters, *, keys=('c_fool', 'j_joker'), ranking=(6, 9, 8), illegal=(), **changes):
    state = dict(state='SHOP', back='b_black', ante=1, shop_jokers=[dict(key=k) for k in keys])
    state.update(changes)
    slots = list(meters)
    scores = np.full((len(slots), 152), -np.inf)
    scores[:, ranking] = -np.arange(len(ranking))
    mask = np.isfinite(scores).astype(np.uint8)
    mask[:, illegal] = 0
    prims = budget.Primitives(slots, meters)
    out = policy.act(slots, scores, None, mask, None, None, [visible.encode(state)] * len(slots), prims)
    assert prims.usage(0)[:, :6].tolist() == [[1, 0, 0, 0, 0, 0]] * len(slots)
    return out[:, 0].tolist()


def test_first_matching_exit_once_per_game_even_when_slots_reused():
    policy = Script()
    meters = {0: budget.Meter(0), 1: budget.Meter(1012.18), 2: budget.Meter(1012.18)}
    for slot in meters:
        policy.begin(slot, slot)
    assert decide(policy, meters, ranking=(6, 8, 9)) == [6, 6, 6]  # no searching past the runner-up
    assert decide(policy, meters) == [6, 9, 9]
    assert decide(policy, meters, ante=2) == [6, 6, 6]
    policy.begin(1, 3)
    meters[1] = budget.Meter(1012.18)
    assert decide(policy, meters, ante=3, keys=('j_joker',), illegal=(9,)) == [6, 8, 6]


@pytest.mark.parametrize('case', [dict(ante=0), dict(ante=4), dict(back='b_blue'), dict(state='TAROT_PACK'),
                                  dict(keys=('j_joker',)), dict(illegal=(9,)), dict(illegal=(8, 9)),
                                  dict(ranking=(6, 7, 9)), dict(ranking=(6, 16, 9))])
def test_only_a_legal_current_joker_in_an_early_black_deck_shop(case):
    policy = Script()
    policy.begin(0, 42)
    meters = {0: budget.Meter(1012.18)}
    assert decide(policy, meters, **case) == [6]
    assert decide(policy, meters, ranking=(7, 9, 6)) == [7]
    assert decide(policy, meters) == [9]


def test_shop_fork_requires_the_recorded_suffix_and_ending():
    pytest.importorskip('antezero_sim')
    from jimbomind import lasthand, replay, shop_replay
    from jimbomind.simenv import EvalSettings

    class Exits:
        def __init__(self):
            self.policy = Script()
            self.meters = {}

        def begin(self, slot, seed, units):
            self.policy.begin(slot, seed)
            self.meters[slot] = budget.Meter(units)

        def act(self, slots, obs, sel, mask, specs, hctx, states):
            prims = budget.Primitives(slots, self.meters)
            scores = np.zeros_like(mask, dtype=float)
            scores[:, [6, 8]] = [2, 1]
            actions = self.policy.act(slots, scores, sel, mask, specs, hctx, states, prims)
            return actions, prims.usage(0)

    class Greedy:
        def greedy(self, rows):
            action = int(np.flatnonzero(rows[2])[0])
            return [0, 0] if action == 0 else [action]

    # Buying Castle leaves only the automatic exit. Both paths then lose Big playing single cards.
    settings = EvalSettings(reorder_mask=True)
    actions = [[2], [147, 2, 3, 1, 4, 6], [6], [2], [0, 0], [0, 0], [0, 0]]
    rec = dict(opening=dict(deck='b_black', seed='GTATZSZK'), actions=actions, agent_seed=42,
               eval_settings=settings.eval_settings(), action_layer=settings.action_layer(),
               ending='lost', won=False, final_ante=1, softlock=False, n_actions=len(actions))
    pair = shop_replay.screen(rec, Exits(), Greedy())['pair']
    assert pair['original']['actions'] == actions[2:]
    assert pair['changed']['actions'] == [[8], *actions[3:]]
    assert replay.matches(rec, pair['changed'])
    for bad in (dict(rec, actions=actions[:-1] + [[0, 1]]), dict(rec, final_ante=2)):
        with pytest.raises(lasthand.Unreplayable, match='trajectory'):
            shop_replay.screen(bad, Exits(), Greedy())
