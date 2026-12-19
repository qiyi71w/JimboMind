"""Offline Black Deck screening. Query the isolated shop agent only on recorded early exits."""
import numpy as np

from . import lasthand as lh, records, replay, rescue, shop, visible
from .judge import Judge
from .search import _picks


def _exit(agent, rows, raw, original):
    # Same public inputs and agent random stream; slot 0 is the zero-budget control.
    actions, usage = agent.act([0, 1], *(np.stack((r, r)) for r in rows), [raw, raw])
    if not (usage[:, 0] == 1).all() or usage[:, 1:6].any():
        raise ValueError('unexpected shop computation')
    if [int(actions[0, 0]), *_picks(actions[0])] != original:
        raise lh.Unreplayable('original exit mismatch')
    return [int(actions[1, 0]), *_picks(actions[1])]


def _pair(rec, env, rows, judge, choice, policy):
    step = judge.steps
    before = rescue._snapshot(env)
    twin = env.clone()
    limit = rec['eval_settings']['action_limit']
    original = rescue._finish(env, rows, judge, policy.greedy(rows), limit, policy)
    if original['actions'] != rec['actions'][step:] or not replay.matches(rec, original):
        raise lh.Unreplayable('original trajectory mismatch')
    changed = rescue._finish(twin, rows, Judge(before['ante'], steps=step), choice, limit, policy)
    return dict(before=before, original=original, changed=changed)


def screen(rec, agent, policy=None):
    """Find the first intervention. Supply a frozen greedy policy to also run out both branches."""
    env, rows, judge = rescue._restore(rec, 0)
    agent.begin(0, rec['agent_seed'], 0)
    agent.begin(1, rec['agent_seed'], shop.UNITS)
    events = []
    for step, action in enumerate(rec['actions']):
        if action == [shop.LEAVE]:
            raw = env.visible()
            state = visible.decode(raw)
            if shop.early_shop(state):
                choice = _exit(agent, rows, raw, action)
                events.append(dict(step=step, ante=state['ante'], original=action, choice=choice))
                if choice != action:
                    if len(choice) != 1 or not shop.offered_joker(state, choice[0]) or not rows[2][choice[0]]:
                        raise lh.Unreplayable('invalid purchase')
                    pair = _pair(rec, env, rows, judge, choice, policy) if policy is not None else None
                    return dict(events=events, eligible=True, pair=pair)
        info = env.step(action[0], action[1:], rows)
        if info['illegal'] or info['truncated']:
            raise lh.Unreplayable('record prefix mismatch')
        won = judge.observe(info['ante'], info['blinds'])
        if won or info['terminated']:
            result = dict(won=won, ending=records.WON if won else records.LOST, final_ante=judge.ante,
                          softlock=bool(info['softlock']) and not won, n_actions=judge.steps)
            if judge.steps == len(rec['actions']) and replay.matches(rec, result):
                return dict(events=events, eligible=False, pair=None)
            break
    raise lh.Unreplayable('original ending mismatch')
