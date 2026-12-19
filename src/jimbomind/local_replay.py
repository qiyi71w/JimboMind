"""Offline first-trigger screen with a batched, isolated direct agent."""
import numpy as np

from . import lasthand as lh, lookahead, records, replay, rescue, visible
from .judge import Judge
from .search import _picks


def _points(rec):
    env, rows, judge = rescue._restore(rec, 0)
    for step, action in enumerate(rec['actions']):
        if action[0] in lookahead.HAND_ACTIONS:
            raw = env.visible()
            if visible.decode(raw)['hands_left'] > 1:
                yield step, rows, raw
        info = env.step(action[0], action[1:], rows)
        if info['illegal'] or info['truncated']:
            raise lh.Unreplayable('record prefix mismatch')
        won = judge.observe(info['ante'], info['blinds'])
        if won or info['terminated']:
            result = dict(won=won, ending=records.WON if won else records.LOST, final_ante=judge.ante,
                          softlock=bool(info['softlock']) and not won, n_actions=judge.steps)
            if judge.steps == len(rec['actions']) and replay.matches(rec, result):
                return
            break
    raise lh.Unreplayable('original ending mismatch')


def screen(batch, agent):
    """Return the first direct replacement per record, or None. No hidden inputs enter the agent."""
    if agent.hello['agent']['inference']['aids'] != ['direct']:
        raise ValueError('expected the direct agent')
    pending = dict(enumerate(map(_points, batch)))
    events = [None] * len(batch)
    for slot in pending:
        agent.begin(slot, batch[slot]['agent_seed'], lookahead.UNITS)
    while pending:
        points = {s: point for s, it in pending.items() if (point := next(it, None)) is not None}
        if not points:
            break
        steps, inputs, raw = zip(*points.values())
        actions, usage = agent.act(list(points), *(np.stack(x) for x in zip(*inputs)), list(raw))
        pending = {s: pending[s] for s in points}
        for slot, step, row, state, cost in zip(points, steps, actions, raw, usage):
            action = [int(row[0]), *_picks(row)]
            original = batch[slot]['actions'][step]
            change = action != original
            if cost[:6].tolist() != [1, int(change), 0, 0, int(change), 0]:
                raise lh.Unreplayable('direct action or charge mismatch')
            if change:
                events[slot] = dict(step=step, ante=visible.decode(state)['ante'], original=original, choice=action)
                del pending[slot]
    return events


def pair(rec, event, policy):
    """Replay the complete original suffix, then replace one action and hand back to the same greedy model."""
    step = event['step']
    env, rows, judge = rescue._restore(rec, step)
    before = rescue._snapshot(env)
    choice = event['choice']
    if (event['original'] != rec['actions'][step] or choice[0] == event['original'][0]
            or choice[0] not in lookahead.HAND_ACTIONS or not rows[2][choice[0]]):
        raise lh.Unreplayable('invalid alternative')
    twin = env.clone()
    limit = rec['eval_settings']['action_limit']
    original = rescue._finish(env, rows, judge, policy.greedy(rows), limit, policy)
    if original['actions'] != rec['actions'][step:] or not replay.matches(rec, original):
        raise lh.Unreplayable('original trajectory mismatch')
    changed = rescue._finish(twin, rows, Judge(before['ante'], steps=step), choice, limit, policy)
    return dict(before=before, original=original, changed=changed)
