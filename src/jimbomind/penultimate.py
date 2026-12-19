"""Offline screening, stopping at the first provable penultimate-hand change."""
from . import last_live, lasthand as lh, records, replay, rescue, skeleton, visible


def _offline(count, fn, *args, **kwargs):
    return fn(*args, **kwargs)


def screen(rec, policy=None):
    """Scan a bound trajectory. With a frozen policy, also play out the first eligible fork."""
    env, rows, judge = rescue._restore(rec, 0)
    events = []
    reordered = False
    for step, action in enumerate(rec['actions']):
        verb = action[0]
        if verb in lh.PLAY_ACTIONS:
            state = visible.decode(env.visible())
            if state['hands_left'] == 2:
                event = dict(step=step, ante=state['ante'], blind=state['blind_on_deck'], original=action)
                events.append(event)
                try:
                    scores, reason = last_live.evidence(state, rows, action, reordered, _offline, event)
                except skeleton.DecodeError:
                    scores, reason = {}, 'decode'
                event['result'] = reason or 'eligible'
                if scores:
                    pair = rescue.continue_pair(rec, policy, env, rows, judge, scores) if policy is not None else None
                    return dict(events=events, pair=pair)
        reordered = verb == skeleton.REORDER_JOKERS
        info = env.step(verb, action[1:], rows)
        if info['illegal'] or info['truncated']:
            raise lh.Unreplayable('record prefix mismatch')
        won = judge.observe(info['ante'], info['blinds'])
        if won or info['terminated']:
            result = dict(won=won, ending=records.WON if won else records.LOST, final_ante=judge.ante,
                          softlock=bool(info['softlock']) and not won, n_actions=judge.steps)
            if judge.steps == len(rec['actions']) and replay.matches(rec, result):
                return dict(events=events, pair=None)
            break
    raise lh.Unreplayable('original ending mismatch')
