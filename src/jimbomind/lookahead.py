"""Development agent: one comparison per game, decided by blind clears alone."""
import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from . import budget, protocol, search, skeleton, visible
from .agent import GreedyPolicy, _gap

UNITS = 1012.18
HAND_ACTIONS = (*search.PLAYS, 1)


def pending(state):
    """Only consecutive skips immediately before this blind are still unpaid."""
    small = state['blind_states']['Small'] == 'Skipped'
    if state['blind_on_deck'] == 'Boss':
        return 1 + small if state['blind_states']['Big'] == 'Skipped' else 0
    return int(state['blind_on_deck'] == 'Big' and small)


@dataclass
class Blind:
    env: object
    rows: list
    unpaid: int

    def clone(self):
        return Blind(self.env.clone(), [x.copy() for x in self.rows], self.unpaid)

    def step(self, row):
        info = self.env.step_into(int(row[0]), search._picks(row), *self.rows)
        # reset_game_into resets the wrapper's reward tally. Its default blind price is one.
        if info['blinds']:
            info['reward'] += self.unpaid
            self.unpaid = 0
        return info


def draw(base, state, rng, rows, reordered):
    game = skeleton.draw(base, state['available'], rng)
    if game is None or visible.project(json.loads(game.state_json()), game.legal_codes()) != state:
        return None
    env = search.search_env(True)
    scratch = [np.zeros_like(x) for x in rows]
    env.reset_game_into(game, *scratch, jokers_reordered=reordered)
    if all(np.array_equal(a, b) for a, b in zip(rows, scratch)):
        return Blind(env, scratch, pending(state))
    return None


def _advance(lines, actions, counts):
    live = []
    incomplete = False
    for (batch, candidate, world), action in zip(lines, actions):
        info = world.step(action)
        if info['illegal'] or info['truncated']:
            incomplete = True
        elif info['blinds']:
            counts[batch][candidate] += 1
        elif not info['terminated']:
            live.append((batch, candidate, world))
    return None if incomplete else live


def _first_steps(worlds, actions, counts):
    # Clone sampled worlds only after the first batch of steps has been paid for.
    lines = [(i // 4, arm, w if arm else w.clone()) for i, w in enumerate(worlds) for arm in range(2)]
    return _advance(lines, actions, counts)


def _compare(d, worlds, second, event):
    actions = [d.greedy, second] * 8
    counts = [[0, 0], [0, 0]]
    lines = d.simulate(_first_steps, worlds, actions, counts, calls=len(actions))
    while lines:
        actions, _, _ = yield from d.forward([world.rows for _, _, world in lines])
        lines = d.simulate(_advance, lines, actions, counts, calls=len(lines))
    if lines is None:
        return 'unfinished'
    event['clears'] = counts
    if all(b > a for a, b in counts):
        return 'changed'
    if any(a == b for a, b in counts):
        return 'tie'
    return 'split' if any(b > a for a, b in counts) else 'original'


def _audit(event):
    os.write(2, ('local-live ' + json.dumps(event) + '\n').encode())


def _action(row):
    return [int(row[0]), *search._picks(row)]


class LocalPolicy(GreedyPolicy):
    def __init__(self, checkpoint, mode):
        super().__init__(checkpoint, device='cuda', autocast='none')
        self.mode = mode
        self.games = {}
        agent = self.identity()['agent']
        agent.update(kind='local-live-v1', budget=4048.72 if mode == 'local16' else UNITS)
        agent['inference'].update(policy='pure_model_plus_aids', aids=[mode])
        agent['code']['lookahead'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

    def begin(self, slot, agent_seed):
        self.games[slot] = (agent_seed, search.GameState(agent_seed))
        _audit(dict(game=agent_seed, begin=True))

    def worlds(self, d, event):
        rng, h = d.game.rng, d.game.history
        base = d.simulate(skeleton.skeleton, d.state, d.rows[0], rng=rng, calls=1,
                          face_down_jokers=h.face_down_jokers(d.state), sold=h.sold)
        valid = []
        for _ in range(8 + skeleton.MAX_REDRAWS):
            world = d.simulate(draw, base, d.state, rng, d.rows, h.jokers_reordered, calls=1)
            event['draws'] += 1
            if world is None:
                event['filtered'] += 1
            else:
                valid.append(world)
                if len(valid) == 8:
                    break
        return valid

    def _decide(self, d, second, event):
        if self.mode != 'direct':
            # A visible countdown can lag scoring; a face-down joker could be Loyalty Card.
            if any(c.get('key') == 'j_loyalty_card' or c.get('facing') == 'back' for c in d.state['jokers']):
                event['result'] = 'uncertain_joker'
                return
            try:
                worlds = self.worlds(d, event)
            except skeleton.DecodeError:
                event['result'] = 'decode'
                return
            if len(worlds) != 8:
                event['result'] = 'insufficient'
                return
        rows, _, _ = yield from d.forward([d.rows], [second])
        choice = rows[0]
        event['result'] = 'changed' if self.mode == 'direct' else (yield from _compare(d, worlds, choice, event))
        if event['result'] == 'changed':
            event['choice'] = _action(choice)
            return choice

    def act(self, slots, obs, sel, mask, specs, hctx, states, prims):
        greedy, logp, _ = prims.forward(slots, self.forward, obs, sel, mask, specs, hctx)
        self._checked(greedy)
        events = {}

        def aid(i, slot):
            current = self.games[slot]
            if current is None:
                return
            seed, game = current
            step = game.decisions
            game.decisions += 1
            first = int(greedy[i, 0])
            if self.mode == 'direct' and first not in HAND_ACTIONS:
                return
            state = visible.decode(states[i])
            game.history.saw(state)
            if first not in HAND_ACTIONS or state['state'] != 'SELECTING_HAND' or state['hands_left'] <= 1:
                game.history.acted(first)
                return
            legal = np.flatnonzero(mask[i])
            others = legal[legal != first]
            second = int(others[np.argmax(logp[i, others])]) if len(others) else None
            gap = _gap(logp[i], mask[i])
            if second not in HAND_ACTIONS or (self.mode != 'wide' and gap >= .10):
                game.history.acted(first)
                return
            self.games[slot] = None  # consume the opportunity even on refusal
            event = dict(game=seed, step=step, original=_action(greedy[i]), second=second, gap=gap,
                         result='exhausted', draws=0, filtered=0)
            events[slot] = event
            rows = obs[i], sel[i], mask[i], specs[i], hctx[i]
            d = search.Decision(slot, state, rows, greedy[i], logp[i], game, prims, None, prims.remaining(slot))
            return self._decide(d, second, event)

        out = budget.with_fallback(greedy, slots, prims, aid, run=search.serve(prims, self.forward))
        for slot, event in events.items():
            with prims.decision(slot):
                event['remaining'] = prims.remaining(slot)
                _audit(event)
        return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint')
    parser.add_argument('mode', choices=('direct', 'local', 'wide', 'local16'))
    args = parser.parse_args()
    protocol.serve(LocalPolicy(args.checkpoint, args.mode))
