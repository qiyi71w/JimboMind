"""Development agent: one early Black Deck shop purchase, using the shared forward only."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from . import budget, protocol, visible
from .agent import GreedyPolicy
from .search import _row

LEAVE = 6
BUY = range(8, 16)  # direct purchases in shop_jokers order, not buy-and-use
UNITS = 1012.18


def early_shop(state):
    return state['state'] == 'SHOP' and state['back'] == 'b_black' and 1 <= state['ante'] <= 3


def offered_joker(state, action):
    items = state['shop_jokers'] or ()
    index = action - BUY.start
    return action in BUY and index < len(items) and items[index].get('key', '').startswith('j_')


def _audit(event):
    os.write(2, ('shop-live ' + json.dumps(event) + '\n').encode())


class ShopPolicy(GreedyPolicy):
    def __init__(self, checkpoint):
        super().__init__(checkpoint, device='cuda', autocast='none')
        agent = self.identity()['agent']
        agent.update(kind='shop-live-v1', budget=UNITS)
        agent['inference'].update(policy='pure_model_plus_aids', aids=['early_shop'])
        agent['code']['shop'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        self.games = {}

    def begin(self, slot, agent_seed):
        self.games[slot] = (agent_seed, 0, False)
        _audit(dict(game=agent_seed, begin=True))

    def act(self, slots, obs, sel, mask, specs, hctx, states, prims):
        actions, logp, _ = prims.forward(slots, self.forward, obs, sel, mask, specs, hctx)
        self._checked(actions)
        for i, slot in enumerate(slots):
            game, step, bought = self.games[slot]
            self.games[slot] = game, step + 1, bought
            if bought or actions[i, 0] != LEAVE:
                continue
            with prims.decision(slot):
                state = visible.decode(states[i])
                if not early_shop(state):
                    continue
                others = np.flatnonzero(mask[i])
                others = others[others != LEAVE]
                if not len(others):
                    continue
                second = int(others[np.argmax(logp[i, others])])
                if not offered_joker(state, second):
                    continue
                remaining = prims.remaining(slot)
                event = dict(game=game, step=step, original=[LEAVE], remaining=remaining, result='exhausted')
                if remaining > 0:
                    actions[i] = _row(second, [])
                    self.games[slot] = game, step + 1, True
                    event.update(result='changed', choice=[second])
                _audit(event)
        return actions


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint')
    protocol.serve(ShopPolicy(parser.parse_args().checkpoint))
