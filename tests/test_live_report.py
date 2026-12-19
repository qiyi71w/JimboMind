import json

import pytest

from jimbomind import harness, live_report, records, versions
from jimbomind.panel import DECKS, Opening, Panel
from jimbomind.simenv import EvalSettings


def test_full_denominator_and_reverse_flips():
    pairs = {deck: [(0, 0), (1, 1)] for deck in DECKS}
    pairs['b_black'] = [(0, 1), (1, 0), (0, 1), (0, 0)]
    result = live_report.paired(pairs)
    black = result['decks']['b_black']
    assert (black['gained'], black['lost'], black['net'], black['n']) == (2, 1, 1, 4)
    assert result['difference']['value'] == pytest.approx(1 / 60)
    assert result['minimum_difference'] == .25
    assert result['excluding_black']['value'] == 0


@pytest.mark.parametrize('case', ['reset', 'stale', 'unacknowledged', 'missing'])
def test_only_replies_from_the_recorded_attempt_count(tmp_path, case):
    openings = tuple(Opening(d, str(i), i, j * 2 + i) for j, d in enumerate(DECKS) for i in range(2))
    panel = Panel('test', 'digest', openings)
    version = {'wheel_sha256': versions.ADMITTED_WHEEL_SHA256}
    audit = tmp_path / 'audit'
    lines = [dict(game=o.index, begin=True) for o in openings[1:]]
    if case in ('stale', 'unacknowledged'):
        lines.extend([dict(game=0, begin=True), dict(game=0, step=0, choice=[0, 1], original=[0, 2],
                                                      result='changed', risk='certain')])
    audit.write_text(''.join('last-live ' + json.dumps(e) + '\n' for e in lines))
    for name, units in [('base', 0), ('aid', 1012.18)]:
        path = tmp_path / name
        path.mkdir()
        agent = dict(budget=units, weights_sha256='x', model_config={}, code={}, conversion_factor={},
                     inference=dict(aids=['last_hand'] if units else [], autocast='none', tf32=False))
        run = harness._binding(panel, openings, EvalSettings(reorder_mask=True), version, None)
        (path / 'run.json').write_text(json.dumps(dict(run, agent=agent)))
        for o in openings:
            fault = None
            if units and o.index == 0 and case != 'missing':
                fault = {'class': 'agent' if case == 'unacknowledged' else 'env'}
            game = harness.Game(o)
            rec = dict(run, agent=agent, gpu='test', agent_seed=o.index, fault=fault, won=not fault,
                       actions=[], compute=harness.compute_record(game, units),
                       opening=dict(deck=o.deck, seed=o.seed, stake=8, id=o.id, panel=panel.name, index=o.index))
            records.append(path, rec)
    args = panel, tmp_path / 'base', tmp_path / 'aid', audit, version
    if case == 'missing':
        with pytest.raises(ValueError, match='audit'):
            live_report.compare(*args)
        return
    result = live_report.compare(*args)
    red = result['decks']['b_red']
    assert (red['n'], red['lost'], red['events']['changes']) == (2, 1, 0)
    assert result['faults'] == [{}, {'agent' if case == 'unacknowledged' else 'env': 1}]


def test_shop_audit_counts_one_purchase_against_all_openings(tmp_path):
    openings = tuple(Opening(d, str(i), i, j * 2 + i) for j, d in enumerate(DECKS) for i in range(2))
    panel = Panel('test', 'digest', openings)
    version = {'wheel_sha256': versions.ADMITTED_WHEEL_SHA256}
    target = next(o for o in openings if o.deck == 'b_black')
    audit = tmp_path / 'audit'
    lines = [dict(game=o.index, begin=True) for o in openings]
    event = dict(game=target.index, step=0, choice=[9], original=[6], result='changed', remaining=1012.18)
    lines.append(event)
    audit.write_text(''.join('shop-live ' + json.dumps(e) + '\n' for e in lines))
    for name, units in [('base', 0), ('aid', 1012.18)]:
        path = tmp_path / name
        path.mkdir()
        agent = dict(budget=units, weights_sha256='x', model_config={}, code={}, conversion_factor={},
                     inference=dict(aids=['early_shop'] if units else [], autocast='none', tf32=False))
        run = harness._binding(panel, openings, EvalSettings(reorder_mask=True), version, None)
        (path / 'run.json').write_text(json.dumps(dict(run, agent=agent)))
        for o in openings:
            game = harness.Game(o, decisions=1)
            game.usage[0] = 1
            changed = bool(units and o == target)
            records.append(path, dict(run, agent=agent, gpu='test', agent_seed=o.index, fault=None, won=changed,
                                      actions=[[9 if changed else 6]], compute=harness.compute_record(game, units),
                                      opening=dict(deck=o.deck, seed=o.seed, stake=8, id=o.id, panel=panel.name,
                                                   index=o.index)))
    args = panel, tmp_path / 'base', tmp_path / 'aid', audit, version
    black = live_report.compare(*args)['decks']['b_black']
    assert black['events']['changes'] == black['events']['triggered'] == 1
    assert black['difference']['value'] == .5
    with audit.open('a') as stream:
        stream.write('shop-live ' + json.dumps(event) + '\n')
    with pytest.raises(ValueError, match='shop intervention'):
        live_report.compare(*args)
