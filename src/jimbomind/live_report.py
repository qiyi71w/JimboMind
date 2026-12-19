"""Paired development-panel outcomes, intervention events and per-game metering."""
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import numpy as np

from . import budget, harness, records, report, stats, versions
from .panel import DECKS
from .simenv import EvalSettings


def paired(groups):
    """Deck -> list of (control, treatment) wins, including games with no trigger. Rates as fractions."""
    decks = {}
    rng = np.random.default_rng(14)
    samples = []
    for deck in DECKS:
        pairs = np.asarray(groups[deck], dtype=int)
        n = len(pairs)
        a, b = pairs.sum(axis=0).tolist()
        delta = pairs[:, 1] - pairs[:, 0]
        decks[deck] = dict(n=n, control=a, aided=b, control_ci=stats.wilson95(a, n), aided_ci=stats.wilson95(b, n),
                           gained=int((delta == 1).sum()), lost=int((delta == -1).sum()), net=b - a,
                           difference=stats.Estimate((b - a) / n, float(delta.std(ddof=1) / math.sqrt(n))).as_dict())
        # Resample the four joint outcomes, not the two marginals independently.
        counts = np.bincount(pairs @ [2, 1], minlength=4)
        draws = rng.multinomial(n, counts / n, 20_000)
        samples.append((draws[:, [2, 1]] + draws[:, 3, None]) / n)
    samples = np.stack(samples)
    rates = np.array([[d[arm] / d['n'] for arm in ('control', 'aided')] for d in decks.values()])

    def interval(values):
        return np.quantile(values[:, 1] - values[:, 0], [.025, .975]).tolist()

    def mean(decks):
        values = [d['difference'] for d in decks]
        return stats.Estimate(sum(d['value'] for d in values) / len(values),
                              math.sqrt(sum(d['se'] ** 2 for d in values)) / len(values)).as_dict()

    other = {k: d for k, d in decks.items() if k != 'b_black'}
    best = max(other, key=lambda k: other[k]['difference']['value'])
    return dict(decks=decks, mean=rates.mean(axis=0).tolist(), difference=mean(decks.values()),
                bootstrap_mean=interval(samples.mean(axis=0)), minimum=rates.min(axis=0).tolist(),
                minimum_decks=[[d for d, x in zip(DECKS, column) if x == column.min()] for column in rates.T],
                minimum_difference=float(np.diff(rates.min(axis=0))[0]), bootstrap_min=interval(samples.min(axis=0)),
                excluding_black=mean(other.values()), largest_other=best,
                excluding_both=mean([d for k, d in other.items() if k != best]))


def events(log, prefix='last-live '):
    games = {}
    with Path(log).open() as stream:
        for line in stream:
            if line.startswith(prefix):
                e = json.loads(line[len(prefix):])
                if e.get('begin'):
                    games[e['game']] = []  # a resumed opening starts afresh
                else:
                    games[e['game']].append(e)
    return games


def _check_usage(rec, units):
    c = rec['compute']
    b = c['budgeted']
    cost = b['network_samples'] + b['other_network_units'] + b['simulator_calls'] * budget.SIMULATOR_CALL_UNITS
    if (c['budget'] != units or c['first_forwards'] != c['decisions'] or cost > units + 1e-8
            or not math.isclose(cost, b['units'], abs_tol=1e-8)):
        raise ValueError('meter mismatch')


def _read(path, panel, run_version):
    path = Path(path)
    run = json.loads((path / 'run.json').read_text())
    data = records.read(path)
    expected = harness._binding(panel, panel.openings, EvalSettings(reorder_mask=True), run_version, None)
    if (any(run[k] != v for k, v in expected.items()) or data.malformed or data.duplicates
            or len(data.by_id) != len(panel.openings)):
        raise ValueError('incomplete or wrong panel')
    for o in panel.openings:
        r = data.by_id[o.id]
        if (r['opening'] != dict(deck=o.deck, seed=o.seed, stake=8, id=o.id, panel=panel.name, index=o.index)
                or any(r[k] != run[k] for k in ('agent', 'action_layer', 'eval_settings', 'judge', 'visible_state',
                                                 'record_format', 'run_version'))):
            raise ValueError('record mismatch')
        _check_usage(r, run['agent']['budget'])
    return run, data.by_id


def compare(panel, control, aided, audit, version):
    """Run after checking agent identities, hardware, concurrency and timing against the experiment plan."""
    if version['wheel_sha256'] != versions.ADMITTED_WHEEL_SHA256:
        raise ValueError('unadmitted simulator')
    base, a = _read(control, panel, version)
    run, b = _read(aided, panel, version)
    pure, aid = base['agent'], run['agent']
    local = aid.get('kind') == 'local-live-v1'
    expected = 4048.72 if local and aid['inference']['aids'] == ['local16'] else 1012.18
    if (pure['budget'] or pure['inference']['aids'] or aid['budget'] != expected
            or any(pure[k] != aid[k] for k in ('weights_sha256', 'model_config', 'conversion_factor'))
            or any(pure['inference'][k] != aid['inference'][k] for k in ('autocast', 'tf32'))
            or any(aid['code'][k] != v for k, v in pure['code'].items())):
        raise ValueError('different models or budgets')
    groups = defaultdict(list)
    shop = aid['inference']['aids'] == ['early_shop']
    prefix = 'local-live ' if local else 'shop-live ' if shop else 'last-live '
    by_game = events(audit, prefix)
    totals = defaultdict(Counter)
    reasons = Counter()
    for oid, rec in b.items():
        deck = rec['opening']['deck']
        if rec['gpu'] != a[oid]['gpu'] or rec['agent_seed'] != a[oid]['agent_seed']:
            raise ValueError('different device or agent random stream')
        groups[deck].append((a[oid]['won'], rec['won']))
        # A reset can fail before BEGIN. A crashed agent can log a choice before returning the batch.
        # Only replies on the final attempt were charged by the harness.
        replies = rec['compute']['decisions']
        if not replies and rec['fault']:
            ev = []
        else:
            if rec['agent_seed'] not in by_game:
                raise ValueError('missing intervention audit')
            ev = by_game[rec['agent_seed']]
            if rec['fault']:
                ev = [e for e in ev if e['step'] < replies]
        changed = [e for e in ev if e['result'] == 'changed']
        for e in ev:
            if e['step'] < len(rec['actions']) and rec['actions'][e['step']] != e.get('choice', e['original']):
                raise ValueError('event/action mismatch')
            if e['step'] >= replies:
                raise ValueError('event without reply')
        used = rec['compute']['budgeted']['units']
        if local and len(ev) > 1:
            raise ValueError('repeated local intervention')
        if shop and (len(changed) > 1 or (changed and deck != 'b_black') or used != 0):
            raise ValueError('unexpected shop intervention or charge')
        if not math.isclose(used, aid['budget'] - ev[-1]['remaining'] if ev else 0, abs_tol=1e-8):
            raise ValueError('event/meter mismatch')
        reasons.update(e['result'] for e in ev)
        totals[deck].update(triggered=bool(ev), unchanged_games=not changed, changed=bool(changed),
                            fallback=any(e['result'] != 'changed' for e in ev), triggers=len(ev), changes=len(changed),
                            draws=sum(e.get('draws', 0) for e in ev), filtered=sum(e.get('filtered', 0) for e in ev))
        if not shop and not local:
            totals[deck].update(e['risk'] for e in changed)
    out = paired(groups)
    for deck, counts in totals.items():
        out['decks'][deck]['events'] = dict(counts)
    out['faults'] = [dict(Counter(r['fault']['class'] for r in arm.values() if r['fault'])) for arm in (a, b)]
    out.update(reasons=dict(reasons), compute=[report._compute(list(x.values()), False) for x in (a, b)])
    return out
