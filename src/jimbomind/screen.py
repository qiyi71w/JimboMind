"""Compare two pure continuations on the original development panel, after settlement."""
from fractions import Fraction

from . import live_report, stats
from .panel import DECKS, DEV_PANEL_PER_DECK, load_panel

# Cumulative cost seconds at 12.35 CU/h, including previous bills and preparation.
# The evaluation deadline uses only the current allocation's cap, less the release reserve.
CUTOFF = 8650
MARKS = (CUTOFF * .8, CUTOFF * .9, CUTOFF - 10)


def milestones(elapsed):
    """Yield the first completed save at each mark. Stop before starting another update."""
    mark = 0
    previous = 0
    for i, seconds in enumerate(elapsed):
        if not previous < seconds <= CUTOFF:
            raise ValueError('invalid allocation clock or overrun')
        previous = seconds
        if seconds >= MARKS[mark]:
            mark += 1
            if mark < len(MARKS) and seconds >= MARKS[mark]:
                raise ValueError('missed checkpoint window')
            yield i
            if mark == len(MARKS):
                return
    raise ValueError('update limit before cost target')


def _score(panel, outcomes):
    if len(outcomes) != len(panel.openings):
        raise ValueError('incomplete panel')
    wins = dict.fromkeys(DECKS, 0)
    for o in panel.openings:
        if type(outcomes.get(o.id)) is not bool:
            raise ValueError('wrong panel or outcome')
        wins[o.deck] += outcomes[o.id]
    n = DEV_PANEL_PER_DECK
    floor = min(wins.values())
    return dict(wins=sum(wins.values()), floor=floor, mean=sum(wins.values()) / len(outcomes), minimum=floor / n,
                minimum_decks=[d for d in DECKS if wins[d] == floor],
                decks={d: dict(wins=w, n=n, rate=w / n, ci95=stats.wilson95(w, n)) for d, w in wins.items()})


def _select(panel, versions, cu):
    if set(versions) != {'last', 'avg'}:
        raise ValueError('expected only last and avg')
    scores = {name: _score(panel, outcomes) for name, outcomes in versions.items()}
    # Every deck has exactly 200 openings; compare integer counts, including ties.
    selected = max(scores, key=lambda k: (scores[k]['wins'], scores[k]['floor'], k == 'last'))
    return dict(scores, selected=selected, cu=str(cu))


def _pp(point, interval):
    return dict(value=float(100 * point), ci95=[100 * x for x in interval])


def decide(control, candidate, control_cu, candidate_cu, *, caps=(40, 40)):
    """Two verified sets of opening id -> bool and the two settled, all-inclusive decimal CU bills."""
    costs = [Fraction(str(x)) for x in (control_cu, candidate_cu)]
    if min(costs) <= 0:
        raise ValueError('invalid bill')
    panel = load_panel()
    a, b = _select(panel, control, control_cu), _select(panel, candidate, candidate_cu)
    report = dict(control=a, candidate=b, historical_cu='173.57', decision='unresolved_cost')
    over_cap = any(cost > min(40, cap) for cost, cap in zip(costs, caps, strict=True))
    if over_cap or 20 * max(costs) > 21 * min(costs):
        report['over_arm_cap'] = over_cap
        report['over_cost_gap'] = 20 * max(costs) > 21 * min(costs)
        return report
    x, y = a['selected'], b['selected']
    groups = {d: [] for d in DECKS}
    for o in panel.openings:
        groups[o.deck].append((control[x][o.id], candidate[y][o.id]))
    paired = live_report.paired(groups)
    mean = Fraction(b[y]['wins'] - a[x]['wins'], len(panel.openings))
    minimum = Fraction(b[y]['floor'] - a[x]['floor'], DEV_PANEL_PER_DECK)
    decks = {d: dict(_pp(Fraction(row['net'], row['n']), row['difference']['ci95']),
                     regressed=row['net'] < 0, gained=row['gained'], lost=row['lost'])
             for d, row in paired['decks'].items()}
    report['difference_pp'] = dict(decks=decks, mean=_pp(mean, paired['difference']['ci95']),
                                   minimum=_pp(minimum, paired['bootstrap_min']))
    passes = mean > 0 and minimum >= Fraction(-2, 100)
    report['decision'] = 'request_validation' if passes else 'stop_method'
    return report
