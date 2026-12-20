"""Reconstruct the early stop from verified paired reports and pure-model outcomes."""
from decimal import Decimal

from . import direction, screen
from .panel import DECKS


_CAPS = dict(probe=20, inference=60, control=40, candidate=40, validation=300,
             confirmation=100, endless=20, emergency=20)


def _settle(cu):
    if cu.keys() != _CAPS.keys():
        raise ValueError('expected all settled CU pools')
    bills = {k: Decimal(str(v)) for k, v in cu.items()}
    if any(not v.is_finite() or not 0 <= v <= _CAPS[k] for k, v in bills.items()):
        raise ValueError('invalid or over-limit bill')
    if any(bills[k] for k in ('validation', 'confirmation', 'endless')):
        raise ValueError('unexpected spend after screening')
    return bills


def _baseline(report, n):
    pure, aid = report['compute']
    decks = report['decks']
    if (report['faults'] != [{}, {}] or pure['budget'] != 0 or aid['budget'] != 1012.18
            or any(decks[d]['n'] != n for d in DECKS)):
        raise ValueError('expected complete 4x reports against zero-budget A2')
    return [decks[d]['control'] for d in DECKS]


def no_candidate(*, archives, lookahead, verified, control, candidate, cu, screening_caps):
    """Report only the clear-head screening loss with no retained A2 aid.

    Before calling, audit opening pairs, identities, intervention eligibility,
    recovery and settlement. Counts alone cannot establish matching runs.
    """
    bills = _settle(cu)
    if (archives.keys() != {'last', 'penultimate', 'shop'} or verified.keys() != archives.keys()
            or any(type(v) is not bool for v in verified.values()) or lookahead.keys() != {'local', 'direct', 'wide'}):
        raise ValueError('incomplete rule evidence')
    early, late = archives['last']
    baseline = _baseline(early, 200), _baseline(late, 1000)
    for first, second in archives.values():
        if (_baseline(first, 200), _baseline(second, 1000)) != baseline:
            raise ValueError('inconsistent A2 results')
    if any(_baseline(report, 200) != baseline[0] for report in lookahead.values()):
        raise ValueError('inconsistent lookahead baseline')
    # The development panel is balanced. Compare integers, even on a tie.
    net = {k: sum(r['decks'][d]['net'] for d in DECKS) for k, r in lookahead.items()}
    if net['local'] > max(0, net['direct']):
        raise ValueError('lookahead requires a retest')
    decision = direction.decide(dict(archives, local='eliminated'), targets={'b_black'},
                                verified_aids={k for k, ok in verified.items() if ok})
    if decision['training'] != ('selected', 'clear_head', 'mean'):
        raise ValueError('different training route')
    caps = tuple(Decimal(str(screening_caps[k])) for k in ('control', 'candidate'))
    training = screen.decide(control, candidate, bills['control'], bills['candidate'], caps=caps)
    if training['decision'] != 'stop_method':
        raise ValueError('validation required or costs unresolved')
    # Neither arm of a screening pair is a validated model.
    ranking = direction.rank(archives, eligible=set(decision['aids']), pure=set())
    if ranking:
        raise ValueError('eligible candidate remains')
    total = sum(bills.values())
    return dict(live=archives, lookahead=lookahead, verified=verified, direction=decision,
                training=training, ranking=ranking, confirmation=None, endless=None,
                cu={k: str(v) for k, v in bills.items()}, spent_cu=str(total),
                remaining_cu=str(sum(_CAPS.values()) - total))
