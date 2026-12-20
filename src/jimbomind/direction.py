"""Select a training variable, qualify inference aids and rank complete agents."""
from fractions import Fraction

from .budget import SIMULATOR_CALL_UNITS
from .panel import DECKS


_RULES = ('last', 'penultimate', 'shop', 'local')
_BLACK = 'b_black'


def _scores(report):
    # Exact point comparisons: cancellation and the two tolerance boundaries matter.
    rows = report['decks']
    control = {d: Fraction(rows[d]['control'], rows[d]['n']) for d in DECKS}
    aided = {d: Fraction(rows[d]['aided'], rows[d]['n']) for d in DECKS}
    delta = {d: aided[d] - control[d] for d in DECKS}
    mean = sum(delta.values()) / len(DECKS)
    minimum = min(aided.values()) - min(control.values())
    rows_passed = set()
    if minimum > 0 and mean >= Fraction(-1, 200):
        rows_passed.add('minimum')
    if mean > 0 and minimum >= Fraction(-1, 50):
        rows_passed.add('mean')
    return delta, rows_passed, (sum(aided.values()) / len(DECKS), min(aided.values()))


def _panel(report, targets, focus):
    delta, rows_passed, _ = _scores(report)
    mean = sum(delta.values()) / len(DECKS)
    outside = [d for d in DECKS if d not in targets]
    largest = max(outside, key=delta.get)  # First in panel order on ties.
    rest = sum(delta[d] for d in outside)
    if focus == 'minimum':
        lower = report['bootstrap_min'][0]
    else:
        lower = report['difference']['ci95'][0]
    passes = focus in rows_passed
    return dict(general=mean > 0 and rest > 0 and rest - delta[largest] > 0,
                target=sum(delta[d] for d in targets) > 0, black=delta[_BLACK] > 0,
                largest=largest, passes=passes, lower=lower)


def decide(archives, *, targets, verified_aids=frozenset(), exploration='pending'):
    """Use verified (screen, repeat) live reports or documented final exclusions.

    The caller checks replay completeness, run identities, panel pairing and reasons for
    exclusion before admission. Targets are fixed before screening; Black is singled
    out for training only when registered as the sole target.
    Include a rule in verified_aids only if the exact measured implementation also
    satisfies its intervention contract for future play.
    """
    if set(archives) != set(_RULES) or not targets <= set(DECKS) or len(targets) == len(DECKS):
        raise ValueError('expected all four rules and a proper subset of decks')
    rules = {}
    aids = []
    general = black = False
    for name in _RULES:
        evidence = archives[name]
        if evidence in ('budget_cut', 'eliminated'):
            rules[name] = dict(direction='unresolved', reason=evidence)
            continue
        if not isinstance(evidence, tuple) or len(evidence) != 2 or not all(evidence):
            raise ValueError(f'{name}: unresolved evidence or missing retest')
        focus = 'minimum' if name == 'shop' else 'mean'
        screen, repeat = (_panel(report, targets, focus) for report in evidence)
        direction = 'unresolved'
        if screen['general'] and repeat['general']:
            direction = 'general'
            general = True
        elif screen['target'] and repeat['target']:
            direction = 'local'
        if targets == {_BLACK} and screen['black'] and repeat['black']:
            black = True
        if name in verified_aids and screen['passes'] and repeat['passes'] and repeat['lower'] > 0:
            aids.append(name)
        rules[name] = dict(direction=direction, focus=focus, screen=screen, repeat=repeat)

    if general:
        training = ('selected', 'clear_head', 'mean')
    elif black:
        training = ('selected', 'black_weight', 'minimum')
    elif exploration == 'approved':
        training = ('exploratory', 'clear_head', 'mean')
    elif exploration == 'declined':
        training = ('no_route', None, None)
    elif exploration == 'pending':
        training = ('pending', None, None)
    else:
        raise ValueError('unknown exploration decision')
    return dict(training=training, aids=aids, rules=rules)


def _candidate_panel(report, per_deck):
    if any(report['decks'][d]['n'] != per_deck for d in DECKS) or report['compute'][0]['budget'] != 0:
        raise ValueError('expected a complete panel against zero-budget A2')
    _, passed, score = _scores(report)
    usage = report['compute'][1]
    # Compare totals across the same 18,000 openings, without rounding per-panel averages.
    units = (Fraction(str(usage['network_samples'])) + Fraction(str(usage['other_network_units']))
             + usage['simulator_calls'] * Fraction(str(SIMULATOR_CALL_UNITS)))
    return passed, score, units


def rank(archives, *, eligible, pure):
    """Return (name, focus) in preference order for eligible, verified A2 comparisons.

    Supply (screen, repeat) reports in registration order. The caller verifies
    identities, pairing and method/aid eligibility independently of these scores.
    """
    if not eligible <= archives.keys():
        raise ValueError('missing reports for an eligible agent')
    ranked = []
    for name, reports in archives.items():
        if name not in eligible:
            continue
        screen, repeat = reports
        early, screen_score, screen_units = _candidate_panel(screen, 200)
        late, repeat_score, repeat_units = _candidate_panel(repeat, 1000)
        common = early & late
        if common:
            focus = 'mean' if 'mean' in common else 'minimum'
            key = (len(common), repeat_score, screen_score, name in pure, -(screen_units + repeat_units))
            ranked.append((key, name, focus))
    ranked.sort(key=lambda item: item[0], reverse=True)  # Stable on registration order.
    return [(name, focus) for _, name, focus in ranked]
