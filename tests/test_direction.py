import pytest

from jimbomind.direction import decide
from jimbomind.live_report import paired
from jimbomind.panel import DECKS


BLACK = 'b_black'
RED, BLUE = DECKS[:2]


def panel(net, *, control=None, n=100):
    groups = {}
    for deck in DECKS:
        wins = (control or {}).get(deck, n // 2)
        change = net.get(deck, 0)
        groups[deck] = [(int(i < wins), int(i < wins + change)) for i in range(n)]
    return paired(groups)


def archive(**rules):
    return dict({'last': 'eliminated', 'penultimate': 'eliminated', 'shop': 'budget_cut',
                 'local': 'eliminated'}, **rules)


def test_concentrated_gain_can_keep_aid_without_supporting_general_training():
    result = panel({BLACK: 2, RED: 8})
    decision = decide(archive(last=(result, result)), targets={BLACK}, verified_aids={'last'})
    assert decision['rules']['last']['direction'] == 'local'
    assert decision['aids'] == ['last']
    assert decision['training'] == ('selected', 'black_weight', 'minimum')
    assert decide(archive(last=(result, result)), targets=set())['training'] == (
        'selected', 'clear_head', 'mean')


def test_general_beats_black_even_if_interval_does_not_support_retention():
    broad = panel({RED: 1, BLUE: 1})
    black = panel({BLACK: 6}, control={BLACK: 10})
    decision = decide(archive(last=(broad, broad), shop=(black, black)), targets={BLACK},
                      verified_aids={'last', 'shop'})
    assert decision['training'] == ('selected', 'clear_head', 'mean')
    assert decision['aids'] == ['shop']
    assert broad['difference']['ci95'][0] < 0


def test_both_panels_must_support_same_rule_and_same_row():
    broad = panel({RED: 6, BLUE: 6})
    narrow = panel({RED: 8, BLACK: -3})
    decision = decide(archive(last=(broad, narrow), penultimate=(narrow, broad)), targets={BLACK},
                      verified_aids={'last', 'penultimate'})
    assert decision['training'] == ('pending', None, None)
    assert decision['aids'] == []


def test_historical_gains_do_not_qualify_an_unverified_aid():
    broad = panel({RED: 6, BLUE: 6})
    records = archive(last=(broad, broad))
    historical = decide(records, targets={BLACK})
    assert historical['training'] == ('selected', 'clear_head', 'mean')
    assert historical['aids'] == []
    assert decide(records, targets={BLACK}, verified_aids={'last'})['aids'] == ['last']


def test_migrating_and_tied_minimum_and_inclusive_tolerance():
    # Black starts at 0%; red and blue end tied at 20%. Mean loss is exactly 0.5 pp.
    result = panel({BLACK: 50, RED: -30, BLUE: -35}, control={BLACK: 0, RED: 70, BLUE: 75}, n=200)
    assert result['minimum_decks'] == [[BLACK], [RED, BLUE]]
    assert result['bootstrap_min'][0] > 0
    assert decide(archive(shop=(result, result)), targets={BLACK}, verified_aids={'shop'})['aids'] == ['shop']
    at_limit = panel({BLACK: -2, RED: 14}, control={BLACK: 30})
    assert decide(archive(last=(at_limit, at_limit)), targets={BLACK}, verified_aids={'last'})['aids'] == ['last']


def test_zero_lower_bound_does_not_qualify_shop():
    result = panel({BLACK: 1}, control={BLACK: 10})
    assert result['bootstrap_min'][0] == 0
    decision = decide(archive(shop=(result, result)), targets={BLACK}, verified_aids={'shop'})
    assert decision['training'] == ('selected', 'black_weight', 'minimum')
    assert decision['aids'] == []


@pytest.mark.parametrize('approval,expected', [('pending', ('pending', None, None)),
                                               ('approved', ('exploratory', 'clear_head', 'mean')),
                                               ('declined', ('no_route', None, None))])
def test_no_trigger_requires_explicit_disposition(approval, expected):
    unchanged = panel({})
    decision = decide(archive(last=(unchanged, unchanged)), targets={BLACK}, exploration=approval)
    assert decision['training'] == expected
    assert decision['aids'] == []


@pytest.mark.parametrize('missing', [None, 'pending', 'fault', ({}, None)])
def test_unresolved_evidence_blocks_even_approved_exploration(missing):
    with pytest.raises(ValueError):
        decide(archive(local=missing), targets={BLACK}, exploration='approved')
