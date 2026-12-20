import pytest

from jimbomind import strategy_report
from jimbomind.panel import DECKS, load_panel


def live(n, gain):
    decks = {d: dict(n=n, control=50, aided=50 + gain, net=gain) for d in DECKS}
    return dict(decks=decks, difference=dict(ci95=[.001, .1]), bootstrap_min=[.001, .1],
                faults=[{}, {}], compute=[dict(budget=0), dict(budget=1012.18, network_samples=0,
                                                             other_network_units=0, simulator_calls=100)])


@pytest.fixture
def inputs():
    outcomes = {o.id: False for o in load_panel().openings}
    versions = dict(last=outcomes, avg=outcomes)
    return dict(archives=dict(last=(live(200, 1), live(1000, 1)),
                              penultimate=(live(200, 1), live(1000, -1)),
                              shop=(live(200, 1), live(1000, -1))),
                lookahead=dict(local=live(200, 1), direct=live(200, 1), wide=live(200, 2)),
                verified=dict(last=False, penultimate=True, shop=True),
                control=versions, candidate=versions,
                screening_caps=dict(control='36.86', candidate='40'),
                cu=dict(probe='1.20', inference='3', control='31.20', candidate='31',
                        validation=0, confirmation=0, endless=0, emergency=0))


def test_historical_winner_is_not_a_candidate(inputs):
    report = strategy_report.no_candidate(**inputs)
    assert report['direction']['rules']['last']['direction'] == 'general'
    assert report['ranking'] == []
    assert report['confirmation'] is report['endless'] is None
    assert report['spent_cu'] == '66.40'
    assert report['remaining_cu'] == '533.60'
    for pool in ('confirmation', 'endless'):
        assert report['cu'][pool] == '0'
        with pytest.raises(ValueError):
            strategy_report.no_candidate(**(inputs | {'cu': inputs['cu'] | {pool: '.01'}}))


def test_original_cumulative_approval_limits_the_comparison(inputs):
    inputs['cu'].update(control='36.86', candidate='36.86')
    assert strategy_report.no_candidate(**inputs)['training']['decision'] == 'stop_method'
    inputs['cu']['control'] = '36.87'
    with pytest.raises(ValueError, match='costs unresolved'):
        strategy_report.no_candidate(**inputs)


def test_cannot_skip_a_required_stage(inputs):
    with pytest.raises(ValueError, match='candidate'):
        strategy_report.no_candidate(**(inputs | {'verified': inputs['verified'] | {'last': True}}))
    with pytest.raises(ValueError, match='retest'):
        strategy_report.no_candidate(**(inputs | {'lookahead': inputs['lookahead'] | {'direct': live(200, 0)}}))
    inputs['candidate'] = dict(inputs['candidate'])
    inputs['candidate']['avg'] = dict.fromkeys(inputs['candidate']['last'], True)
    with pytest.raises(ValueError, match='validation'):
        strategy_report.no_candidate(**inputs)
