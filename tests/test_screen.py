import pytest

from jimbomind.panel import DECKS, load_panel
from jimbomind.screen import decide, milestones


def outcomes(red, blue, yellow=100):
    wins = dict(zip(DECKS, [red, blue, yellow]))
    return {o.id: o.deck_index < wins.get(o.deck, 100) for o in load_panel().openings}


def test_two_choices_and_moving_minimum_at_both_limits():
    # Control: equal means, average has the higher minimum. Candidate: exact tie.
    control = dict(last=outcomes(30, 60), avg=outcomes(40, 50))
    candidate = dict(last=outcomes(55, 36), avg=outcomes(36, 55))
    report = decide(control, candidate, '30.20', '31.71')
    assert report['control']['selected'] == 'avg'
    assert report['candidate']['selected'] == 'last'
    assert report['decision'] == 'request_validation'
    delta = report['difference_pp']
    assert delta['mean']['value'] == pytest.approx(1 / 30)
    assert delta['minimum']['value'] == -2
    assert delta['decks']['b_blue']['value'] == -7
    assert delta['decks']['b_blue']['regressed']
    assert delta['decks']['b_red']['ci95'][0] > 0
    assert delta['minimum']['ci95'][0] < -2 < delta['minimum']['ci95'][1]
    report = decide(control, candidate, '31.711', '30.20')
    assert report['decision'] == 'unresolved_cost' and 'difference_pp' not in report
    assert report['control']['cu'] == '31.711'


def test_mean_first_but_both_thresholds_required():
    control = dict(last=outcomes(40, 40), avg=outcomes(50, 50, 79))
    candidate = dict(last=outcomes(35, 46), avg=outcomes(40, 40))
    report = decide(control, candidate, '32', '32')
    assert report['candidate']['selected'] == 'last'
    assert report['control']['last']['minimum_decks'] == ['b_red', 'b_blue']
    assert report['decision'] == 'stop_method'
    assert decide(control, control, '32', '32')['decision'] == 'stop_method'


def test_no_decision_for_missing_opening_or_missing_bill():
    arm = dict(last=outcomes(30, 40), avg=outcomes(30, 40))
    with pytest.raises(ValueError, match='bill'):
        decide(arm, arm, '32', '0')
    arm['last'].popitem()
    with pytest.raises(ValueError, match='panel'):
        decide(arm, arm, '32', '32')


def test_last_three_are_cost_based_not_update_based():
    assert list(milestones([100, 6921, 6925, 7785, 8200, 8643])) == [1, 3, 5]
    with pytest.raises(ValueError):
        list(milestones([100, 6921, 7785, 8600]))
    with pytest.raises(ValueError):
        list(milestones([100, 6921, 7785, 8651]))


def test_export_is_a_pure_model_and_preserves_full_saves(tmp_path):
    torch = pytest.importorskip('torch')
    from jimbomind.runfiles import sha256_file
    from jimbomind.screen_run import export

    saves = []
    for update, value in enumerate([1., 2., 9.], 1):
        state = dict(update=update, next_seed=update, games=1, steps=update)
        path = tmp_path / f'{update}.pt'
        model = {'policy': torch.tensor(value), 'clear.weight': torch.ones(1), 'clear.bias': torch.zeros(1)}
        torch.save(dict(model=model, state=state, config={}), path)
        saves.append(dict(state, file=path.name, sha256=sha256_file(path)))
    models = export(tmp_path, 'candidate', saves)
    for name, expected in [('last', 9.), ('avg', 4.)]:
        net = torch.load(tmp_path / models[name]['file'], weights_only=True)
        assert net['model'] == {'policy': expected}
    assert all(sha256_file(tmp_path / row['file']) == row['sha256'] for row in saves)


@pytest.mark.parametrize('lower, gap', [('38.00', True), ('40', False)])
def test_over_cap_settlement_reports_scores_but_never_releases(lower, gap):
    arm = dict(last=outcomes(30, 40), avg=outcomes(30, 40))
    report = decide(arm, arm, lower, '40.01')
    assert report['decision'] == 'unresolved_cost' and 'difference_pp' not in report
    assert report['over_arm_cap'] and report['over_cost_gap'] is gap
    assert report['candidate']['cu'] == '40.01' and report['control']['last']['wins'] == 1370
