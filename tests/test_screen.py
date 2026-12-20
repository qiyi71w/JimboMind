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


def test_failed_session_counts_against_the_same_cost_clock():
    from decimal import Decimal
    from jimbomind.screen_run import allocation

    def plan(start=3_800_000_000, stream=4_423_456, prior='12.57', cap='24.29', age=100):
        return allocation(start, stream, Decimal(prior), Decimal(cap), 12.35, age)

    group, elapsed, remaining = plan()
    assert group.end == 4_193_217_024
    assert elapsed == pytest.approx(3764.12955, abs=.001)
    assert remaining == pytest.approx(6680.48583, abs=.001)
    assert plan(prior='0', cap='40')[1] == 100
    for invalid in [dict(start=3_400_000_000), dict(stream=3_433_457), dict(cap='27.44'),
                    dict(cap='1'), dict(age=-1), dict(age=3800), dict(prior='-1')]:
        with pytest.raises(ValueError):
            plan(**invalid)


def test_lower_approved_cap_applies_even_when_total_costs_match():
    from decimal import Decimal

    a = dict(last=outcomes(40, 40), avg=outcomes(40, 40))
    b = dict(last=outcomes(41, 41), avg=outcomes(41, 41))
    caps = (Decimal('36.86'), 40)
    assert decide(a, b, '36.86', '36.86', caps=caps)['decision'] == 'request_validation'
    result = decide(a, b, '36.87', '36.87', caps=caps)
    assert result['decision'] == 'unresolved_cost' and result['over_arm_cap']
    assert 'difference_pp' not in result and result['control']['cu'] == '36.87'


def test_archived_screen_applies_prior_and_session_cap_together(tmp_path):
    import json
    from shutil import copytree

    from jimbomind import agent, harness, records, runfiles as rf, screen_run, versions
    from jimbomind.simenv import EvalSettings

    panel = load_panel()
    version = dict(simulator='antezero', source=versions.FORK_REPO, commit=versions.FORK_COMMIT,
                   fork=True, wheel_sha256=versions.ADMITTED_WHEEL_SHA256)
    binding = harness._binding(panel, panel.openings, EvalSettings(reorder_mask=True), version, None)
    inference = dict(policy=agent.PURE_MODEL, autocast='none', tf32=False, aids=[])
    salt = bytes.fromhex(screen_run.SALT)
    compute = harness.compute_record(harness.Game(panel.openings[0]), 0)
    for arm, prior, cap, wins in [('control', '12.57', '24.29', 40), ('candidate', '0', '40', 41)]:
        root = tmp_path / arm
        path = root / 'last'
        path.mkdir(parents=True)
        rf.write_json_atomic(root / 'plan.json', dict(screen={'gpu': screen_run.GPU}))
        rf.write_json_atomic(root / 'audit.json', dict(arm=arm, sha256=screen_run.SOURCE, gpu=screen_run.GPU,
                                                       rate=12.35, prior_cu=prior, cap_cu=cap))
        (root / 'weights').write_bytes(arm.encode())
        digest = rf.sha256_file(root / 'weights')
        identity = dict(weights_sha256=digest, budget=0, inference=inference)
        run = dict(binding, agent=identity, salt=screen_run.SALT)
        rf.write_json_atomic(path / 'run.json', run)
        with (path / records.RECORDS).open('w') as stream:
            for o in panel.openings:
                won = o.deck_index < wins
                opening = dict(deck=o.deck, seed=o.seed, stake=8, id=o.id, panel=panel.name, index=o.index)
                row = dict(run, opening=opening, compute=compute, agent_seed=harness.agent_seed(salt, o.index),
                           gpu=screen_run.GPU, won=won, ending=records.WON if won else records.LOST)
                stream.write(json.dumps(row) + '\n')
        copytree(path, root / 'avg')
        model = dict(file='weights', sha256=digest, weights=digest, records=rf.sha256_file(path / records.RECORDS))
        rf.write_json_atomic(root / 'models.json', dict(last=model, avg=model))

    arms = tmp_path / 'control', tmp_path / 'candidate'
    assert screen_run.compare(*arms, '36.86', '36.86')['decision'] == 'request_validation'
    result = screen_run.compare(*arms, '36.87', '36.87')
    assert result['decision'] == 'unresolved_cost' and result['over_arm_cap'] and not result['over_cost_gap']
    assert 'difference_pp' not in result and result['control']['cu'] == '36.87'
    assert result['control']['last']['wins'] == 600 and result['candidate']['last']['wins'] == 615


@pytest.mark.parametrize('arm, prior, cap, times', [
    ('control', '12.57', '24.29', [3255, 3256, 4121, 4976]),
    ('candidate', '0', '40', [6919, 6920, 7785, 8640]),
])
def test_saved_updates_follow_cumulative_cost(tmp_path, monkeypatch, arm, prior, cap, times):
    import json
    from decimal import Decimal
    from types import SimpleNamespace

    torch = pytest.importorskip('torch')
    pytest.importorskip('antezero_sim')
    pytest.importorskip('antezero_agent')
    pytest.importorskip('yaml')
    from jimbomind import probe, screen_run as runner
    from jimbomind.recovery import BASE, BATCH, UPDATE

    clock = SimpleNamespace(now=0)
    trainer = SimpleNamespace(dir=tmp_path, should_stop=lambda: False)

    def updates(root, arm, receipt, source, deadline):
        for i, clock.now in enumerate(times, 1):
            (tmp_path / 'ckpt.pt').touch()
            yield trainer, dict(update=BASE + i, steps=(BASE + i) * UPDATE,
                                next_seed=receipt['start'] + BATCH + i * UPDATE)

    monkeypatch.setattr(runner, 'time', SimpleNamespace(monotonic=lambda: clock.now, time=lambda: 0))
    monkeypatch.setattr(torch.cuda, 'get_device_name', lambda: runner.GPU)
    monkeypatch.setattr(runner, 'audit_source', lambda *_: {'simulator': {}})
    monkeypatch.setattr(runner.versions, 'simulator_version', lambda _: {})
    monkeypatch.setattr(runner, 'range', lambda *_: (), raising=False)  # skip the training bucket scan
    monkeypatch.setattr(probe, 'training_updates', updates)
    monkeypatch.setattr(runner, 'export', lambda *_: {})
    out = tmp_path / 'screen'
    runner.run(SimpleNamespace(arm=arm, out=out, start=3_800_000_000, stream=4_423_456, rate=12.35,
                               allocated_at=0, prior_cu=Decimal(prior), cap_cu=Decimal(cap),
                               source=None, run=None, wheel=None))
    saved = json.loads((out / 'saves.json').read_text())['kept']
    assert [s['update'] for s in saved] == [BASE + 2, BASE + 3, BASE + 4]
    assert [s['elapsed'] for s in saved] == pytest.approx([6920, 7785, 8640], abs=.14)
