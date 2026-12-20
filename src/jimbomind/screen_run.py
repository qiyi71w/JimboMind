"""Run one authorized G4 allocation. The enclosing controller enforces release, billing and archival."""
import argparse
from contextlib import suppress
from decimal import Decimal
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from . import agent, harness, live_report, records, runfiles as rf, train, versions
from .buckets import is_reserved
from .panel import load_panel
from .recovery import BASE, BATCH, SOURCE, UPDATE, Drill, Group, Limits, audit_source
from .screen import CUTOFF, MARKS, decide, milestones

GPU = 'NVIDIA RTX PRO 6000 Blackwell Server Edition'
SALT = '2bc1378409c02437a2701d439daa62d0'


def allocation(start, stream, prior, cap, rate, age):
    """Reserve a fresh pair. Clock offsets in seconds from now, including earlier charges."""
    group = Group(start, (stream,), Limits(6000, (), CUTOFF), Limits(3000, (), CUTOFF))
    # The previous reservation and its auxiliary streams are spent, including any uncertain tail.
    if start < 3_793_217_024 or group.end > 2**32 or not 3_433_457 < stream < 2**32 - 10_001:
        raise ValueError('unavailable screen reservation')
    if (rate != 12.35 or not age >= 0 or not prior.is_finite() or not cap.is_finite()
            or prior < 0 or cap <= 0 or prior + cap > 40):
        raise ValueError('allocation time or cost outside plan')
    elapsed = age + float(prior) * 3600 / rate
    remaining = float(cap) * 3600 / rate - age - 300  # transfer and release
    if elapsed >= MARKS[0] - 300 or remaining < CUTOFF - elapsed + 500:
        raise ValueError('insufficient time for training and evaluation')
    return group, elapsed, remaining


def export(directory, arm, saves):
    """Preserve the full mirrors. Strip the training-only head before averaging or evaluating."""
    import torch
    updates = []
    (directory / rf.KEPT_DIR).mkdir()
    for row in saves:
        path = directory / row['file']
        if rf.sha256_file(path) != row['sha256']:
            raise ValueError('damaged screen checkpoint')
        ck = torch.load(path, map_location='cpu', weights_only=True)
        if any(ck['state'][k] != row[k] for k in ('update', 'steps', 'next_seed', 'games')):
            raise ValueError('checkpoint counters disagree')
        model = ck['model']
        extra = {k for k in model if k.startswith('clear.')}
        if extra != ({'clear.weight', 'clear.bias'} if arm == 'candidate' else set()):
            raise ValueError('wrong auxiliary head')
        for k in extra:
            del model[k]
        u = row['update']
        updates.append(u)
        out = directory / rf.kept_name(u)
        torch.save(dict(config=ck['config'], model=model), out)
        rf.append_jsonl(directory / rf.CHECKPOINTS, dict(update=u, sha256=rf.sha256_file(out)))
    avg = train.average_checkpoints(directory, updates, u)
    return dict(last=dict(file=rf.kept_name(u), sha256=rf.sha256_file(out)), avg=avg)


def _continue(book, group, arm, source, origin):
    from .probe import training_updates

    root = book.directory
    elapsed = time.monotonic() - origin
    if not 0 <= elapsed < MARKS[0] - 300:
        raise ValueError('insufficient time for startup')
    receipt = book._reserve('screen', arm, SOURCE, getattr(group, arm).updates, CUTOFF)
    kept = []
    log = root / 'updates.jsonl'

    trainer = None

    def stopped():
        return (root / rf.STOP).exists() or trainer.should_stop()

    def times():
        nonlocal trainer
        for i, (trainer, row) in enumerate(training_updates(root, arm, receipt, source, origin + CUTOFF), 1):
            cursor = group.start + BATCH + UPDATE * i
            if (row['update'] != BASE + i or row['steps'] != (BASE + i) * UPDATE
                    or row['next_seed'] != cursor or cursor > receipt['upper']):
                raise ValueError('screen continuity lost')
            row['elapsed'] = time.monotonic() - origin
            rf.append_jsonl(log, row)
            if stopped():
                raise SystemExit(rf.EXIT_STOPPED)
            yield row['elapsed']

    for index in milestones(times()):
        rows = rf.read_jsonl(log)
        if len(rows) != index + 1:
            raise ValueError('incomplete training log')
        row = rows[-1]
        mirror = root / f"mirror-{row['update']}.pt"
        # Run.save atomically replaces ckpt.pt; its previous inode remains pinned.
        mirror.hardlink_to(trainer.dir / 'ckpt.pt')
        kept.append(dict(row, file=mirror.name))
    if book.report('screen', arm)['segments'] != [receipt]:
        raise ValueError('changed reservation')
    rf.write_json_atomic(root / 'saves.json', dict(kept=kept, used=[group.start, kept[-1]['next_seed']]))
    return export(root, arm, kept), stopped


def _evaluate(cmd, deadline, stopped):
    if stopped() or time.monotonic() >= deadline:
        raise SystemExit(rf.EXIT_STOPPED)
    proc = subprocess.Popen(cmd, start_new_session=True)
    try:
        while proc.poll() is None:
            remaining = deadline - time.monotonic()
            if stopped() or remaining <= 0:
                raise SystemExit(rf.EXIT_STOPPED)
            time.sleep(min(1, remaining))
        if proc.returncode:
            raise subprocess.CalledProcessError(proc.returncode, cmd)
    except BaseException:
        # Let the harness reap its workers, then stop any surviving group members.
        with suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGTERM)
        with suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=10)
        with suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
        raise


def run(args):
    import antezero_sim
    import torch

    now = time.monotonic()
    group, elapsed, remaining = allocation(args.start, args.stream, args.prior_cu, args.cap_cu, args.rate,
                                           time.time() - args.allocated_at)
    deadline = now + remaining
    book = Drill(args.out, {'screen': group})
    audit = audit_source(args.source, args.run, args.wheel)
    if (torch.cuda.get_device_name() != GPU or versions.simulator_version(args.wheel) != audit['simulator']
            or any(is_reserved(antezero_sim.balatro_seed_from_index(i)) for i in range(group.start, group.end))):
        raise ValueError('wrong GPU, simulator or training bucket')
    book._write('audit.json', dict(audit, arm=args.arm, gpu=GPU, rate=args.rate, allocated_at=args.allocated_at,
                                   prior_cu=str(args.prior_cu), cap_cu=str(args.cap_cu), marks=MARKS,
                                   checked=group.end - group.start, torch=str(torch.__version__)))
    models, stopped = _continue(book, group, args.arm, args.source, now - elapsed)
    torch.cuda.empty_cache()
    for name, info in models.items():
        path = args.out / info['file']
        if rf.sha256_file(path) != info['sha256']:
            raise ValueError('damaged evaluation weights')
        info['weights'] = agent.weights_sha256(torch.load(path, map_location='cpu', weights_only=True)['model'])
        cmd = [sys.executable, '-m', 'jimbomind.cli', 'eval', '--sim-wheel', str(args.wheel), '--checkpoint',
               str(path), '--out', str(args.out / name), '--salt', SALT, '--device', 'cuda', '--autocast', 'none',
               '--batch', '256', '--workers', '4', '--reorder-mask']
        start = time.monotonic()
        remaining = deadline - start
        if remaining < (500 if name == 'last' else 250):
            raise ValueError('insufficient evaluation budget')
        _evaluate(cmd, deadline, stopped)
        info['seconds'] = time.monotonic() - start
        info['records'] = rf.sha256_file(args.out / name / records.RECORDS)
        book._write('models.json', models)


def compare(control, candidate, control_cu, candidate_cu):
    """Recompute after checking the allocation records, mirrors and settled bills against the plan."""
    panel = load_panel()
    version = dict(simulator='antezero', source=versions.FORK_REPO, commit=versions.FORK_COMMIT,
                   fork=True, wheel_sha256=versions.ADMITTED_WHEEL_SHA256)
    identities = []
    arms = []
    plans = []
    caps = []
    for arm, root in [('control', Path(control)), ('candidate', Path(candidate))]:
        audit = json.loads((root / 'audit.json').read_text())
        plans.append(json.loads((root / 'plan.json').read_text())['screen'])
        caps.append(Decimal(audit['prior_cu']) + Decimal(audit['cap_cu']))
        if (audit['arm'], audit['sha256'], audit['gpu'], audit['rate']) != (arm, SOURCE, GPU, 12.35):
            raise ValueError('wrong screen arm')
        models = json.loads((root / 'models.json').read_text())
        outcomes = {}
        for name in ('last', 'avg'):
            info = models[name]
            if rf.sha256_file(root / info['file']) != info['sha256']:
                raise ValueError('damaged evaluation weights')
            if rf.sha256_file(root / name / records.RECORDS) != info['records']:
                raise ValueError('damaged evaluation records')
            meta, rows = live_report._read(root / name, panel, version)
            identity = dict(meta['agent'])
            if (identity.pop('weights_sha256') != info['weights'] or meta['salt'] != SALT or identity['budget']
                    or identity['inference'] != dict(policy=agent.PURE_MODEL, autocast='none', tf32=False, aids=[])):
                raise ValueError('wrong weights or inference')
            identities.append(identity)
            for o in panel.openings:
                row = rows[o.id]
                if (row['gpu'] != GPU or row['agent_seed'] != harness.agent_seed(bytes.fromhex(SALT), o.index)
                        or row['ending'] not in (*records.NATURAL, records.ENV_FAULT, records.AGENT_FAULT)
                        or row['won'] != (row['ending'] == records.WON)):
                    raise ValueError('inconsistent paired outcome')
            outcomes[name] = {k: row['won'] for k, row in rows.items()}
        arms.append(outcomes)
    if plans[0] != plans[1]:
        raise ValueError('different screen reservations')
    if any(identity != identities[0] for identity in identities):
        raise ValueError('different evaluation identities')
    return decide(*arms, control_cu, candidate_cu, caps=caps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('source', 'run', 'wheel', 'out'):
        parser.add_argument(f'--{key}', type=Path, required=True)
    parser.add_argument('--arm', choices=('control', 'candidate'), required=True)
    parser.add_argument('--allocated-at', type=float, required=True)
    parser.add_argument('--rate', type=float, required=True)
    parser.add_argument('--start', type=int, required=True)
    parser.add_argument('--stream', type=int, required=True)
    parser.add_argument('--prior-cu', type=Decimal, required=True)
    parser.add_argument('--cap-cu', type=Decimal, required=True)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
