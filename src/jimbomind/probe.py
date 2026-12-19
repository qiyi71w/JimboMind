"""Controlled process interruptions on one GPU. The enclosing session owns billing and archival."""
import argparse
import math
import multiprocessing
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from antezero_agent import models
from antezero_agent.algorithms import Collector, PPO
from antezero_agent.checkpoint import Run
from antezero_agent.config import parse
from antezero_agent.curriculum import Curriculum
from antezero_agent.env import make_vec_env
from antezero_agent.logging import Trackers

from . import runfiles as rf
from .buckets import is_reserved
from .clear_head import Recompute
from .recovery import BASE, BATCH, SOURCE, UPDATE, Drill, Group, Limits, audit_source
from .versions import simulator_version

POOL = 1.0000000000010001e-5
LR = 1.8299416213424463e-5
FACTOR = 0.36598832426848926


class ClearPPO(PPO):
    def attach(self, seed):
        # Extend Adam only after loading the old groups. Keep the policy's evaluation inputs unchanged.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            head = torch.nn.Linear(self.cfg.d_model, 1).to(self.dev)
        self.opt.opts[-1].add_param_group({'params': list(head.parameters()), 'lr': LR})
        self.aux = Recompute(self.cfg, self.model, head, seed + 1)
        self.model.clear = head  # include it in clipping and full continuation checkpoints

    def _minibatch(self, *args):
        metrics = super()._minibatch(*args)
        self.aux.backward(self)
        return metrics


class ClearTrackers(Trackers):
    def after_step(self, r, info, ok, fresh):
        super().after_step(r, info, ok, fresh)
        self.games_cache.observe(info['ante'], info['blinds'], info['terminated'], info['truncated'])


def restore(directory, arm, receipt, checkpoint, device):
    """Load and compare all persisted state before the first reset, including on a rewind."""
    if rf.sha256_file(checkpoint) != receipt['sha256']:
        raise ValueError('damaged input mirror')
    seed = receipt['stream']
    cfg = parse(['configs/baseline_1024x64.yaml', f'name={arm}-{receipt["segment"]}', f'out_dir={directory}',
                 'wandb=', 'resume=True', 'reorder_mask=True', 'keep_ckpt_every=0', f'seed={seed}',
                 'kl_step=0.0', f'start_frac={POOL}', f'start_frac_end={POOL}'])
    if (cfg.num_envs, cfg.num_steps, cfg.epochs, cfg.minibatch_size, cfg.lr_schedule, cfg.target_kl,
            cfg.start_frac_anneal_updates, cfg.start_reseed) != (BATCH, 64, 1, 4096, 'exp', .0012, BASE, True):
        raise ValueError('changed baseline recipe')
    run = Run(cfg)
    shutil.copyfile(checkpoint, run.dir / 'ckpt.pt')
    if rf.sha256_file(run.dir / 'ckpt.pt') != receipt['sha256']:
        raise ValueError('failed to stage mirror')
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    env = make_vec_env(cfg)
    net = models.build(cfg, env.groups, device)
    candidate = arm == 'candidate'
    algo = (ClearPPO if candidate else PPO)(cfg, net, device)
    source = receipt['sha256'] == SOURCE
    # CPU torch seeds use the low 32 bits. Reserve two substreams inside each 100,000 block.
    head_seed = seed + 10_000
    if candidate and not source:
        algo.attach(head_seed)
    state, saved = run.resume(net, algo, env, device)
    plan = Curriculum(cfg, env, state.update, saved)
    tally = (ClearTrackers if candidate else Trackers)(cfg, env, run.dir, saved)
    actual = state.to_dict(algo.state_dict(), env.next_seed)
    if (actual != saved['state'] or any(actual[k] != receipt[k] for k in ('update', 'steps', 'next_seed'))
            or plan.combos.state() != saved['combos'] or tally.completion.state() != saved['completion']
            or plan.starts.frac != POOL or actual['kl_ctl']['m'] != FACTOR):
        raise ValueError('incomplete state restoration')
    torch.testing.assert_close(net.model.state_dict(), saved['model'], rtol=0, atol=0)
    for actual_opt, old in zip(algo.opt.state_dict(), saved['opt'], strict=True):
        if actual_opt['param_groups'] != old['param_groups']:
            raise ValueError('optimizer groups changed')
        torch.testing.assert_close(actual_opt['state'], old['state'], rtol=0, atol=0, check_device=False)
    if candidate:
        if source:
            algo.attach(head_seed)
        tally.games_cache = algo.aux.games
    run.save_config()
    rf.write_json_atomic(run.dir / 'restored.json', dict(receipt=receipt, state=actual, code=run.code,
                         tensors=len(saved['model']), slots=[len(o['state']) for o in saved['opt']],
                         completion=len(saved['completion'][8]), curriculum={k: len(v) for k, v in saved['combos'].items()}))
    env.next_seed = receipt['start']
    return run, env, net, algo, state, plan, tally


def training_updates(directory, arm, receipt, checkpoint, deadline):
    """Yield each checked full save before the trainer can replace it on the next update."""
    dev = torch.device('cuda')
    run, env, net, algo, state, plan, tally = restore(directory, arm, receipt, checkpoint, dev)
    cfg = run.cfg
    plan.start()
    collector = Collector(cfg, env, net, dev, plan, tally, run.dir)
    if run.should_stop() or (directory / rf.STOP).exists():
        raise SystemExit(rf.EXIT_STOPPED)
    if time.monotonic() >= deadline or env.next_seed + BATCH + UPDATE > receipt['upper']:
        raise ValueError('no reset allowance')
    first = collector.reset(state)
    if cfg.compile:
        net.probe(first, collector.amp, algo.opt, greedy=False)
    algo.setup(first[0].shape[1], env.n_actions, collector.amp)
    n = receipt['segment']
    while env.next_seed < receipt['upper']:
        if run.should_stop() or (directory / rf.STOP).exists():
            raise SystemExit(rf.EXIT_STOPPED)
        start = time.monotonic()
        if start >= deadline or env.next_seed + UPDATE > receipt['upper']:
            raise ValueError('segment exhausted')
        plan.set_update(state.update)
        algo.begin_update(state)
        rates = [g['lr'] for g in algo.opt.param_groups]
        if any(rate != LR for rate in rates) or plan.starts.frac != POOL:
            raise ValueError('schedule drift')
        roll = collector.collect(algo.buffer, state)
        state.advance(UPDATE, roll)
        if arm == 'candidate':
            algo.aux.prepare(algo.buffer)
        metrics = algo.update(collector.last_x, state)
        torch.cuda.synchronize()
        elapsed = time.monotonic() - start
        ctl = algo.state_dict()['kl_ctl']
        if ctl['m'] != FACTOR or not math.isfinite(ctl['ema']) or not math.isfinite(metrics['kl']):
            raise ValueError('controller drift')
        run.save(state, net, algo, env, plan, tally)
        path = run.dir / 'ckpt.pt'
        digest = rf.sha256_file(path)
        record = dict(arm=arm, segment=n, stream=receipt['stream'], update=state.update, steps=state.steps,
                      next_seed=env.next_seed, games=state.games, rates=rates, kl_ctl=ctl, pool=plan.starts.frac,
                      seconds=elapsed, with_save_s=time.monotonic() - start, peak=torch.cuda.max_memory_allocated(),
                      aux=algo.aux.stats if arm == 'candidate' else None, sha256=digest)
        yield run, record


def _train(directory, arm, receipt, checkpoint, deadline):
    n = receipt['segment']
    for run, record in training_updates(directory, arm, receipt, checkpoint, deadline):
        source = run.dir / 'ckpt.pt'
        path = directory / f'{arm}-{n}-{record["update"]}.pt'
        start = time.monotonic()
        shutil.copyfile(source, path)
        record['with_save_s'] += time.monotonic() - start
        record['file'] = path.name
        rf.append_jsonl(source.parent / 'updates.jsonl', record)
    if n == 1:
        os._exit(75)  # lost trainer; controller retains the penultimate mirror


class Probe(Drill):
    def arm(self, arm, source, seconds):
        mirror, path = SOURCE, source
        for n, updates in enumerate((8, 2, 2)):
            spent = self.report('probe', arm)['spent']
            allowed = seconds - spent
            # G4 startup and update estimates, with the same margin as the session quote.
            quote = math.ceil((136 + 2 * updates) * 1.25)
            if allowed < quote:
                raise ValueError('insufficient budget')
            receipt = self._reserve('probe', arm, mirror, updates, quote)
            start = time.monotonic()
            worker = multiprocessing.get_context('spawn').Process(
                target=_train, args=(self.directory, arm, receipt, path, start + allowed))
            worker.start()
            worker.join(max(0, allowed - (time.monotonic() - start)))
            if worker.is_alive():
                worker.kill()
                worker.join()
            rows = rf.read_jsonl(self.directory / f'{arm}-{n}' / 'updates.jsonl')
            charge = math.ceil(time.monotonic() - start)
            try:
                if worker.exitcode != (75 if n == 1 else 0) or len(rows) != updates:
                    raise RuntimeError('unsettled trainer interruption')
                self._settle('probe', arm, rows, n == 1, charge)
            except (RuntimeError, ValueError, KeyError, OSError) as exc:
                self._write(f'{arm}-failure.json', dict(charge=charge, exitcode=worker.exitcode, rows=rows,
                                                        receipt=receipt, error=str(exc)))
                raise
            chosen = rows[-2 if n == 1 else -1]
            mirror, path = chosen['sha256'], self.directory / chosen['file']
        # Ask for another real reservation. There must be no remaining restart.
        try:
            self._reserve('probe', arm, mirror, 1, 1)
        except ValueError as exc:
            if str(exc) not in ('restart limit', 'insufficient budget'):
                raise
            self._write(f'{arm}-stop.json', dict(reason=str(exc), mirror=mirror))
        else:
            raise RuntimeError('unexpected additional reservation')


def main():
    import antezero_sim
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('source', 'run', 'wheel', 'out'):
        parser.add_argument(f'--{key}', type=Path, required=True)
    for key in ('start', 'stream', 'seconds'):
        parser.add_argument(f'--{key}', type=int, required=True)
    args = parser.parse_args()
    limits = Limits(11, (0, UPDATE), args.seconds)
    group = Group(args.start, tuple(args.stream + i * 100_000 for i in range(3)), limits, limits)
    probe = Probe(args.out, {'probe': group})
    version = simulator_version(args.wheel)
    audit = audit_source(args.source, args.run, args.wheel)
    if version != audit['simulator'] or any(is_reserved(antezero_sim.balatro_seed_from_index(i))
                                            for i in range(group.start, group.end)):
        raise ValueError('unverified simulator or training bucket')
    probe._write('audit.json', dict(audit, checked=group.end - group.start, gpu=torch.cuda.get_device_name(),
                                    torch=str(torch.__version__), cuda=torch.version.cuda))
    for arm in ('control', 'candidate'):
        probe.arm(arm, args.source, args.seconds)


if __name__ == '__main__':
    main()
