"""Training-only clear probability, using the pinned PPO collector's visible input buffer."""
import copy
import time

import numpy as np
import torch
from torch import nn

from .judge import WIN_ANTE


class Episodes:
    """Keep only pre-decision rows, never a view into a reused rollout or an entire batch."""
    def __init__(self, size):
        self.pending = [[] for _ in range(size)]
        self.endless = np.zeros(size, bool)
        self.previous = np.zeros(size, int)  # fresh starts and the human pool both start below ante 8
        self.events = []

    def observe(self, ante, blinds, terminated, truncated):
        won = (self.previous == WIN_ANTE) & (ante == WIN_ANTE + 1) & (blinds > 0)
        done = (terminated != 0) | (truncated != 0)
        self.events.append((won, terminated != 0, done))
        self.previous = np.where(done, 0, ante)

    @property
    def pending_rows(self):
        return sum(len(chunk) for game in self.pending for chunk in game)

    def finish(self, inputs):
        """Drain one rollout. Unresolved timeouts and interrupted runs supply no targets."""
        if len(self.events) != len(inputs):
            raise ValueError('misaligned visible inputs')
        first = np.zeros(len(self.pending), int)
        decided = []
        for t, (won, lost, done) in enumerate(self.events, 1):
            for i in np.flatnonzero(won | done):
                if not self.endless[i] and (won[i] or lost[i]):
                    chunks = self.pending[i] + [inputs[first[i]:t, i]]
                    decided.append((torch.cat(chunks), bool(won[i])))
                self.pending[i].clear()
                self.endless[i] = not done[i]
                first[i] = t
        for i in np.flatnonzero(~self.endless & (first < len(inputs))):
            self.pending[i].append(inputs[first[i]:, i].clone())
        self.events.clear()
        return decided


def readout(model, head):
    """Reuse Policy's shared readout and length bucketing, not its compiled bound methods.

    The shallow view shares every encoder parameter. Only its output slot changes; the
    original value distribution and evaluation forward remain untouched.
    """
    view = copy.copy(model)
    view._modules = model._modules.copy()
    view.v, view.v_shape, view.rows_fn = head, (), None
    return view


def auxiliary_backward(view, x, labels, weights, chunk, amp):
    for i in range(0, len(x), chunk):
        part = slice(i, i + chunk)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
            _, logits = view(x[part])
        loss = nn.functional.binary_cross_entropy_with_logits(logits.float(), labels[part], reduction='none')
        (0.1 * (loss * weights[part]).sum()).backward()


class Recompute:
    """One independently shuffled pass over all decisions resolved in this PPO update."""
    def __init__(self, cfg, model, head, seed):
        self.view = readout(model, head)
        self.games = Episodes(cfg.num_envs)
        self.rng = torch.Generator().manual_seed(seed)
        self.batches = cfg.num_envs * cfg.num_steps // cfg.minibatch_size

    def prepare(self, buffer):
        if buffer.x.is_cuda:
            torch.cuda.synchronize()
        start = time.perf_counter()
        inputs = buffer.x.cpu()
        ready = self.games.finish(inputs)
        self.index = 0
        self.parts = []
        if ready:
            x = torch.cat([rows for rows, _ in ready])
            labels = torch.cat([torch.full((len(rows),), float(won)) for rows, won in ready])
            # Averaged over the original optimizer steps, each game has unit relative mass.
            weights = torch.cat([torch.full((len(rows),), self.batches / (len(ready) * len(rows)))
                                 for rows, _ in ready])
            self.parts = torch.randperm(len(x), generator=self.rng).tensor_split(self.batches)
            self.data = x, labels, weights
        else:
            self.data = None
        rows = sum(len(x) for x, _ in ready)
        self.stats = dict(games=len(ready), wins=sum(won for _, won in ready), rows=rows,
                          cache_bytes=(self.games.pending_rows + rows) * inputs.shape[-1] * inputs.element_size(),
                          cache_s=time.perf_counter() - start, recompute_s=0.)
        self.view.train()

    def backward(self, algo):
        if not self.parts:
            return
        if algo.dev.type == 'cuda':
            torch.cuda.synchronize()
        start = time.perf_counter()
        indices = self.parts[self.index]
        if len(indices):
            x, y, weights = (a[indices].to(algo.dev) for a in self.data)
            auxiliary_backward(self.view, x, y, weights, algo.cfg.microbatch_size, algo.amp)
            if algo.dev.type == 'cuda':
                torch.cuda.synchronize()
        self.stats['recompute_s'] += time.perf_counter() - start
        self.index += 1
