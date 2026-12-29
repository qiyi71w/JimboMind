"""Learning the in-round estimate: whether a blind gets cleared from what a move left behind. The network runs in the
native module; here it is fitted to blinds the in-round player played."""

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

import jimbomind_native as J
from jimbomind.own.net import check_inputs


def flat(net: nn.Sequential) -> np.ndarray:
    """The weights as the native module takes them: layer by layer, each input's weights in turn, then the biases."""
    parts = []
    for m in net:
        if isinstance(m, nn.Linear):
            parts += [m.weight.detach().T.reshape(-1), m.bias.detach()]
    return torch.cat(parts).float().cpu().numpy()


def network(weights: np.ndarray | None, device: torch.device) -> nn.Sequential:
    a, b = J.HIDDEN
    net = nn.Sequential(nn.Linear(J.FEATURES, a), nn.ReLU(), nn.Linear(a, b), nn.ReLU(), nn.Linear(b, 2)).to(device)
    if weights is None:
        return net
    left = torch.from_numpy(weights).to(device)
    with torch.no_grad():
        for m in net:
            if isinstance(m, nn.Linear):
                n = m.weight.numel()
                m.weight.copy_(left[:n].view(m.in_features, m.out_features).T)
                m.bias.copy_(left[n : n + m.out_features])
                left = left[n + m.out_features :]
    assert len(left) == 0
    return net


def save(path: Path, weights: np.ndarray) -> None:
    np.savez(path, w=weights, inputs=J.INPUTS)


def load(path: Path) -> np.ndarray:
    """The weights `save` kept, if they were learned on what this engine tells."""
    with np.load(path) as kept:
        check_inputs(path, int(kept["inputs"]) if "inputs" in kept else None)
        return kept["w"]


class Learner:
    """Fits the estimate to the last `keep` batches of played blinds: the log-odds to clear one, and the hands left."""

    def __init__(self, weights: np.ndarray | None, device: torch.device, keep: int) -> None:
        self.device, self.keep = device, keep
        self.net = network(weights, device)
        self.opt = torch.optim.AdamW(self.net.parameters(), weight_decay=1e-4)
        self.kept: list[tuple[Tensor, Tensor, Tensor]] = []

    def add(self, x: np.ndarray, cleared: np.ndarray, hands: np.ndarray) -> None:
        if len(x):
            put = lambda v: torch.from_numpy(v).to(self.device)
            self.kept.append((put(x).half(), put(cleared).float(), put(hands).float()))
            self.kept = self.kept[-self.keep :]

    def practise(self, blinds: "J.Blinds", n: int, seed: int, first: int = 0, explore: float = 0.15) -> float:
        """Plays `n` of the `blinds` to learn from and returns the share cleared."""
        r = blinds.play(self.weights(), n, seed, first=first, explore=explore, rows=True)
        self.add(r["x"], r["cleared"][r["blind"]], r["hands"][r["blind"]])
        return float(r["cleared"].mean())

    def fit(self, steps: int, lr: float, batch: int = 16384) -> float:
        """Takes `steps` steps and returns the mean loss of the clear chance, in nats."""
        for g in self.opt.param_groups:
            g["lr"] = lr
        x, y, h = (torch.cat([k[i] for k in self.kept]) for i in range(3))
        total = torch.zeros((), device=self.device)
        for _ in range(steps):
            i = torch.randint(len(x), (batch,), device=self.device)
            out = self.net(x[i].float())
            loss = F.binary_cross_entropy_with_logits(out[:, 0], y[i])
            self.opt.zero_grad(set_to_none=True)
            (loss + 0.05 * F.mse_loss(out[:, 1], h[i])).backward()
            self.opt.step()
            total += loss.detach()
        return float(total) / steps

    def weights(self) -> np.ndarray:
        return flat(self.net)


def main() -> None:
    p = argparse.ArgumentParser(description="Learns the in-round estimate from the player's own play of made-up blinds.")
    p.add_argument("out", type=Path)
    p.add_argument("--rounds", type=int, default=40)
    p.add_argument("--start", type=Path)
    p.add_argument("--blinds", type=int, default=60000, help="blinds played per round")
    args = p.parse_args()
    learner = Learner(load(args.start) if args.start else None, torch.device("cuda"), keep=8)
    made, test = J.Blinds(), J.Blinds()
    test.synthesize(20000, 1 << 62)
    for k in range(args.rounds):
        if k % 5 == 0:
            made.clear()
            made.synthesize(40000, (1 << 61) + k * 40000)
        cleared = learner.practise(made, args.blinds, 7000 + k, k * args.blinds, 0.15 if args.start or k else 1.0)
        loss = learner.fit(400, 1e-3 * (0.5 + 0.5 * math.cos(math.pi * k / args.rounds)) + 3e-5)
        if k % 5 == 4 or k == args.rounds - 1:
            t = test.play(learner.weights(), len(test), 5)["cleared"]
            print(f"{k + 1:3d}  practice {100 * cleared:.2f}  test {100 * t.mean():.2f} ±{100 * t.std() / len(t) ** 0.5:.2f}"
                  f"  loss {loss:.4f}", flush=True)
            save(args.out, learner.weights())


if __name__ == "__main__":
    main()
