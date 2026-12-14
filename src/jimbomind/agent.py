"""The pure-model agent process: an AnteZero 4475dad checkpoint playing greedily, one network forward per decision.

    python -m jimbomind.agent --checkpoint runs/100/ckpt.pt [--device auto|cpu|cuda] [--autocast auto|bf16|none]

It reads visible states, observations and legal actions on stdin and answers actions on stdout (`jimbomind.protocol`).
Like AnteZero's own greedy evaluation it takes the most likely legal action and, pick by pick, the most likely cards,
under bfloat16 autocast on CUDA. Its one forward per decision goes through the shared-network primitive, where each
decision's first sample is free: its budget is 0. It draws no random numbers, so the per-game agent seeds go unused.
"""
import argparse
import hashlib
import json
from importlib import metadata

import numpy as np

from . import budget, protocol


def weights_sha256(state_dict) -> str:
    """SHA-256 over the network's tensors: name, dtype, shape and bytes of each, in name order."""
    import torch

    h = hashlib.sha256()
    for k in sorted(state_dict):
        t = state_dict[k].detach().cpu().contiguous()
        h.update(f"{k}|{t.dtype}|{tuple(t.shape)}|".encode())
        h.update(t.view(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def antezero_agent_source():
    """Where the installed antezero-agent package came from (its PEP 610 direct_url), or None."""
    try:
        raw = metadata.distribution("antezero-agent").read_text("direct_url.json")
    except metadata.PackageNotFoundError:
        return None
    if not raw:
        return None
    d = json.loads(raw)
    vcs = d.get("vcs_info", {})
    return {"url": d.get("url"), "commit": vcs.get("commit_id"), "subdirectory": d.get("subdirectory")}


class GreedyPolicy:
    def __init__(self, checkpoint, device="auto", autocast="auto"):
        import torch
        import antezero_sim
        from antezero_agent import models

        self.torch = torch
        self.dev = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device)
        if autocast == "auto":
            autocast = "bf16" if self.dev.type == "cuda" else "none"
        if autocast == "bf16" and self.dev.type != "cuda":
            raise SystemExit("bf16 autocast needs a CUDA device")
        self.amp = autocast == "bf16"
        if self.dev.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
        groups, _ = antezero_sim.balatro_obs_layout()
        self.model, mc = models.load(checkpoint, groups, self.dev)
        self.model.eval()
        self._identity = {
            "agent": {
                "kind": "antezero-4475dad-greedy",
                "weights_sha256": weights_sha256(self.model.state_dict()),
                "model_config": {k: list(v) if isinstance(v, tuple) else v for k, v in mc.items()},
                "inference": {"policy": "pure_model_greedy", "autocast": autocast,
                              "tf32": self.dev.type == "cuda", "aids": []},
                "budget": 0,
                "conversion_factor": budget.CONVERSION,
                "code": {"antezero_agent": antezero_agent_source()},
            },
            "device": torch.cuda.get_device_name(self.dev) if self.dev.type == "cuda" else "cpu",
        }

    def identity(self):
        return self._identity

    def begin(self, slot, agent_seed):
        """Greedy play draws no random numbers: nothing to seed."""

    def act(self, slots, obs, sel, mask, specs, hctx, visible, prims):
        out = prims.forward(slots, self._forward, obs, sel, mask, specs, hctx)
        if out.shape[1] != 1 + protocol.MAX_PICKS:
            raise RuntimeError(f"the network picked {out.shape[1] - 1} cards per action, expected {protocol.MAX_PICKS}")
        return out

    def _forward(self, obs, sel, mask, specs, hctx):
        torch, dev = self.torch, self.dev
        with torch.inference_mode():
            x = torch.cat([torch.from_numpy(obs), torch.from_numpy(sel)], 1).to(dev)
            m = torch.from_numpy(mask.view(bool)).to(dev)
            spec_t = torch.from_numpy(specs).to(dev).long()
            hctx_t = torch.from_numpy(hctx).to(dev)
            a, _, _, pk, _, _ = self.model.act(x, m, spec_t, hctx_t, hctx, amp=self.amp,
                                               pick_fn=self.model.pick_cards, greedy=True)
            return torch.cat([a[:, None], pk], 1).cpu().numpy().astype(np.int32)


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m jimbomind.agent", description=__doc__.split("\n\n")[0])
    p.add_argument("--checkpoint", required=True, help="AnteZero 4475dad ckpt.pt / model.pt, or a run directory")
    p.add_argument("--device", default="auto")
    p.add_argument("--autocast", default="auto", choices=["auto", "bf16", "none"])
    a = p.parse_args(argv)
    protocol.serve(GreedyPolicy(a.checkpoint, a.device, a.autocast))


if __name__ == "__main__":
    main()
