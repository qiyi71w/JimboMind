"""The agent process: an AnteZero 4475dad checkpoint, as the pure model or with inference aids.

    python -m jimbomind.agent --checkpoint runs/100/ckpt.pt [--device auto|cpu|cuda] [--autocast auto|bf16|none]
                              [--inference CONFIG_JSON]

It reads visible states, observations and legal actions on stdin and answers actions on stdout (`jimbomind.protocol`).
The pure model, like AnteZero's own greedy evaluation, takes the most likely legal action and, pick by pick, the most
likely cards. Evaluation defaults to FP32; CUDA also supports explicit BF16 autocast. The shared-network
primitive counts one free forward per decision: its budget is 0. It draws no random numbers, so the per-game
agent seeds go unused.

With `--inference` (a configuration as JSON text, `jimbomind.inference`) the agent is the pure model plus inference
aids (`jimbomind.search`) within the configuration's per-game budget. At each game's BEGIN it makes the game's
`skeleton.History` and seeds the game's random numbers from the BEGIN's agent seed, both anew. Each decision takes
the pure model's forward first; then, in the decision's block of the counting primitives, the agent records the
visible state in the History, the allocation gives the decision its allowance, and the aids spend it through the
primitives; a decision whose game has no budget left, or whose aid a primitive refuses, keeps the greedy action. The
aids in a request advance together (`search.serve`). Each round's logical batch can span several CUDA forwards.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from . import budget, inference, protocol, search, skeleton, visible

# The C4 inference policy of the pure model, the one agent that draws no random numbers.
PURE_MODEL = "pure_model_greedy"

# CUDA kernels can round differently with either the batch size or the longest packed sequence. Group by
# the policy's own token count; keep full evaluation batches for common states and bound memory for long ones.
_TOKEN_BLOCK = 48
_BATCH = 256
_LONG_BATCH = 16


def weights_sha256(state_dict) -> str:
    """SHA-256 over the network's tensors: name, dtype, shape and bytes of each, in name order."""
    import torch

    h = hashlib.sha256()
    for k in sorted(state_dict):
        t = state_dict[k].detach().cpu().contiguous()
        h.update(f"{k}|{t.dtype}|{tuple(t.shape)}|".encode())
        h.update(t.view(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def implementation():
    """Bind the policy and its dependencies by content, not the machine-specific installation URL."""
    import antezero_agent

    def digest(files):
        h = hashlib.sha256()
        for name, path in files:
            h.update(name.encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest())
        return h.hexdigest()

    root = Path(__file__).parent
    external = Path(antezero_agent.__file__).parent
    modules = ("agent", "budget", "inference", "protocol", "search", "skeleton", "visible")
    return {"jimbomind_sha256": digest((m, root / f"{m}.py") for m in modules),
            "antezero_agent_sha256": digest((p.relative_to(external).as_posix(), p)
                                            for p in sorted(external.rglob("*.py")))}


class GreedyPolicy:
    """The pure model."""

    def __init__(self, checkpoint, device="auto", autocast="auto"):
        import torch
        import antezero_sim
        from antezero_agent import models
        from antezero_agent.models import hand_select

        self.torch, self.hand_select = torch, hand_select
        self.dev = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device)
        if autocast == "auto":
            autocast = "none"
        if autocast == "bf16" and self.dev.type != "cuda":
            raise SystemExit("bf16 autocast needs a CUDA device")
        self.amp = autocast == "bf16"
        if self.dev.type == "cuda":
            # Disabling autocast alone still permits reduced-precision float32 matrix products.
            torch.backends.cuda.matmul.allow_tf32 = self.amp
            torch.backends.cudnn.allow_tf32 = self.amp
        groups, _ = antezero_sim.balatro_obs_layout()
        self.model, mc = models.load(checkpoint, groups, self.dev)
        self.model.eval()
        if self.dev.type == "cuda":
            self.model.len_round = _TOKEN_BLOCK
        self._identity = {
            "agent": {
                "kind": "antezero-4475dad-greedy",
                "weights_sha256": weights_sha256(self.model.state_dict()),
                "model_config": {k: list(v) if isinstance(v, tuple) else v for k, v in mc.items()},
                "inference": {"policy": PURE_MODEL, "autocast": autocast,
                              "tf32": self.amp, "aids": []},
                "budget": 0,
                "conversion_factor": budget.CONVERSION,
                "code": implementation(),
            },
            "device": torch.cuda.get_device_name(self.dev) if self.dev.type == "cuda" else "cpu",
        }

    def identity(self):
        return self._identity

    def begin(self, slot, agent_seed):
        """Greedy play draws no random numbers: nothing to seed."""

    def act(self, slots, obs, sel, mask, specs, hctx, visible, prims):
        return self._checked(prims.forward(slots, self.forward, obs, sel, mask, specs, hctx)[0])

    @staticmethod
    def _checked(out):
        if out.shape[1] != 1 + protocol.MAX_PICKS:
            raise RuntimeError(f"the network picked {out.shape[1] - 1} cards per action, expected {protocol.MAX_PICKS}")
        return out

    def forward(self, obs, sel, mask, specs, hctx, actions=None):
        """A forward of the shared network over decisions' rows, as AnteZero's greedy `Policy.act`: (action rows int32
        [n, 1 + MAX_PICKS]: the most likely legal action, or `actions[k]` where it is not -1, with its most likely
        cards pick by pick; log-probabilities float32 [n, actions] of the legal actions; values float32 [n])."""
        if self.dev.type != "cuda":
            return self._forward(obs, sel, mask, specs, hctx, actions)

        # The model counts only observation groups, not selection features. Its len_round pads to the next
        # block (capped at n_slots); no longer neighbour can change a row's attention shape within a group.
        lengths = self.model.row_lens(self.torch.from_numpy(obs)).numpy()
        groups = (lengths - 1) // _TOKEN_BLOCK
        if len(obs) == _BATCH and not groups.any():
            return self._forward(obs, sel, mask, specs, hctx, actions)

        inputs = (obs, sel, mask, specs, hctx)
        if actions is not None:
            inputs += (np.asarray(actions),)
        result = None
        for group in np.unique(groups):
            width = _LONG_BATCH if group else _BATCH
            indices = np.flatnonzero(groups == group)
            for start in range(0, len(indices), width):
                take = indices[start:start + width]
                # Empty lanes carry no game data. Each actual sample runs once, including forced picks.
                batch = []
                for x in inputs:
                    block = np.empty((width, *x.shape[1:]), dtype=x.dtype)
                    np.take(x, take, axis=0, out=block[:len(take)], mode="clip")
                    block[len(take):] = 0
                    batch.append(block)
                outputs = self._forward(*batch)
                if result is None:
                    result = tuple(np.empty((len(obs), *y.shape[1:]), dtype=y.dtype) for y in outputs)
                for dest, y in zip(result, outputs):
                    dest[take] = y[:len(take)]
        return result

    def _forward(self, obs, sel, mask, specs, hctx, actions=None):
        torch, dev, model = self.torch, self.dev, self.model
        with torch.inference_mode():
            x = torch.cat([torch.from_numpy(obs), torch.from_numpy(sel)], 1).to(dev)
            m = torch.from_numpy(mask.view(bool)).to(dev)
            spec_t = torch.from_numpy(specs).to(dev).long()
            hctx_t = torch.from_numpy(hctx).to(dev)
            with torch.autocast("cuda", torch.bfloat16, enabled=self.amp):
                out = model(x, extra=True)
                lp_a, _ = model.action_dist(out[0], out[3], m)
            a = lp_a.argmax(1)
            if actions is not None:
                given = torch.as_tensor(np.asarray(actions), dtype=torch.long, device=dev)
                a = torch.where(given >= 0, given, a)
            vi = model.sel_vmap[a]
            lo_, hi_, el_ = spec_t.gather(1, vi.clamp(min=0)[:, None, None].expand(-1, 1, 3)).squeeze(1).unbind(1)
            hi_ = torch.where(vi >= 0, hi_, torch.full_like(hi_, -1))
            tgt = torch.where((vi >= 0) & (hi_ >= 0), model.sel_ht[vi.clamp(min=0)], -1)
            msk = self.hand_select.HandMasker(hctx_t, tgt, boss=True, ctx_host=hctx)
            with torch.autocast("cuda", torch.bfloat16, enabled=self.amp):
                pk = model.pick_cards(out[2].float(), out[3].float(), vi, lo_, hi_, el_, hand_info=out[4],
                                      masker=msk, record=True, joker_h=out[5].float(), greedy=True)[0]
            rows = torch.cat([a[:, None], pk], 1).cpu().numpy().astype(np.int32)
            return rows, lp_a.float().cpu().numpy(), model.value(out[1]).float().cpu().numpy()


def _gap(logp, mask) -> float:
    """The difference between the probabilities of the two most likely legal actions (1 with one legal action)."""
    p = np.sort(np.exp(logp[mask.view(bool)].astype(np.float64)))
    return float(p[-1] - p[-2]) if len(p) > 1 else 1.0


class AidedPolicy(GreedyPolicy):
    """The pure model plus the inference aids of `config` (`jimbomind.inference`)."""

    def __init__(self, checkpoint, config: dict, device="auto", autocast="auto"):
        super().__init__(checkpoint, device, autocast)
        self.cfg = inference.normalize(config)
        agent = self._identity["agent"]
        agent["kind"] = "antezero-4475dad-aided"
        agent["inference"] = {
            "policy": "pure_model_plus_aids", "autocast": agent["inference"]["autocast"],
            "tf32": agent["inference"]["tf32"], "aids": self.cfg["aids"],
            **{k: self.cfg[k] for k in (*self.cfg["aids"], "allocation")},
            "search": {"decoder": skeleton.FORMAT, "reorder_mask": self.cfg["reorder_mask"]},
        }
        agent["budget"] = self.cfg["budget"]
        self.env = search.search_env(self.cfg["reorder_mask"])
        self.games = {}

    def begin(self, slot, agent_seed):
        self.games[slot] = search.GameState(agent_seed)

    def act(self, slots, obs, sel, mask, specs, hctx, visible_states, prims):
        greedy, logp, _ = prims.forward(slots, self.forward, obs, sel, mask, specs, hctx)
        greedy = self._checked(greedy)
        slots = [int(s) for s in slots]
        states = []
        for i, s in enumerate(slots):
            with prims.decision(s):
                states.append(visible.decode(visible_states[i]))
                self.games[s].history.saw(states[-1])
        cfg = self.cfg

        def aid(i, s):
            g, state = self.games[s], states[i]
            allow = inference.allowance(cfg["allocation"], budget=cfg["budget"], remaining=prims.remaining(s),
                                        decision=g.decisions, state=state, gap=_gap(logp[i], mask[i]))
            if allow <= 0:
                return None
            return self._aids(search.Decision(s, state, (obs[i], sel[i], mask[i], specs[i], hctx[i]), greedy[i],
                                              logp[i], g, prims, self.env, allow))

        # The aids of all the request's decisions advance together; their forwards run batched (`search.serve`).
        out = budget.with_fallback(greedy, slots, prims, aid, run=search.serve(prims, self.forward))
        for i, s in enumerate(slots):
            with prims.decision(s):
                self.games[s].history.acted(int(out[i, 0]))
                self.games[s].decisions += 1
        return out

    def _aids(self, d):
        """The decision's aids in turn, a generator of their forwards: the row of the first aid that changes the
        decision, or None."""
        cfg = self.cfg
        try:
            row = (yield from search.joker_order(d, cfg["joker_order"])) if "joker_order" in cfg["aids"] else None
            if row is None and "lookahead" in cfg["aids"]:
                row = yield from search.lookahead(d, cfg["lookahead"])
        except skeleton.DecodeError:
            return None
        return row


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m jimbomind.agent", description=__doc__.split("\n\n")[0])
    p.add_argument("--checkpoint", required=True, help="AnteZero 4475dad ckpt.pt / model.pt, or a run directory")
    p.add_argument("--device", default="auto")
    p.add_argument("--autocast", default="auto", choices=["auto", "bf16", "none"])
    p.add_argument("--inference", help="inference configuration (JSON text, jimbomind.inference); none: pure model")
    a = p.parse_args(argv)
    if a.inference:
        policy = AidedPolicy(a.checkpoint, json.loads(a.inference), a.device, a.autocast)
    else:
        policy = GreedyPolicy(a.checkpoint, a.device, a.autocast)
    protocol.serve(policy)


if __name__ == "__main__":
    main()
