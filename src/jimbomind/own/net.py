"""The strategist: a small transformer over the things on the table. It scores every offered action and states, blind by
blind, the chance to get past each one that is left."""

from dataclasses import asdict, dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

import jimbomind_native as J


@dataclass
class Shape:
    width: int = 192
    layers: int = 4
    heads: int = 6
    spread: int = 3


@dataclass
class Batch:
    """Decisions, their tokens one after another: `counts[i]` rows of `items`, `ids` and `areas` belong to decision i."""

    world: Tensor
    items: Tensor
    ids: Tensor
    areas: Tensor
    counts: Tensor
    offered: Tensor
    place: Tensor

    def __len__(self) -> int:
        return len(self.counts)

    def take(self, i: Tensor) -> "Batch":
        """The decisions `i`, in that order."""
        starts = self.counts.cumsum(0) - self.counts
        n = self.counts[i]
        rows = torch.repeat_interleave(starts[i] - (n.cumsum(0) - n), n) + torch.arange(int(n.sum()), device=n.device)
        return Batch(self.world[i], self.items[rows], self.ids[rows], self.areas[rows], n, self.offered[i], self.place[i])

    @staticmethod
    def cat(parts: list["Batch"]) -> "Batch":
        return Batch(*(torch.cat([getattr(p, k) for p in parts]) for k in Batch.__dataclass_fields__))

    @staticmethod
    def of(view: dict, device: torch.device) -> "Batch":
        """From the arrays of `Table.observe`."""

        def put(k: str) -> Tensor:
            return torch.from_numpy(view[k]).pin_memory().to(device, non_blocking=True)

        return Batch(put("global"), put("items"), put("ids"), put("areas"), put("counts").long(), put("offered"), put("place"))


class Block(nn.Module):
    def __init__(self, s: Shape) -> None:
        super().__init__()
        self.heads = s.heads
        self.pre = nn.LayerNorm(s.width)
        self.qkv = nn.Linear(s.width, 3 * s.width, bias=False)
        self.out = nn.Linear(s.width, s.width, bias=False)
        self.mid = nn.LayerNorm(s.width)
        self.up = nn.Linear(s.width, 2 * s.spread * s.width)
        self.down = nn.Linear(s.spread * s.width, s.width)

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        n, t, d = x.shape
        q, k, v = self.qkv(self.pre(x)).view(n, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        x = x + self.out(F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2).reshape(n, t, d))
        a, b = self.up(self.mid(x)).chunk(2, dim=-1)
        return x + self.down(a * F.silu(b))


class Net(nn.Module):
    """`forward` gives the logits of all actions (minus infinity where not offered) and the logits of the chances to
    get past each blind, given that it is reached."""

    SPECIAL = 2  # the policy's and the critic's own token

    def __init__(self, shape: Shape | None = None) -> None:
        super().__init__()
        self.shape = s = shape or Shape()
        self.id = nn.Embedding(J.IDS, s.width)
        self.area = nn.Embedding(J.AREAS, s.width)
        self.item = nn.Sequential(nn.Linear(J.ITEM, s.width), nn.SiLU(), nn.Linear(s.width, s.width))
        self.world = nn.Sequential(nn.Linear(J.GLOBAL, 2 * s.width), nn.SiLU(), nn.Linear(2 * s.width, self.SPECIAL * s.width))
        self.blocks = nn.ModuleList(Block(s) for _ in range(s.layers))
        self.norm = nn.LayerNorm(s.width)
        self.verbs = nn.Linear(s.width, J.VERBS)
        self.acts = nn.Linear(s.width, 2)
        self.passing = nn.Linear(s.width, J.PLACES)
        nn.init.normal_(self.id.weight, std=0.5)
        nn.init.normal_(self.area.weight, std=0.5)
        for b in self.blocks:
            nn.init.zeros_(b.out.weight)
            nn.init.zeros_(b.down.weight)
            nn.init.zeros_(b.down.bias)
        for m in (self.verbs, self.acts):
            nn.init.normal_(m.weight, std=0.01)
            nn.init.zeros_(m.bias)
        nn.init.zeros_(self.passing.weight)
        nn.init.constant_(self.passing.bias, 1.5)

    def forward(self, b: Batch) -> tuple[Tensor, Tensor]:
        """Short and long decisions go through in groups of like length, so that little of the work is padding."""
        n = len(b)
        if n <= 512:
            return self._run(b)
        order = b.counts.argsort()
        logits, passing = zip(*(self._run(b.take(part)) for part in order.chunk(max(2, min(6, n // 1024)))))
        back = torch.empty_like(order)
        back[order] = torch.arange(n, device=order.device)
        return torch.cat(logits)[back], torch.cat(passing)[back]

    def _run(self, b: Batch) -> tuple[Tensor, Tensor]:
        n, longest = len(b), int(b.counts.max())
        s = self.SPECIAL
        world = self.world(b.world.float()).view(n, s, -1)
        x = world.new_zeros(n, s + longest, world.shape[-1])
        x[:, :s] = world
        there = torch.arange(longest, device=x.device) < b.counts[:, None]
        tokens = self.id(b.ids) + self.area(b.areas) + self.item(b.items.float())
        x[:, s:][there] = tokens.to(x.dtype)
        mask = torch.cat([there.new_ones(n, s), there], 1)[:, None, None, :]
        for block in self.blocks:
            x = block(x, mask)
        x = self.norm(x)
        logits = x.new_full((n, J.ACTIONS), 0.0, dtype=torch.float32)
        logits[:, : J.VERBS] = self.verbs(x[:, 0]).float()
        acts = self.acts(x[:, s:]).float().flatten(1)
        logits[:, J.VERBS : J.VERBS + acts.shape[1]] = acts
        return logits.masked_fill(~b.offered, -torch.inf), self.passing(x[:, 1]).float()


def save(path, net: Net, **extra) -> None:
    torch.save({"shape": asdict(net.shape), "net": net.state_dict(), **extra}, path)


def load(path, device: torch.device) -> tuple[Net, dict]:
    kept = torch.load(path, map_location=device, weights_only=True)
    net = Net(Shape(**kept["shape"])).to(device)
    net.load_state_dict(kept["net"])
    return net, kept
