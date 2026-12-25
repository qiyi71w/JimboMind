"""Small transformers over the things on the table: a policy scores every offered action, critics state, blind by blind, the
chance to get past each one that is left."""

from dataclasses import asdict, dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

import jimbomind_native as J


# Where the inputs state the log-odds to clear each of the next blinds, and what the two actions on a token change.
CHANCES_AT, CHANCES = J.LIKELY, J.AHEAD
EFFECT = J.EFFECT
EFFECT_AT = J.ITEM - 2 * EFFECT


@dataclass
class Shape:
    width: int = 192
    layers: int = 4
    heads: int = 6
    spread: int = 3


def send(x: Tensor, device: torch.device) -> Tensor:
    """To the GPU without waiting for what it is at."""
    return x.pin_memory().to(device, non_blocking=True)


@dataclass
class Batch:
    """Decisions, their tokens one after another: `counts[i]` rows of `items`, `ids` and `areas` belong to decision i.
    `counts` stays on the CPU: every shape follows from it, so nothing has to wait for the GPU."""

    world: Tensor
    items: Tensor
    ids: Tensor
    areas: Tensor
    counts: Tensor
    offered: Tensor
    place: Tensor
    came: Tensor

    def small(self) -> "Batch":
        """The same in less memory."""
        return Batch(
            self.world.half(), self.items.half(), self.ids.short(), self.areas.byte(), self.counts, self.offered, self.place, self.came,
        )

    def __len__(self) -> int:
        return len(self.counts)

    def take(self, i: Tensor) -> "Batch":
        """The decisions `i` (on the CPU), in that order."""
        n = self.counts[i]
        skipped = (self.counts.cumsum(0) - self.counts)[i] - (n.cumsum(0) - n)
        rows = send(torch.repeat_interleave(skipped, n) + torch.arange(int(n.sum())), self.ids.device)
        at = send(i, self.ids.device)
        return Batch(
            self.world[at], self.items[rows], self.ids[rows], self.areas[rows], n, self.offered[at], self.place[at], self.came[at],
        )

    @staticmethod
    def cat(parts: list["Batch"]) -> "Batch":
        return Batch(*(torch.cat([getattr(p, k) for p in parts]) for k in Batch.__dataclass_fields__))

    @staticmethod
    def of(view: dict, device: torch.device) -> "Batch":
        """From the arrays of `Table.observe`."""

        def put(k: str) -> Tensor:
            return send(torch.as_tensor(view[k]), device)

        counts = torch.as_tensor(view["counts"]).long()
        return Batch(put("global"), put("items"), put("ids"), put("areas"), counts, put("offered"), put("place"), put("came"))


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
    """`forward` gives a policy's logits of all actions (minus infinity where not offered), or a critic's logits of the
    chances to get past each blind, given that it is reached. A critic is also told what was done last. That adds nothing to
    what a state is worth, but a small network takes a build that just lost a joker for one that never had it; so it learns
    what came of such actions on the whole."""

    SPECIAL = 2  # the policy's and the critic's own token

    def __init__(self, shape: Shape | None = None, critic: bool = False, spread: float = 0.05) -> None:
        super().__init__()
        self.shape = s = shape or Shape()
        self.id = nn.Embedding(J.IDS, s.width)
        self.area = nn.Embedding(J.AREAS, s.width)
        self.item = nn.Sequential(nn.Linear(J.ITEM, s.width), nn.SiLU(), nn.Linear(s.width, s.width))
        self.world = nn.Sequential(nn.Linear(J.GLOBAL, 2 * s.width), nn.SiLU(), nn.Linear(2 * s.width, self.SPECIAL * s.width))
        self.blocks = nn.ModuleList(Block(s) for _ in range(s.layers))
        self.norm = nn.LayerNorm(s.width)
        if critic:
            self.passing = nn.Linear(s.width, J.PLACES)
            # How far each chance follows the one worked out for that blind: by its distance, and by the state.
            self.follow, self.trust = nn.Parameter(torch.zeros(CHANCES)), nn.Linear(s.width, J.PLACES, bias=False)
        else:
            self.verbs, self.acts = nn.Linear(s.width, J.VERBS), nn.Linear(s.width, 2)
            # What each change an action makes counts for in this state.
            self.weigh = nn.Linear(s.width, EFFECT, bias=False)
        self.came = nn.Embedding(J.WAYS, s.width) if critic else None
        for table in (self.id, self.area, *([self.came] if critic else [])):
            nn.init.normal_(table.weight, std=spread)
        for b in self.blocks:
            nn.init.zeros_(b.out.weight)
            nn.init.zeros_(b.down.weight)
            nn.init.zeros_(b.down.bias)
        if critic:
            nn.init.zeros_(self.passing.weight)
            nn.init.zeros_(self.trust.weight)
            nn.init.constant_(self.passing.bias, 1.5)
        else:
            nn.init.zeros_(self.weigh.weight)
            for m in (self.verbs, self.acts):
                nn.init.normal_(m.weight, std=0.01)
                nn.init.zeros_(m.bias)

    def forward(self, b: Batch) -> Tensor:
        """Short and long decisions go through in groups of like length, so that little of the work is padding."""
        n = len(b)
        if n <= 512:
            return self._run(b)
        order = b.counts.argsort()
        out = torch.cat([self._run(b.take(part)) for part in order.chunk(max(2, min(6, n // 1024)))])
        return out[send(order.argsort(), b.ids.device)]

    def _run(self, b: Batch) -> Tensor:
        n, longest = len(b), int(b.counts.max())
        s, device = self.SPECIAL, b.ids.device
        world = self.world(b.world.float()).view(n, s, -1)
        if self.came is not None:
            last = self.came(b.came[:, 0]) + self.id(b.came[:, 1])
            world = torch.stack([world[:, 0], world[:, 1] + last], 1)
        tokens = self.id(b.ids.long()) + self.area(b.areas.long()) + self.item(b.items.float())
        # Token k of decision i goes to place i * longest + k.
        gaps = torch.arange(n) * longest - (b.counts.cumsum(0) - b.counts)
        at = send(torch.repeat_interleave(gaps, b.counts) + torch.arange(len(b.ids)), device)
        body = world.new_zeros(n * longest, world.shape[-1]).index_copy(0, at, tokens.to(world.dtype))
        x = torch.cat([world, body.view(n, longest, -1)], 1)
        there = torch.arange(s + longest, device=device) < s + send(b.counts, device)[:, None]
        mask = there[:, None, None, :]
        for block in self.blocks:
            x = block(x, mask)
        x = self.norm(x)
        if self.came is not None:
            away = (torch.arange(J.PLACES, device=device) - b.place[:, None]).clamp(0, CHANCES - 1)
            known = b.world[:, CHANCES_AT : CHANCES_AT + CHANCES].float().gather(1, away)
            return self.passing(x[:, 1]).float() + (self.follow[away] + self.trust(x[:, 1]).float()) * known
        logits = x.new_full((n, J.ACTIONS), 0.0, dtype=torch.float32)
        logits[:, : J.VERBS] = self.verbs(x[:, 0]).float()
        changes = b.items[:, EFFECT_AT:].float().view(-1, 2, EFFECT)
        weights = torch.repeat_interleave(self.weigh(x[:, 0]).float(), send(b.counts, device), 0, output_size=len(changes))
        weighed = (changes * weights[:, None]).sum(-1)
        acts = self.acts(x[:, s:]).float()
        acts = acts + acts.new_zeros(n * longest, 2).index_copy(0, at, weighed).view(n, longest, 2)
        logits[:, J.VERBS : J.VERBS + 2 * longest] = acts.flatten(1)
        return logits.masked_fill(~b.offered, -torch.inf)


class Critics(nn.Module):
    """Small critics side by side. What single ones make up differs from one to the next, so their mean says better what an
    action changes. Gives the chances to get past each blind, given that it is reached."""

    def __init__(self, shape: Shape, n: int) -> None:
        super().__init__()
        self.members = nn.ModuleList(Net(shape, critic=True) for _ in range(n))

    def forward(self, b: Batch) -> Tensor:
        return torch.stack([m(b).sigmoid() for m in self.members]).mean(0)


def save(path, net: Net, **extra) -> None:
    torch.save({"shape": asdict(net.shape), "net": net.state_dict(), **extra}, path)


def load(path, device: torch.device) -> tuple[Net, dict]:
    kept = torch.load(path, map_location=device, weights_only=True)
    net = Net(Shape(**kept["shape"])).to(device)
    net.load_state_dict(kept["net"])
    return net, kept
