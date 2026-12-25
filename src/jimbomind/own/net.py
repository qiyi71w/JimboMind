"""Small transformers over the things on the table: a policy scores every offered action, critics state, blind by blind, the
chance to get past each one that is left."""

from dataclasses import asdict, dataclass, replace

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
        """What critics look at, in less memory."""
        return Batch(
            self.world.half(), self.items[:, : J.TOLD].half(), self.ids.short(), self.areas.byte(), self.counts, self.offered, self.place,
            self.came,
        )

    def told(self) -> "Batch":
        """Without what every action would change."""
        return replace(self, items=self.items[:, : J.TOLD])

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


STATE = 2  # tokens a network has for the state as a whole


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
        for x in (self.out.weight, self.down.weight, self.down.bias):
            nn.init.zeros_(x)

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        n, t, d = x.shape
        q, k, v = self.qkv(self.pre(x)).view(n, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        x = x + self.out(F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2).reshape(n, t, d))
        a, b = self.up(self.mid(x)).chunk(2, dim=-1)
        return x + self.down(a * F.silu(b))


def by_length(b: Batch) -> tuple[Tensor, list[Tensor]]:
    """An order of the decisions and its parts of like length, so that little of the work on each is padding."""
    order = b.counts.argsort()
    return order, order.chunk(max(1, min(6, len(b) // 1024), len(b) // 16384))


def places(b: Batch, longest: int) -> tuple[Tensor, Tensor]:
    """Where in rows of `longest` tokens those of `b` go, one row per decision; and which places are taken in rows that have
    the tokens for the state in front."""
    gaps = torch.arange(len(b)) * longest - (b.counts.cumsum(0) - b.counts)
    at = send(torch.repeat_interleave(gaps, b.counts) + torch.arange(int(b.counts.sum())), b.ids.device)
    return at, torch.arange(STATE + longest, device=b.ids.device) < STATE + send(b.counts, b.ids.device)[:, None]


class Net(nn.Module):
    """The policy: `forward` gives the logits of all actions, minus infinity where not offered, and `both` also those of the
    chance to get past each blind, given that it is reached. Nothing goes by the latter. But what pays off is mostly luck,
    too much so for a network to learn from it alone what sets one state apart from another; the fate of the runs shows."""

    def __init__(self, shape: Shape | None = None) -> None:
        super().__init__()
        self.shape = s = shape or Shape()
        self.id = nn.Embedding(J.IDS, s.width)
        self.area = nn.Embedding(J.AREAS, s.width)
        self.item = nn.Sequential(nn.Linear(J.ITEM, s.width), nn.SiLU(), nn.Linear(s.width, s.width))
        self.world = nn.Sequential(nn.Linear(J.GLOBAL, 2 * s.width), nn.SiLU(), nn.Linear(2 * s.width, STATE * s.width))
        self.blocks = nn.ModuleList(Block(s) for _ in range(s.layers))
        self.norm = nn.LayerNorm(s.width)
        self.verbs, self.acts = nn.Linear(s.width, J.VERBS), nn.Linear(s.width, 2)
        # What each change an action makes counts for in this state.
        self.weigh = nn.Linear(s.width, J.EFFECT, bias=False)
        # The chances to pass, and how far each follows the one worked out for that blind, by its distance.
        self.passing, self.follow = nn.Linear(s.width, J.PLACES), nn.Parameter(torch.zeros(J.AHEAD))
        for table in (self.id, self.area):
            nn.init.normal_(table.weight, std=0.05)
        for m in (self.verbs, self.acts):
            nn.init.normal_(m.weight, std=0.01)
            nn.init.zeros_(m.bias)
        nn.init.zeros_(self.weigh.weight)
        nn.init.zeros_(self.passing.weight)
        nn.init.constant_(self.passing.bias, 1.5)

    def forward(self, b: Batch) -> Tensor:
        return self.both(b)[0]

    def both(self, b: Batch) -> tuple[Tensor, Tensor]:
        order, parts = by_length(b)
        back = send(order.argsort(), b.ids.device)
        return tuple(torch.cat(x)[back] for x in zip(*(self._run(b.take(part)) for part in parts)))

    def _run(self, b: Batch) -> tuple[Tensor, Tensor]:
        n, longest = len(b), int(b.counts.max())
        at, there = places(b, longest)
        items = b.items.float()
        tokens = self.id(b.ids.long()) + self.area(b.areas.long()) + self.item(items)
        body = tokens.new_zeros(n * longest, tokens.shape[-1]).index_copy(0, at, tokens)
        x = torch.cat([self.world(b.world.float()).view(n, STATE, -1).to(tokens.dtype), body.view(n, longest, -1)], 1)
        for block in self.blocks:
            x = block(x, there[:, None, None])
        x = self.norm(x)
        changes = items[:, J.TOLD :].view(-1, 2, J.EFFECT)
        weights = torch.repeat_interleave(self.weigh(x[:, 0]).float(), send(b.counts, x.device), 0, output_size=len(changes))
        acts = self.acts(x[:, STATE:]).float()
        acts = acts + acts.new_zeros(n * longest, 2).index_copy(0, at, (changes * weights[:, None]).sum(-1)).view(n, longest, 2)
        logits = x.new_zeros((n, J.ACTIONS), dtype=torch.float32)
        logits[:, : J.VERBS] = self.verbs(x[:, 0]).float()
        logits[:, J.VERBS : J.VERBS + 2 * longest] = acts.flatten(1)
        away, known = worked_out(b)
        return logits.masked_fill(~b.offered, -torch.inf), self.passing(x[:, 1]).float() + self.follow[away] * known


def worked_out(b: Batch) -> tuple[Tensor, Tensor]:
    """How far off every blind is, and the chance worked out for the build at hand to clear it, the furthest ones' going by the
    last one worked out."""
    away = (torch.arange(J.PLACES, device=b.place.device) - b.place[:, None]).clamp(0, J.AHEAD - 1)
    return away, b.world[:, J.LIKELY : J.LIKELY + J.AHEAD].float().gather(1, away)


class Maps(nn.Module):
    """Linear maps side by side: the first axis of what goes in and comes out tells them apart."""

    def __init__(self, n: int, inputs: int, outputs: int, bias: bool = True) -> None:
        super().__init__()
        reach = inputs**-0.5
        self.weight = nn.Parameter(torch.empty(n, outputs, inputs).uniform_(-reach, reach))
        self.bias = nn.Parameter(torch.empty(n, 1, outputs).uniform_(-reach, reach)) if bias else None

    def forward(self, x: Tensor) -> Tensor:
        flat = x.flatten(1, -2)
        out = flat @ self.weight.mT if self.bias is None else torch.baddbmm(self.bias, flat, self.weight.mT)
        return out.view(*x.shape[:-1], -1)


class Norms(nn.Module):
    """Layer norms side by side."""

    def __init__(self, n: int, width: int) -> None:
        super().__init__()
        self.scale, self.shift = nn.Parameter(torch.ones(n, 1, width)), nn.Parameter(torch.zeros(n, 1, width))

    def forward(self, x: Tensor) -> Tensor:
        flat = F.layer_norm(x, x.shape[-1:]).flatten(1, -2)
        return (flat * self.scale + self.shift).view(x.shape)


class Blocks(nn.Module):
    """What [`Block`] is, for networks side by side."""

    def __init__(self, n: int, s: Shape) -> None:
        super().__init__()
        self.heads = s.heads
        self.pre, self.mid = Norms(n, s.width), Norms(n, s.width)
        self.qkv, self.out = Maps(n, s.width, 3 * s.width, bias=False), Maps(n, s.width, s.width, bias=False)
        self.up, self.down = Maps(n, s.width, 2 * s.spread * s.width), Maps(n, s.spread * s.width, s.width)
        for x in (self.out.weight, self.down.weight, self.down.bias):
            nn.init.zeros_(x)

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        m, n, t, d = x.shape
        q, k, v = self.qkv(self.pre(x)).view(m * n, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        x = x + self.out(F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2).reshape(m, n, t, d))
        a, b = self.up(self.mid(x)).chunk(2, dim=-1)
        return x + self.down(a * F.silu(b))


class Critics(nn.Module):
    """Small networks side by side, each of which states, blind by blind, the chance to get past it, given that it is reached.
    What single ones make up differs from one to the next, so their mean says better what an action changes.

    They see what is on the table, but not what every action would change: that takes long to work out and tells them
    nothing new. They are also told what was done last. That adds nothing to what a state is worth, but a small network takes
    a build that just lost a joker for one that never had it; so it learns what came of such actions on the whole."""

    def __init__(self, shape: Shape, n: int) -> None:
        super().__init__()
        self.shape, self.n = shape, n
        w = shape.width
        self.id, self.area, self.came = (nn.Parameter(torch.randn(n, k, w) * 0.05) for k in (J.IDS, J.AREAS, J.WAYS))
        self.item, self.item_out = Maps(n, J.TOLD, w), Maps(n, w, w)
        self.world, self.world_out = Maps(n, J.GLOBAL, 2 * w), Maps(n, 2 * w, STATE * w)
        self.blocks = nn.ModuleList(Blocks(n, shape) for _ in range(shape.layers))
        self.norm, self.passing = Norms(n, w), Maps(n, w, J.PLACES)
        # How far each chance follows the one worked out for that blind: by its distance, and by the state.
        self.follow, self.trust = nn.Parameter(torch.zeros(n, J.AHEAD)), Maps(n, w, J.PLACES, bias=False)
        nn.init.zeros_(self.passing.weight)
        nn.init.constant_(self.passing.bias, 1.5)
        nn.init.zeros_(self.trust.weight)
        self.register_buffer("seen", (torch.arange(J.TOLD) != J.WEAKEST).float(), persistent=False)

    def forward(self, b: Batch) -> Tensor:
        """The mean of the chances they give."""
        order, parts = by_length(b)
        out = [self._run(b.take(part), 1).sigmoid().mean(0) for part in parts]
        return torch.cat(out)[send(order.argsort(), b.ids.device)]

    def each(self, b: Batch) -> tuple[Tensor, Tensor]:
        """The logits where every network gets an equal lot of the decisions for itself, [network, decision, blind], and which
        decision of `b` each stands for."""
        rows = torch.randperm(len(b)).view(self.n, -1)
        rows = rows.gather(1, b.counts[rows].argsort(1))
        parts = rows.chunk(max(1, min(6, rows.shape[1] // 512)), 1)
        return torch.cat([self._run(b.take(part.flatten()), self.n) for part in parts], 1), rows

    def _run(self, b: Batch, groups: int) -> Tensor:
        """The decisions belong to `groups` of the networks in turn, or all of them to every network."""
        longest, device = int(b.counts.max()), b.ids.device
        at, there = places(b, longest)
        rows = lambda x: x.new_zeros(len(b) * longest, *x.shape[1:]).index_copy(0, at, x).view(groups, -1, longest, *x.shape[1:])
        spread = lambda x: x.view(groups, -1, *x.shape[1:]).expand(self.n, *(-1 for _ in range(x.dim())))
        which = torch.arange(self.n, device=device)[:, None, None]
        items = rows(b.items[:, : J.TOLD].float() * self.seen).expand(self.n, -1, -1, -1)
        body = self.id[which, rows(b.ids.long())] + self.area[which, rows(b.areas.long())]
        body = body + self.item_out(F.silu(self.item(items)))
        came = spread(b.came)
        last = self.came[which[:, 0], came[..., 0]] + self.id[which[:, 0], came[..., 1]]
        world = self.world_out(F.silu(self.world(spread(b.world.float())))).unflatten(-1, (STATE, -1)).to(body.dtype)
        x = torch.cat([world[:, :, :-1], world[:, :, -1:] + last[:, :, None], body], 2)
        mask = there.view(groups, -1, 1, 1, STATE + longest).expand(self.n, -1, -1, -1, -1).flatten(0, 1)
        for block in self.blocks:
            x = block(x, mask)
        x = self.norm(x[:, :, STATE - 1 : STATE])[:, :, 0]
        away, known = (spread(x) for x in worked_out(b))
        follow = self.follow[which, away] + self.trust(x).float()
        return self.passing(x).float() + follow * known


def save(path, net: Net, **extra) -> None:
    torch.save({"shape": asdict(net.shape), "net": net.state_dict(), **extra}, path)
