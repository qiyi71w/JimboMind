"""A small transformer over the things on the table: it scores every offered action and states, blind by blind, the chance to
get past each one that is left."""

from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

import jimbomind_native as J


@dataclass
class Shape:
    width: int = 256
    layers: int = 4
    heads: int = 8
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
    hint: Tensor | None = None  # by action, what the network said of where it leads, if it was asked (see `train.hint`)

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
            None if self.hint is None else self.hint[at],
        )

    @staticmethod
    def cat(parts: list["Batch"]) -> "Batch":
        columns = ([getattr(p, k) for p in parts] for k in Batch.__dataclass_fields__)
        return Batch(*(None if c[0] is None else torch.cat(c) for c in columns))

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


class Net(nn.Module):
    """`forward` gives the logits of all actions, minus infinity where not offered, and those of the chance to get past each
    blind, given that it is reached; `foretell` gives only the latter. What pays off is mostly luck, too much so to learn from
    it alone what sets one state apart from another: that comes from the chances, which the layers below serve as well.

    What the actions would change takes long to work out. It weighs in only where they are scored, so that the chances can be
    told from what is on the table alone."""

    def __init__(self, shape: Shape | None = None) -> None:
        super().__init__()
        self.shape = s = shape or Shape()
        w = s.width
        self.id, self.area = nn.Embedding(J.IDS, w), nn.Embedding(J.AREAS, w)
        # What was done last adds nothing to what a state is worth. But where networks take a build that just lost a joker
        # for one that never had it, they can learn what came of such actions on the whole.
        self.came = nn.Embedding(J.WAYS, w)
        self.item = nn.Sequential(nn.Linear(J.TOLD, w), nn.SiLU(), nn.Linear(w, w))
        self.world = nn.Sequential(nn.Linear(J.GLOBAL, 2 * w), nn.SiLU(), nn.Linear(2 * w, STATE * w))
        self.blocks = nn.ModuleList(Block(s) for _ in range(s.layers))
        self.norm = nn.LayerNorm(w)
        # The chances, and how far each follows the one worked out for that blind: by its distance, and by the state.
        self.passing, self.trust = nn.Linear(w, J.PLACES), nn.Linear(w, J.PLACES, bias=False)
        self.follow = nn.Parameter(torch.zeros(J.AHEAD))
        self.strength = nn.Linear(w, J.PLACES)
        # The actions: by the state or their token, and by what they change, which counts for more or less in this state.
        self.verbs, self.acts = nn.Linear(w, J.VERBS), nn.Linear(w, 2)
        self.weigh = nn.Linear(w, J.EFFECT, bias=False)
        self.scene, self.thing = nn.Linear(w, w), nn.Linear(w, w, bias=False)
        self.change, self.rate = nn.Linear(J.EFFECT + 1, w, bias=False), nn.Linear(w, 2)
        # How far to go by its own word on where the actions lead.
        self.heed = nn.Linear(w, 1)
        for table in (self.id, self.area, self.came):
            nn.init.normal_(table.weight, std=0.05)
        for m in (self.verbs, self.acts, self.rate):
            nn.init.normal_(m.weight, std=0.01)
            nn.init.zeros_(m.bias)
        for m in (self.weigh, self.passing, self.trust, self.strength, self.heed):
            nn.init.zeros_(m.weight)
        nn.init.zeros_(self.heed.bias)
        nn.init.constant_(self.passing.bias, 1.5)
        self.register_buffer("seen", (torch.arange(J.TOLD) != J.WEAKEST).float(), persistent=False)

    def forward(self, b: Batch) -> tuple[Tensor, Tensor]:
        return self._by_length(b, self._both)

    def foretell(self, b: Batch) -> Tensor:
        return self._by_length(b, lambda part: (self._chances(part, self._read(part)[0]),))[0]

    def _by_length(self, b: Batch, run) -> tuple[Tensor, ...]:
        """In parts of like length, so that little of the work on each is padding."""
        order = b.counts.argsort()
        parts = [run(b.take(part)) for part in order.chunk(max(1, min(6, len(b) // 1024), len(b) // 16384))]
        back = send(order.argsort(), b.ids.device)
        return tuple(torch.cat(x)[back] for x in zip(*parts))

    def _read(self, b: Batch) -> tuple[Tensor, Tensor]:
        """What the layers make of the state and of every token, one row per decision, and where in the rows, put one after
        another without the state, the tokens are."""
        n, longest = len(b), int(b.counts.max())
        gaps = torch.arange(n) * longest - (b.counts.cumsum(0) - b.counts)
        at = send(torch.repeat_interleave(gaps, b.counts) + torch.arange(int(b.counts.sum())), b.ids.device)
        there = torch.arange(STATE + longest, device=b.ids.device) < STATE + send(b.counts, b.ids.device)[:, None]
        tokens = self.id(b.ids) + self.area(b.areas) + self.item(b.items[:, : J.TOLD] * self.seen)
        width = tokens.shape[-1]
        body = tokens.new_zeros(n * longest, width).index_copy(0, at, tokens).view(n, longest, width)
        world = self.world(b.world).view(n, STATE, -1).to(tokens.dtype)
        last = (self.came(b.came[:, 0]) + self.id(b.came[:, 1])).to(tokens.dtype)
        x = torch.cat([world[:, :1], world[:, 1:] + last[:, None], body], 1)
        for block in self.blocks:
            x = block(x, there[:, None, None])
        return self.norm(x), at

    def _chances(self, b: Batch, x: Tensor) -> Tensor:
        away = (torch.arange(J.PLACES, device=b.place.device) - b.place[:, None]).clamp(0, J.AHEAD - 1)
        known = b.world[:, J.LIKELY : J.LIKELY + J.AHEAD].gather(1, away)
        return self.passing(x[:, 1]).float() + (self.follow[away] + self.trust(x[:, 1]).float()) * known

    def _both(self, b: Batch) -> tuple[Tensor, Tensor]:
        x, at = self._read(b)
        n, longest = len(b), x.shape[1] - STATE
        state, things = x[:, 0], x[:, STATE:].flatten(0, 1)[at]
        changes = b.items[:, J.TOLD :].view(-1, 2, J.EFFECT)
        whose = torch.repeat_interleave(torch.arange(n, device=at.device), send(b.counts, at.device), output_size=len(at))
        flag = b.items[:, J.WEAKEST, None, None].expand(-1, 2, 1)
        inner = F.silu((self.scene(state)[whose] + self.thing(things))[:, None] + self.change(torch.cat([changes, flag], -1)))
        acts = self.acts(things).float() + self.rate(inner).float().diagonal(dim1=1, dim2=2)
        acts = acts + (changes * self.weigh(state).float()[whose][:, None]).sum(-1)
        logits = x.new_zeros((n, J.ACTIONS), dtype=torch.float32)
        logits[:, : J.VERBS] = self.verbs(state).float()
        logits[:, J.VERBS : J.VERBS + 2 * longest] = acts.new_zeros(n * longest, 2).index_copy(0, at, acts).view(n, -1)
        if b.hint is not None:
            logits = logits + self.heed(state).float().exp() * b.hint
        return logits.masked_fill(~b.offered, -torch.inf), self._chances(b, x), self.strength(x[:, 1]).float()


def save(path: Path, shape: Shape, state: dict) -> None:
    """In one go: whoever reads the file finds all of it."""
    part = path.with_suffix(".part")
    torch.save({"shape": asdict(shape), **state}, part)
    part.replace(path)
