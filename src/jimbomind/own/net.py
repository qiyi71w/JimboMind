"""A small transformer over the things on the table: it scores every offered action and states, blind by blind, the chance to
get past each one that is left."""

from dataclasses import asdict, dataclass, replace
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
    """Keep host tensors in place; only CUDA transfers need pinned storage."""
    if device.type == "cpu":
        return x.to(device)
    return x.pin_memory().to(device, non_blocking=True)


def mixed(net: "Net") -> torch.autocast:
    """What to run a network in: one held in half precision as it is, else only its products in half precision, of the kind with
    the wider range, which learning needs."""
    return torch.autocast("cuda", torch.float16 if next(net.parameters()).dtype == torch.float16 else torch.bfloat16)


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

    def table(self) -> "Batch":
        """All that the chances are told from: what the actions would change is left out."""
        return replace(self, items=self.items[:, : J.TOLD])

    @staticmethod
    def cat(parts: list["Batch"]) -> "Batch":
        return Batch(*(torch.cat([getattr(p, k) for p in parts]) for k in Batch.__dataclass_fields__))

    def to(self, device: torch.device) -> "Batch":
        return Batch(*(x if k == "counts" else send(x, device) for k in Batch.__dataclass_fields__ for x in [getattr(self, k)]))

    @staticmethod
    def of(view: dict, device: torch.device | None = None) -> "Batch":
        """From the arrays of `Table.observe`; without a device they stay where they are."""
        names = ("global", "items", "ids", "areas", "counts", "offered", "place", "came")
        b = Batch(*(torch.as_tensor(view[k]) for k in names))
        b.counts = b.counts.long()
        return b.to(device) if device else b


STATE = 2  # tokens a network has for the state as a whole
MOST = 16384  # decisions read at once: more would only take memory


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

    def forward(self, x: Tensor, at: Tensor, masks: list[Tensor]) -> Tensor:
        """`x` are the tokens of many decisions, one after another. Only to look at each other they stand in rows, one for every
        decision, as long as the longest of its group: `at` tells where, and the mask of each group which places are taken."""
        d, rows = x.shape[-1], self.qkv(self.pre(x))
        rows = rows.new_zeros(sum(m.numel() for m in masks), 3 * d).index_copy(0, at, rows)
        seen, first = [], 0
        for mask in masks:
            n, t = len(mask), mask.shape[-1]
            q, k, v = rows[first : first + n * t].view(n, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
            seen.append(F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2).reshape(n * t, d))
            first += n * t
        x = x + self.out(torch.cat(seen).index_select(0, at))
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
        # The actions: by the state or their token, and by what they change, which counts for more or less in this state.
        self.verbs, self.acts = nn.Linear(w, J.VERBS), nn.Linear(w, 2)
        self.weigh = nn.Linear(w, J.EFFECT, bias=False)
        self.scene, self.thing = nn.Linear(w, w), nn.Linear(w, w, bias=False)
        self.change, self.rate = nn.Linear(J.EFFECT + 1, w, bias=False), nn.Linear(w, 2)
        # How far to follow the in-round player where a round is played.
        self.agree = nn.Linear(w, 1)
        self.skip = nn.Linear(w, 1)
        for table in (self.id, self.area, self.came):
            nn.init.normal_(table.weight, std=0.05)
        for m in (self.verbs, self.acts, self.rate):
            nn.init.normal_(m.weight, std=0.01)
            nn.init.zeros_(m.bias)
        for m in (self.weigh, self.passing, self.trust, self.agree, self.skip):
            nn.init.zeros_(m.weight)
        nn.init.zeros_(self.agree.bias)
        nn.init.constant_(self.passing.bias, 1.5)
        nn.init.constant_(self.skip.bias, -2.0)
        self.register_buffer("seen", (torch.arange(J.TOLD) != J.WEAKEST).float(), persistent=False)
        # By the place a run faces: how many blinds ahead of it each blind is.
        places = torch.arange(J.PLACES)
        self.register_buffer("ahead", (places - places[:, None]).clamp(0, J.AHEAD - 1), persistent=False)

    def forward(self, b: Batch) -> tuple[Tensor, Tensor]:
        return self._in_parts(b, self._both)

    def foretell(self, b: Batch) -> Tensor:
        return self._in_parts(b, lambda part: (self._chances(part, self._read(part)[0]),))[0]

    def _in_parts(self, b: Batch, run) -> tuple[Tensor, ...]:
        if len(b) <= MOST:
            return run(b)
        # Even parts: for a handful of decisions left over the blocks would have to be compiled once more.
        parts = torch.arange(len(b)).tensor_split(-(-len(b) // MOST))
        return tuple(torch.cat(x) for x in zip(*(run(b.take(i)) for i in parts)))

    def _read(self, b: Batch) -> tuple[Tensor, Tensor, Tensor]:
        """What the layers make of everything: first the one, then the other token of the state of all decisions, then what is on
        their tables. And of every thing there whose it is, and which of theirs."""
        n, size, device = len(b), len(b.ids), b.ids.device
        # Most decisions have much less on the table than the longest: they get shorter rows.
        order, start, masks, first = b.counts.argsort(), torch.empty(n, dtype=torch.long), [], 0
        for some in order.tensor_split((n // 2, 4 * n // 5)) if n >= 64 else (order,):
            row = STATE + int(b.counts[some].max())
            start[some] = first + torch.arange(len(some)) * row
            masks.append(send((torch.arange(row) < STATE + b.counts[some, None])[:, None, None], device))
            first += len(some) * row
        counts, start = send(b.counts, device), send(start, device)
        whose = torch.repeat_interleave(torch.arange(n, device=device), counts, output_size=size)
        which = torch.arange(size, device=device) - (counts.cumsum(0) - counts).index_select(0, whose)
        at = torch.cat([start, start + 1, start.index_select(0, whose) + STATE + which])
        tokens = self.id(b.ids) + self.area(b.areas) + self.item(b.items[:, : J.TOLD] * self.seen)
        one, two = self.world(b.world).to(tokens.dtype).chunk(STATE, -1)
        x = torch.cat([one, two + (self.came(b.came[:, 0]) + self.id(b.came[:, 1])).to(tokens.dtype), tokens])
        for block in self.blocks:
            x = block(x, at, masks)
        return self.norm(x), whose, which

    def _chances(self, b: Batch, x: Tensor) -> Tensor:
        state = x[len(b) : 2 * len(b)]
        known = b.world[:, J.LIKELY : J.LIKELY + J.AHEAD].gather(1, self.ahead[b.place])
        # By place first: the way back from a pick for every blind of every decision takes the GPU longer than all layers.
        follow = self.follow[self.ahead].index_select(0, b.place)
        return self.passing(state).float() + (follow + self.trust(state).float()) * known

    def _both(self, b: Batch) -> tuple[Tensor, Tensor]:
        x, whose, which = self._read(b)
        n, most = len(b), (J.ACTIONS - J.VERBS) // 2
        state, things = x[:n], x[STATE * n :]
        # What this input says of a move of a round is how far the in-round player prefers another one.
        changes, weakest, moves = b.items[:, J.TOLD :].view(-1, 2, J.EFFECT), b.items[:, J.WEAKEST], (b.areas >= J.MOVE).float()
        flag = (weakest * (1 - moves))[:, None, None].expand(-1, 2, 1)
        scene = self.scene(state).index_select(0, whose)
        inner = F.silu((scene + self.thing(things))[:, None] + self.change(torch.cat([changes, flag], -1)))
        acts = self.acts(things).float() + self.rate(inner).float().diagonal(dim1=1, dim2=2)
        acts = acts + (changes * self.weigh(state).float().index_select(0, whose)[:, None]).sum(-1)
        prefer = 10 * weakest * moves * self.agree(state).float().exp()[:, 0].index_select(0, whose)
        acts = acts + torch.stack([prefer, torch.zeros_like(prefer)], -1)
        # Whether to skip a blind for its tag is asked first, and all else there is to do shares what that leaves.
        tags, at = (b.areas == J.TAG)[:, None], whose * most + which
        acts = torch.where(tags, self.skip(things).float(), acts)
        acts = acts.new_zeros(n * most, 2).index_copy(0, at, acts).view(n, -1)
        tags = tags.new_zeros(n * most, 2).index_copy(0, at, tags.expand(-1, 2)).view(n, -1)
        scores = torch.cat([self.verbs(state).float(), acts], -1).masked_fill(~b.offered, -torch.inf)
        skips = torch.cat([tags.new_zeros(n, J.VERBS), tags], -1)
        rest = scores.masked_fill(skips, -torch.inf).logsumexp(-1, keepdim=True)
        return torch.where(skips, scores + rest, scores), self._chances(b, x)


ENGINE = {"commit": J.COMMIT, "digest": J.DIGEST}  # the one at hand


def save(path: Path, shape: Shape, engine: dict | None, state: dict) -> None:
    """In one go: whoever reads the file finds all of it. `engine` is the one the weights were last trained with, if known."""
    part = path.with_suffix(".part")
    torch.save({"shape": asdict(shape), "inputs": J.INPUTS, "engine": engine, **state}, part)
    part.replace(path)


def check_inputs(path: Path, inputs: int | None) -> None:
    """Refuses the weights in `path`, trained on version `inputs` of what the engine tells, if this one tells other things."""
    # Files that do not say are older than the first change of the inputs, own-agent-v1 among them.
    inputs = 1 if inputs is None else inputs
    if inputs != J.INPUTS:
        raise ValueError(f"{path} was trained on version {inputs} of the engine's inputs, and this engine gives version {J.INPUTS}")


def load(path: Path, device: torch.device) -> dict:
    """What `save` kept. An engine that tells a network other things than it was trained on does not get it; one that only
    works differently does."""
    kept = torch.load(path, map_location=device, weights_only=True)
    check_inputs(path, kept.get("inputs"))
    return kept
