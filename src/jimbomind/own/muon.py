"""Muon (Jordan et al., 2024) for the hidden matrices of a network and AdamW for the rest, as one optimizer. Muon steps along
the momentum of a matrix with all its directions made equally long, so that what few examples ask for is learned too."""

import torch
from torch import nn

# How much of a step the encoders of the inputs take. In whole ones they used up most of what an update may change of the policy
# and only wandered; now that is left to the layers that get somewhere.
CALM = 0.1


class Muon(torch.optim.Optimizer):
    """Every parameter group holds matrices of one shape, which are worked on together."""

    def __init__(self, matrices: list[nn.Parameter], lr: float, decay: float, momentum: float) -> None:
        shapes: dict[torch.Size, list[nn.Parameter]] = {}
        for p in matrices:
            shapes.setdefault(p.shape, []).append(p)
        super().__init__([{"params": ps} for ps in shapes.values()], {"lr": lr, "decay": decay, "momentum": momentum})

    @torch.no_grad()
    def step(self) -> None:
        for group in self.param_groups:
            ps, lr = group["params"], group["lr"]
            grads = torch.stack([p.grad for p in ps])
            state = self.state[ps[0]]
            if not state:
                state["momentum"] = torch.zeros_like(grads)
            state["momentum"].mul_(group["momentum"]).add_(grads)
            x = grads.add(state["momentum"], alpha=group["momentum"])
            rows, columns = x.shape[1:]
            if rows > columns:
                x = x.mT
            # Newton-Schulz iterations take the singular values to around 1.
            x = x / x.norm(dim=(1, 2), keepdim=True).clamp_min(1e-12)
            for _ in range(5):
                square = x @ x.mT
                x = 3.4445 * x + (2.0315 * (square @ square) - 4.775 * square) @ x
            if rows > columns:
                x = x.mT
            # As long as a step of Adam (Liu et al., 2025).
            torch._foreach_mul_(ps, 1 - lr * group["decay"])
            torch._foreach_add_(ps, list(x.unbind()), alpha=-lr * 0.2 * max(rows, columns) ** 0.5)


class Optimizer:
    """For networks whose hidden matrices are those in `blocks` and whose inputs are encoded by `item` and `world`."""

    def __init__(self, net: nn.Module, lr: float, decay: float = 1e-3, momentum: float = 0.95) -> None:
        hidden = {name for name, p in net.named_parameters() if "blocks." in name and name.endswith(".weight") and p.ndim > 1}
        matrices = [p for name, p in net.named_parameters() if name in hidden]
        rest = [p for name, p in net.named_parameters() if name not in hidden]
        # Adam's averages reach back half as far, its squares ten times as far as that.
        reach = 2 * (1 - momentum)
        self.parts = [
            Muon(matrices, lr, decay, momentum),
            torch.optim.AdamW(rest, lr=lr, betas=(1 - reach, 1 - reach / 10), eps=1e-6, weight_decay=decay, fused=True),
        ]
        self.calm = [p for name, p in net.named_parameters() if name.split(".")[0] in ("item", "world")]

    def set_lr(self, lr: float) -> None:
        for part in self.parts:
            for group in part.param_groups:
                group["lr"] = lr

    def zero_grad(self) -> None:
        for part in self.parts:
            part.zero_grad(set_to_none=True)

    @torch.no_grad()
    def step(self) -> None:
        before = [p.clone() for p in self.calm]
        for part in self.parts:
            part.step()
        torch._foreach_lerp_(self.calm, before, 1 - CALM)

    def state_dict(self) -> list[dict]:
        return [part.state_dict() for part in self.parts]

    def load_state_dict(self, state: list[dict]) -> None:
        """What the averages were; how to go on is as given here."""
        for part, s in zip(self.parts, state, strict=True):
            how = [{k: v for k, v in group.items() if k != "params"} for group in part.param_groups]
            part.load_state_dict(s)
            for group, h in zip(part.param_groups, how, strict=True):
                group.update(h)
