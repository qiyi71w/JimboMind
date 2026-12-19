from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip('torch')
from jimbomind.clear_head import Episodes, Recompute


def test_decided_games_only_across_rollouts():
    games = Episodes(3)
    # A boss win by survival (including Mr. Bones), a short loss and a timeout.
    for t in range(64):
        games.observe(np.array([8, 2, 5]), np.zeros(3), np.array([0, t == 63, 0]), np.zeros(3))
    x = torch.arange(64.).reshape(64, 1, 1).expand(-1, 3, -1).clone()
    [(short, won)] = games.finish(x)
    assert not won and len(short) == 64
    x.zero_()  # the PPO buffer is reused
    games.observe(np.array([9, 1, 5]), np.array([1, 0, 0]), np.zeros(3), np.array([0, 0, 1]))
    games.observe(np.array([10, 1, 1]), np.ones(3), np.array([1, 0, 0]), np.zeros(3))
    [(long, won)] = games.finish(torch.full((2, 3, 1), 64.))
    assert won and long.flatten().tolist() == list(range(65))
    # Neither the endless loss nor the truncated game produces another label.
    assert games.pending_rows == 3


def test_shared_gradient_is_game_weighted_and_policy_does_not_use_head():
    class Policy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.shared = torch.nn.Linear(1, 1, bias=False)
            self.v = torch.nn.Linear(1, 1)

        def forward(self, x):
            return x, self.v(self.shared(x)).flatten()

    model = Policy()
    head = torch.nn.Linear(1, 1, bias=False)
    model.shared.weight.data.zero_()
    head.weight.data.fill_(1.)
    cfg = SimpleNamespace(num_envs=1, num_steps=4, minibatch_size=2, microbatch_size=1)
    aux = Recompute(cfg, model, head, 13)
    model.clear = head
    for ante, blinds, lost in [(8, 0, 0), (8, 0, 0), (9, 1, 1), (1, 0, 1)]:
        aux.games.observe(np.array([ante]), np.array([blinds]), np.array([lost]), np.zeros(1))
    x = torch.tensor([[3.], [3.], [3.], [1.]])
    # Three win decisions at x=3 vs one loss at x=1. At logit zero the
    # shared gradient is .1 * (-1.5 + .5) / 2, regardless of chunking.
    aux.prepare(SimpleNamespace(x=x[:, None, :]))
    algo = SimpleNamespace(cfg=cfg, dev=x.device, amp=False)
    for _ in range(2):
        aux.backward(algo)
    assert model.shared.weight.grad.item() / 2 == pytest.approx(-.05)
    assert model.v.weight.grad is None
    head.register_forward_hook(lambda *_: pytest.fail('evaluation called the clear head'))
    model.eval()(x)


def test_documented_probe_flags_reach_reservation_guard(tmp_path, monkeypatch):
    pytest.importorskip('antezero_agent')
    pytest.importorskip('antezero_sim')
    pytest.importorskip('yaml')
    from jimbomind.probe import main

    out = tmp_path / 'probe'
    monkeypatch.setattr('sys.argv', ['probe', '--source', 'source.pt', '--wheel', 'sim.whl',
                                     '--run', 'run.json', '--out', str(out), '--seconds', '610',
                                     '--start', '1310724096', '--stream', '1234'])
    with pytest.raises(ValueError, match='historical or cross-group overlap'):
        main()
    assert not out.exists()
