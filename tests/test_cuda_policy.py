"""CUDA greedy inference on the same decision alone and in mixed batches."""
import numpy as np
import pytest

from jimbomind.agent import GreedyPolicy
from jimbomind.invariance import _rows
from jimbomind.panel import load_panel
from jimbomind.simenv import EvalSettings, SimEnv


@pytest.mark.parametrize("autocast", ["auto", "none", "bf16"])
def test_cuda_decision_is_independent_of_batch_size_and_longer_neighbours(tmp_path, autocast):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    sim = pytest.importorskip("antezero_sim")
    models = pytest.importorskip("antezero_agent.models")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        net = models.Policy(sim.balatro_obs_layout()[0], layers=1)
    path = tmp_path / "model.pt"
    torch.save({"model": net.state_dict(), "config": {"d_model": 256, "layers": 1, "heads": 8, "deck_emb": False}}, path)
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    old_cudnn = torch.backends.cudnn.allow_tf32
    try:
        # A process may start with TF32 enabled even when no autocast was requested.
        bf16 = autocast == "bf16"
        torch.backends.cuda.matmul.allow_tf32 = not bf16
        torch.backends.cudnn.allow_tf32 = not bf16
        policy = GreedyPolicy(path, device="cuda", autocast=autocast)
        inference = policy.identity()["agent"]["inference"]
        assert inference["autocast"] == ("bf16" if bf16 else "none")
        assert inference["tf32"] is bf16
        assert torch.backends.cuda.matmul.allow_tf32 is bf16
        assert torch.backends.cudnn.allow_tf32 is bf16
        rows = _rows(SimEnv.dims())
        opening = load_panel().openings[0]
        SimEnv(EvalSettings()).reset(opening.deck, opening.seed, rows)
        full = [np.repeat(x[None], 256, axis=0) for x in rows]
        # A deck of special cards needs more tokens than an ordinary opening.
        long = [x[:1].copy() for x in full]
        deck = net.part(torch.from_numpy(long[0]), "deck")
        deck[..., 4] = (deck[..., 0] > 0).float()
        single = policy.forward(*(x[:1] for x in full))
        env = SimEnv(EvalSettings())
        env.reset(opening.deck, opening.seed, rows)
        env.step(2, [], rows)  # select the blind
        hand = [x[None] for x in rows]
        n, h, k = net.row_lens(torch.from_numpy(np.concatenate((full[0][:1], hand[0], long[0])))).tolist()
        assert n < h <= 48 < k
        assert rows[2][0]  # a legal play with card picks
        play = policy.forward(*hand, actions=[0])[0][0]
        assert play[1] >= 0
        longer = policy.forward(*long)
        together = policy.forward(*full)
        mixed = [np.concatenate((x[:1], y, z, x[1:])) for x, y, z in zip(full, long, hand)]
        forced = np.full(258, -1, np.int32)
        forced[2] = 0
        actual = policy.forward(*mixed, actions=forced)
        np.testing.assert_array_equal(actual[0][2], play)
        for one, other, batch, result in zip(single, longer, together, actual):
            np.testing.assert_array_equal(batch[-1], one[0])
            np.testing.assert_array_equal(result[0], one[0])
            np.testing.assert_array_equal(result[1], other[0])
            np.testing.assert_array_equal(result[-1], one[0])
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32
        torch.backends.cudnn.allow_tf32 = old_cudnn
