"""Checkpoints in the AnteZero 4475dad format: {"model": state dict, "config": antezero_agent.models.model_config}."""


def init_checkpoint(path, seed=0):
    """Writes a randomly initialised network of AnteZero's baseline shape (d256 x 6 layers x 8 heads, deck and stake
    embeddings, HL-Gauss value head of 64 bins over [-2, 78]) in the format of the trainer's model.pt. The card text
    embeddings stay random too (no `embed_from`)."""
    import antezero_sim
    import torch
    from antezero_agent import models
    from antezero_agent.config import Config

    cfg = Config()
    cfg.d_model, cfg.layers, cfg.heads, cfg.value_bins = 256, 6, 8, 64
    cfg.compile, cfg.embed_from = False, ""
    torch.manual_seed(seed)
    groups, _ = antezero_sim.balatro_obs_layout()
    net = models.build(cfg, groups, torch.device("cpu"))
    torch.save({"model": net.model.state_dict(), "config": models.model_config(cfg)}, path)
