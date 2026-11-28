from __future__ import annotations

import pytest
import torch

from cover_real.constants import IMAGE_SIZE, MAIN_CAM_KEY, PIPER_ACTION_DIM, STATE_KEY, WRIST_CAM_KEY
from cover_real.data.episode_dataset import IMAGENET_STATS
from cover_real.policies import DiffusionConfig, DiffusionPolicy, load_policy, load_policy_from_payload, save_policy


def _dummy_stats(dim: int = PIPER_ACTION_DIM) -> dict:
    return {
        STATE_KEY: {
            "min": [-30.0] * dim,
            "max": [30.0] * dim,
            "mean": [0.0] * dim,
            "std": [10.0] * dim,
        },
        "action": {
            "min": [-30.0] * dim,
            "max": [30.0] * dim,
            "mean": [0.0] * dim,
            "std": [10.0] * dim,
        },
        MAIN_CAM_KEY: IMAGENET_STATS,
        WRIST_CAM_KEY: IMAGENET_STATS,
    }


def test_diffusion_policy_train_infer_peek_and_save_load(tmp_path):
    cfg = DiffusionConfig(
        state_dim=PIPER_ACTION_DIM,
        action_dim=PIPER_ACTION_DIM,
        n_obs_steps=2,
        horizon=8,
        n_action_steps=4,
        down_dims=(32, 64),
        diffusion_step_embed_dim=32,
        spatial_softmax_num_keypoints=8,
        num_train_timesteps=20,
        num_inference_steps=4,
        crop_shape=(112, 112),
    )
    stats = _dummy_stats(PIPER_ACTION_DIM)
    policy = DiffusionPolicy(cfg, stats)

    batch = {
        STATE_KEY: torch.randn(2, 2, PIPER_ACTION_DIM),
        MAIN_CAM_KEY: torch.rand(2, 2, 3, *IMAGE_SIZE),
        WRIST_CAM_KEY: torch.rand(2, 2, 3, *IMAGE_SIZE),
        "action": torch.randn(2, 8, PIPER_ACTION_DIM),
        "action_is_pad": torch.zeros(2, 8, dtype=torch.bool),
    }
    policy.train()
    loss, loss_dict = policy.compute_loss(batch)
    loss.backward()
    assert torch.isfinite(loss)
    assert "loss" in loss_dict

    policy.eval()
    policy.reset()
    obs = {
        STATE_KEY: torch.zeros(1, PIPER_ACTION_DIM),
        MAIN_CAM_KEY: torch.rand(1, 3, *IMAGE_SIZE),
        WRIST_CAM_KEY: torch.rand(1, 3, *IMAGE_SIZE),
    }
    a0 = policy.select_action(obs)
    assert a0.shape == (1, PIPER_ACTION_DIM)
    peek1 = policy.peek_next_action()
    assert peek1 is not None and peek1.shape == (1, PIPER_ACTION_DIM)
    a1 = policy.select_action(obs)
    assert torch.allclose(a1, peek1, atol=1e-5)

    ckpt_path = tmp_path / "diffusion_policy.pt"
    save_policy(policy, ckpt_path)
    loaded = load_policy(ckpt_path, device="cpu", ddim_steps=5)
    assert isinstance(loaded, DiffusionPolicy)
    assert loaded.config.noise_scheduler_type == "DDIM"
    assert loaded.diffusion.num_inference_steps == 5
    out = loaded.select_action(obs)
    assert out.shape == (1, PIPER_ACTION_DIM) and torch.isfinite(out).all()


def test_load_policy_rejects_non_diffusion():
    with pytest.raises(ValueError, match="diffusion"):
        load_policy_from_payload({"policy_type": "act", "config": {}, "state_dict": {}})
