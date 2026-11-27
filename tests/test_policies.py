from __future__ import annotations

import torch

from cover_real.constants import IMAGE_SIZE, MAIN_CAM_KEY, STATE_KEY, WRIST_CAM_KEY
from cover_real.data.episode_dataset import IMAGENET_STATS
from cover_real.policies import ACTConfig, ACTPolicy, DiffusionConfig, DiffusionPolicy, load_policy, save_policy


def _dummy_stats(dim: int) -> dict:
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
        state_dim=8,
        action_dim=8,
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
    stats = _dummy_stats(8)
    policy = DiffusionPolicy(cfg, stats)

    batch = {
        STATE_KEY: torch.randn(2, 2, 8),
        MAIN_CAM_KEY: torch.rand(2, 2, 3, *IMAGE_SIZE),
        WRIST_CAM_KEY: torch.rand(2, 2, 3, *IMAGE_SIZE),
        "action": torch.randn(2, 8, 8),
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
        STATE_KEY: torch.zeros(1, 8),
        MAIN_CAM_KEY: torch.rand(1, 3, *IMAGE_SIZE),
        WRIST_CAM_KEY: torch.rand(1, 3, *IMAGE_SIZE),
    }
    a0 = policy.select_action(obs)
    assert a0.shape == (1, 8)
    peek1 = policy.peek_next_action()
    assert peek1 is not None and peek1.shape == (1, 8)
    a1 = policy.select_action(obs)
    assert torch.allclose(a1, peek1, atol=1e-5)

    # Save & reload with DDIM override (no stats required at load time)
    ckpt_path = tmp_path / "diffusion_policy.pt"
    save_policy(policy, ckpt_path)
    loaded = load_policy(ckpt_path, device="cpu", ddim_steps=5)
    assert isinstance(loaded, DiffusionPolicy)
    assert loaded.config.noise_scheduler_type == "DDIM"
    assert loaded.diffusion.num_inference_steps == 5
    out = loaded.select_action(obs)
    assert out.shape == (1, 8) and torch.isfinite(out).all()


def test_act_policy_train_chunk_ensemble_and_save_load(tmp_path):
    cfg = ACTConfig(
        state_dim=7,
        action_dim=7,
        chunk_size=6,
        n_action_steps=3,
        dim_model=64,
        n_heads=4,
        dim_feedforward=128,
        n_encoder_layers=1,
        n_decoder_layers=1,
        n_vae_encoder_layers=1,
        use_vae=True,
        latent_dim=16,
        pretrained_backbone_weights=None,
    )
    stats = _dummy_stats(7)
    policy = ACTPolicy(cfg, stats)

    batch = {
        STATE_KEY: torch.randn(2, 7),
        MAIN_CAM_KEY: torch.rand(2, 3, *IMAGE_SIZE),
        WRIST_CAM_KEY: torch.rand(2, 3, *IMAGE_SIZE),
        "action": torch.randn(2, 6, 7),
        "action_is_pad": torch.zeros(2, 6, dtype=torch.bool),
    }
    policy.train()
    loss, loss_dict = policy.compute_loss(batch)
    loss.backward()
    assert torch.isfinite(loss)
    assert "l1_loss" in loss_dict and "kld_loss" in loss_dict

    policy.eval()
    policy.reset()
    obs = {
        STATE_KEY: torch.zeros(1, 7),
        MAIN_CAM_KEY: torch.rand(1, 3, *IMAGE_SIZE),
        WRIST_CAM_KEY: torch.rand(1, 3, *IMAGE_SIZE),
    }
    a0 = policy.select_action(obs)
    peek1 = policy.peek_next_action()
    assert a0.shape == (1, 7)
    assert peek1 is not None and peek1.shape == (1, 7)
    a1 = policy.select_action(obs)
    assert torch.allclose(a1, peek1, atol=1e-5)

    ckpt_path = tmp_path / "act_policy.pt"
    save_policy(policy, ckpt_path)
    loaded = load_policy(ckpt_path, device="cpu")
    assert isinstance(loaded, ACTPolicy)
    assert loaded.select_action(obs).shape == (1, 7)

    # Also verify temporal ensembling mode
    cfg_te = ACTConfig(
        state_dim=7,
        action_dim=7,
        chunk_size=4,
        n_action_steps=1,
        temporal_ensemble_coeff=0.01,
        dim_model=64,
        n_heads=4,
        dim_feedforward=128,
        n_encoder_layers=1,
        n_decoder_layers=1,
        use_vae=False,
        pretrained_backbone_weights=None,
    )
    policy_te = ACTPolicy(cfg_te, stats)
    policy_te.eval()
    t0 = policy_te.select_action(obs)
    t1 = policy_te.select_action(obs)
    assert t0.shape == (1, 7) and t1.shape == (1, 7)
