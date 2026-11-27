from __future__ import annotations

import torch
from tensordict import TensorDict
from torchrl.data import LazyTensorStorage, TensorDictReplayBuffer

from cover_real.constants import BASE_ACTION_KEY, IMAGE_SIZE, MAIN_CAM_KEY, STATE_KEY, WRIST_CAM_KEY
from cover_real.lane import LaNERewardShaper, MLPE2C


def _fake_dino_embed(main_u8: torch.Tensor, wrist_u8: torch.Tensor) -> torch.Tensor:
    """Deterministic fast 768-D mock embedding (384 main + 384 wrist) for CPU unit tests."""
    b = main_u8.shape[0]
    m_mean = main_u8.float().mean(dim=(1, 2, 3), keepdim=False).unsqueeze(-1) / 255.0
    w_mean = wrist_u8.float().mean(dim=(1, 2, 3), keepdim=False).unsqueeze(-1) / 255.0
    idx = torch.linspace(0.1, 1.0, 384, device=main_u8.device).unsqueeze(0)
    return torch.cat([m_mean * idx, w_mean * idx], dim=1).reshape(b, 768)


def _make_demo_rb(num_episodes: int = 2, ep_len: int = 4, action_dim: int = 8) -> TensorDictReplayBuffer:
    total = num_episodes * ep_len
    rb = TensorDictReplayBuffer(storage=LazyTensorStorage(max_size=total), batch_size=4)
    for ep in range(num_episodes):
        for t in range(ep_len):
            done = t == (ep_len - 1)
            td = TensorDict(
                {
                    "obs": TensorDict(
                        {
                            STATE_KEY: torch.zeros(action_dim),
                            BASE_ACTION_KEY: torch.zeros(action_dim),
                            MAIN_CAM_KEY: torch.full((3, *IMAGE_SIZE), (t + 1) * 20, dtype=torch.uint8),
                            WRIST_CAM_KEY: torch.full((3, *IMAGE_SIZE), (t + 1) * 30, dtype=torch.uint8),
                        },
                        batch_size=[],
                    ),
                    "action": torch.full((action_dim,), 0.1 * t),
                    "gamma": torch.tensor(0.99),
                    "nonterminal": torch.tensor(not done),
                    "next": TensorDict(
                        {
                            "obs": TensorDict(
                                {
                                    STATE_KEY: torch.zeros(action_dim),
                                    BASE_ACTION_KEY: torch.zeros(action_dim),
                                    MAIN_CAM_KEY: torch.full((3, *IMAGE_SIZE), (t + 2) * 20, dtype=torch.uint8),
                                    WRIST_CAM_KEY: torch.full((3, *IMAGE_SIZE), (t + 2) * 30, dtype=torch.uint8),
                                },
                                batch_size=[],
                            ),
                            "done": torch.tensor(done),
                            "reward": torch.tensor(1.0 if done else 0.0),
                        },
                        batch_size=[],
                    ),
                },
                batch_size=[],
            ).unsqueeze(0)
            rb.extend(td)
    return rb


def test_mlp_e2c_forward_and_loss():
    model = MLPE2C(obs_shape=(384,), action_dim=8, z_dimension=8)
    obs = torch.randn(6, 384)
    act = torch.randn(6, 8)
    nxt = torch.randn(6, 384)
    dkl, mse, ref_kl, pred = model(obs, act, nxt)
    loss = dkl + mse * 384 + ref_kl
    loss.backward()
    assert pred.shape == (6, 384)
    assert torch.isfinite(loss)


def test_lane_reward_shaper_decoupled_and_unified():
    rb = _make_demo_rb(num_episodes=2, ep_len=4, action_dim=8)
    shaper = LaNERewardShaper(
        device=torch.device("cpu"),
        action_dim=8,
        offline_rb=rb,
        p_reward=0.1,
        action_l2_reg_weight=0.05,
        reward_type="reward_pbrs_no_mask_nstep_weighted_time",
        e2c_mode="decoupled",
        z_dim=8,
        embed_fn=_fake_dino_embed,
    )
    shaper.precompute_buffer_dino(rb)
    shaper.initialize_demos()

    batch = rb.sample(4)
    orig_rew = batch["next", "reward"].clone()
    # Add non-zero residual action (action != base_action) to trigger L2 penalty
    batch["action"] = batch["obs", BASE_ACTION_KEY] + 0.2
    stats = shaper.shape_reward(batch)

    assert "lane/PBRS_dense_avg" in stats
    assert stats["lane/action_l2_penalty"] > 0.0
    assert not torch.allclose(batch["next", "reward"], orig_rew)

    # Also test unified mode + E2C update
    rb_u = _make_demo_rb(num_episodes=2, ep_len=4, action_dim=7)
    shaper_u = LaNERewardShaper(
        device=torch.device("cpu"),
        action_dim=7,
        offline_rb=rb_u,
        p_reward=0.1,
        action_l2_reg_weight=0.01,
        reward_type="reward_pbrs_unified_no_mask_nstep",
        e2c_mode="unified",
        z_dim=8,
        embed_fn=_fake_dino_embed,
    )
    shaper_u.precompute_buffer_dino(rb_u)
    e2c_metrics = shaper_u.update_e2c(num_updates=2, batch_size=4, mse_tol=None)
    assert "lane/e2c_loss_u" in e2c_metrics
    shaper_u.initialize_demos()
    batch_u = rb_u.sample(4)
    stats_u = shaper_u.shape_reward(batch_u)
    assert "lane/S_unified_next_avg" in stats_u
