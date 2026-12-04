from __future__ import annotations

import numpy as np
import torch
from tensordict import TensorDict

from cover_real.constants import BASE_ACTION_KEY, IMAGE_SIZE, MAIN_CAM_KEY, PIPER_ACTION_DIM, STATE_KEY, WRIST_CAM_KEY
from cover_real.data.episode_dataset import EpisodeDataset, EpisodeRecorder
from cover_real.policies.diffusion import DiffusionConfig, DiffusionPolicy
from cover_real.rl.buffers import compute_episode_multistep, make_replay_buffer, populate_offline_buffer
from cover_real.rl.config import ActorConfig, CriticConfig, QAgentConfig, VitEncoderConfig
from cover_real.rl.normalization import ActionScaler, StateStandardizer
from cover_real.rl.q_agent import ActorInferenceAgent, QAgent
from cover_real.rl.utils import eval_mode


def test_compute_episode_multistep_exact_nstep_and_terminal_handling():
    T = 4
    td = TensorDict(
        {
            "obs": TensorDict({STATE_KEY: torch.arange(T, dtype=torch.float32).unsqueeze(-1)}, batch_size=[T]),
            "action": torch.zeros(T, PIPER_ACTION_DIM),
            "next": TensorDict(
                {
                    "obs": TensorDict(
                        {STATE_KEY: (torch.arange(T, dtype=torch.float32) + 1.0).unsqueeze(-1)}, batch_size=[T]
                    ),
                    "reward": torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float32),
                    "done": torch.tensor([False, False, False, True]),
                },
                batch_size=[T],
            ),
        },
        batch_size=[T],
    )
    out = compute_episode_multistep(td, n_steps=3, gamma=0.99)
    assert out.shape == torch.Size([4])
    assert out["steps_to_next_obs"].tolist() == [3, 3, 2, 1]
    assert out["nonterminal"].tolist() == [True, False, False, False]
    assert torch.allclose(
        out["next", "reward"],
        torch.tensor([0.0, 0.99**2, 0.99, 1.0], dtype=torch.float32),
        atol=1e-5,
    )
    assert out["next", "obs", STATE_KEY].squeeze(-1).tolist() == [3.0, 4.0, 4.0, 4.0]


def test_q_agent_update_and_lightweight_actor_inference_sync():
    cfg = QAgentConfig(
        device="cpu",
        actor_lr=1e-3,
        critic_lr=1e-3,
        vit=VitEncoderConfig(depth=1, embed_dim=32, num_heads=4),
        critic=CriticConfig(hidden_dim=64, spatial_emb=64, num_q=4, num_layers=1),
        actor=ActorConfig(
            feature_dim=32,
            hidden_dim=64,
            num_layers=1,
            action_scale=0.1,
            actor_last_layer_init_scale=0.0,
        ),
    )
    agent = QAgent(
        obs_shape=(3, *IMAGE_SIZE),
        prop_shape=(PIPER_ACTION_DIM,),
        action_dim=PIPER_ACTION_DIM,
        rl_cameras=[MAIN_CAM_KEY, WRIST_CAM_KEY],
        cfg=cfg,
        residual_actor=True,
    )

    single_obs = {
        STATE_KEY: torch.randn(PIPER_ACTION_DIM),
        BASE_ACTION_KEY: torch.zeros(PIPER_ACTION_DIM),
        MAIN_CAM_KEY: torch.randint(0, 255, (3, *IMAGE_SIZE), dtype=torch.uint8),
        WRIST_CAM_KEY: torch.randint(0, 255, (3, *IMAGE_SIZE), dtype=torch.uint8),
    }

    with eval_mode(agent):
        init_act = agent.act(single_obs, eval_mode=True, cpu=True)
    assert torch.allclose(init_act, torch.zeros(PIPER_ACTION_DIM), atol=1e-6)

    B = 4
    batch = TensorDict(
        {
            "obs": TensorDict(
                {
                    STATE_KEY: torch.randn(B, PIPER_ACTION_DIM),
                    BASE_ACTION_KEY: torch.zeros(B, PIPER_ACTION_DIM),
                    MAIN_CAM_KEY: torch.randint(0, 255, (B, 3, *IMAGE_SIZE), dtype=torch.uint8),
                    WRIST_CAM_KEY: torch.randint(0, 255, (B, 3, *IMAGE_SIZE), dtype=torch.uint8),
                },
                batch_size=[B],
            ),
            "action": torch.randn(B, PIPER_ACTION_DIM).clamp(-1.0, 1.0),
            "gamma": torch.full((B,), 0.99**3),
            "nonterminal": torch.tensor([True, True, False, True]),
            "next": TensorDict(
                {
                    "obs": TensorDict(
                        {
                            STATE_KEY: torch.randn(B, PIPER_ACTION_DIM),
                            BASE_ACTION_KEY: torch.zeros(B, PIPER_ACTION_DIM),
                            MAIN_CAM_KEY: torch.randint(0, 255, (B, 3, *IMAGE_SIZE), dtype=torch.uint8),
                            WRIST_CAM_KEY: torch.randint(0, 255, (B, 3, *IMAGE_SIZE), dtype=torch.uint8),
                        },
                        batch_size=[B],
                    ),
                    "reward": torch.tensor([0.0, 0.1, 1.0, 0.0]),
                    "done": torch.tensor([False, False, True, False]),
                },
                batch_size=[B],
            ),
        },
        batch_size=[B],
    )
    metrics = agent.update(batch, stddev=0.05, update_actor=True)
    assert "train/critic_loss" in metrics and "train/actor_loss_total" in metrics

    infer_agent = ActorInferenceAgent(
        obs_shape=(3, *IMAGE_SIZE),
        prop_shape=(PIPER_ACTION_DIM,),
        action_dim=PIPER_ACTION_DIM,
        rl_cameras=[MAIN_CAM_KEY, WRIST_CAM_KEY],
        cfg=cfg,
        residual_actor=True,
    )
    infer_agent.load_actor_state_dict(agent.actor_state_dict())

    with eval_mode(agent):
        expected_act = agent.act(single_obs, eval_mode=True, cpu=True)
    actual_act = infer_agent.act(single_obs, eval_mode=True, cpu=True)
    assert torch.allclose(expected_act, actual_act, atol=1e-6)
    assert not torch.allclose(actual_act, torch.zeros(PIPER_ACTION_DIM), atol=1e-6)


def test_populate_offline_buffer_resets_diffusion_policy_per_episode(tmp_path):
    rec = EpisodeRecorder(tmp_path / "demos", robot_type="piper", fps=30, state_dim=PIPER_ACTION_DIM, action_dim=PIPER_ACTION_DIM)
    for ep in range(2):
        for t in range(4):
            rec.add_step(
                state=np.full(PIPER_ACTION_DIM, float(t + ep), dtype=np.float32),
                main_img=np.full((3, *IMAGE_SIZE), 50, dtype=np.uint8),
                wrist_img=np.full((3, *IMAGE_SIZE), 80, dtype=np.uint8),
                action=np.full(PIPER_ACTION_DIM, float(t + 1), dtype=np.float32),
            )
        rec.save_episode()

    ds = EpisodeDataset(tmp_path / "demos")
    scaler = ActionScaler.from_dataset_stats(ds.stats["action"], action_scale=0.1)
    stdizer = StateStandardizer.from_dataset_stats(ds.stats[STATE_KEY])
    diff_cfg = DiffusionConfig(
        state_dim=PIPER_ACTION_DIM,
        action_dim=PIPER_ACTION_DIM,
        n_obs_steps=2,
        horizon=8,
        n_action_steps=4,
        down_dims=(32, 64),
        diffusion_step_embed_dim=32,
        spatial_softmax_num_keypoints=8,
        num_train_timesteps=10,
        num_inference_steps=2,
        noise_scheduler_type="DDIM",
        pretrained_backbone_weights=None,
    )
    policy = DiffusionPolicy(diff_cfg, ds.stats)
    reset_calls = 0
    orig_reset = policy.reset

    def tracked_reset(*args, **kwargs):
        nonlocal reset_calls
        reset_calls += 1
        return orig_reset(*args, **kwargs)

    policy.reset = tracked_reset
    rb = make_replay_buffer(max_size=16, batch_size=4, scratch_dir=tmp_path / "rb")
    added = populate_offline_buffer(
        dataset=ds,
        rb=rb,
        action_scaler=scaler,
        state_standardizer=stdizer,
        n_steps=3,
        gamma=0.99,
        base_policy=policy,
        device="cpu",
    )
    assert added == 6
    assert len(rb) == 6
    assert reset_calls == 2


def test_actor_mask_gripper_residual_zeros_mean_noise_and_update():
    cfg = QAgentConfig(
        device="cpu",
        actor_lr=1e-3,
        critic_lr=1e-3,
        vit=VitEncoderConfig(depth=1, embed_dim=32, num_heads=4),
        critic=CriticConfig(hidden_dim=64, spatial_emb=64, num_q=4, num_layers=1),
        actor=ActorConfig(
            feature_dim=32,
            hidden_dim=64,
            num_layers=1,
            action_scale=0.1,
            actor_last_layer_init_scale=0.05,
            mask_gripper_residual=True,
        ),
    )
    assert "action_mask" not in QAgent(
        obs_shape=(3, *IMAGE_SIZE),
        prop_shape=(PIPER_ACTION_DIM,),
        action_dim=PIPER_ACTION_DIM,
        rl_cameras=[MAIN_CAM_KEY, WRIST_CAM_KEY],
        cfg=cfg,
        residual_actor=True,
    ).actor.state_dict()

    agent = QAgent(
        obs_shape=(3, *IMAGE_SIZE),
        prop_shape=(PIPER_ACTION_DIM,),
        action_dim=PIPER_ACTION_DIM,
        rl_cameras=[MAIN_CAM_KEY, WRIST_CAM_KEY],
        cfg=cfg,
        residual_actor=True,
    )
    single_obs = {
        STATE_KEY: torch.randn(PIPER_ACTION_DIM),
        BASE_ACTION_KEY: torch.zeros(PIPER_ACTION_DIM),
        MAIN_CAM_KEY: torch.randint(0, 255, (3, *IMAGE_SIZE), dtype=torch.uint8),
        WRIST_CAM_KEY: torch.randint(0, 255, (3, *IMAGE_SIZE), dtype=torch.uint8),
    }

    with eval_mode(agent):
        det_act = agent.act(single_obs, eval_mode=True, cpu=True)
        noisy_act = agent.act(single_obs, eval_mode=False, stddev=0.05, cpu=True)
    assert float(det_act[-1].abs()) == 0.0
    assert float(noisy_act[-1].abs()) == 0.0
    assert float(det_act[:-1].abs().max()) > 0.0

    B = 4
    batch = TensorDict(
        {
            "obs": TensorDict(
                {
                    STATE_KEY: torch.randn(B, PIPER_ACTION_DIM),
                    BASE_ACTION_KEY: torch.zeros(B, PIPER_ACTION_DIM),
                    MAIN_CAM_KEY: torch.randint(0, 255, (B, 3, *IMAGE_SIZE), dtype=torch.uint8),
                    WRIST_CAM_KEY: torch.randint(0, 255, (B, 3, *IMAGE_SIZE), dtype=torch.uint8),
                },
                batch_size=[B],
            ),
            "action": torch.randn(B, PIPER_ACTION_DIM).clamp(-1.0, 1.0),
            "gamma": torch.full((B,), 0.99**3),
            "nonterminal": torch.tensor([True, True, False, True]),
            "next": TensorDict(
                {
                    "obs": TensorDict(
                        {
                            STATE_KEY: torch.randn(B, PIPER_ACTION_DIM),
                            BASE_ACTION_KEY: torch.zeros(B, PIPER_ACTION_DIM),
                            MAIN_CAM_KEY: torch.randint(0, 255, (B, 3, *IMAGE_SIZE), dtype=torch.uint8),
                            WRIST_CAM_KEY: torch.randint(0, 255, (B, 3, *IMAGE_SIZE), dtype=torch.uint8),
                        },
                        batch_size=[B],
                    ),
                    "reward": torch.tensor([0.0, 0.1, 1.0, 0.0]),
                    "done": torch.tensor([False, False, True, False]),
                },
                batch_size=[B],
            ),
        },
        batch_size=[B],
    )
    metrics = agent.update(batch, stddev=0.05, update_actor=True)
    assert torch.isfinite(torch.tensor(metrics["train/critic_loss"]))
    assert torch.isfinite(torch.tensor(metrics["train/actor_loss_total"]))
    assert float(metrics["_actions"][:, -1].abs().max()) == 0.0
    assert float(metrics["_actions"][:, :-1].abs().max()) > 0.0

    infer_agent = ActorInferenceAgent(
        obs_shape=(3, *IMAGE_SIZE),
        prop_shape=(PIPER_ACTION_DIM,),
        action_dim=PIPER_ACTION_DIM,
        rl_cameras=[MAIN_CAM_KEY, WRIST_CAM_KEY],
        cfg=cfg,
        residual_actor=True,
    )
    infer_agent.load_actor_state_dict(agent.actor_state_dict())
    for eval_mode_flag, std in ((True, 0.0), (False, 0.05)):
        a = infer_agent.act(single_obs, eval_mode=eval_mode_flag, stddev=std, cpu=True)
        assert float(a[-1].abs()) == 0.0

    infer_agent.actor.set_mask_gripper_residual(False)
    samples = [float(infer_agent.act(single_obs, eval_mode=False, stddev=0.05, cpu=True)[-1].abs()) for _ in range(8)]
    assert max(samples) > 0.0
