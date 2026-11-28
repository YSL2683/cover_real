from __future__ import annotations

import time
import numpy as np
import torch

from cover_real.cameras.mock_camera import MockCamera
from cover_real.constants import IMAGE_SIZE, PIPER_ACTION_DIM, STATE_KEY
from cover_real.data.episode_dataset import EpisodeDataset, EpisodeRecorder
from cover_real.envs.real_env import RealRobotEnv
from cover_real.policies import DiffusionConfig, DiffusionPolicy, save_policy
from cover_real.rl.config import ActorConfig, CriticConfig, QAgentConfig, RLAlgoConfig, VitEncoderConfig
from cover_real.robots.mock_robot import MockRobot
from cover_real.runtime.actor_runner import ActorRunner
from cover_real.runtime.ipc import EpisodeClient, EpisodeServer
from cover_real.runtime.learner_engine import LearnerEngine


def _mock_dino_embed(main_u8: torch.Tensor, wrist_u8: torch.Tensor) -> torch.Tensor:
    b = main_u8.shape[0]
    m = main_u8.float().mean(dim=(1, 2, 3)).unsqueeze(-1) / 255.0
    w = wrist_u8.float().mean(dim=(1, 2, 3)).unsqueeze(-1) / 255.0
    basis = torch.linspace(0.1, 1.0, 384, device=main_u8.device).unsqueeze(0)
    return torch.cat([m * basis, w * basis], dim=1).reshape(b, 768)


class _ScriptedKeys:
    def __init__(self, trigger_step: int | None, key: str | None):
        self.trigger_step = trigger_step
        self.key = key
        self.calls = 0

    def poll(self) -> str | None:
        idx = self.calls
        self.calls += 1
        if self.trigger_step is not None and idx == self.trigger_step:
            return self.key
        return None


def _build_demo_and_diffusion(tmp_path):
    demo_dir = tmp_path / "demos"
    rec = EpisodeRecorder(demo_dir, robot_type="piper", fps=30, state_dim=PIPER_ACTION_DIM, action_dim=PIPER_ACTION_DIM)
    for _ in range(2):
        for t in range(5):
            rec.add_step(
                state=np.full(PIPER_ACTION_DIM, float(t), dtype=np.float32),
                main_img=np.full((3, *IMAGE_SIZE), 40 + t * 10, dtype=np.uint8),
                wrist_img=np.full((3, *IMAGE_SIZE), 80 + t * 10, dtype=np.uint8),
                action=np.full(PIPER_ACTION_DIM, float(t + 0.5), dtype=np.float32),
            )
        rec.save_episode()

    ds = EpisodeDataset(demo_dir, n_obs_steps=2, action_horizon=8, squeeze_single_obs=False)
    bc_cfg = DiffusionConfig(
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
    bc_policy = DiffusionPolicy(bc_cfg, ds.stats)
    bc_ckpt = tmp_path / "bc_policy.pt"
    save_policy(bc_policy, bc_ckpt)
    return demo_dir, bc_ckpt


def _small_cfgs(**algo_overrides):
    agent_cfg = QAgentConfig(
        device="cpu",
        actor_lr=1e-3,
        critic_lr=1e-3,
        vit=VitEncoderConfig(depth=1, embed_dim=32, num_heads=4),
        critic=CriticConfig(hidden_dim=64, spatial_emb=64, num_q=4, num_layers=1),
        actor=ActorConfig(feature_dim=32, hidden_dim=64, num_layers=1, action_scale=0.1, actor_last_layer_init_scale=0.0),
    )
    algo_kwargs = dict(
        batch_size=4,
        buffer_size=200,
        learning_starts=8,
        critic_warmup_steps=2,
        actor_lr_warmup_steps=0,
        target_utd=2.0,
        actor_update_cadence=1,
        offline_fraction=0.5,
        warmup_mode="hybrid",
        warmup_pure_base_episodes=1,
        random_action_noise_scale=0.05,
        moving_avg_window=4,
        weight_publish_interval=2,
        checkpoint_interval=100,
    )
    algo_kwargs.update(algo_overrides)
    return agent_cfg, RLAlgoConfig(**algo_kwargs)


def test_episodic_async_e2e_boundary_sync_warmup_modes_moving_avg_best_and_resume(tmp_path):
    demo_dir, bc_ckpt = _build_demo_and_diffusion(tmp_path)
    agent_cfg, algo_cfg = _small_cfgs()
    work_dir = tmp_path / "learner_work"

    server = EpisodeServer(host="127.0.0.1", port=0, broadcast_port=0)
    learner = LearnerEngine(
        dataset_dir=demo_dir,
        bc_ckpt_path=bc_ckpt,
        agent_cfg=agent_cfg,
        algo_cfg=algo_cfg,
        server=server,
        work_dir=work_dir,
        embed_fn=_mock_dino_embed,
    )
    server.start()
    host, port = server.address

    real_env = RealRobotEnv(
        robot=MockRobot(action_dim=PIPER_ACTION_DIM),
        cameras={"main": MockCamera(320, 240, 60), "wrist": MockCamera(320, 240, 90)},
        control_freq=200.0,
        max_step_delta_deg=10.0,
    )
    real_env.connect()

    actor = ActorRunner.from_remote_learner(
        real_env=real_env,
        host=host,
        port=port,
        agent_cfg=agent_cfg,
        algo_cfg=algo_cfg,
        device="cpu",
    )

    try:
        # 1) Discarded episode -> dropped in Actor RAM, never reaches Learner
        r_disc = actor.run_episode(key_poll=_ScriptedKeys(2, "x").poll, max_steps=10, move_to_init=False)
        assert r_disc["outcome"] == "discarded"
        actor.client.flush(timeout=2.0)
        learner.drain_incoming()
        assert learner.online_steps == 0

        # 2) Base-only eval & RL eval -> tracked in baseline_sr / eval_sr without entering online_rb
        r_base = actor.run_episode(key_poll=_ScriptedKeys(2, "s").poll, max_steps=10, rollout_kind="base_eval", move_to_init=False)
        r_eval = actor.run_episode(key_poll=_ScriptedKeys(2, "f").poll, max_steps=10, rollout_kind="eval", move_to_init=False)
        assert r_base["episode_mode"] == "base_eval" and r_eval["episode_mode"] == "eval"
        actor.client.flush(timeout=2.0)
        learner.drain_incoming()
        assert learner.online_steps == 0
        assert learner.baseline_sr == 1.0
        assert learner.eval_sr == 0.0

        # 3) Hybrid Warmup (W1): Ep 0 (learner_online_episodes=0 < 1) must be warmup_pure (zero residual)!
        started = actor.begin_episode(rollout_kind="train", move_to_init=False)
        assert started["episode_mode"] == "warmup_pure"
        res_w0 = actor._select_residual_action(started["obs"], episode_mode="warmup_pure")
        assert torch.allclose(res_w0, torch.zeros(PIPER_ACTION_DIM))
        for _ in range(4):
            actor.step_once(skip_sleep=True)
        r_w0 = actor.finalize_episode("failed")
        assert r_w0["episode_mode"] == "warmup_pure" and r_w0["steps"] == 4

        actor.client.flush(timeout=2.0)
        deadline = time.time() + 2.0
        while learner.online_steps < 4 and time.time() < deadline:
            learner.drain_incoming()
            time.sleep(0.02)
        assert learner.online_steps == 4
        assert learner.online_episodes == 1
        assert abs(learner.baseline_sr - 0.5) < 1e-6  # 1 base_eval success + 1 warmup_pure fail = 0.5

        # 4) Ep 1 (learner_online_episodes=1 >= 1) in hybrid mode -> warmup_noisy!
        r_w1 = actor.run_episode(key_poll=_ScriptedKeys(3, "s").poll, max_steps=10, rollout_kind="train", move_to_init=False)
        assert r_w1["episode_mode"] == "warmup_noisy" and r_w1["steps"] == 4

        actor.client.flush(timeout=2.0)
        deadline = time.time() + 2.0
        while learner.online_steps < 8 and time.time() < deadline:
            learner.drain_incoming()
            time.sleep(0.02)
        assert learner.online_steps == 8

        # Run learner steps: 8 * 2.0 UTD = 16 grad steps, critic warmup completes!
        for _ in range(30):
            learner.step_training()
        assert learner.critic_warmed_up is True
        assert learner.is_warmup_done is True
        assert learner.grad_steps == 16

        # 5) Boundary-only weight sync check: mid-episode weight broadcasts do NOT swap weights until boundary!
        seq_before_ep = actor.weight_seq
        ep_mid = actor.begin_episode(rollout_kind="train", move_to_init=False)
        assert ep_mid["episode_mode"] == "rl"
        assert actor.warmup_done is True
        assert actor.weight_seq > seq_before_ep
        seq_during_ep = actor.weight_seq
        # Simulate learner publishing while Actor is mid-episode
        learner._publish_weights()
        actor.step_once(skip_sleep=True)
        # Weight seq on Actor must remain unchanged during episode!
        assert actor.weight_seq == seq_during_ep
        actor.finalize_episode("success")

        # Next episode boundary syncs the newer published weights
        assert actor.sync_weights() is True
        assert actor.weight_seq > seq_during_ep

        # 6) Run 4 more RL success episodes -> triggers moving_avg_sr & best_actor.pt auto-save!
        for _ in range(4):
            r_rl = actor.run_episode(key_poll=_ScriptedKeys(3, "s").poll, max_steps=10, rollout_kind="train", move_to_init=False)
            assert r_rl["episode_mode"] == "rl"
        actor.client.flush(timeout=2.0)
        deadline = time.time() + 2.0
        while learner.online_episodes < 7 and time.time() < deadline:
            learner.drain_incoming()
            time.sleep(0.02)
        for _ in range(60):
            learner.step_training()

        assert (work_dir / "checkpoints" / "best_actor.pt").exists()
        assert learner.best_ma_sr >= 0.75
        assert learner.moving_avg_sr >= 0.75
        saved_online_steps = learner.online_steps
        saved_grad_steps = learner.grad_steps
        saved_ma_sr = learner.moving_avg_sr
        saved_best = learner.best_ma_sr
        saved_hist_len = len(learner.episode_history)
    finally:
        actor.close()
        real_env.close()
        server.stop()

    # 7) Crash Recovery (--resume): restart LearnerEngine on same work_dir and verify full restoration!
    server2 = EpisodeServer(host="127.0.0.1", port=0, broadcast_port=0)
    learner2 = LearnerEngine(
        dataset_dir=demo_dir,
        bc_ckpt_path=bc_ckpt,
        agent_cfg=agent_cfg,
        algo_cfg=algo_cfg,
        server=server2,
        work_dir=work_dir,
        resume=True,
        embed_fn=_mock_dino_embed,
    )
    server2.start()
    try:
        assert len(learner2.online_rb) == saved_online_steps
        assert learner2.online_steps == saved_online_steps
        assert learner2.grad_steps == saved_grad_steps
        assert abs(learner2.moving_avg_sr - saved_ma_sr) < 1e-6
        assert abs(learner2.best_ma_sr - saved_best) < 1e-6
        assert len(learner2.episode_history) == saved_hist_len
    finally:
        server2.stop()


def test_warmup_modes_w2_w3_and_force_finish_rpc(tmp_path):
    demo_dir, bc_ckpt = _build_demo_and_diffusion(tmp_path)
    agent_cfg, algo_cfg = _small_cfgs(warmup_mode="pure_base", learning_starts=100, critic_warmup_steps=2)

    server = EpisodeServer(host="127.0.0.1", port=0, broadcast_port=0)
    learner = LearnerEngine(
        dataset_dir=demo_dir,
        bc_ckpt_path=bc_ckpt,
        agent_cfg=agent_cfg,
        algo_cfg=algo_cfg,
        server=server,
        work_dir=tmp_path / "w_work",
        embed_fn=_mock_dino_embed,
    )
    server.start()
    host, port = server.address
    real_env = RealRobotEnv(
        robot=MockRobot(action_dim=PIPER_ACTION_DIM),
        cameras={"main": MockCamera(320, 240, 60), "wrist": MockCamera(320, 240, 90)},
        control_freq=200.0,
    )
    real_env.connect()
    actor = ActorRunner.from_remote_learner(
        real_env=real_env, host=host, port=port, agent_cfg=agent_cfg, algo_cfg=algo_cfg, device="cpu"
    )
    rpc_client = EpisodeClient(host=host, port=port)

    try:
        # Force finish with empty buffer must cleanly fail (without crashing)
        res_err = learner.force_finish_warmup()
        assert res_err["ok"] is False

        # W3 (pure_base): episode mode is warmup_pure
        r3 = actor.run_episode(key_poll=_ScriptedKeys(2, "s").poll, max_steps=10, move_to_init=False)
        assert r3["episode_mode"] == "warmup_pure"

        # Switch live to W2 (noisy_base) via RPC
        resp = rpc_client.request({"type": "set_warmup", "warmup_mode": "noisy_base"})
        assert resp["warmup_mode"] == "noisy_base"
        r2 = actor.run_episode(key_poll=_ScriptedKeys(2, "s").poll, max_steps=10, move_to_init=False)
        assert r2["episode_mode"] == "warmup_noisy"

        actor.client.flush(timeout=2.0)
        deadline = time.time() + 2.0
        while len(learner.online_rb) < 6 and time.time() < deadline:
            learner.drain_incoming()
            time.sleep(0.02)

        # Force finish warmup via RPC while online_steps (6) < learning_starts (100)!
        resp2 = rpc_client.request({"type": "set_warmup", "force_finish_warmup": True})
        assert resp2["warmup_done"] is True
        assert learner.is_warmup_done is True

        actor.sync_weights()
        assert actor.warmup_done is True
    finally:
        rpc_client.close()
        actor.close()
        real_env.close()
        server.stop()
