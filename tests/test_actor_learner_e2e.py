from __future__ import annotations

import time
import numpy as np
import pytest
import torch

from cover_real.cameras.mock_camera import MockCamera
from cover_real.constants import IMAGE_SIZE, PIPER_ACTION_DIM, STATE_KEY
from cover_real.data.episode_dataset import EpisodeDataset, EpisodeRecorder
from cover_real.envs.real_env import RealRobotEnv
from cover_real.policies import DiffusionConfig, DiffusionPolicy, save_policy
from cover_real.rl.config import (
    ActorConfig,
    CriticConfig,
    QAgentConfig,
    RLAlgoConfig,
    VitEncoderConfig,
    compute_progressive_epsilon,
)
from cover_real.robots.mock_robot import MockRobot
from cover_real.runtime.actor_runner import ActorRunner
from cover_real.runtime.ipc import EpisodeClient, EpisodeServer
from cover_real.runtime.learner_engine import LearnerEngine, allocate_run_work_dir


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
        st_before = learner.get_status_dict()
        assert st_before["critic_warmup_progress"] == 0
        assert st_before["actor_lr_warmup_steps"] == algo_cfg.actor_lr_warmup_steps
        assert st_before["bc_ckpt_name"] == "bc_policy.pt"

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
        st_after = learner.get_status_dict()
        assert st_after["critic_warmup_progress"] == algo_cfg.critic_warmup_steps
        assert st_after["actor_lr_warmup_steps"] == algo_cfg.actor_lr_warmup_steps

        actor.sync_weights()
        assert actor.warmup_done is True
    finally:
        rpc_client.close()
        actor.close()
        real_env.close()
        server.stop()


def test_policy_decorator_progressive_exploration_schedule_and_eval_determinism(tmp_path):
    default_algo = RLAlgoConfig()
    assert default_algo.critic_warmup_steps == 10_000
    assert default_algo.actor_lr_warmup_steps == 25_000
    assert default_algo.progressive_exploration_end_steps == 20_000
    assert default_algo.progressive_exploration_granularity == "episode"
    assert default_algo.action_noise_space == "ee_ik"
    assert default_algo.warmup_mode == "noisy_base"
    assert default_algo.random_action_noise_scale == 0.2
    assert default_algo.stddev_max == 0.05
    assert default_algo.stddev_min == 0.05
    assert ActorConfig().mask_gripper_residual is True

    assert compute_progressive_epsilon(0, 1500, 10000) == 0.0
    assert compute_progressive_epsilon(1500, 1500, 10000) == 0.0
    assert abs(compute_progressive_epsilon(5750, 1500, 10000) - 0.5) < 1e-9
    assert compute_progressive_epsilon(10000, 1500, 10000) == 1.0
    assert compute_progressive_epsilon(12000, 1500, 10000) == 1.0

    demo_dir, bc_ckpt = _build_demo_and_diffusion(tmp_path)
    agent_cfg, algo_cfg = _small_cfgs(
        action_noise_space="joint",
        warmup_mode="pure_base",
        learning_starts=4,
        critic_warmup_steps=1,
        progressive_exploration_enable=True,
        progressive_exploration_start_steps=4,
        progressive_exploration_end_steps=8,
        progressive_exploration_granularity="step",
    )
    server = EpisodeServer(host="127.0.0.1", port=0, broadcast_port=0)
    learner = LearnerEngine(
        dataset_dir=demo_dir,
        bc_ckpt_path=bc_ckpt,
        agent_cfg=agent_cfg,
        algo_cfg=algo_cfg,
        server=server,
        work_dir=tmp_path / "prog_work",
        ddim_steps=3,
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
    # Local ddim_steps=7 differs from Learner ddim_steps=3 -> Actor must align to Learner's 3
    actor = ActorRunner.from_remote_learner(
        real_env=real_env, host=host, port=port, agent_cfg=agent_cfg, algo_cfg=algo_cfg, device="cpu", ddim_steps=7
    )
    assert actor.env.base_policy.diffusion.num_inference_steps == 3
    try:
        dummy_obs, _ = real_env.reset(move_to_init=False)
        actor.warmup_done = True
        fixed_res = torch.full((PIPER_ACTION_DIM,), 0.07, dtype=torch.float32)
        actor.infer_agent.act = lambda obs, **kw: fixed_res

        # Below start_steps (2 <= 4): epsilon == 0 -> rl outputs 0, eval still deterministic fixed_res
        actor.learner_online_steps = 2
        assert actor.current_progressive_epsilon == 0.0
        assert torch.allclose(actor._select_residual_action(dummy_obs, episode_mode="rl"), torch.zeros(PIPER_ACTION_DIM))
        assert torch.allclose(actor._select_residual_action(dummy_obs, episode_mode="eval"), fixed_res)

        # Midpoint (6 in [4, 8]): epsilon == 0.5 -> step granularity mixes zeros and fixed_res
        actor.learner_online_steps = 6
        assert abs(actor.current_progressive_epsilon - 0.5) < 1e-6
        seen_zero = False
        seen_nonzero = False
        for _ in range(80):
            a = actor._select_residual_action(dummy_obs, episode_mode="rl")
            if float(a.abs().max()) == 0.0:
                seen_zero = True
            else:
                seen_nonzero = True
        assert seen_zero and seen_nonzero

        # At/above end_steps (10 >= 8): epsilon == 1.0 -> always residual
        actor.learner_online_steps = 10
        assert actor.current_progressive_epsilon == 1.0
        assert torch.allclose(actor._select_residual_action(dummy_obs, episode_mode="rl"), fixed_res)

        # Episode granularity via live set_warmup RPC + genuine Learner state sync
        learner._forced_warmup_done = True
        learner.critic_warmed_up = True
        learner.online_steps = 2
        rpc_client = EpisodeClient(host=host, port=port)
        try:
            resp = rpc_client.request(
                {"type": "set_warmup", "progressive_exploration_granularity": "episode"}
            )
            assert resp["progressive_exploration_granularity"] == "episode"
        finally:
            rpc_client.close()
        actor.sync_weights()
        assert actor.progressive_exploration_granularity == "episode"
        assert actor.warmup_done is True

        actor.begin_episode(rollout_kind="train", move_to_init=False)
        assert actor._active_ep_use_residual is False
        assert torch.allclose(actor._select_residual_action(dummy_obs, episode_mode="rl"), torch.zeros(PIPER_ACTION_DIM))
        actor.finalize_episode("discarded")

        learner.online_steps = 10
        learner.stddev_schedule = "linear(0.01,0.01,100000)"
        learner._publish_weights()
        actor.sync_weights()
        assert actor.stddev_schedule == "linear(0.01,0.01,100000)"
        actor.begin_episode(rollout_kind="train", move_to_init=False)
        assert actor._active_ep_use_residual is True
        assert torch.allclose(actor._select_residual_action(dummy_obs, episode_mode="rl"), fixed_res)
        actor.finalize_episode("discarded")
    finally:
        actor.close()
        real_env.close()
        server.stop()


def test_learner_offline_buffer_disk_cache_hit_and_invalidation(tmp_path, monkeypatch):
    import json
    import shutil
    import cover_real.runtime.learner_engine as le_mod
    from cover_real.lane.reward_shaper import LaNERewardShaper

    demo_dir, bc_ckpt = _build_demo_and_diffusion(tmp_path)
    bc_ckpt_alt = tmp_path / "bc_alt.pt"
    shutil.copy2(bc_ckpt, bc_ckpt_alt)

    agent_cfg, algo_cfg = _small_cfgs()
    outputs_root = tmp_path / "outputs"
    work_dir_1 = outputs_root / "cached_work_1"
    work_dir_2 = outputs_root / "cached_work_2"
    shared_root = outputs_root / ".offline_rb_cache"

    # 1) Cold start -> builds offline_rb and writes dataset-shared cache under outputs/.offline_rb_cache
    s1 = EpisodeServer(host="127.0.0.1", port=0, broadcast_port=0)
    l1 = LearnerEngine(
        dataset_dir=demo_dir,
        bc_ckpt_path=bc_ckpt,
        agent_cfg=agent_cfg,
        algo_cfg=algo_cfg,
        server=s1,
        work_dir=work_dir_1,
        ddim_steps=2,
        embed_fn=_mock_dino_embed,
        use_offline_cache=True,
    )
    try:
        assert l1.offline_cache_hit is False
        assert l1.offline_cache_path is not None and l1.offline_cache_path.parent == shared_root
        assert l1.offline_cache_path.is_dir()
        meta_files = list(shared_root.glob("*.meta.json"))
        assert len(meta_files) == 1
        saved_meta = json.loads(meta_files[0].read_text(encoding="utf-8"))
        assert saved_meta["version"] == 3
        assert saved_meta["built_with_bc_ckpt"] == bc_ckpt.name
        assert saved_meta["bc_ckpt_name"] == bc_ckpt.name
        assert saved_meta["bc_sha256"] is not None
        expected_len = len(l1.offline_rb)
        expected_dino = l1.offline_rb[:expected_len]["dino"].clone()
    finally:
        s1.stop()

    # 2) Warm start in different work_dir with same bc_ckpt and ddim_steps -> MUST reuse shared cache
    def _fail_rebuild(*args, **kwargs):
        raise AssertionError("Cache hit must not rebuild offline buffer or recompute DINO embeddings")

    monkeypatch.setattr(le_mod, "populate_offline_buffer", _fail_rebuild)
    monkeypatch.setattr(LaNERewardShaper, "precompute_buffer_dino", _fail_rebuild)

    s2 = EpisodeServer(host="127.0.0.1", port=0, broadcast_port=0)
    l2 = LearnerEngine(
        dataset_dir=demo_dir,
        bc_ckpt_path=bc_ckpt,
        agent_cfg=agent_cfg,
        algo_cfg=algo_cfg,
        server=s2,
        work_dir=work_dir_2,
        ddim_steps=2,
        embed_fn=_mock_dino_embed,
        use_offline_cache=True,
    )
    try:
        assert l2.offline_cache_hit is True
        assert l2.offline_cache_path == l1.offline_cache_path
        assert len(l2.offline_rb) == expected_len
        assert torch.allclose(l2.offline_rb[:expected_len]["dino"], expected_dino)
        sample_b = l2.offline_rb.sample(2)
        assert "dino" in sample_b.keys()
    finally:
        s2.stop()

    # 3) Legacy v1 per-work_dir cache fallback (ignoring v1 bc_ckpt/ddim_steps mismatches)
    legacy_work = outputs_root / "legacy_work"
    legacy_cache_dir = legacy_work / "offline_rb_cache"
    legacy_cache_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(l1.offline_cache_path, legacy_cache_dir)
    v1_meta = {
        "version": 1,
        "dataset_dir": str(demo_dir.resolve()),
        "num_episodes": saved_meta["num_episodes"],
        "num_offline_episodes": saved_meta["num_offline_episodes"],
        "episode_lengths": saved_meta["episode_lengths"],
        "meta_size": saved_meta["meta_size"],
        "meta_mtime_ns": 12345,
        "bc_ckpt": "/some/other/ckpt.pt",
        "bc_size": 999,
        "bc_mtime_ns": 67890,
        "ddim_steps": 99,
        "n_step": saved_meta["n_step"],
        "gamma": saved_meta["gamma"],
        "action_scale": saved_meta["action_scale"],
        "has_dino": saved_meta["has_dino"],
        "embed_fn_name": saved_meta["embed_fn_name"],
    }
    (legacy_work / "offline_rb_cache_meta.json").write_text(json.dumps(v1_meta), encoding="utf-8")
    shutil.rmtree(shared_root)

    s_leg = EpisodeServer(host="127.0.0.1", port=0, broadcast_port=0)
    l_leg = LearnerEngine(
        dataset_dir=demo_dir,
        bc_ckpt_path=bc_ckpt,
        agent_cfg=agent_cfg,
        algo_cfg=algo_cfg,
        server=s_leg,
        work_dir=legacy_work,
        embed_fn=_mock_dino_embed,
        use_offline_cache=True,
    )
    try:
        assert l_leg.offline_cache_hit is True
        assert l_leg.offline_cache_path == legacy_cache_dir
        assert len(l_leg.offline_rb) == expected_len
    finally:
        s_leg.stop()

    # 4) Cache invalidation when bc_ckpt changes -> misses cache and rebuilds with new ckpt
    monkeypatch.undo()
    s_alt = EpisodeServer(host="127.0.0.1", port=0, broadcast_port=0)
    l_alt = LearnerEngine(
        dataset_dir=demo_dir,
        bc_ckpt_path=bc_ckpt_alt,
        agent_cfg=agent_cfg,
        algo_cfg=algo_cfg,
        server=s_alt,
        work_dir=outputs_root / "alt_ckpt_work",
        ddim_steps=2,
        embed_fn=_mock_dino_embed,
        use_offline_cache=True,
    )
    try:
        assert l_alt.offline_cache_hit is False
        assert l_alt.offline_cache_path != l1.offline_cache_path
        assert len(l_alt.offline_rb) == expected_len
    finally:
        s_alt.stop()

    # 5) Cache invalidation when dataset changes (meta.json modified) -> rebuilds cleanly
    meta_path = demo_dir / "meta.json"
    meta_obj = json.loads(meta_path.read_text(encoding="utf-8"))
    meta_obj["dataset_rev"] = 2
    meta_path.write_text(json.dumps(meta_obj), encoding="utf-8")

    s3 = EpisodeServer(host="127.0.0.1", port=0, broadcast_port=0)
    l3 = LearnerEngine(
        dataset_dir=demo_dir,
        bc_ckpt_path=bc_ckpt,
        agent_cfg=agent_cfg,
        algo_cfg=algo_cfg,
        server=s3,
        work_dir=work_dir_1,
        embed_fn=_mock_dino_embed,
        use_offline_cache=True,
    )
    try:
        assert l3.offline_cache_hit is False
        assert len(l3.offline_rb) == expected_len
    finally:
        s3.stop()


def test_gripper_residual_mask_syncs_and_delegates_to_base_policy(tmp_path):
    demo_dir, bc_ckpt = _build_demo_and_diffusion(tmp_path)
    agent_cfg, algo_cfg = _small_cfgs(
        action_noise_space="joint",
        warmup_mode="noisy_base",
        learning_starts=100,
        critic_warmup_steps=2,
        random_action_noise_scale=0.05,
    )
    assert agent_cfg.actor.mask_gripper_residual is True

    server = EpisodeServer(host="127.0.0.1", port=0, broadcast_port=0)
    learner = LearnerEngine(
        dataset_dir=demo_dir,
        bc_ckpt_path=bc_ckpt,
        agent_cfg=agent_cfg,
        algo_cfg=algo_cfg,
        server=server,
        work_dir=tmp_path / "grip_work",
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
    # Use a distinct ActorConfig so we verify Learner payload drives Actor's mask setting
    actor_agent_cfg = QAgentConfig(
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
            mask_gripper_residual=False,
        ),
    )
    actor = ActorRunner.from_remote_learner(
        real_env=real_env, host=host, port=port, agent_cfg=actor_agent_cfg, algo_cfg=algo_cfg, device="cpu"
    )
    try:
        # Learner's mask_gripper_residual=True synced during bootstrap
        assert actor.mask_gripper_residual is True
        assert float(actor.infer_agent.actor.action_mask[-1]) == 0.0

        dummy_obs, _ = actor.env.reset(move_to_init=False)
        for _ in range(10):
            noisy_res = actor._select_residual_action(dummy_obs, episode_mode="warmup_noisy")
            assert float(noisy_res[-1].abs()) == 0.0

        actor.warmup_done = True
        actor.progressive_exploration_enable = False
        for mode in ("rl", "eval"):
            res = actor._select_residual_action(dummy_obs, episode_mode=mode)
            assert float(res[-1].abs()) == 0.0

        # Toggling off on Learner and publishing syncs to Actor
        learner.agent_cfg.actor.mask_gripper_residual = False
        learner._publish_weights()
        actor.sync_weights()
        assert actor.mask_gripper_residual is False
        assert float(actor.infer_agent.actor.action_mask[-1]) == 1.0
        unmasked_noisy = [float(actor._select_residual_action(dummy_obs, episode_mode="warmup_noisy")[-1].abs()) for _ in range(10)]
        assert max(unmasked_noisy) > 0.0
    finally:
        actor.close()
        real_env.close()
        server.stop()


def test_nested_run_dir_uses_shared_outputs_cache_and_warns_on_resume_mismatch(tmp_path, monkeypatch):
    import json
    import shutil
    import cover_real.runtime.learner_engine as le_mod
    from cover_real.lane.reward_shaper import LaNERewardShaper

    demo_dir, bc_ckpt = _build_demo_and_diffusion(tmp_path)
    bc_step60k = tmp_path / "bc_policy_step_60000.pt"
    shutil.copy2(bc_ckpt, bc_step60k)

    outputs_root = tmp_path / "outputs"
    run_1 = allocate_run_work_dir(outputs_root, "demos", run_label="cw10k grip0")
    assert run_1.parent == outputs_root / "demos" / "runs"
    assert run_1.name.endswith("_cw10k_grip0")

    agent_cfg, algo_cfg = _small_cfgs()
    s1 = EpisodeServer(host="127.0.0.1", port=0, broadcast_port=0)
    l1 = LearnerEngine(
        dataset_dir=demo_dir,
        bc_ckpt_path=bc_ckpt,
        agent_cfg=agent_cfg,
        algo_cfg=algo_cfg,
        server=s1,
        work_dir=run_1,
        embed_fn=_mock_dino_embed,
        use_offline_cache=True,
    )
    try:
        assert l1.offline_cache_hit is False
        assert l1.offline_cache_path is not None
        assert l1.offline_cache_path.parent == outputs_root / ".offline_rb_cache"
        meta = json.loads((run_1 / "run_meta.json").read_text(encoding="utf-8"))
        assert meta["bc_ckpt_name"] == "bc_policy.pt"
        assert meta["dataset_name"] == "demos"
        assert meta["mask_gripper_residual"] is True
        cache_path_1 = l1.offline_cache_path
    finally:
        s1.stop()

    # Second nested run directory must hit outputs/.offline_rb_cache without rebuilding
    run_2 = allocate_run_work_dir(outputs_root, "demos", run_label="cw10k grip0")
    assert run_2 != run_1
    assert run_2.parent == outputs_root / "demos" / "runs"

    def _fail_rebuild(*args, **kwargs):
        raise AssertionError("Nested run directory must reuse outputs/.offline_rb_cache")

    monkeypatch.setattr(le_mod, "populate_offline_buffer", _fail_rebuild)
    monkeypatch.setattr(LaNERewardShaper, "precompute_buffer_dino", _fail_rebuild)
    s2 = EpisodeServer(host="127.0.0.1", port=0, broadcast_port=0)
    l2 = LearnerEngine(
        dataset_dir=demo_dir,
        bc_ckpt_path=bc_ckpt,
        agent_cfg=agent_cfg,
        algo_cfg=algo_cfg,
        server=s2,
        work_dir=run_2,
        embed_fn=_mock_dino_embed,
        use_offline_cache=True,
    )
    try:
        assert l2.offline_cache_hit is True
        assert l2.offline_cache_path == cache_path_1
    finally:
        s2.stop()

    # Resuming run_1 with a mismatched bc_ckpt misses the prior checkpoint cache and records a warning
    monkeypatch.undo()
    s_res = EpisodeServer(host="127.0.0.1", port=0, broadcast_port=0)
    l_res = LearnerEngine(
        dataset_dir=demo_dir,
        bc_ckpt_path=bc_step60k,
        agent_cfg=agent_cfg,
        algo_cfg=algo_cfg,
        server=s_res,
        work_dir=run_1,
        resume=True,
        embed_fn=_mock_dino_embed,
        use_offline_cache=True,
    )
    try:
        assert len(l_res.resume_warnings) == 1
        assert "bc_ckpt mismatch" in l_res.resume_warnings[0]
        status = l_res.get_status_dict()
        assert status["work_dir"] == str(run_1)
        assert status["resume_warnings"] == l_res.resume_warnings
    finally:
        s_res.stop()


def test_ee_ik_action_noise_syncs_and_perturbs_in_cartesian_space(tmp_path):
    from cover_real.robots.kinematics import PiperKinematics

    # Build a small well-conditioned pick-and-place dataset around an interior arm pose
    demo_dir = tmp_path / "demos_ee"
    base_pose = np.array([10.0, 70.0, -60.0, 5.0, 40.0, -10.0, 60.0], dtype=np.float32)
    rec = EpisodeRecorder(demo_dir, robot_type="piper", fps=20, state_dim=PIPER_ACTION_DIM, action_dim=PIPER_ACTION_DIM)
    for _ in range(2):
        for t in range(5):
            st = base_pose + np.array([t * 2.0, t * 2.0, -t * 1.5, t * 1.0, t * 1.5, t * 2.0, 0.0], dtype=np.float32)
            rec.add_step(
                state=st,
                main_img=np.full((3, *IMAGE_SIZE), 40 + t * 10, dtype=np.uint8),
                wrist_img=np.full((3, *IMAGE_SIZE), 80 + t * 10, dtype=np.uint8),
                action=st + np.array([1.0, 1.0, -0.5, 0.5, 0.5, 1.0, 0.0], dtype=np.float32),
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
    bc_ckpt = tmp_path / "bc_policy_ee.pt"
    save_policy(DiffusionPolicy(bc_cfg, ds.stats), bc_ckpt)

    agent_cfg, algo_cfg = _small_cfgs(
        warmup_mode="noisy_base",
        learning_starts=4,
        critic_warmup_steps=1,
        action_noise_space="joint",
        random_action_noise_scale=0.2,
        stddev_max=0.05,
        stddev_min=0.05,
    )
    server = EpisodeServer(host="127.0.0.1", port=0, broadcast_port=0)
    learner = LearnerEngine(
        dataset_dir=demo_dir,
        bc_ckpt_path=bc_ckpt,
        agent_cfg=agent_cfg,
        algo_cfg=algo_cfg,
        server=server,
        work_dir=tmp_path / "ee_work",
        embed_fn=_mock_dino_embed,
        tip_offset_z=0.18,
    )
    server.start()
    host, port = server.address
    kin = PiperKinematics(tip_offset_z=0.18)
    real_env = RealRobotEnv(
        robot=MockRobot(action_dim=PIPER_ACTION_DIM),
        cameras={"main": MockCamera(320, 240, 60), "wrist": MockCamera(320, 240, 90)},
        control_freq=200.0,
        kinematics=kin,
    )
    real_env.connect()
    actor = ActorRunner.from_remote_learner(
        real_env=real_env, host=host, port=port, agent_cfg=agent_cfg, algo_cfg=algo_cfg, device="cpu"
    )
    rpc_client = EpisodeClient(host=host, port=port)

    try:
        # 1) Live switch to ee_ik via set_warmup RPC and sync on Actor
        resp = rpc_client.request(
            {
                "type": "set_warmup",
                "action_noise_space": "ee_ik",
                "random_action_noise_scale": 0.2,
                "stddev": 0.04,
                "ee_noise_include_rotation": False,
            }
        )
        assert resp["action_noise_space"] == "ee_ik"
        assert learner.algo_cfg.stddev_max == 0.04 and learner.algo_cfg.stddev_min == 0.04
        assert learner.algo_cfg.ee_noise_include_rotation is False
        actor.sync_weights()
        assert actor.action_noise_space == "ee_ik"
        assert actor.random_action_noise_scale == 0.2
        assert actor.ee_noise_include_rotation is False
        assert actor.ee_pos_scale_m == 0.05
        assert actor.ee_rot_scale_deg == pytest.approx(28.6479)

        # Verify invalid space is cleanly rejected
        with pytest.raises(RuntimeError, match="Invalid action_noise_space"):
            rpc_client.request({"type": "set_warmup", "action_noise_space": "invalid_space"})

        # 2) Direct warmup_noisy & eval residual checks on a sample observation
        obs, _ = actor.env.reset(move_to_init=False)
        res_warmup = actor._select_residual_action(obs, episode_mode="warmup_noisy")
        assert float(res_warmup[-1]) == 0.0
        assert float(res_warmup[:-1].abs().max()) > 0.0
        nom_deg = actor.env.action_scaler.unscale(obs["observation.base_action"]).numpy()
        noisy_deg = actor.env.action_scaler.unscale(obs["observation.base_action"] + res_warmup).numpy()
        p_nom, _, _ = kin.forward_kinematics_and_jacobian(nom_deg)
        p_noisy, _, _ = kin.forward_kinematics_and_jacobian(noisy_deg)
        assert 0.0 < float(np.linalg.norm(p_noisy - p_nom)) < 0.04

        # Rotation toggle: position-only noise must keep EE orientation nearly unchanged,
        # whereas include_rotation=True perturbs orientation (warmup scale 0.2 -> up to +/-5.7 deg per axis).
        def _rot_angle_deg(res: torch.Tensor) -> float:
            nd = actor.env.action_scaler.unscale(obs["observation.base_action"] + res).numpy()
            _, r_n, _ = kin.forward_kinematics_and_jacobian(nd)
            _, r_0, _ = kin.forward_kinematics_and_jacobian(nom_deg)
            cos = (np.trace(np.asarray(r_0).T @ np.asarray(r_n)) - 1.0) / 2.0
            return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))

        pos_only_angles = [
            _rot_angle_deg(actor._select_residual_action(obs, episode_mode="warmup_noisy")) for _ in range(5)
        ]
        actor.ee_noise_include_rotation = True
        with_rot_angles = [
            _rot_angle_deg(actor._select_residual_action(obs, episode_mode="warmup_noisy")) for _ in range(5)
        ]
        assert max(with_rot_angles) > 2.0 * max(pos_only_angles) or max(pos_only_angles) < 0.5
        assert max(with_rot_angles) > 0.5
        actor.ee_noise_include_rotation = False

        res_eval1 = actor._select_residual_action(obs, episode_mode="eval")
        res_eval2 = actor._select_residual_action(obs, episode_mode="eval")
        assert torch.allclose(res_eval1, res_eval2)

        # 3) Run 2 warmup episodes -> Learner completes critic warmup + training steps with ee_ik TD3 smoothing
        for _ in range(2):
            r = actor.run_episode(key_poll=_ScriptedKeys(2, "s").poll, max_steps=6, move_to_init=False)
            assert r["episode_mode"] == "warmup_noisy"

        deadline = time.time() + 2.0
        while learner.online_episodes < 2 and time.time() < deadline:
            learner.drain_incoming()
            time.sleep(0.02)
        assert learner.online_episodes == 2
        assert learner.online_steps >= 4
        m = learner.step_training()
        assert m is not None
        assert learner.critic_warmed_up is True
        assert learner.is_warmup_done is True

        # 4) Sync weights -> Actor enters RL phase with ee_ik truncated normal noise & gripper still masked
        actor.sync_weights()
        assert actor.warmup_done is True
        res_rl = actor._select_residual_action(obs, episode_mode="rl")
        assert float(res_rl[-1]) == 0.0
        assert float(res_rl[:-1].abs().max()) > 0.0
    finally:
        rpc_client.close()
        actor.client.close()
        real_env.disconnect()
        server.stop()
