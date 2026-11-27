from __future__ import annotations

import time
import numpy as np
import torch

from cover_real.cameras.mock_camera import MockCamera
from cover_real.constants import IMAGE_SIZE, MAIN_CAM_KEY, STATE_KEY, WRIST_CAM_KEY
from cover_real.data.episode_dataset import EpisodeDataset, EpisodeRecorder
from cover_real.envs.real_env import RealRobotEnv
from cover_real.envs.residual_wrapper import ResidualEnvWrapper
from cover_real.policies import ACTConfig, ACTPolicy, save_policy
from cover_real.rl.config import ActorConfig, CriticConfig, QAgentConfig, RLAlgoConfig, VitEncoderConfig
from cover_real.rl.normalization import ActionScaler, StateStandardizer
from cover_real.robots.mock_robot import MockRobot
from cover_real.runtime.actor_runner import ActorRunner
from cover_real.runtime.ipc import AtomicWeightStore, EpisodeClient, EpisodeServer
from cover_real.runtime.learner_engine import LearnerEngine


def _mock_dino_embed(main_u8: torch.Tensor, wrist_u8: torch.Tensor) -> torch.Tensor:
    b = main_u8.shape[0]
    m = main_u8.float().mean(dim=(1, 2, 3)).unsqueeze(-1) / 255.0
    w = wrist_u8.float().mean(dim=(1, 2, 3)).unsqueeze(-1) / 255.0
    basis = torch.linspace(0.1, 1.0, 384, device=main_u8.device).unsqueeze(0)
    return torch.cat([m * basis, w * basis], dim=1).reshape(b, 768)


class _ScriptedKeys:
    """Feeds a predetermined key at a specific step in an episode."""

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


def test_decoupled_actor_learner_e2e_ipc_discard_eval_utd_and_weight_hotswap(tmp_path):
    # 1. Record 2 offline demos (8D Nero)
    demo_dir = tmp_path / "demos"
    rec = EpisodeRecorder(demo_dir, robot_type="nero", fps=30, state_dim=8, action_dim=8)
    for ep in range(2):
        for t in range(5):
            rec.add_step(
                state=np.full(8, float(t), dtype=np.float32),
                main_img=np.full((3, *IMAGE_SIZE), 40 + t * 10, dtype=np.uint8),
                wrist_img=np.full((3, *IMAGE_SIZE), 80 + t * 10, dtype=np.uint8),
                action=np.full(8, float(t + 0.5), dtype=np.float32),
            )
        rec.save_episode()

    ds = EpisodeDataset(demo_dir, n_obs_steps=1, action_horizon=4, squeeze_single_obs=True)

    # 2. Train 2 steps of BC (ACT) & save checkpoint
    bc_cfg = ACTConfig(
        state_dim=8,
        action_dim=8,
        chunk_size=4,
        n_action_steps=4,
        dim_model=32,
        n_heads=4,
        dim_feedforward=64,
        n_encoder_layers=1,
        n_decoder_layers=1,
        use_vae=False,
        pretrained_backbone_weights=None,
    )
    bc_policy = ACTPolicy(bc_cfg, ds.stats)
    opt = torch.optim.AdamW(bc_policy.parameters(), lr=1e-3)
    loader = torch.utils.data.DataLoader(ds, batch_size=4, shuffle=True)
    bc_policy.train()
    for step_idx, batch in enumerate(loader):
        loss, _ = bc_policy.compute_loss(batch)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step_idx >= 1:
            break
    bc_ckpt = tmp_path / "bc_policy.pt"
    save_policy(bc_policy, bc_ckpt)

    # 3. Start LearnerEngine on ephemeral localhost port
    agent_cfg = QAgentConfig(
        device="cpu",
        actor_lr=1e-3,
        critic_lr=1e-3,
        vit=VitEncoderConfig(depth=1, embed_dim=32, num_heads=4),
        critic=CriticConfig(hidden_dim=64, spatial_emb=64, num_q=4, num_layers=1),
        actor=ActorConfig(feature_dim=32, hidden_dim=64, num_layers=1, action_scale=0.1, actor_last_layer_init_scale=0.0),
    )
    algo_cfg = RLAlgoConfig(
        batch_size=4,
        buffer_size=200,
        learning_starts=6,
        critic_warmup_steps=2,
        actor_lr_warmup_steps=0,
        target_utd=2.0,
        actor_update_cadence=1,
        offline_fraction=0.5,
        weight_publish_interval=2,
        checkpoint_interval=100,
    )

    weight_path = tmp_path / "weights" / "actor_latest.pt"
    weight_store = AtomicWeightStore(weight_path)
    server = EpisodeServer(host="127.0.0.1", port=0)
    server.start()
    host, port = server.address

    learner = LearnerEngine(
        dataset_dir=demo_dir,
        bc_ckpt_path=bc_ckpt,
        agent_cfg=agent_cfg,
        algo_cfg=algo_cfg,
        server=server,
        weight_store=weight_store,
        work_dir=tmp_path / "learner_work",
        embed_fn=_mock_dino_embed,
    )

    # 4. Build ActorRunner connected to Learner's port
    robot = MockRobot(action_dim=8)
    cams = {"main": MockCamera(320, 240, 60), "wrist": MockCamera(320, 240, 90)}
    real_env = RealRobotEnv(robot=robot, cameras=cams, control_freq=200.0, max_step_delta_deg=10.0)
    real_env.connect()

    scaler = ActionScaler.from_dataset_stats(ds.stats["action"], action_scale=agent_cfg.actor.action_scale)
    stdizer = StateStandardizer.from_dataset_stats(ds.stats[STATE_KEY])
    actor_bc = ACTPolicy(bc_cfg, ds.stats)
    actor_bc.load_state_dict(bc_policy.state_dict())
    wrapped_env = ResidualEnvWrapper(real_env, actor_bc, scaler, stdizer, device="cpu")

    client = EpisodeClient(host=host, port=port)
    actor = ActorRunner(
        wrapped_env=wrapped_env,
        agent_cfg=agent_cfg,
        algo_cfg=algo_cfg,
        client=client,
        weight_store=AtomicWeightStore(weight_path),
    )

    try:
        # (a) Episode 1: Discarded ('x' at step 3) -> MUST NOT enter online_rb!
        res_discard = actor.run_episode(key_poll=_ScriptedKeys(3, "x").poll, max_steps=10, eval_mode=False, move_to_init=False)
        assert res_discard["outcome"] == "discarded"
        time.sleep(0.05)
        learner.drain_incoming()
        assert learner.online_steps == 0

        # (b) Episode 2: Eval ('s' at step 3, eval_mode=True) -> logged as eval, MUST NOT enter online_rb!
        res_eval = actor.run_episode(key_poll=_ScriptedKeys(3, "s").poll, max_steps=10, eval_mode=True, move_to_init=False)
        assert res_eval["outcome"] == "success" and res_eval["eval_mode"] is True
        time.sleep(0.05)
        learner.drain_incoming()
        assert learner.online_steps == 0
        assert learner.eval_episodes == 1 and learner.eval_successes == 1

        # (c) Episode 3: Train Success ('s' at step 4 -> 4 transitions) & Episode 4: Train Timeout (max_steps=4 -> 4 transitions)
        res_succ = actor.run_episode(key_poll=_ScriptedKeys(3, "s").poll, max_steps=10, eval_mode=False, move_to_init=False)
        res_fail = actor.run_episode(key_poll=_ScriptedKeys(None, None).poll, max_steps=4, eval_mode=False, move_to_init=False)
        assert res_succ["outcome"] == "success" and res_succ["steps"] == 4
        assert res_fail["outcome"] == "timeout" and res_fail["steps"] == 4

        # Wait briefly for socket delivery, then step learner until UTD throttle kicks in
        deadline = time.time() + 2.0
        while learner.online_steps < 8 and time.time() < deadline:
            learner.drain_incoming()
            time.sleep(0.02)
        assert learner.online_steps == 8

        # Run learner steps: target_utd = 2.0 * 8 = 16 max grad steps!
        for _ in range(30):
            learner.step_training()

        assert learner.critic_warmed_up is True
        assert learner.grad_steps == 16  # Strictly UTD-throttled at 8 * 2.0 = 16!

        # (d) Next Actor episode must hot-swap the newly published weights and switch warmup_done -> True!
        prev_mtime = actor.last_weight_mtime
        res_post = actor.run_episode(key_poll=_ScriptedKeys(2, "f").poll, max_steps=5, eval_mode=False, move_to_init=False)
        assert res_post["outcome"] == "failed"
        assert actor.warmup_done is True
        assert actor.last_weight_mtime > prev_mtime
    finally:
        wrapped_env.close()
        server.stop()
