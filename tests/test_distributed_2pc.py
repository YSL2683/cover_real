from __future__ import annotations

import time
import numpy as np
import torch

from cover_real.cameras.mock_camera import MockCamera
from cover_real.constants import IMAGE_SIZE
from cover_real.data.episode_dataset import EpisodeDataset
from cover_real.envs.real_env import RealRobotEnv
from cover_real.policies import ACTConfig, ACTPolicy, save_policy
from cover_real.rl.config import ActorConfig, CriticConfig, QAgentConfig, RLAlgoConfig, VitEncoderConfig
from cover_real.robots.mock_robot import MockRobot
from cover_real.runtime.actor_runner import ActorRunner
from cover_real.runtime.data_server import DemoDataServer
from cover_real.runtime.ipc import EpisodeClient, EpisodeServer
from cover_real.runtime.learner_engine import LearnerEngine


def _mock_dino_embed(main_u8: torch.Tensor, wrist_u8: torch.Tensor) -> torch.Tensor:
    b = main_u8.shape[0]
    m = main_u8.float().mean(dim=(1, 2, 3)).unsqueeze(-1) / 255.0
    w = wrist_u8.float().mean(dim=(1, 2, 3)).unsqueeze(-1) / 255.0
    basis = torch.linspace(0.1, 1.0, 384, device=main_u8.device).unsqueeze(0)
    return torch.cat([m * basis, w * basis], dim=1).reshape(b, 768)


class _ScriptedKeys:
    def __init__(self, step_idx: int | None, key: str | None):
        self.step_idx = step_idx
        self.key = key
        self.n = 0

    def poll(self) -> str | None:
        cur = self.n
        self.n += 1
        return self.key if (self.step_idx is not None and cur == self.step_idx) else None


def test_2pc_remote_demo_recording_and_stateless_actor_bootstrap_and_rpc_weights(tmp_path):
    """Simulates Two Separate PCs:
    - Server PC owns `server_dir` (data/ + checkpoints/ + outputs/)
    - Robot PC has ZERO access to `server_dir`; communicates ONLY via TCP (host, port)!
    """
    server_data_dir = tmp_path / "server_pc" / "data" / "piper_task"
    server_ckpt_dir = tmp_path / "server_pc" / "checkpoints"
    server_work_dir = tmp_path / "server_pc" / "outputs"

    # --- Phase 1: Remote Teleop Demo Recording (Robot PC -> Server PC over TCP) ---
    data_srv = DemoDataServer(
        dataset_dir=server_data_dir,
        robot_type="piper",
        fps=20.0,
        state_dim=7,
        action_dim=7,
        host="127.0.0.1",
        port=0,
    )
    data_srv.start()
    d_host, d_port = data_srv.address

    try:
        rec_client = EpisodeClient(host=d_host, port=d_port)
        for ep in range(2):
            states = np.stack([np.full(7, float(t + ep), dtype=np.float32) for t in range(5)], axis=0)
            actions = np.stack([np.full(7, float(t + 0.5), dtype=np.float32) for t in range(5)], axis=0)
            main_imgs = np.full((5, 3, *IMAGE_SIZE), 50 + ep * 10, dtype=np.uint8)
            wrist_imgs = np.full((5, 3, *IMAGE_SIZE), 100 + ep * 10, dtype=np.uint8)
            resp = rec_client.request(
                {
                    "type": "save_demo_episode",
                    "states": states,
                    "actions": actions,
                    "main_imgs": main_imgs,
                    "wrist_imgs": wrist_imgs,
                }
            )
            assert resp["ok"] is True
            assert resp["episode_id"] == ep
            assert resp["num_saved_episodes"] == ep + 1
    finally:
        data_srv.stop()

    # Verify dataset exists on Server PC
    ds = EpisodeDataset(server_data_dir, n_obs_steps=1, action_horizon=4, squeeze_single_obs=True)
    assert ds.num_episodes == 2

    # --- Phase 2: Train BC on Server PC ---
    bc_cfg = ACTConfig(
        state_dim=7,
        action_dim=7,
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
    bc_ckpt = server_ckpt_dir / "bc_policy.pt"
    save_policy(bc_policy, bc_ckpt)

    # --- Phase 3: Start Learner on Server PC & Stateless Actor on Robot PC (NO shared filesystem!) ---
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
    )

    server = EpisodeServer(host="127.0.0.1", port=0)
    learner = LearnerEngine(
        dataset_dir=server_data_dir,
        bc_ckpt_path=bc_ckpt,
        agent_cfg=agent_cfg,
        algo_cfg=algo_cfg,
        server=server,
        weight_store=None,  # Pure network RPC mode (no shared filesystem needed!)
        work_dir=server_work_dir,
        embed_fn=_mock_dino_embed,
    )
    server.start()
    l_host, l_port = server.address

    # Robot PC: creates RealRobotEnv, then bootstraps BasePolicy + Stats + Actor weights purely from (l_host, l_port)!
    robot_env = RealRobotEnv(
        robot=MockRobot(action_dim=7),
        cameras={"main": MockCamera(320, 240, 70), "wrist": MockCamera(320, 240, 110)},
        control_freq=200.0,
    )
    robot_env.connect()

    try:
        actor = ActorRunner.from_remote_learner(
            real_env=robot_env,
            host=l_host,
            port=l_port,
            agent_cfg=agent_cfg,
            algo_cfg=algo_cfg,
            device="cpu",
        )
        assert actor.weight_seq >= 1
        assert actor.warmup_done is False

        # Collect 2 episodes (4 steps each = 8 online steps >= learning_starts=6)
        r1 = actor.run_episode(key_poll=_ScriptedKeys(3, "s").poll, max_steps=10, eval_mode=False, move_to_init=False)
        r2 = actor.run_episode(key_poll=_ScriptedKeys(3, "f").poll, max_steps=10, eval_mode=False, move_to_init=False)
        assert r1["steps"] == 4 and r2["steps"] == 4

        deadline = time.time() + 2.0
        while learner.online_steps < 8 and time.time() < deadline:
            learner.drain_incoming()
            time.sleep(0.02)
        assert learner.online_steps == 8

        prev_seq = actor.weight_seq
        for _ in range(25):
            learner.step_training()
        assert learner.grad_steps == 16

        # Robot PC pulls updated weights over TCP RPC before next episode!
        synced = actor.sync_weights()
        assert synced is True
        assert actor.weight_seq > prev_seq
        assert actor.warmup_done is True
        assert actor.learner_grad_steps == 16

        # Second sync when nothing changed must return False without re-downloading weights
        assert actor.sync_weights() is False
    finally:
        robot_env.close()
        server.stop()
