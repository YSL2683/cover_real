from __future__ import annotations

import time
import numpy as np
import pytest
import torch

from cover_real.cameras.mock_camera import MockCamera
from cover_real.constants import IMAGE_SIZE
from cover_real.data.episode_dataset import EpisodeRecorder
from cover_real.envs.real_env import RealRobotEnv
from cover_real.policies import ACTConfig, ACTPolicy, save_policy
from cover_real.rl.config import ActorConfig, CriticConfig, QAgentConfig, RLAlgoConfig, VitEncoderConfig
from cover_real.robots.mock_robot import MockRobot
from cover_real.runtime.actor_runner import ActorRunner
from cover_real.runtime.ipc import EpisodeClient, EpisodeServer, pack_payload, unpack_payload
from cover_real.runtime.learner_engine import LearnerEngine
from cover_real.teleop import MockTeleop


def _mock_dino_embed(main_u8: torch.Tensor, wrist_u8: torch.Tensor) -> torch.Tensor:
    b = main_u8.shape[0]
    m = main_u8.float().mean(dim=(1, 2, 3)).unsqueeze(-1) / 255.0
    w = wrist_u8.float().mean(dim=(1, 2, 3)).unsqueeze(-1) / 255.0
    basis = torch.linspace(0.1, 1.0, 384, device=main_u8.device).unsqueeze(0)
    return torch.cat([m * basis, w * basis], dim=1).reshape(b, 768)


class _StepKeySequence:
    """Returns a scripted key at specific poll indices."""

    def __init__(self, schedule: dict[int, str]):
        self.schedule = dict(schedule)
        self.idx = 0

    def poll(self) -> str | None:
        k = self.schedule.get(self.idx)
        self.idx += 1
        return k


def test_lz4_hmac_wire_packing_and_zmq_pubsub_latest_only_weights():
    sample = {
        "frames": np.full((10, 3, 128, 128), 120, dtype=np.uint8),
        "state": np.zeros((10, 7), dtype=np.float32),
    }
    raw_wire = pack_payload(sample, authkey=b"secret_a")
    # 10 * 3 * 128 * 128 = 491,520 bytes raw; LZ4 compressed wire must be drastically smaller
    assert len(raw_wire) < 20_000
    restored = unpack_payload(raw_wire, authkey=b"secret_a")
    assert np.array_equal(restored["frames"], sample["frames"])

    with pytest.raises( ValueError, match="HMAC" ):
        unpack_payload(raw_wire, authkey=b"wrong_secret")

    srv = EpisodeServer(host="127.0.0.1", port=0, broadcast_port=0)
    srv.start()
    cli = EpisodeClient(host="127.0.0.1", port=srv.address[1], broadcast_port=srv.broadcast_port)
    try:
        cli.start_weight_subscriber(srv.broadcast_port)
        # Allow ZMQ SUB handshake
        time.sleep(0.08)

        # Publish 3 consecutive weight updates; subscriber should coalesce/drain to latest seq=3
        for seq in (1, 2, 3):
            srv.publish_weights({"seq": seq, "actor_state": {"w": seq}, "warmup_done": seq == 3})
        deadline = time.time() + 1.5
        latest = None
        while time.time() < deadline:
            w = cli.pop_latest_weights()
            if w is not None:
                latest = w
                if latest["seq"] == 3:
                    break
            time.sleep(0.02)
        assert latest is not None
        assert latest["seq"] == 3
        assert latest["warmup_done"] is True
    finally:
        cli.close()
        srv.stop()


def test_hil_serl_chunk_streaming_abort_intervention_and_pubsub_sync(tmp_path):
    data_dir = tmp_path / "demos"
    rec = EpisodeRecorder(data_dir, robot_type="piper", fps=20.0, state_dim=7, action_dim=7)
    for ep in range(2):
        for t in range(5):
            rec.add_step(
                state=np.full(7, float(t + ep), dtype=np.float32),
                main_img=np.full((3, *IMAGE_SIZE), 40 + t * 5, dtype=np.uint8),
                wrist_img=np.full((3, *IMAGE_SIZE), 90 + t * 5, dtype=np.uint8),
                action=np.full(7, float(t + 0.5), dtype=np.float32),
            )
        rec.save_episode()

    from cover_real.data.episode_dataset import EpisodeDataset

    ds = EpisodeDataset(data_dir, n_obs_steps=1, action_horizon=4, squeeze_single_obs=True)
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
    bc_ckpt = tmp_path / "bc.pt"
    save_policy(ACTPolicy(bc_cfg, ds.stats), bc_ckpt)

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
        learning_starts=4,
        critic_warmup_steps=2,
        actor_lr_warmup_steps=0,
        target_utd=2.0,
        actor_update_cadence=1,
        offline_fraction=0.5,
        weight_publish_interval=2,
    )

    server = EpisodeServer(host="127.0.0.1", port=0, broadcast_port=0)
    learner = LearnerEngine(
        dataset_dir=data_dir,
        bc_ckpt_path=bc_ckpt,
        agent_cfg=agent_cfg,
        algo_cfg=algo_cfg,
        server=server,
        weight_store=None,
        work_dir=tmp_path / "work",
        embed_fn=_mock_dino_embed,
    )
    server.start()
    l_host, l_port = server.address

    robot_env = RealRobotEnv(
        robot=MockRobot(action_dim=7),
        cameras={"main": MockCamera(320, 240, 60), "wrist": MockCamera(320, 240, 120)},
        control_freq=200.0,
    )
    robot_env.connect()
    teleop = MockTeleop(action_dim=7)
    teleop.connect()

    try:
        actor = ActorRunner.from_remote_learner(
            real_env=robot_env,
            host=l_host,
            port=l_port,
            agent_cfg=agent_cfg,
            algo_cfg=algo_cfg,
            device="cpu",
            teleop=teleop,
            stream_chunk_size=2,
            sync_weights_in_episode=True,
        )

        # 1) Streamed episode that gets ABORTED ('x' at step 4 after 2 chunks already streamed!)
        res_abort = actor.run_episode(
            key_poll=_StepKeySequence({4: "x"}).poll,
            max_steps=10,
            eval_mode=False,
            move_to_init=False,
        )
        assert res_abort["outcome"] == "discarded"
        actor.client.flush(timeout=3.0)
        learner.drain_incoming()
        assert learner.online_steps == 0
        assert len(learner._staged_episodes) == 0

        # 2) HIL-SERL Episode with mid-episode human teleop intervention:
        #    poll 0 -> 'i' (enable intervention before step 1), poll 2 -> 'i' (disable before step 3), poll 5 -> 's'
        #    Wait: key_poll is checked at end of each step!
        #    Step 0: policy (poll 0 returns 'i' -> intervening=True for step 1, 2)
        #    Step 1: HIL teleop (poll 1 -> None)
        #    Step 2: HIL teleop (poll 2 returns 'i' -> intervening=False for step 3+)
        #    Step 3: policy (poll 3 -> None)
        #    Step 4: policy (poll 4 -> None)
        #    Step 5: policy (poll 5 returns 's' -> success! Total 6 steps, 2 HIL intervened steps)
        res_hil = actor.run_episode(
            key_poll=_StepKeySequence({0: "i", 2: "i", 5: "s"}).poll,
            max_steps=10,
            eval_mode=False,
            move_to_init=False,
        )
        assert res_hil["outcome"] == "success"
        assert res_hil["steps"] == 6
        assert res_hil["intervened_steps"] == 2

        actor.client.flush(timeout=3.0)
        deadline = time.time() + 2.0
        while learner.online_steps < 6 and time.time() < deadline:
            learner.drain_incoming()
            time.sleep(0.02)

        assert learner.online_steps == 6
        assert learner.intvn_steps == 2
        assert len(learner.intvn_rb) == 2

        # 3) Run Learner updates (mixed batch sampling from online_rb + offline_rb + intvn_rb)
        #    and verify ZMQ PUB/SUB pushes updated weights to Actor without manual file store!
        prev_seq = actor.weight_seq
        for _ in range(20):
            learner.step_training()
        assert learner.grad_steps == 12  # 6 online_steps * target_utd(2.0)

        deadline = time.time() + 1.5
        synced = False
        while time.time() < deadline:
            if actor.sync_weights(allow_rpc_fallback=False):
                synced = True
                break
            time.sleep(0.02)
        assert synced is True
        assert actor.weight_seq > prev_seq
        assert actor.warmup_done is True
    finally:
        teleop.disconnect()
        robot_env.close()
        actor.close()
        server.stop()
