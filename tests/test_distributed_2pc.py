from __future__ import annotations

import json
import time
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
import zmq

from cover_real.cameras.mock_camera import MockCamera
from cover_real.constants import IMAGE_SIZE, PIPER_ACTION_DIM
from cover_real.data.episode_dataset import EpisodeDataset, EpisodeRecorder
from cover_real.data.hf_hub import download_dataset_from_hub, upload_dataset_to_hub
from cover_real.envs.real_env import RealRobotEnv
from cover_real.policies import DiffusionConfig, DiffusionPolicy, save_policy
from cover_real.rl.config import ActorConfig, CriticConfig, QAgentConfig, RLAlgoConfig, VitEncoderConfig
from cover_real.robots.mock_robot import MockRobot
from cover_real.runtime.actor_runner import ActorRunner
from cover_real.runtime.ipc import EpisodeClient, EpisodeServer, pack_payload, unpack_payload
from cover_real.runtime.learner_engine import LearnerEngine


def _mock_dino_embed(main_u8, wrist_u8):
    import torch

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


def test_lz4_hmac_wire_packing_and_zmq_pubsub():
    sample = {
        "frames": np.full((10, 3, 128, 128), 120, dtype=np.uint8),
        "state": np.zeros((10, PIPER_ACTION_DIM), dtype=np.float32),
    }
    raw_wire = pack_payload(sample, authkey=b"secret_a")
    assert len(raw_wire) < 20_000
    restored = unpack_payload(raw_wire, authkey=b"secret_a")
    assert np.array_equal(restored["frames"], sample["frames"])

    with pytest.raises(ValueError, match="HMAC"):
        unpack_payload(raw_wire, authkey=b"wrong_secret")

    srv = EpisodeServer(host="127.0.0.1", port=0, broadcast_port=0)
    srv.start()
    cli = EpisodeClient(host="127.0.0.1", port=srv.address[1], broadcast_port=srv.broadcast_port)
    try:
        cli.start_weight_subscriber(srv.broadcast_port)
        time.sleep(0.08)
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
        assert latest is not None and latest["seq"] == 3 and latest["warmup_done"] is True
    finally:
        cli.close()
        srv.stop()


def test_episode_server_rejects_unregistered_rpcs_while_initializing():
    srv = EpisodeServer(host="127.0.0.1", port=0, broadcast_port=0)
    srv.start()
    cli = EpisodeClient(host="127.0.0.1", port=srv.address[1])
    try:
        for rpc_type in ("get_bootstrap", "get_weights", "get_status", "set_warmup"):
            with pytest.raises(RuntimeError, match="not ready yet"):
                cli.request({"type": rpc_type}, timeout_ms=1000)
        assert srv.pop_all() == []
    finally:
        cli.close()
        srv.stop()


def test_unpack_payload_cross_version_numpy_compat(monkeypatch):
    from cover_real.runtime import ipc as ipc_mod

    arr = np.arange(12, dtype=np.float32).reshape(3, 4)
    wire = pack_payload({"arr": arr, "scalar": np.float32(1.5), "flag": np.bool_(True)})

    orig_find = ipc_mod._CompatUnpickler._find_global

    def _simulate_numpy1_find(self, module, name):
        if module == "numpy._core" or module.startswith("numpy._core."):
            raise ModuleNotFoundError(f"No module named {module!r}", name=module)
        return orig_find(self, module, name)

    monkeypatch.setattr(ipc_mod._CompatUnpickler, "_find_global", _simulate_numpy1_find)
    restored = unpack_payload(wire)
    assert np.array_equal(restored["arr"], arr)
    assert float(restored["scalar"]) == pytest.approx(1.5)
    assert bool(restored["flag"]) is True


def test_hf_hub_dataset_upload_and_download_roundtrip(tmp_path):
    src_dir = tmp_path / "robot_pc" / "data" / "piper_task"
    rec = EpisodeRecorder(src_dir, robot_type="piper", fps=30.0, state_dim=PIPER_ACTION_DIM, action_dim=PIPER_ACTION_DIM)
    for _ in range(2):
        for t in range(4):
            rec.add_step(
                state=np.full(PIPER_ACTION_DIM, float(t), dtype=np.float32),
                main_img=np.full((3, *IMAGE_SIZE), 60 + t, dtype=np.uint8),
                wrist_img=np.full((3, *IMAGE_SIZE), 90 + t, dtype=np.uint8),
                action=np.full(PIPER_ACTION_DIM, float(t + 0.5), dtype=np.float32),
            )
        rec.save_episode()

    fake_hub_store = tmp_path / "hf_remote_store"
    fake_api = MagicMock()

    def _upload_folder(*, folder_path, repo_id, repo_type, commit_message):
        import shutil

        dest = fake_hub_store / repo_id.replace("/", "__")
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(folder_path, dest)

    fake_api.upload_folder.side_effect = _upload_folder

    up_res = upload_dataset_to_hub(src_dir, "moai/piper_pick", private=True, api=fake_api)
    assert up_res["ok"] is True
    assert up_res["num_episodes"] == 2
    assert (src_dir / "README.md").exists()
    fake_api.create_repo.assert_called_once_with(repo_id="moai/piper_pick", repo_type="dataset", private=True, exist_ok=True)

    dst_dir = tmp_path / "server_pc" / "data" / "piper_task"

    def _snapshot_download(*, repo_id, repo_type, local_dir, token=None, revision=None):
        import shutil

        src = fake_hub_store / repo_id.replace("/", "__")
        shutil.copytree(src, Path(local_dir), dirs_exist_ok=True)
        return local_dir

    dl_res = download_dataset_from_hub("moai/piper_pick", dst_dir, snapshot_fn=_snapshot_download)
    assert dl_res["ok"] is True and dl_res["num_episodes"] == 2
    ds = EpisodeDataset(dst_dir)
    assert ds.num_episodes == 2 and len(ds) == 8


def test_hf_hub_online_buffer_upload(tmp_path):
    from cover_real.data.hf_hub import upload_online_buffer_to_hub

    work_dir = tmp_path / "server_pc" / "outputs" / "piper_task"
    ep_dir = work_dir / "online_episodes"
    ep_dir.mkdir(parents=True)
    for idx, succ in enumerate((True, False)):
        np.savez_compressed(
            ep_dir / f"online_ep_{idx:05d}.npz",
            action=np.zeros((5, PIPER_ACTION_DIM), dtype=np.float32),
            success=np.array(succ),
        )

    fake_api = MagicMock()
    res = upload_online_buffer_to_hub(work_dir, "moai/piper_online_rl", private=True, api=fake_api)
    assert res["ok"] is True
    assert res["num_episodes"] == 2
    assert res["num_successes"] == 1
    assert res["total_steps"] == 10
    assert (ep_dir / "online_meta.json").exists()
    assert (ep_dir / "README.md").exists()
    fake_api.create_repo.assert_called_once_with(
        repo_id="moai/piper_online_rl", repo_type="dataset", private=True, exist_ok=True
    )
    fake_api.upload_folder.assert_called_once()


def test_2pc_stateless_actor_bootstrap_and_rpc_weights(tmp_path):
    server_data_dir = tmp_path / "server_pc" / "data" / "piper_task"
    server_ckpt_dir = tmp_path / "server_pc" / "checkpoints"
    server_work_dir = tmp_path / "server_pc" / "outputs"

    rec = EpisodeRecorder(server_data_dir, robot_type="piper", fps=30.0, state_dim=PIPER_ACTION_DIM, action_dim=PIPER_ACTION_DIM)
    for ep in range(2):
        for t in range(5):
            rec.add_step(
                state=np.full(PIPER_ACTION_DIM, float(t + ep), dtype=np.float32),
                main_img=np.full((3, *IMAGE_SIZE), 50 + ep * 10, dtype=np.uint8),
                wrist_img=np.full((3, *IMAGE_SIZE), 100 + ep * 10, dtype=np.uint8),
                action=np.full(PIPER_ACTION_DIM, float(t + 0.5), dtype=np.float32),
            )
        rec.save_episode()

    ds = EpisodeDataset(server_data_dir, n_obs_steps=2, action_horizon=8)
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
    bc_ckpt = server_ckpt_dir / "bc_policy.pt"
    save_policy(DiffusionPolicy(bc_cfg, ds.stats), bc_ckpt)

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
        warmup_mode="noisy_base",
        weight_publish_interval=2,
    )

    server = EpisodeServer(host="127.0.0.1", port=0, broadcast_port=0)
    learner = LearnerEngine(
        dataset_dir=server_data_dir,
        bc_ckpt_path=bc_ckpt,
        agent_cfg=agent_cfg,
        algo_cfg=algo_cfg,
        server=server,
        work_dir=server_work_dir,
        embed_fn=_mock_dino_embed,
    )
    server.start()
    l_host, l_port = server.address

    robot_env = RealRobotEnv(
        robot=MockRobot(action_dim=PIPER_ACTION_DIM),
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
        assert actor.weight_seq >= 1 and actor.warmup_done is False

        r1 = actor.run_episode(key_poll=_ScriptedKeys(3, "s").poll, max_steps=10, move_to_init=False)
        r2 = actor.run_episode(key_poll=_ScriptedKeys(3, "f").poll, max_steps=10, move_to_init=False)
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

        assert actor.sync_weights() is True
        assert actor.weight_seq > prev_seq
        assert actor.warmup_done is True
        assert actor.learner_grad_steps == 16
        assert actor.sync_weights() is False
    finally:
        actor.close()
        robot_env.close()
        server.stop()


def test_episode_client_request_updates_socket_timeouts():
    server = EpisodeServer(host="127.0.0.1", port=0, broadcast_port=0)
    server.start()
    host, port = server.address
    client = EpisodeClient(host=host, port=port)
    try:
        r1 = client.request({"type": "ping"}, timeout_ms=250)
        assert r1["ok"] is True
        assert client._rpc_sock.getsockopt(zmq.RCVTIMEO) == 250
        assert client._rpc_sock.getsockopt(zmq.SNDTIMEO) == 250

        r2 = client.request({"type": "ping"}, timeout_ms=42000)
        assert r2["ok"] is True
        assert client._rpc_sock.getsockopt(zmq.RCVTIMEO) == 42000
        assert client._rpc_sock.getsockopt(zmq.SNDTIMEO) == 42000
    finally:
        client.close()
        server.stop()
