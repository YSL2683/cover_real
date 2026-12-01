from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch

from cover_real.config_loader import load_yaml_config
from cover_real.constants import IMAGE_SIZE, PIPER_ACTION_DIM
from cover_real.data.episode_dataset import EpisodeDataset, EpisodeRecorder
from cover_real.policies import DiffusionConfig, DiffusionPolicy, save_policy
from cover_real.rl.config import ActorConfig, CriticConfig, QAgentConfig, RLAlgoConfig, VitEncoderConfig
from cover_real.runtime.ipc import EpisodeServer
from cover_real.runtime.learner_engine import LearnerEngine
from cover_real.web import ComputeJobManager, RobotSessionManager, WebGuiServer


def _http_json(url: str, method: str = "GET", payload: dict | None = None) -> tuple[int, dict]:
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=body,
        method=method,
        headers={"Content-Type": "application/json"} if body is not None else {},
    )
    with urllib.request.urlopen(req, timeout=10.0) as resp:
        return int(resp.status), json.loads(resp.read().decode("utf-8"))


def _http_bytes(url: str) -> tuple[int, bytes]:
    with urllib.request.urlopen(url, timeout=10.0) as resp:
        return int(resp.status), resp.read()


def _mock_dino_embed(main_u8: torch.Tensor, wrist_u8: torch.Tensor) -> torch.Tensor:
    b = main_u8.shape[0]
    m = main_u8.float().mean(dim=(1, 2, 3)).unsqueeze(-1) / 255.0
    w = wrist_u8.float().mean(dim=(1, 2, 3)).unsqueeze(-1) / 255.0
    basis = torch.linspace(0.1, 1.0, 384, device=main_u8.device).unsqueeze(0)
    return torch.cat([m * basis, w * basis], dim=1).reshape(b, 768)


def test_web_gui_standalone_state_machine_and_2pc_proxy(tmp_path: Path):
    cfg = load_yaml_config(Path("configs/piper_pico_vr.yaml"))
    cfg["task_name"] = "web_test_task"
    cfg["control_freq"] = 100.0
    cfg["agent"] = {
        "actor_lr": 1e-3,
        "critic_lr": 1e-3,
        "vit": {"depth": 1, "embed_dim": 32, "num_heads": 4},
        "critic": {"hidden_dim": 64, "spatial_emb": 64, "num_q": 4, "num_layers": 1},
        "actor": {"feature_dim": 32, "hidden_dim": 64, "num_layers": 1, "action_scale": 0.1},
    }
    cfg["algo"]["batch_size"] = 4
    cfg["algo"]["learning_starts"] = 4
    cfg["algo"]["critic_warmup_steps"] = 2

    # Seed dataset + BC checkpoint + live Learner on ephemeral ZMQ port
    data_dir = tmp_path / "data" / "web_test_task"
    rec = EpisodeRecorder(data_dir, robot_type="piper", fps=30.0, state_dim=PIPER_ACTION_DIM, action_dim=PIPER_ACTION_DIM)
    for _ in range(2):
        for t in range(4):
            rec.add_step(
                state=np.full(PIPER_ACTION_DIM, float(t), dtype=np.float32),
                main_img=np.full((3, *IMAGE_SIZE), 50 + t * 5, dtype=np.uint8),
                wrist_img=np.full((3, *IMAGE_SIZE), 80 + t * 5, dtype=np.uint8),
                action=np.full(PIPER_ACTION_DIM, float(t + 0.5), dtype=np.float32),
            )
        rec.save_episode()

    ds = EpisodeDataset(data_dir, n_obs_steps=2, action_horizon=8)
    bc_ckpt = tmp_path / "checkpoints" / "web_test_task" / "bc_policy.pt"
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
    save_policy(DiffusionPolicy(bc_cfg, ds.stats), bc_ckpt)

    ep_srv = EpisodeServer(host="127.0.0.1", port=0, broadcast_port=0)
    agent_cfg = QAgentConfig(
        device="cpu",
        vit=VitEncoderConfig(depth=1, embed_dim=32, num_heads=4),
        critic=CriticConfig(hidden_dim=64, spatial_emb=64, num_q=4, num_layers=1),
        actor=ActorConfig(feature_dim=32, hidden_dim=64, num_layers=1, action_scale=0.1),
    )
    algo_cfg = RLAlgoConfig(batch_size=4, learning_starts=4, critic_warmup_steps=2, moving_avg_window=4)
    learner = LearnerEngine(
        dataset_dir=data_dir,
        bc_ckpt_path=bc_ckpt,
        agent_cfg=agent_cfg,
        algo_cfg=algo_cfg,
        server=ep_srv,
        work_dir=tmp_path / "outputs" / "web_test_task",
        embed_fn=_mock_dino_embed,
    )
    ep_srv.start()
    l_host, l_port = ep_srv.address
    cfg["ipc"]["host"] = l_host
    cfg["ipc"]["port"] = l_port
    cfg["ipc"]["broadcast_port"] = ep_srv.broadcast_port

    rm = RobotSessionManager(repo_root=tmp_path, cfg=cfg, mock=True, learner_host=l_host, device="cpu")
    cm = ComputeJobManager(repo_root=tmp_path, config_path=Path("configs/piper_pico_vr.yaml"), cfg=cfg, device="cpu")
    gui = WebGuiServer(
        host="127.0.0.1",
        port=0,
        role="standalone",
        cfg=cfg,
        robot_manager=rm,
        compute_manager=cm,
        learner_host=l_host,
    )
    gui.start()
    base_url = f"http://127.0.0.1:{gui.address[1]}"

    # Also boot a 2-PC robot-role proxy pointing to the server above
    rm_proxy = RobotSessionManager(repo_root=tmp_path / "robot_pc", cfg=cfg, mock=True, learner_host=l_host, device="cpu")
    gui_robot = WebGuiServer(
        host="127.0.0.1",
        port=0,
        role="robot",
        cfg=cfg,
        robot_manager=rm_proxy,
        compute_manager=None,
        server_url=base_url,
        learner_host=l_host,
    )
    gui_robot.start()
    robot_url = f"http://127.0.0.1:{gui_robot.address[1]}"

    try:
        # 1) HTML & static JS & placeholder JPEG frames
        code, html = _http_bytes(f"{base_url}/")
        assert code == 200 and b"cover_real" in html
        code_js, js = _http_bytes(f"{base_url}/static/app.js")
        assert code_js == 200 and b"pollState" in js
        code_jpg, jpg = _http_bytes(f"{base_url}/api/frame/main.jpg")
        assert code_jpg == 200 and jpg.startswith(b"\xff\xd8")

        # 2) Hardware discover + connect + teleop + demo record/save/delete
        _, disc = _http_json(f"{base_url}/api/robot/discover_cameras", "POST", {})
        assert disc["ok"] and len(disc["cameras"]) == 2
        _, conn = _http_json(f"{base_url}/api/robot/connect", "POST", {})
        assert conn["state"] == "IDLE_READY"

        _, t_on = _http_json(f"{base_url}/api/robot/teleop_start", "POST", {})
        assert t_on["state"] == "TELEOP_FREE"
        _, d_on = _http_json(f"{base_url}/api/robot/demo_start", "POST", {})
        assert d_on["state"] == "DEMO_RECORDING"
        time.sleep(0.08)
        _, d_sv = _http_json(f"{base_url}/api/robot/demo_save", "POST", {})
        assert d_sv["ok"] and d_sv["num_saved_episodes"] == 3
        _, st_after_save = _http_json(f"{base_url}/api/state", "GET")
        demo_state = st_after_save["robot"]["demo"]
        assert demo_state["num_saved_episodes"] == 3
        assert len(demo_state["episodes"]) == 3
        assert demo_state["episodes"][-1]["filename"] == "episode_0002.npz"
        assert demo_state["total_frames"] >= 10
        assert any("저장 완료: episode_0002.npz" in line for line in demo_state["logs"])
        _, d_del = _http_json(f"{base_url}/api/robot/demo_delete_last", "POST", {})
        assert d_del["deleted_episode"] == 2 and d_del["num_saved_episodes"] == 2
        _, st_after_del = _http_json(f"{base_url}/api/state", "GET")
        assert any("마지막 에피소드 삭제: episode_0002.npz" in line for line in st_after_del["robot"]["demo"]["logs"])

        # 3) RL Actor connect -> start rollout -> stop_to_judge -> judge success -> verify Learner ingested & MA SR
        _, rl_conn = _http_json(f"{base_url}/api/robot/rl_connect_learner", "POST", {"host": l_host, "port": l_port})
        assert rl_conn["ok"] is True
        _, rl_go = _http_json(f"{base_url}/api/robot/rl_start_episode", "POST", {"rollout_kind": "train"})
        assert rl_go["state"] == "RL_RUNNING"
        time.sleep(0.08)
        _, rl_pause = _http_json(f"{base_url}/api/robot/rl_stop_to_judge", "POST", {})
        assert rl_pause["state"] == "AWAITING_JUDGMENT"
        _, rl_ok = _http_json(f"{base_url}/api/robot/rl_judge", "POST", {"outcome": "success"})
        assert rl_ok["state"] == "IDLE_READY"
        assert rl_ok["result"]["outcome"] == "success" and rl_ok["result"]["steps"] >= 1

        deadline = time.time() + 2.0
        while learner.online_episodes < 1 and time.time() < deadline:
            learner.drain_incoming()
            time.sleep(0.02)
        assert learner.online_episodes == 1
        assert learner.moving_avg_sr == 1.0

        # 4) E-STOP & clear
        _, es = _http_json(f"{base_url}/api/robot/estop", "POST", {})
        assert es["state"] == "ESTOP"
        _, cl = _http_json(f"{base_url}/api/robot/clear_estop", "POST", {})
        assert cl["state"] == "IDLE_READY"

        # 5) Verify 2-PC Robot Web GUI transparently proxies compute telemetry & warmup RPC to Server Web GUI!
        _, proxied_state = _http_json(f"{robot_url}/api/state", "GET")
        assert proxied_state["role"] == "robot"
        assert proxied_state["compute"]["artifacts"]["bc_ready"] is True
        assert proxied_state["compute"]["learner"]["moving_avg_sr"] == 1.0
        _, proxied_warmup = _http_json(
            f"{robot_url}/api/compute/learner_set_warmup",
            "POST",
            {"warmup_mode": "pure_base"},
        )
        assert proxied_warmup["ok"] is True and proxied_warmup["warmup_mode"] == "pure_base"
    finally:
        gui_robot.shutdown()
        rm_proxy.shutdown()
        gui.shutdown()
        rm.shutdown()
        cm.shutdown()
        ep_srv.stop()


def test_compute_manager_custom_paths_and_artifact_discovery(tmp_path: Path, monkeypatch):
    cfg = load_yaml_config(Path("configs/piper_pico_vr.yaml"))
    cfg["task_name"] = "task_a"

    # Seed two datasets, two BC checkpoints, two E2C dirs, two work dirs
    for name, n_eps in (("task_a", 2), ("task_b", 5)):
        ds_dir = tmp_path / "data" / name
        ds_dir.mkdir(parents=True)
        (ds_dir / "meta.json").write_text(
            json.dumps({"num_episodes": n_eps, "total_frames": n_eps * 100, "fps": 20.0}),
            encoding="utf-8",
        )
    (tmp_path / "checkpoints" / "task_a" / "e2c").mkdir(parents=True)
    (tmp_path / "checkpoints" / "task_a" / "e2c" / "e2c_main.pt").write_bytes(b"ok")
    (tmp_path / "checkpoints" / "task_a" / "bc_policy.pt").write_bytes(b"ok")
    (tmp_path / "checkpoints" / "task_b" / "e2c").mkdir(parents=True)
    (tmp_path / "checkpoints" / "task_b" / "e2c" / "e2c_unified.pt").write_bytes(b"ok")
    (tmp_path / "checkpoints" / "task_b" / "bc_v2.pt").write_bytes(b"ok")
    (tmp_path / "outputs" / "run_1").mkdir(parents=True)
    (tmp_path / "outputs" / "run_2").mkdir(parents=True)

    cm = ComputeJobManager(repo_root=tmp_path, config_path=Path("configs/piper_pico_vr.yaml"), cfg=cfg, device="cpu")
    try:
        info = cm.get_artifacts_info()
        ds_paths = [d["path"] for d in info["available_datasets"]]
        assert "data/task_a" in ds_paths and "data/task_b" in ds_paths
        assert "checkpoints/task_a/bc_policy.pt" in info["available_bc_ckpts"]
        assert "checkpoints/task_b/bc_v2.pt" in info["available_bc_ckpts"]
        assert "checkpoints/task_a/e2c" in info["available_e2c_dirs"]
        assert "checkpoints/task_b/e2c" in info["available_e2c_dirs"]
        assert "outputs/run_1" in info["available_work_dirs"] and "outputs/run_2" in info["available_work_dirs"]
        assert info["defaults"]["dataset_dir"] == "data/task_a"

        captured_cmds: list[tuple[str, list[str]]] = []

        def fake_start(job_type: str, cmd: list[str]):
            captured_cmds.append((job_type, cmd))
            return {"ok": True, "job_type": job_type, "pid": 12345}

        monkeypatch.setattr(cm, "_start_training_subprocess", fake_start)

        res_lane = cm.train_lane_start(
            mode="unified",
            z_dim=16,
            epochs=50,
            dataset_dir="data/task_b",
            save_dir="checkpoints/task_b/e2c",
        )
        assert res_lane["ok"] is True
        lane_cmd = captured_cmds[-1][1]
        assert lane_cmd[lane_cmd.index("--dataset-dir") + 1] == str(tmp_path / "data" / "task_b")
        assert lane_cmd[lane_cmd.index("--save-dir") + 1] == str(tmp_path / "checkpoints" / "task_b" / "e2c")

        res_bc = cm.train_bc_start(
            steps=100,
            batch_size=16,
            dataset_dir="data/task_b",
            output_path="checkpoints/task_b/bc_v2.pt",
        )
        assert res_bc["ok"] is True
        bc_cmd = captured_cmds[-1][1]
        assert bc_cmd[bc_cmd.index("--dataset-dir") + 1] == str(tmp_path / "data" / "task_b")
        assert bc_cmd[bc_cmd.index("--output") + 1] == str(tmp_path / "checkpoints" / "task_b" / "bc_v2.pt")

        learner_cmds: list[list[str]] = []

        class _DummyProc:
            pid = 99999
            stdout = iter([])

            def poll(self):
                return 0

            def wait(self, timeout=None):
                return 0

        def fake_popen(cmd, **kwargs):
            learner_cmds.append(cmd)
            return _DummyProc()

        monkeypatch.setattr("cover_real.web.compute_manager.subprocess.Popen", fake_popen)
        res_rl = cm.learner_start(
            dataset_dir="data/task_b",
            bc_ckpt="checkpoints/task_b/bc_v2.pt",
            e2c_dir="checkpoints/task_b/e2c",
            work_dir="outputs/run_2",
        )
        assert res_rl["ok"] is True
        rl_cmd = learner_cmds[-1]
        assert rl_cmd[rl_cmd.index("--dataset-dir") + 1] == str(tmp_path / "data" / "task_b")
        assert rl_cmd[rl_cmd.index("--bc-ckpt") + 1] == str(tmp_path / "checkpoints" / "task_b" / "bc_v2.pt")
        assert rl_cmd[rl_cmd.index("--e2c-dir") + 1] == str(tmp_path / "checkpoints" / "task_b" / "e2c")
        assert rl_cmd[rl_cmd.index("--work-dir") + 1] == str(tmp_path / "outputs" / "run_2")
    finally:
        cm.shutdown()
