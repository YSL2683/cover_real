from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from cover_real.config_loader import load_yaml_config
from cover_real.constants import IMAGE_SIZE, PIPER_ACTION_DIM
from cover_real.data.episode_dataset import EpisodeDataset, EpisodeRecorder
from cover_real.policies import DiffusionConfig, DiffusionPolicy, save_policy
from cover_real.rl.config import ActorConfig, CriticConfig, QAgentConfig, RLAlgoConfig, VitEncoderConfig
from cover_real.runtime.ipc import EpisodeServer
from cover_real.runtime.learner_engine import LearnerEngine
from cover_real.web import ComputeJobManager, RobotSessionManager, WebGuiServer
from cover_real.web.robot_manager import _encode_rgb_jpeg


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
        with urllib.request.urlopen(f"{base_url}/static/app.js", timeout=10.0) as resp:
            assert int(resp.status) == 200
            assert resp.headers.get("Cache-Control") == "no-store"
            js = resp.read()
        assert b"pollState" in js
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
        assert demo_state["recording_step"] == 0
        assert len(demo_state["episodes"]) == 3
        assert demo_state["episodes"][-1]["filename"] == "episode_0002.npz"
        assert demo_state["total_frames"] >= 10
        assert any("저장 완료: episode_0002.npz" in line for line in demo_state["logs"])
        _, d_del = _http_json(f"{base_url}/api/robot/demo_delete_last", "POST", {})
        assert d_del["deleted_episode"] == 2 and d_del["num_saved_episodes"] == 2
        _, st_after_del = _http_json(f"{base_url}/api/state", "GET")
        assert any("마지막 에피소드 삭제: episode_0002.npz" in line for line in st_after_del["robot"]["demo"]["logs"])

        # Switch Robot PC demo dataset path via API and reject while recording
        _, set_ds = _http_json(f"{base_url}/api/robot/set_dataset_dir", "POST", {"dataset_dir": "custom_task_v2"})
        assert set_ds["ok"] is True and set_ds["dataset_dir_rel"] == "data/custom_task_v2"
        _, st_custom = _http_json(f"{base_url}/api/state", "GET")
        assert st_custom["robot"]["demo"]["dataset_dir_rel"] == "data/custom_task_v2"
        assert st_custom["robot"]["demo"]["num_saved_episodes"] == 0
        assert any(d["path"] == "data/custom_task_v2" for d in st_custom["robot"]["demo"]["available_datasets"])
        _http_json(f"{base_url}/api/robot/demo_start", "POST", {})
        with pytest.raises(urllib.error.HTTPError):
            _http_json(f"{base_url}/api/robot/set_dataset_dir", "POST", {"dataset_dir": "web_test_task"})
        _http_json(f"{base_url}/api/robot/demo_discard", "POST", {})
        _, set_back = _http_json(f"{base_url}/api/robot/set_dataset_dir", "POST", {"dataset_dir": "web_test_task"})
        assert set_back["ok"] is True and set_back["num_saved_episodes"] == 2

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


def test_web_gui_safety_estop_pre_reset_and_watchdog(tmp_path: Path):
    cfg = load_yaml_config(Path("configs/piper_pico_vr.yaml"))
    cfg["task_name"] = "web_safety_test"
    cfg["control_freq"] = 100.0
    cfg["safety"]["watchdog"] = {
        "enabled": True,
        "max_camera_age_ms": 60.0,
        "max_can_age_ms": 500.0,
        "check_driver_faults": True,
    }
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

    data_dir = tmp_path / "data" / "web_safety_test"
    rec = EpisodeRecorder(data_dir, robot_type="piper", fps=30.0, state_dim=PIPER_ACTION_DIM, action_dim=PIPER_ACTION_DIM)
    for _ in range(2):
        for t in range(4):
            rec.add_step(
                state=np.full(PIPER_ACTION_DIM, float(t), dtype=np.float32),
                main_img=np.full((3, *IMAGE_SIZE), 50, dtype=np.uint8),
                wrist_img=np.full((3, *IMAGE_SIZE), 80, dtype=np.uint8),
                action=np.full(PIPER_ACTION_DIM, float(t + 0.5), dtype=np.float32),
            )
        rec.save_episode()

    ds = EpisodeDataset(data_dir, n_obs_steps=2, action_horizon=8)
    bc_ckpt = tmp_path / "checkpoints" / "web_safety_test" / "bc_policy.pt"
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
    _learner = LearnerEngine(
        dataset_dir=data_dir,
        bc_ckpt_path=bc_ckpt,
        agent_cfg=agent_cfg,
        algo_cfg=algo_cfg,
        server=ep_srv,
        work_dir=tmp_path / "outputs" / "web_safety_test",
        embed_fn=_mock_dino_embed,
    )
    ep_srv.start()
    l_host, l_port = ep_srv.address
    cfg["ipc"]["host"] = l_host
    cfg["ipc"]["port"] = l_port
    cfg["ipc"]["broadcast_port"] = ep_srv.broadcast_port

    rm = RobotSessionManager(repo_root=tmp_path, cfg=cfg, mock=True, learner_host=l_host, device="cpu")
    try:
        assert rm.connect()["ok"] is True

        # 1) Pre-episode reset before demo recording
        rm._env.robot._state[:] = 35.0
        resets_before = rm._env.robot.reset_count
        assert rm.demo_start()["state"] == "DEMO_RECORDING"
        assert rm._env.robot.reset_count > resets_before
        assert np.max(np.abs(rm._recorder._buffer[0]["state"][:6] if rm._recorder._buffer else rm._env.robot._state[:6])) < 15.0
        assert rm.demo_discard()["state"] == "IDLE_READY"
        assert rm.get_state()["demo"]["recording_step"] == 0

        # VR controller right-stick -> ('c') while in IDLE_READY starts a new DEMO_RECORDING episode
        ev_queue = ["c"]
        orig_poll = getattr(rm._teleop, "poll_event", None)
        rm._teleop.poll_event = lambda *, recording=False: ev_queue.pop(0) if (not recording and ev_queue) else None
        deadline = time.time() + 2.0
        while rm.state != "DEMO_RECORDING" and time.time() < deadline:
            time.sleep(0.02)
        assert rm.state == "DEMO_RECORDING"
        if orig_poll is None:
            delattr(rm._teleop, "poll_event")
        else:
            rm._teleop.poll_event = orig_poll
        assert rm.demo_discard()["state"] == "IDLE_READY"

        # 2) Hardware E-STOP & Resume counters
        rm.estop()
        assert rm.state == "ESTOP"
        assert rm._env.robot.estop_count >= 1
        assert rm.clear_estop()["state"] == "IDLE_READY"
        assert rm._env.robot.resume_count >= 1

        # 3) Pre-episode reset before RL start + live stale camera watchdog auto-ESTOP
        assert rm.rl_connect_learner(host=l_host, port=l_port)["ok"] is True
        rm._env.robot._state[:] = 25.0
        resets_before_rl = rm._env.robot.reset_count
        assert rm.rl_start_episode("train")["state"] == "RL_RUNNING"
        assert rm._env.robot.reset_count > resets_before_rl

        # Simulate frozen USB camera frame (get_image returns stale frame without refreshing last_frame_ts)
        main_cam = rm._env.cameras["main"]
        frozen_img = np.zeros((main_cam.height, main_cam.width, 3), dtype=np.uint8)
        main_cam.last_frame_ts = time.monotonic() - 1.0
        main_cam.get_image = lambda: frozen_img

        deadline = time.time() + 2.0
        while rm.state != "ESTOP" and time.time() < deadline:
            time.sleep(0.02)
        assert rm.state == "ESTOP"
        assert rm._actor._active_ep is None
        st = rm.get_state()
        assert st["watchdog"]["ok"] is False
        assert "Camera 'main'" in (st["watchdog"]["reason"] or "")
    finally:
        rm.shutdown()
        ep_srv.stop()


def test_web_gui_crop_guide_overlay_geometry_and_immutability():
    cases = [
        # (H, W, green_xs, yellow_xs)
        (480, 640, (80, 560), (110, 530)),
        (240, 320, (40, 280), (55, 265)),
    ]
    for h, w, green_xs, yellow_xs in cases:
        rgb = np.full((h, w, 3), 20, dtype=np.uint8)
        orig = rgb.copy()

        jpg = _encode_rgb_jpeg(rgb, quality=95, draw_crop_guides=True, cam_label="main")
        assert len(jpg) > 0
        # Caller RGB image must never be mutated in-place.
        assert np.array_equal(rgb, orig)

        bgr = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert bgr is not None and bgr.shape == (h, w, 3)

        ym = h // 2
        for x in green_xs:
            b, g, r = (int(v) for v in bgr[ym, x])
            assert g > r + 80 and g > b + 80, f"Expected green border at {(ym, x)}, got BGR={(b, g, r)}"
        for x in yellow_xs:
            b, g, r = (int(v) for v in bgr[ym, x])
            assert r > b + 80 and g > b + 80, f"Expected yellow border at {(ym, x)}, got BGR={(b, g, r)}"
        assert int(np.max(bgr[ym, 10])) < 50

        jpg_plain = _encode_rgb_jpeg(rgb, quality=95, draw_crop_guides=False)
        bgr_plain = cv2.imdecode(np.frombuffer(jpg_plain, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert bgr_plain is not None
        assert int(np.max(bgr_plain[ym, green_xs[0]])) < 50


def test_web_gui_data_viewer_endpoints_and_static_assets(tmp_path: Path):
    cfg = load_yaml_config(Path("configs/piper_pico_vr.yaml"))
    ds_pnp = tmp_path / "data" / "piper_pick_and_place"
    rec1 = EpisodeRecorder(ds_pnp, robot_type="piper", fps=20.0, state_dim=PIPER_ACTION_DIM, action_dim=PIPER_ACTION_DIM)
    for ep_len, offset in ((10, 0), (6, 20)):
        for t in range(ep_len):
            main_chw = np.zeros((3, *IMAGE_SIZE), dtype=np.uint8)
            main_chw[0] = (t * 20 + offset) % 255
            main_chw[1] = 40
            wrist_chw = np.zeros((3, *IMAGE_SIZE), dtype=np.uint8)
            wrist_chw[2] = (t * 15 + 50) % 255
            state = np.array([t * 1.0 + j for j in range(PIPER_ACTION_DIM)], dtype=np.float32)
            action = state + 2.5
            rec1.add_step(state=state, main_img=main_chw, wrist_img=wrist_chw, action=action)
        rec1.save_episode()

    ds_other = tmp_path / "data" / "other_task"
    rec2 = EpisodeRecorder(ds_other, robot_type="piper", fps=20.0, state_dim=PIPER_ACTION_DIM, action_dim=PIPER_ACTION_DIM)
    for t in range(4):
        rec2.add_step(
            state=np.full(PIPER_ACTION_DIM, float(t), dtype=np.float32),
            main_img=np.full((3, *IMAGE_SIZE), 30, dtype=np.uint8),
            wrist_img=np.full((3, *IMAGE_SIZE), 60, dtype=np.uint8),
            action=np.full(PIPER_ACTION_DIM, float(t + 1), dtype=np.float32),
        )
    rec2.save_episode()

    gui = WebGuiServer(host="127.0.0.1", port=0, role="standalone", cfg=cfg, repo_root=tmp_path)
    gui.start()
    host, port = gui.address
    base = f"http://{host}:{port}"
    try:
        # 1) Dataset discovery & default_dir
        code, ds_res = _http_json(f"{base}/api/data_viewer/datasets")
        assert code == 200 and ds_res["ok"] is True
        paths = {d["path"]: d for d in ds_res["datasets"]}
        assert "data/piper_pick_and_place" in paths
        assert paths["data/piper_pick_and_place"]["num_episodes"] == 2
        assert "data/other_task" in paths
        assert ds_res["default_dir"] in paths

        # 2) Episode list
        q_dir = urllib.parse.urlencode({"dir": "data/piper_pick_and_place"})
        code, ep_list = _http_json(f"{base}/api/data_viewer/episodes?{q_dir}")
        assert code == 200 and ep_list["num_episodes"] == 2
        assert ep_list["fps"] == pytest.approx(20.0)
        assert ep_list["episodes"][0]["filename"] == "episode_0000.npz"
        assert ep_list["episodes"][0]["steps"] == 10
        assert ep_list["episodes"][1]["steps"] == 6

        # 3) Episode state/action data
        q_ep = urllib.parse.urlencode({"dir": "data/piper_pick_and_place", "episode": "episode_0000.npz"})
        code, ep_data = _http_json(f"{base}/api/data_viewer/episode?{q_ep}")
        assert code == 200 and ep_data["num_steps"] == 10
        assert ep_data["state_dim"] == 7 and ep_data["action_dim"] == 7
        assert ep_data["has_main"] is True and ep_data["has_wrist"] is True
        assert ep_data["joint_labels"][-1] == "Grip"
        assert ep_data["states"][3][0] == pytest.approx(3.0)
        assert ep_data["actions"][3][0] == pytest.approx(5.5)

        # 4) Frame JPEG retrieval + color verification
        q_frame = urllib.parse.urlencode(
            {"dir": "data/piper_pick_and_place", "episode": "episode_0000.npz", "cam": "main", "step": 3}
        )
        code, jpg = _http_bytes(f"{base}/api/data_viewer/frame?{q_frame}")
        assert code == 200 and len(jpg) > 0
        bgr = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert bgr is not None and bgr.shape == (128, 128, 3)
        # step=3 main RGB=(60, 40, 0) -> BGR=(0, 40, 60)
        mean_bgr = bgr.mean(axis=(0, 1))
        assert mean_bgr[2] > 50 and abs(mean_bgr[1] - 40) < 12 and mean_bgr[0] < 15

        # 5) Validation & error handling (400 / 404)
        for bad_url, expected_code in [
            (f"{base}/api/data_viewer/episode?{urllib.parse.urlencode({'dir': 'data/piper_pick_and_place', 'episode': '../secret.npz'})}", 400),
            (f"{base}/api/data_viewer/frame?{urllib.parse.urlencode({'dir': 'data/piper_pick_and_place', 'episode': 'episode_0000.npz', 'cam': 'bad', 'step': 0})}", 400),
            (f"{base}/api/data_viewer/frame?{urllib.parse.urlencode({'dir': 'data/piper_pick_and_place', 'episode': 'episode_0000.npz', 'cam': 'main', 'step': 999})}", 400),
            (f"{base}/api/data_viewer/episodes?{urllib.parse.urlencode({'dir': 'data/nonexistent_dir'})}", 404),
        ]:
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                urllib.request.urlopen(bad_url, timeout=5.0)
            assert exc_info.value.code == expected_code

        # 6) Static HTML contains Data Viewer tab & elements
        code, html_bytes = _http_bytes(f"{base}/")
        html = html_bytes.decode("utf-8")
        assert code == 200
        for marker in ("tab-viewer", "dv-dataset-select", "dv-scrubber", "dv-arm-chart", "dv-grip-chart"):
            assert marker in html
    finally:
        gui.shutdown()


def test_web_gui_data_viewer_delete_selected_episodes_and_renumbering(tmp_path: Path):
    cfg = load_yaml_config(Path("configs/piper_pico_vr.yaml"))
    cfg["task_name"] = "dv_delete_test"
    cfg["control_freq"] = 100.0
    ds_dir = tmp_path / "data" / "dv_delete_test"

    rec = EpisodeRecorder(ds_dir, robot_type="piper", fps=20.0, state_dim=PIPER_ACTION_DIM, action_dim=PIPER_ACTION_DIM)
    for ep_len, sig in ((4, 0.0), (6, 100.0), (8, 200.0), (10, 300.0)):
        for t in range(ep_len):
            st = np.full(PIPER_ACTION_DIM, sig + float(t), dtype=np.float32)
            rec.add_step(
                state=st,
                main_img=np.full((3, *IMAGE_SIZE), int((sig + t) % 250), dtype=np.uint8),
                wrist_img=np.full((3, *IMAGE_SIZE), 80, dtype=np.uint8),
                action=st + 1.0,
            )
        rec.save_episode()

    rm = RobotSessionManager(repo_root=tmp_path, cfg=cfg, mock=True, device="cpu")
    gui = WebGuiServer(host="127.0.0.1", port=0, role="standalone", cfg=cfg, robot_manager=rm)
    gui.start()
    host, port = gui.address
    base = f"http://{host}:{port}"
    try:
        # Warm cache for episode_0001.npz before deletion
        q_ep1 = urllib.parse.urlencode({"dir": "data/dv_delete_test", "episode": "episode_0001.npz"})
        code, warm = _http_json(f"{base}/api/data_viewer/episode?{q_ep1}")
        assert code == 200 and warm["num_steps"] == 6 and warm["states"][0][0] == pytest.approx(100.0)

        # Validation errors (400 / 404)
        for payload, expected_code in [
            ({"dir": "data/dv_delete_test", "episodes": []}, 400),
            ({"dir": "data/dv_delete_test", "episodes": ["../secret.npz"]}, 400),
            ({"dir": "data/dv_delete_test", "episodes": ["episode_9999.npz"]}, 404),
        ]:
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                _http_json(f"{base}/api/data_viewer/delete_episodes", method="POST", payload=payload)
            assert exc_info.value.code == expected_code

        # Conflict guard (409) while DEMO_RECORDING targets the same dataset dir
        assert rm.connect()["ok"] is True
        assert rm.demo_start()["state"] == "DEMO_RECORDING"
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            _http_json(
                f"{base}/api/data_viewer/delete_episodes",
                method="POST",
                payload={"dir": "data/dv_delete_test", "episodes": ["episode_0000.npz"]},
            )
        assert exc_info.value.code == 409
        assert rm.demo_discard()["state"] == "IDLE_READY"

        # Multi-select delete episodes 1 and 3 -> remaining 0 (len=4, sig=0) and 2 (len=8, sig=200) renumbered to 0000, 0001
        code, del_res = _http_json(
            f"{base}/api/data_viewer/delete_episodes",
            method="POST",
            payload={"dir": "data/dv_delete_test", "episodes": ["episode_0001.npz", "episode_0003.npz"]},
        )
        assert code == 200 and del_res["ok"] is True
        assert del_res["deleted_count"] == 2
        assert del_res["renumbered"] is True
        assert del_res["num_episodes"] == 2
        assert del_res["total_frames"] == 12
        assert [f.name for f in sorted(ds_dir.glob("episode_*.npz"))] == ["episode_0000.npz", "episode_0001.npz"]

        meta = json.loads((ds_dir / "meta.json").read_text(encoding="utf-8"))
        assert meta["episode_lengths"] == [4, 8]
        assert meta["total_frames"] == 12
        assert meta["fps"] == pytest.approx(20.0)
        assert meta["stats"]["observation.state"]["max"][0] < 250.0

        # Cache must be invalidated: episode_0001.npz now serves original ep 2 (len=8, sig=200.0)
        code, refreshed = _http_json(f"{base}/api/data_viewer/episode?{q_ep1}")
        assert code == 200 and refreshed["num_steps"] == 8 and refreshed["states"][0][0] == pytest.approx(200.0)

        # Dataset still loads cleanly via EpisodeDataset
        ds = EpisodeDataset(ds_dir)
        assert ds.num_episodes == 2
        assert len(ds) == 12

        # Delete all remaining episodes -> meta.json removed cleanly
        code, clear_res = _http_json(
            f"{base}/api/data_viewer/delete_episodes",
            method="POST",
            payload={"dir": "data/dv_delete_test", "episodes": ["episode_0000.npz", "episode_0001.npz"]},
        )
        assert code == 200 and clear_res["num_episodes"] == 0
        assert not (ds_dir / "meta.json").exists()

        # Verify deletion UI elements are present in HTML
        code, html_bytes = _http_bytes(f"{base}/")
        html = html_bytes.decode("utf-8")
        assert code == 200
        for marker in ("dv-delete-current-btn", "dv-delete-selected-btn", "dv-episode-list"):
            assert marker in html
    finally:
        gui.shutdown()
        rm.shutdown()


def test_compute_manager_shared_config_and_dataset_derived_checkpoint_dirs(tmp_path: Path, monkeypatch):
    base_cfg = load_yaml_config(Path("configs/piper_pico_vr.yaml"))
    (tmp_path / "configs").mkdir(parents=True)
    import yaml

    cfg_default_path = tmp_path / "configs" / "piper_pico_vr.yaml"
    cfg_default_path.write_text(yaml.safe_dump(base_cfg), encoding="utf-8")

    pnp_cfg = dict(base_cfg)
    pnp_cfg["task_name"] = "piper_pick_and_place"
    pnp_cfg["max_episode_steps"] = 450
    pnp_cfg["bc"] = dict(base_cfg["bc"], steps=12345)
    pnp_cfg["algo"] = dict(base_cfg["algo"], learning_starts=1500)
    cfg_pnp_path = tmp_path / "configs" / "piper_pick_and_place.yaml"
    cfg_pnp_path.write_text(yaml.safe_dump(pnp_cfg), encoding="utf-8")

    ds_dir = tmp_path / "data" / "piper_pick_and_place"
    ds_dir.mkdir(parents=True)
    (ds_dir / "meta.json").write_text(
        json.dumps({"num_episodes": 36, "total_frames": 10708, "fps": 20.0}),
        encoding="utf-8",
    )

    cm = ComputeJobManager(repo_root=tmp_path, config_path=cfg_default_path, cfg=base_cfg, device="cpu")
    gui = WebGuiServer(host="127.0.0.1", port=0, role="server", cfg=base_cfg, compute_manager=cm)
    gui.start()
    host, port = gui.address
    base = f"http://{host}:{port}"
    try:
        info = cm.get_artifacts_info()
        assert "configs/piper_pico_vr.yaml" in info["available_configs"]
        assert "configs/piper_pick_and_place.yaml" in info["available_configs"]
        assert "checkpoints/piper_pick_and_place/e2c" in info["available_e2c_dirs"]
        assert "checkpoints/piper_pick_and_place/base" in info["available_bc_dirs"]

        # Shared config selection via HTTP POST updates ComputeJobManager & /api/state
        code, set_res = _http_json(
            f"{base}/api/compute/set_config",
            method="POST",
            payload={"config_path": "configs/piper_pick_and_place.yaml"},
        )
        assert code == 200 and set_res["ok"] is True
        assert set_res["config_path"] == "configs/piper_pick_and_place.yaml"
        assert set_res["task_name"] == "piper_pick_and_place"
        assert set_res["config"]["bc"]["steps"] == 12345
        assert set_res["config"]["algo"]["learning_starts"] == 1500
        assert set_res["config"]["wandb"]["e2c_project"] == "real_rl_e2c"

        code, state_res = _http_json(f"{base}/api/state")
        assert code == 200 and state_res["config_path"] == "configs/piper_pick_and_place.yaml"
        assert state_res["task_name"] == "piper_pick_and_place"
        assert state_res["config"]["wandb"]["base_project"] == "real_rl_base"
        assert state_res["config"]["wandb"]["residual_project"] == "real_rl_residual"

        captured_cmds: list[tuple[str, list[str]]] = []
        monkeypatch.setattr(
            cm,
            "_start_training_subprocess",
            lambda job_type, cmd: (captured_cmds.append((job_type, cmd)), {"ok": True, "job_type": job_type, "pid": 11})[1],
        )

        # Dataset-based default E2C save path -> checkpoints/<dataset>/e2c + default real_rl_e2c project
        res_lane = cm.train_lane_start(
            dataset_dir="data/piper_pick_and_place",
            save_dir=None,
            config_path="configs/piper_pick_and_place.yaml",
        )
        assert res_lane["ok"] is True
        lane_cmd = captured_cmds[-1][1]
        assert lane_cmd[lane_cmd.index("--config") + 1] == str(cfg_pnp_path)
        assert lane_cmd[lane_cmd.index("--save-dir") + 1] == str(tmp_path / "checkpoints" / "piper_pick_and_place" / "e2c")
        assert lane_cmd[lane_cmd.index("--wandb-project") + 1] == "real_rl_e2c"

        # Custom W&B overrides & disable flag
        res_lane_custom = cm.train_lane_start(
            dataset_dir="data/piper_pick_and_place",
            config_path="configs/piper_pick_and_place.yaml",
            wandb_project="custom_e2c_proj",
            wandb_name="exp_e2c_1",
        )
        assert res_lane_custom["ok"] is True
        lane_custom_cmd = captured_cmds[-1][1]
        assert lane_custom_cmd[lane_custom_cmd.index("--wandb-project") + 1] == "custom_e2c_proj"
        assert lane_custom_cmd[lane_custom_cmd.index("--wandb-name") + 1] == "exp_e2c_1"

        res_lane_off = cm.train_lane_start(
            dataset_dir="data/piper_pick_and_place",
            config_path="configs/piper_pick_and_place.yaml",
            wandb_enable=False,
        )
        assert res_lane_off["ok"] is True and "--no-wandb" in captured_cmds[-1][1]

        # BC save path accepts directory (checkpoints/<dataset>/base) or None -> .../base/bc_policy.pt + real_rl_base
        for out_arg in ("checkpoints/piper_pick_and_place/base", None):
            res_bc = cm.train_bc_start(
                dataset_dir="data/piper_pick_and_place",
                output_path=out_arg,
                config_path="configs/piper_pick_and_place.yaml",
            )
            assert res_bc["ok"] is True
            bc_cmd = captured_cmds[-1][1]
            assert bc_cmd[bc_cmd.index("--config") + 1] == str(cfg_pnp_path)
            assert bc_cmd[bc_cmd.index("--output") + 1] == str(
                tmp_path / "checkpoints" / "piper_pick_and_place" / "base" / "bc_policy.pt"
            )
            assert bc_cmd[bc_cmd.index("--wandb-project") + 1] == "real_rl_base"

        # Learner accepts checkpoints/<dataset>/base directory and resolves base/bc_policy.pt + shared config + real_rl_residual
        bc_base_file = tmp_path / "checkpoints" / "piper_pick_and_place" / "base" / "bc_policy.pt"
        bc_base_file.parent.mkdir(parents=True, exist_ok=True)
        bc_base_file.write_bytes(b"ok")

        learner_cmds: list[list[str]] = []

        class _DummyProc:
            pid = 7777

            def __init__(self, cmd, **kwargs):
                del kwargs
                learner_cmds.append(cmd)
                import io
                self.stdout = io.StringIO("")

            def poll(self):
                return 0

            def wait(self, timeout=None):
                return 0

            def terminate(self):
                pass

        monkeypatch.setattr("cover_real.web.compute_manager.subprocess.Popen", _DummyProc)
        res_lr = cm.learner_start(
            dataset_dir="data/piper_pick_and_place",
            bc_ckpt="checkpoints/piper_pick_and_place/base",
            config_path="configs/piper_pick_and_place.yaml",
        )
        assert res_lr["ok"] is True
        l_cmd = learner_cmds[-1]
        assert l_cmd[l_cmd.index("--config") + 1] == str(cfg_pnp_path)
        assert l_cmd[l_cmd.index("--bc-ckpt") + 1] == str(bc_base_file)
        assert l_cmd[l_cmd.index("--e2c-dir") + 1] == str(tmp_path / "checkpoints" / "piper_pick_and_place" / "e2c")
        assert l_cmd[l_cmd.index("--wandb-project") + 1] == "real_rl_residual"

        # UI contains shared config selectors, W&B project inputs, and ordered Data Viewer tab
        code, html_bytes = _http_bytes(f"{base}/")
        html = html_bytes.decode("utf-8")
        assert code == 200
        for marker in (
            "train-config-path",
            "train-config-badge",
            "rl-config-badge",
            "rl-prog-enable",
            "rl-phase-banner",
            "rl-phase-title",
            "rl-phase-detail",
            "base-eval-ckpt",
            "lane-wandb-project",
            "bc-wandb-project",
            "rl-wandb-project",
        ):
            assert marker in html
        assert "rl-prog-granularity" not in html
        pos_data = html.index('data-tab="tab-data"')
        pos_viewer = html.index('data-tab="tab-viewer"')
        pos_pretrain = html.index('data-tab="tab-pretrain"')
        pos_base_eval = html.index('data-tab="tab-base-eval"')
        pos_rl = html.index('data-tab="tab-rl"')
        assert pos_data < pos_viewer < pos_pretrain < pos_base_eval < pos_rl

        # State badge pill is enlarged (2x width & height)
        code_css, css_bytes = _http_bytes(f"{base}/static/styles.css")
        css = css_bytes.decode("utf-8")
        assert code_css == 200
        assert "min-width: 230px;" in css
        assert "min-height: 48px;" in css
        assert "font-size: 22px;" in css

        # Artifacts check resolves timestamped E2C subdirectories and ignores dot-dirs under outputs/
        ts_e2c = tmp_path / "checkpoints" / "piper_pick_and_place" / "e2c" / "20261203131800"
        ts_e2c.mkdir(parents=True, exist_ok=True)
        (ts_e2c / "e2c_main.pt").write_bytes(b"m")
        (ts_e2c / "e2c_wrist.pt").write_bytes(b"w")
        (tmp_path / "outputs" / ".offline_rb_cache").mkdir(parents=True, exist_ok=True)
        (tmp_path / "outputs" / "valid_run").mkdir(parents=True, exist_ok=True)
        art_info = cm.get_artifacts_info()
        assert art_info["e2c_decoupled_ready"] is True
        assert "outputs/valid_run" in art_info["available_work_dirs"]
        assert "outputs/.offline_rb_cache" not in art_info["available_work_dirs"]
    finally:
        gui.shutdown()
        cm.shutdown()


def test_web_gui_standalone_base_policy_eval_and_2pc_ckpt_download(tmp_path: Path):
    srv_root = tmp_path / "server"
    rob_root = tmp_path / "robot"
    srv_root.mkdir()
    rob_root.mkdir()
    (srv_root / "configs").mkdir()
    (rob_root / "configs").mkdir()

    cfg = load_yaml_config(Path("configs/piper_pico_vr.yaml"))
    cfg["task_name"] = "base_eval_task"
    cfg["control_freq"] = 100.0
    cfg["max_episode_steps"] = 12
    cfg.setdefault("safety", {})["reset_before_rl_episode"] = False
    cfg_path = srv_root / "configs" / "base_eval.yaml"
    import yaml

    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    # Create tiny dataset & small Diffusion Base Policy ONLY on Server PC
    ds_dir = srv_root / "data" / "base_eval_task"
    rec = EpisodeRecorder(ds_dir, robot_type="piper", fps=20.0, state_dim=PIPER_ACTION_DIM, action_dim=PIPER_ACTION_DIM)
    for _ in range(2):
        for t in range(4):
            rec.add_step(
                state=np.full(PIPER_ACTION_DIM, float(t), dtype=np.float32),
                main_img=np.full((3, *IMAGE_SIZE), 50, dtype=np.uint8),
                wrist_img=np.full((3, *IMAGE_SIZE), 90, dtype=np.uint8),
                action=np.full(PIPER_ACTION_DIM, float(t + 0.5), dtype=np.float32),
            )
        rec.save_episode()
    ds = EpisodeDataset(ds_dir, n_obs_steps=2, action_horizon=8, squeeze_single_obs=False)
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
    rel_ckpt = "checkpoints/base_eval_task/base/bc_policy_step_20000.pt"
    srv_ckpt = srv_root / rel_ckpt
    save_policy(DiffusionPolicy(bc_cfg, ds.stats), srv_ckpt)
    rel_ckpt2 = "checkpoints/base_eval_task/base/bc_policy_step_40000.pt"
    save_policy(DiffusionPolicy(bc_cfg, ds.stats), srv_root / rel_ckpt2)
    (srv_root / "checkpoints" / "base_eval_task" / "base" / "bc_policy_train_state.pt").write_bytes(b"opt")

    cm = ComputeJobManager(repo_root=srv_root, config_path=cfg_path, cfg=cfg, device="cpu")
    srv_gui = WebGuiServer(host="127.0.0.1", port=0, role="server", cfg=cfg, compute_manager=cm)
    srv_gui.start()
    srv_url = f"http://127.0.0.1:{srv_gui.address[1]}"

    rm = RobotSessionManager(repo_root=rob_root, cfg=cfg, mock=True, server_url=srv_url, device="cpu")
    rob_gui = WebGuiServer(host="127.0.0.1", port=0, role="robot", cfg=cfg, robot_manager=rm, server_url=srv_url)
    rob_gui.start()
    rob_url = f"http://127.0.0.1:{rob_gui.address[1]}"

    try:
        # Path traversal & train_state rejection on Server HTTP endpoints
        with pytest.raises(urllib.error.HTTPError) as exc_trav:
            _http_json(f"{srv_url}/api/compute/bc_ckpt_meta?path=../secret.pt")
        assert exc_trav.value.code == 403

        with pytest.raises(urllib.error.HTTPError) as exc_ts:
            _http_json(
                f"{srv_url}/api/compute/bc_ckpt_meta?path=checkpoints/base_eval_task/base/bc_policy_train_state.pt"
            )
        assert exc_ts.value.code == 400

        code_meta, meta_res = _http_json(f"{srv_url}/api/compute/bc_ckpt_meta?path={rel_ckpt}")
        assert code_meta == 200 and meta_res["size"] == srv_ckpt.stat().st_size

        # Connect Robot PC
        code, c_res = _http_json(f"{rob_url}/api/robot/connect", method="POST", payload={})
        assert code == 200 and c_res["state"] == "IDLE_READY"

        # 1st load auto-downloads from Server PC over HTTP; 2nd load hits local cache
        code, l1 = _http_json(
            f"{rob_url}/api/robot/base_eval_load",
            method="POST",
            payload={"ckpt_path": rel_ckpt, "ddim_steps": 2, "max_steps": 4},
        )
        assert code == 200 and l1["ok"] is True
        assert l1["meta"]["downloaded"] is True
        assert l1["meta"]["ddim_steps"] == 2
        assert (rob_root / rel_ckpt).is_file()

        code, l2 = _http_json(
            f"{rob_url}/api/robot/base_eval_load",
            method="POST",
            payload={"ckpt_path": rel_ckpt, "ddim_steps": 2, "max_steps": 4},
        )
        assert code == 200 and l2["ok"] is True and l2["meta"]["downloaded"] is False

        # Start standalone Base Policy Eval with video recording -> auto-pauses into AWAITING_JUDGMENT after max_steps=4
        code, s_res = _http_json(
            f"{rob_url}/api/robot/base_eval_start",
            method="POST",
            payload={"max_steps": 4, "record_video": True},
        )
        assert code == 200 and s_res["state"] == "BASE_EVAL_RUNNING"

        deadline = time.time() + 5.0
        st_data = {}
        while time.time() < deadline:
            _, st_data = _http_json(f"{rob_url}/api/state")
            if st_data["robot"]["state"] == "AWAITING_JUDGMENT":
                break
            time.sleep(0.03)
        assert st_data["robot"]["state"] == "AWAITING_JUDGMENT"
        be_mid = st_data["robot"]["base_eval"]
        assert be_mid["step"] == 4
        assert be_mid["avg_infer_ms"] is not None and be_mid["avg_infer_ms"] > 0
        assert be_mid["avg_chunk_ms"] is not None and be_mid["avg_chunk_ms"] > 0

        # Mismatched RL judgment must fail cleanly while base_standalone is active
        with pytest.raises(urllib.error.HTTPError) as exc_mismatch:
            _http_json(f"{rob_url}/api/robot/rl_judge", method="POST", payload={"outcome": "success"})
        assert exc_mismatch.value.code == 400

        # Judge standalone Base Eval as success -> saves side-by-side MP4 video in background
        code, j_res = _http_json(
            f"{rob_url}/api/robot/base_eval_judge",
            method="POST",
            payload={"outcome": "success"},
        )
        assert code == 200 and j_res["ok"] is True and j_res["state"] == "IDLE_READY"

        _, st_after = _http_json(f"{rob_url}/api/state")
        be_done = st_after["robot"]["base_eval"]
        assert be_done["num_episodes"] == 1
        assert be_done["num_successes"] == 1
        assert be_done["success_rate"] == 1.0
        assert len(be_done["history"]) == 1
        assert be_done["history"][0]["steps"] == 4
        assert rel_ckpt in be_done["available_local_ckpts"]
        vid_rel = be_done["history"][0]["video_path"]
        assert vid_rel == "outputs/base_eval_task/eval_videos/base/bc_policy_step_20000/trial_001_success_4steps.mp4"
        assert be_done["history"][0]["ckpt_trial"] == 1
        vid_abs = rob_root / vid_rel
        v_deadline = time.time() + 5.0
        while not vid_abs.is_file() and time.time() < v_deadline:
            time.sleep(0.05)
        assert vid_abs.is_file() and vid_abs.stat().st_size > 0
        cap = cv2.VideoCapture(str(vid_abs))
        try:
            assert cap.isOpened()
            vid_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            vid_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            vid_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            assert vid_w > vid_h  # side-by-side horizontal concatenation (main + wrist)
            assert vid_frames == 4
        finally:
            cap.release()

        # Switch to second checkpoint -> numbered independently from 001 under its own folder
        code, l_other = _http_json(
            f"{rob_url}/api/robot/base_eval_load",
            method="POST",
            payload={"ckpt_path": rel_ckpt2, "ddim_steps": 2, "max_steps": 4},
        )
        assert code == 200 and l_other["ok"] is True
        code, _ = _http_json(
            f"{rob_url}/api/robot/base_eval_start",
            method="POST",
            payload={"max_steps": 4, "record_video": True},
        )
        assert code == 200
        deadline = time.time() + 5.0
        while time.time() < deadline:
            _, st_tmp = _http_json(f"{rob_url}/api/state")
            if st_tmp["robot"]["state"] == "AWAITING_JUDGMENT":
                break
            time.sleep(0.03)
        code, j_other = _http_json(
            f"{rob_url}/api/robot/base_eval_judge",
            method="POST",
            payload={"outcome": "failed"},
        )
        assert code == 200 and j_other["ok"] is True
        assert (
            j_other["result"]["video_path"]
            == "outputs/base_eval_task/eval_videos/base/bc_policy_step_40000/trial_001_failed_4steps.mp4"
        )
        assert j_other["result"]["ckpt_trial"] == 1
        _, st_other = _http_json(f"{rob_url}/api/state")
        be_other = st_other["robot"]["base_eval"]
        assert be_other["num_episodes"] == 1
        assert be_other["num_successes"] == 0
        assert be_other["success_rate"] == 0.0

        # Switch back to first checkpoint -> continues sequentially at trial_002 in bc_policy_step_20000/
        code, l_back = _http_json(
            f"{rob_url}/api/robot/base_eval_load",
            method="POST",
            payload={"ckpt_path": rel_ckpt, "ddim_steps": 2, "max_steps": 4},
        )
        assert code == 200 and l_back["ok"] is True
        code, _ = _http_json(
            f"{rob_url}/api/robot/base_eval_start",
            method="POST",
            payload={"max_steps": 4, "record_video": True},
        )
        assert code == 200
        deadline = time.time() + 5.0
        while time.time() < deadline:
            _, st_tmp = _http_json(f"{rob_url}/api/state")
            if st_tmp["robot"]["state"] == "AWAITING_JUDGMENT":
                break
            time.sleep(0.03)
        code, j_back = _http_json(
            f"{rob_url}/api/robot/base_eval_judge",
            method="POST",
            payload={"outcome": "success"},
        )
        assert code == 200 and j_back["ok"] is True
        assert (
            j_back["result"]["video_path"]
            == "outputs/base_eval_task/eval_videos/base/bc_policy_step_20000/trial_002_success_4steps.mp4"
        )
        assert j_back["result"]["ckpt_trial"] == 2
        _, st_back = _http_json(f"{rob_url}/api/state")
        be_back = st_back["robot"]["base_eval"]
        assert be_back["num_episodes"] == 2
        assert be_back["num_successes"] == 2
        assert be_back["success_rate"] == 1.0
        assert [x["trial"] for x in be_back["history"]] == [1, 2]
        for rel_p in (j_other["result"]["video_path"], j_back["result"]["video_path"]):
            abs_p = rob_root / rel_p
            v_dl = time.time() + 5.0
            while not abs_p.is_file() and time.time() < v_dl:
                time.sleep(0.05)
            assert abs_p.is_file() and abs_p.stat().st_size > 0

        # HTML contains tab-base-eval UI markers (restored load dropdown + separate history dropdown), no clear button
        _, html_bytes = _http_bytes(f"{rob_url}/")
        html = html_bytes.decode("utf-8")
        assert "tab-base-eval" in html and "base-eval-history-body" in html
        assert 'id="base-eval-ckpt" onchange="onPathSelectChange(\'base-eval-ckpt\')"' in html
        assert 'id="base-eval-history-ckpt"' in html and "onBaseEvalHistoryCkptChange" in html
        assert "base-eval-history-dir" in html
        assert "clearBaseEvalHistory" not in html and "이력 초기화" not in html
        assert "rl-sync-box" in html and "rl-utd-bar" in html and "rl-weight-sync-text" in html
        assert "rl-learner-logs" in html and "rl-learner-proc-badge" in html
        assert "startRollout('eval')" in html
        assert "startRollout('base_eval')" not in html
        assert 'class="btn btn-judge btn-secondary" onclick="apiPost(\'/api/robot/rl_stop_to_judge\')"' in html
        assert 'class="btn btn-judge btn-secondary" onclick="apiPost(\'/api/robot/base_eval_stop_to_judge\')"' in html
        be_section = html.split('<section id="tab-base-eval"', 1)[1].split("</section>", 1)[0]
        assert be_section.index("judgeBaseEval('failed')") < be_section.index("base_eval_stop_to_judge")

        _, css_bytes = _http_bytes(f"{rob_url}/static/styles.css")
        css = css_bytes.decode("utf-8")
        assert ".global-actions .btn" in css
        assert "font-size: 19px;" in css
        assert ".topbar .pill-info" in css
        assert "font-size: 17px;" in css

        # Clear history endpoint is removed; unload still serves disk history when base_eval_ckpt is queried
        with pytest.raises(urllib.error.HTTPError) as exc_clear:
            _http_json(f"{rob_url}/api/robot/base_eval_clear_history", method="POST", payload={})
        assert exc_clear.value.code == 404

        _http_json(f"{rob_url}/api/robot/base_eval_unload", method="POST", payload={})
        _, st_unloaded = _http_json(f"{rob_url}/api/state")
        assert st_unloaded["robot"]["base_eval"]["loaded"] is False
        assert st_unloaded["robot"]["base_eval"]["num_episodes"] == 0

        q1 = urllib.parse.urlencode({"base_eval_ckpt": rel_ckpt})
        _, st_q1 = _http_json(f"{rob_url}/api/state?{q1}")
        be_q1 = st_q1["robot"]["base_eval"]
        assert be_q1["num_episodes"] == 2
        assert be_q1["num_successes"] == 2
        assert be_q1["success_rate"] == 1.0
        assert be_q1["history_dir"] == "outputs/base_eval_task/eval_videos/base/bc_policy_step_20000"
        assert be_q1["last_video_path"] == "outputs/base_eval_task/eval_videos/base/bc_policy_step_20000/trial_002_success_4steps.mp4"

        q2 = urllib.parse.urlencode({"base_eval_ckpt": rel_ckpt2})
        _, st_q2 = _http_json(f"{rob_url}/api/state?{q2}")
        be_q2 = st_q2["robot"]["base_eval"]
        assert be_q2["num_episodes"] == 1
        assert be_q2["num_successes"] == 0
        assert be_q2["success_rate"] == 0.0
        assert "bc_policy_step_20000" in be_q2["available_eval_video_ckpts"]
        assert "bc_policy_step_40000" in be_q2["available_eval_video_ckpts"]

        # Fast local-only endpoint for dropdown switching without loading checkpoint or proxying Server PC
        _, hist_fast1 = _http_json(
            f"{rob_url}/api/robot/base_eval_history?{urllib.parse.urlencode({'ckpt_path': rel_ckpt})}"
        )
        assert hist_fast1["ok"] is True
        assert hist_fast1["num_episodes"] == 2
        assert hist_fast1["num_successes"] == 2
        assert hist_fast1["success_rate"] == 1.0
        assert hist_fast1["history_dir"] == "outputs/base_eval_task/eval_videos/base/bc_policy_step_20000"
        assert (
            hist_fast1["last_video_path"]
            == "outputs/base_eval_task/eval_videos/base/bc_policy_step_20000/trial_002_success_4steps.mp4"
        )

        _, hist_fast2 = _http_json(
            f"{rob_url}/api/robot/base_eval_history?{urllib.parse.urlencode({'ckpt_path': rel_ckpt2})}"
        )
        assert hist_fast2["ok"] is True
        assert hist_fast2["num_episodes"] == 1
        assert hist_fast2["num_successes"] == 0
        assert hist_fast2["success_rate"] == 0.0

        _, js_bytes = _http_bytes(f"{rob_url}/static/app.js")
        js_src = js_bytes.decode("utf-8")
        assert "/api/robot/base_eval_history" in js_src
        assert "refreshBaseEvalHistory" in js_src
        assert "scheduleNextPoll" in js_src
        assert "_lastAppliedPollSeq" in js_src
        assert "updateRlPhaseBanner" in js_src
        assert "setInterval(pollState" not in js_src
        _, css_bytes = _http_bytes(f"{rob_url}/static/styles.css")
        css_src = css_bytes.decode("utf-8")
        assert ".rl-phase-banner" in css_src
        assert ".phase-critic" in css_src
        assert ".phase-rl-ramp" in css_src

        # Simulated Web GUI restart: fresh RobotSessionManager recovers full disk history & success rate
        rm2 = RobotSessionManager(repo_root=rob_root, cfg=cfg, mock=True, device="cpu")
        try:
            st_restarted = rm2.get_state(base_eval_ckpt=rel_ckpt)["base_eval"]
            assert st_restarted["num_episodes"] == 2
            assert st_restarted["num_successes"] == 2
            assert st_restarted["success_rate"] == 1.0
            assert [x["trial"] for x in st_restarted["history"]] == [1, 2]
            assert [x["steps"] for x in st_restarted["history"]] == [4, 4]
            assert (
                st_restarted["last_video_path"]
                == "outputs/base_eval_task/eval_videos/base/bc_policy_step_20000/trial_002_success_4steps.mp4"
            )
        finally:
            rm2.shutdown()
    finally:
        rob_gui.shutdown()
        rm.shutdown()
        srv_gui.shutdown()
        cm.shutdown()


def test_compute_manager_run_isolation_resume_guard_and_web_markers(tmp_path: Path, monkeypatch):
    cfg = load_yaml_config(Path("configs/piper_pick_and_place.yaml"))
    ds_dir = tmp_path / "data" / "piper_pick_and_place"
    ds_dir.mkdir(parents=True)
    (ds_dir / "meta.json").write_text(
        json.dumps({"num_episodes": 3, "total_frames": 300, "fps": 20.0}),
        encoding="utf-8",
    )
    bc_dir = tmp_path / "checkpoints" / "piper_pick_and_place" / "base"
    bc_dir.mkdir(parents=True)
    (bc_dir / "bc_policy.pt").write_bytes(b"bc100k")
    (bc_dir / "bc_policy_step_60000.pt").write_bytes(b"bc60k")
    e2c_dir = tmp_path / "checkpoints" / "piper_pick_and_place" / "e2c"
    e2c_dir.mkdir(parents=True)
    (e2c_dir / "e2c_main.pt").write_bytes(b"m")
    (e2c_dir / "e2c_wrist.pt").write_bytes(b"w")

    # Seed eval_videos-only folder (must NOT show up as RL run), a 2-depth run, and a 1-depth legacy run
    eval_vid_dir = tmp_path / "outputs" / "piper_pick_and_place" / "eval_videos" / "base" / "bc_policy_step_60000"
    eval_vid_dir.mkdir(parents=True)
    (eval_vid_dir / "trial_001_success_10steps.mp4").write_bytes(b"mp4")

    run_a = tmp_path / "outputs" / "piper_pick_and_place" / "runs" / "20261204_100000_exp_a"
    (run_a / "online_episodes").mkdir(parents=True)
    (run_a / "checkpoints").mkdir(parents=True)
    (run_a / "online_episodes" / "online_ep_00000.npz").write_bytes(b"ep")
    (run_a / "checkpoints" / "agent_latest.pt").write_bytes(b"latest")
    (run_a / "checkpoints" / "best_actor.pt").write_bytes(b"best")
    (run_a / "metrics_history.jsonl").write_text(
        json.dumps({"online_steps": 250, "grad_steps": 1000, "moving_avg_sr": 0.5, "best_ma_sr": 0.5}) + "\n",
        encoding="utf-8",
    )
    (run_a / "run_meta.json").write_text(
        json.dumps(
            {
                "dataset_dir": "/workspace/data/piper_pick_and_place",
                "dataset_name": "piper_pick_and_place",
                "bc_ckpt": "/workspace/checkpoints/piper_pick_and_place/base/bc_policy_step_60000.pt",
                "bc_ckpt_name": "bc_policy_step_60000.pt",
                "e2c_dir": "/workspace/checkpoints/piper_pick_and_place/e2c",
            }
        ),
        encoding="utf-8",
    )

    legacy_run = tmp_path / "outputs" / "piper_legacy_task"
    (legacy_run / "checkpoints").mkdir(parents=True)
    (legacy_run / "checkpoints" / "agent_latest.pt").write_bytes(b"legacy")

    cfg_path = tmp_path / "configs" / "piper_pick_and_place.yaml"
    cfg_path.parent.mkdir(parents=True)
    import yaml

    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    cm = ComputeJobManager(repo_root=tmp_path, config_path=cfg_path, cfg=cfg, device="cpu")
    gui = WebGuiServer(host="127.0.0.1", port=0, role="server", cfg=cfg, compute_manager=cm)
    gui.start()
    host, port = gui.address
    try:
        base_url = f"http://{host}:{port}"
        _, html_bytes = _http_bytes(f"{base_url}/")
        html = html_bytes.decode("utf-8")
        for marker in ("rl-run-mode", "rl-run-label", "rl-active-work-dir", "rl-resume-meta-box"):
            assert marker in html
        assert 'id="rl-resume"' not in html

        info = cm.get_artifacts_info()
        assert info["best_actor_ready"] is True
        assert info["resume_ready"] is True
        run_map = {r["path"]: r for r in info["available_runs"]}
        assert "outputs/piper_pick_and_place/runs/20261204_100000_exp_a" in run_map
        assert "outputs/piper_legacy_task" in run_map
        assert "outputs/piper_pick_and_place" not in info["available_work_dirs"]
        ra = run_map["outputs/piper_pick_and_place/runs/20261204_100000_exp_a"]
        assert ra["is_legacy"] is False
        assert ra["bc_ckpt_name"] == "bc_policy_step_60000.pt"
        assert ra["online_episodes"] == 1
        assert ra["online_steps"] == 250
        assert ra["best_ma_sr"] == 0.5
        assert run_map["outputs/piper_legacy_task"]["is_legacy"] is True

        learner_cmds: list[list[str]] = []

        class _DummyProc:
            pid = 88888
            stdout = iter([])

            def poll(self):
                return 0

            def wait(self, timeout=None):
                return 0

        monkeypatch.setattr(
            "cover_real.web.compute_manager.subprocess.Popen",
            lambda cmd, **kw: learner_cmds.append(cmd) or _DummyProc(),
        )

        # 1) New run automatically creates isolated outputs/<ds>/runs/<timestamp>_cw10k_grip
        res_new = cm.learner_start(
            run_mode="new",
            run_label="cw10k grip",
            action_noise_space="ee_ik",
            stddev=0.05,
            ee_noise_include_rotation=False,
            dataset_dir="data/piper_pick_and_place",
            bc_ckpt="checkpoints/piper_pick_and_place/base/bc_policy.pt",
        )
        assert res_new["ok"] is True
        assert res_new["resume"] is False
        assert res_new["work_dir"].startswith("outputs/piper_pick_and_place/runs/")
        assert res_new["work_dir"].endswith("_cw10k_grip")
        cmd_new = learner_cmds[-1]
        assert "--resume" not in cmd_new
        assert "--action-noise-space" in cmd_new
        assert cmd_new[cmd_new.index("--action-noise-space") + 1] == "ee_ik"
        assert cmd_new[cmd_new.index("--stddev") + 1] == "0.05"
        assert "--no-ee-noise-include-rotation" in cmd_new
        assert "--ee-warmup-pos-noise-m" not in cmd_new
        assert cmd_new[cmd_new.index("--wandb-name") + 1].endswith("_cw10k_grip")

        # 2) New run refuses silent overwrite of non-empty directory
        res_dup = cm.learner_start(
            run_mode="new",
            work_dir="outputs/piper_pick_and_place/runs/20261204_100000_exp_a",
            dataset_dir="data/piper_pick_and_place",
            bc_ckpt="checkpoints/piper_pick_and_place/base/bc_policy_step_60000.pt",
        )
        assert res_dup["ok"] is False
        assert "already contains RL run data" in res_dup["error"]

        # 3) Resume refuses mismatched bc_ckpt unless force_overwrite=True
        res_bad = cm.learner_start(
            run_mode="resume",
            work_dir="outputs/piper_pick_and_place/runs/20261204_100000_exp_a",
            dataset_dir="data/piper_pick_and_place",
            bc_ckpt="checkpoints/piper_pick_and_place/base/bc_policy.pt",
        )
        assert res_bad["ok"] is False
        assert "mismatch" in res_bad["error"]

        # 4) Matching resume succeeds and sets --resume
        res_ok = cm.learner_start(
            run_mode="resume",
            work_dir="outputs/piper_pick_and_place/runs/20261204_100000_exp_a",
            dataset_dir="data/piper_pick_and_place",
            bc_ckpt="checkpoints/piper_pick_and_place/base/bc_policy_step_60000.pt",
        )
        assert res_ok["ok"] is True
        assert res_ok["resume"] is True
        assert "--resume" in learner_cmds[-1]
    finally:
        gui.shutdown()
        cm.shutdown()


def test_web_gui_main_pose_guide_overlay_and_auto_randomize(tmp_path: Path):
    # 1) Pure display-only overlay geometry, 50%-alpha purple blending, and caller immutability
    rgb = np.full((480, 640, 3), 40, dtype=np.uint8)
    orig = rgb.copy()
    pose_guide = {
        "enabled": True,
        "cx": 100.0,
        "cy": 100.0,
        "length": 20.0,
        "width": 10.0,
        "angle_deg": 0.0,
        "alpha": 0.5,
    }
    jpg = _encode_rgb_jpeg(rgb, quality=95, draw_crop_guides=True, cam_label="main", pose_guide=pose_guide)
    assert len(jpg) > 0
    assert np.array_equal(rgb, orig)

    bgr = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert bgr is not None and bgr.shape == (480, 640, 3)
    for py, px in ((375, 455), (375, 465)):
        b, g, r = (int(v) for v in bgr[py, px])
        assert b > g + 40 and r > g + 30, f"Expected purple tint at {(py, px)}, got BGR={(b, g, r)}"
    assert int(np.max(np.abs(bgr[50, 150].astype(int) - 40))) < 5

    jpg_off = _encode_rgb_jpeg(
        rgb,
        quality=95,
        draw_crop_guides=True,
        cam_label="main",
        pose_guide={**pose_guide, "enabled": False},
    )
    bgr_off = cv2.imdecode(np.frombuffer(jpg_off, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert bgr_off is not None
    assert int(np.max(np.abs(bgr_off[375, 455].astype(int) - 40))) < 5

    # 2) Live Web GUI endpoints, UI markers, and automatic reroll on reset / demo_save
    cfg = load_yaml_config(Path("configs/piper_pico_vr.yaml"))
    cfg["task_name"] = "pose_guide_test"
    cfg["control_freq"] = 100.0
    rm = RobotSessionManager(repo_root=tmp_path, cfg=cfg, mock=True, device="cpu")
    gui = WebGuiServer(host="127.0.0.1", port=0, role="standalone", cfg=cfg, robot_manager=rm)
    gui.start()
    base = f"http://127.0.0.1:{gui.address[1]}"
    try:
        _, conn = _http_json(f"{base}/api/robot/connect", "POST", {})
        assert conn["ok"] is True and conn["state"] == "IDLE_READY"

        _, st = _http_json(f"{base}/api/state", "GET")
        pg = st["robot"]["pose_guide"]
        assert pg["enabled"] is True
        assert pg["cx"] == 100.0 and pg["cy"] == 75.0
        assert pg["length"] == 20.0 and pg["width"] == 10.0
        assert pg["alpha"] == 0.5
        assert 0.0 <= float(pg["angle_deg"]) < 360.0

        _, upd = _http_json(
            f"{base}/api/robot/pose_guide_set",
            "POST",
            {"cx": 96, "cy": 102, "length": 24, "width": 12, "angle_deg": 45},
        )
        assert upd["ok"] is True
        assert upd["pose_guide"]["cx"] == 96.0
        assert upd["pose_guide"]["cy"] == 102.0
        assert upd["pose_guide"]["length"] == 24.0
        assert upd["pose_guide"]["width"] == 12.0
        assert upd["pose_guide"]["angle_deg"] == 45.0

        _, rnd = _http_json(f"{base}/api/robot/pose_guide_randomize", "POST", {})
        assert rnd["ok"] is True and 0.0 <= float(rnd["pose_guide"]["angle_deg"]) < 360.0

        rm._pose_guide_rng = np.random.default_rng(123)
        _http_json(f"{base}/api/robot/pose_guide_set", "POST", {"angle_deg": 12.3})
        _, rst = _http_json(f"{base}/api/robot/safe_reset", "POST", {})
        assert rst["ok"] is True
        _, st_after_reset = _http_json(f"{base}/api/state", "GET")
        assert st_after_reset["robot"]["pose_guide"]["angle_deg"] != 12.3

        _http_json(f"{base}/api/robot/pose_guide_set", "POST", {"angle_deg": 23.4})
        _, d_on = _http_json(f"{base}/api/robot/demo_start", "POST", {})
        assert d_on["ok"] is True and d_on["state"] == "DEMO_RECORDING"
        time.sleep(0.08)
        _, d_sv = _http_json(f"{base}/api/robot/demo_save", "POST", {})
        assert d_sv["ok"] is True
        _, st_after_save = _http_json(f"{base}/api/state", "GET")
        assert st_after_save["robot"]["pose_guide"]["angle_deg"] != 23.4

        _, html_b = _http_bytes(f"{base}/")
        html = html_b.decode("utf-8")
        assert "pose-guide-angle" in html and "pg-cx" in html
        _, js_b = _http_bytes(f"{base}/static/app.js")
        assert "randomizePoseGuide" in js_b.decode("utf-8")
        _, css_b = _http_bytes(f"{base}/static/styles.css")
        assert ".pose-guide-bar" in css_b.decode("utf-8")
    finally:
        gui.shutdown()
        rm.shutdown()


def test_web_gui_ma50_default_no_ma20_and_checkpoint_base_eval_baseline(tmp_path: Path):
    assert RLAlgoConfig().moving_avg_window == 50

    eval_dir = tmp_path / "outputs" / "piper_task" / "eval_videos" / "base" / "bc_policy_step_60000"
    eval_dir.mkdir(parents=True, exist_ok=True)
    for idx, outcome in ((1, "success"), (2, "failed"), (3, "success"), (4, "failed"), (5, "success")):
        (eval_dir / f"trial_{idx:03d}_{outcome}_280steps.mp4").write_bytes(b"mp4")

    cfg = load_yaml_config(Path("configs/piper_pico_vr.yaml"))
    cfg["task_name"] = "piper_pick_and_place"
    assert cfg["algo"]["moving_avg_window"] == 50

    rm = RobotSessionManager(repo_root=tmp_path, cfg=cfg, mock=True, device="cpu")
    gui = WebGuiServer(host="127.0.0.1", port=0, role="standalone", cfg=cfg, robot_manager=rm)
    gui.start()
    base = f"http://127.0.0.1:{gui.address[1]}"
    try:
        _, st = _http_json(f"{base}/api/state", "GET")
        summaries = st["robot"]["base_eval"]["summaries_by_ckpt"]
        assert "bc_policy_step_60000" in summaries
        rec = summaries["bc_policy_step_60000"]
        assert rec["num_episodes"] == 5
        assert rec["num_successes"] == 3
        assert rec["success_rate"] == pytest.approx(0.6)
        assert rec["history_dir"] == "outputs/piper_task/eval_videos/base/bc_policy_step_60000"

        _, html_b = _http_bytes(f"{base}/")
        html = html_b.decode("utf-8")
        assert 'id="rl-ma-window" type="number" value="50"' in html
        assert "kpi-ma-20" not in html
        assert "kpi-base-sr-label" in html
        assert "sr-chart-meta" in html
        assert 'id="rl-noise-space"' in html
        assert 'id="rl-stddev"' in html
        assert 'id="rl-ee-include-rot"' in html
        assert 'id="rl-ee-preview"' in html
        assert 'id="rl-ee-warmup-pos"' not in html

        _, js_b = _http_bytes(f"{base}/static/app.js")
        js = js_b.decode("utf-8")
        assert "_resolveCheckpointBaseEval" in js
        assert "Online Steps" in js
        assert "onNoiseSpaceChange" in js
        assert "applyCoverEeNoisePreset" in js
        assert "moving_avg_20_sr" not in js
    finally:
        gui.shutdown()
        rm.shutdown()


def test_web_gui_mid_rl_eval_and_standalone_rl_policy_eval_2pc(tmp_path: Path):
    import yaml

    srv_root = tmp_path / "server"
    rob_root = tmp_path / "robot"
    srv_root.mkdir()
    rob_root.mkdir()
    (srv_root / "configs").mkdir()
    (rob_root / "configs").mkdir()

    cfg = load_yaml_config(Path("configs/piper_pico_vr.yaml"))
    cfg["task_name"] = "rl_eval_task"
    cfg["control_freq"] = 100.0
    cfg["max_episode_steps"] = 12
    cfg.setdefault("safety", {})["reset_before_rl_episode"] = False
    cfg["agent"] = {
        "actor_lr": 1e-3,
        "critic_lr": 1e-3,
        "vit": {"depth": 1, "embed_dim": 32, "num_heads": 4},
        "critic": {"hidden_dim": 64, "spatial_emb": 64, "num_q": 4, "num_layers": 1},
        "actor": {
            "feature_dim": 32,
            "hidden_dim": 64,
            "num_layers": 1,
            "action_scale": 0.1,
            "actor_last_layer_init_scale": 0.05,
        },
    }
    cfg["algo"]["batch_size"] = 4
    cfg["algo"]["learning_starts"] = 4
    cfg["algo"]["critic_warmup_steps"] = 2

    cfg_path = srv_root / "configs" / "rl_eval.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    ds_rel = "data/rl_eval_task"
    ds_dir = srv_root / ds_rel
    rec = EpisodeRecorder(ds_dir, robot_type="piper", fps=20.0, state_dim=PIPER_ACTION_DIM, action_dim=PIPER_ACTION_DIM)
    for _ in range(2):
        for t in range(4):
            rec.add_step(
                state=np.full(PIPER_ACTION_DIM, float(t), dtype=np.float32),
                main_img=np.full((3, *IMAGE_SIZE), 50, dtype=np.uint8),
                wrist_img=np.full((3, *IMAGE_SIZE), 90, dtype=np.uint8),
                action=np.full(PIPER_ACTION_DIM, float(t + 0.5), dtype=np.float32),
            )
        rec.save_episode()

    ds = EpisodeDataset(ds_dir, n_obs_steps=2, action_horizon=8)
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
    bc_rel = "checkpoints/rl_eval_task/base/bc_policy.pt"
    bc_ckpt = srv_root / bc_rel
    save_policy(DiffusionPolicy(bc_cfg, ds.stats), bc_ckpt)

    run_name = "20261204_120000_exp_eval"
    work_dir = srv_root / "outputs" / "rl_eval_task" / "runs" / run_name
    ep_srv = EpisodeServer(host="127.0.0.1", port=0, broadcast_port=0)
    agent_cfg = QAgentConfig(
        device="cpu",
        vit=VitEncoderConfig(depth=1, embed_dim=32, num_heads=4),
        critic=CriticConfig(hidden_dim=64, spatial_emb=64, num_q=4, num_layers=1),
        actor=ActorConfig(
            feature_dim=32,
            hidden_dim=64,
            num_layers=1,
            action_scale=0.1,
            actor_last_layer_init_scale=0.05,
        ),
    )
    algo_cfg = RLAlgoConfig(batch_size=4, learning_starts=4, critic_warmup_steps=2, moving_avg_window=50)
    learner = LearnerEngine(
        dataset_dir=ds_dir,
        bc_ckpt_path=bc_ckpt,
        agent_cfg=agent_cfg,
        algo_cfg=algo_cfg,
        server=ep_srv,
        work_dir=work_dir,
        ddim_steps=2,
        embed_fn=_mock_dino_embed,
    )
    ep_srv.start()
    l_host, l_port = ep_srv.address
    cfg["ipc"]["host"] = l_host
    cfg["ipc"]["port"] = l_port
    cfg["ipc"]["broadcast_port"] = ep_srv.broadcast_port

    cm = ComputeJobManager(repo_root=srv_root, config_path=cfg_path, cfg=cfg, device="cpu")
    srv_gui = WebGuiServer(host="127.0.0.1", port=0, role="server", cfg=cfg, compute_manager=cm)
    srv_gui.start()
    srv_url = f"http://127.0.0.1:{srv_gui.address[1]}"

    rm = RobotSessionManager(
        repo_root=rob_root,
        cfg=cfg,
        mock=True,
        learner_host=l_host,
        server_url=srv_url,
        device="cpu",
    )
    rob_gui = WebGuiServer(host="127.0.0.1", port=0, role="robot", cfg=cfg, robot_manager=rm, server_url=srv_url)
    rob_gui.start()
    rob_url = f"http://127.0.0.1:{rob_gui.address[1]}"

    try:
        # ---- Part 1: Mid-RL Eval (zero noise, excluded from online_rb, discrete eval_rounds, MP4 saving) ----
        code, conn = _http_json(f"{rob_url}/api/robot/connect", "POST", {})
        assert code == 200 and conn["state"] == "IDLE_READY"
        code, rl_conn = _http_json(
            f"{rob_url}/api/robot/rl_connect_learner",
            "POST",
            {"host": l_host, "port": l_port},
        )
        assert code == 200 and rl_conn["ok"] is True

        for outcome in ("success", "failed"):
            code, go = _http_json(
                f"{rob_url}/api/robot/rl_start_episode",
                "POST",
                {"rollout_kind": "eval", "record_video": True},
            )
            assert code == 200 and go["state"] == "RL_RUNNING" and go["episode_mode"] == "eval"
            time.sleep(0.08)
            code, pause = _http_json(f"{rob_url}/api/robot/rl_stop_to_judge", "POST", {})
            assert code == 200 and pause["state"] == "AWAITING_JUDGMENT"
            code, judge = _http_json(f"{rob_url}/api/robot/rl_judge", "POST", {"outcome": outcome})
            assert code == 200 and judge["state"] == "IDLE_READY"
            assert judge["result"]["eval_mode"] is True
            assert judge["result"]["episode_mode"] == "eval"
            vid_rel = judge["result"]["video_path"]
            assert vid_rel.startswith(f"outputs/rl_eval_task/eval_videos/rl/{run_name}__live_eval/trial_")
            vid_abs = rob_root / vid_rel
            v_dl = time.time() + 5.0
            while not vid_abs.is_file() and time.time() < v_dl:
                time.sleep(0.05)
            assert vid_abs.is_file() and vid_abs.stat().st_size > 0

        deadline = time.time() + 2.0
        while learner.eval_episodes < 2 and time.time() < deadline:
            learner.drain_incoming()
            time.sleep(0.02)
        assert learner.online_episodes == 0
        assert learner.online_steps == 0
        assert learner.eval_episodes == 2
        assert learner.eval_successes == 1
        assert learner.eval_sr == pytest.approx(0.5)
        st_l = learner.get_status_dict()
        assert len(st_l["eval_rounds"]) == 1
        assert st_l["eval_rounds"][0]["num_episodes"] == 2
        assert st_l["eval_rounds"][0]["num_successes"] == 1
        assert st_l["eval_rounds"][0]["success_rate"] == pytest.approx(0.5)
        assert st_l["latest_eval_round"] == st_l["eval_rounds"][0]

        # Save self-contained checkpoints + a legacy checkpoint (no eval_meta), then stop Learner & disconnect Actor
        learner.online_steps = 123
        learner.grad_steps = 456
        learner.best_ma_sr = 0.75
        learner.save_best_checkpoint()
        learner.save_checkpoint(learner.ckpt_dir / "agent_latest.pt")

        legacy_ckpt_rel = f"outputs/rl_eval_task/runs/{run_name}/checkpoints/agent_legacy.pt"
        legacy_payload = torch.load(learner.ckpt_dir / "agent_latest.pt", map_location="cpu", weights_only=False)
        legacy_payload.pop("eval_meta", None)
        torch.save(legacy_payload, srv_root / legacy_ckpt_rel)

        # Disconnect Robot & stop Learner completely -> verify standalone RL eval works with zero Learner!
        _http_json(f"{rob_url}/api/robot/disconnect", "POST", {})
        ep_srv.stop()
        assert rm._actor is None
        _http_json(f"{rob_url}/api/robot/connect", "POST", {})

        # ---- Part 2: Standalone Post-RL Eval (2-PC HTTP download + legacy fallback + history persistence) ----
        best_rel = f"outputs/rl_eval_task/runs/{run_name}/checkpoints/best_actor.pt"
        _, comp_st = _http_json(f"{srv_url}/api/compute/state", "GET")
        rl_ckpt_paths = [c["path"] for c in comp_st["artifacts"]["available_rl_ckpts"]]
        assert best_rel in rl_ckpt_paths
        assert legacy_ckpt_rel in rl_ckpt_paths

        for bad_q, exp_code in (
            ("../secret.pt", 403),
            (bc_rel, 403),
            ("outputs/.offline_rb_cache/foo.pt", 403),
        ):
            with pytest.raises(urllib.error.HTTPError) as exc_sec:
                urllib.request.urlopen(
                    f"{srv_url}/api/compute/rl_ckpt_meta?{urllib.parse.urlencode({'path': bad_q})}",
                    timeout=5.0,
                )
            assert exc_sec.value.code == exp_code

        code_meta, rmeta = _http_json(
            f"{srv_url}/api/compute/rl_ckpt_meta?{urllib.parse.urlencode({'path': best_rel})}"
        )
        assert code_meta == 200 and rmeta["ok"] is True
        assert rmeta["ddim_steps"] == 2
        assert rmeta["bc_ckpt"] == bc_rel
        assert rmeta["dataset_stats"] is not None
        assert rmeta["agent_cfg"] is not None

        # 1st load: auto-downloads best_actor.pt and bc_policy.pt over HTTP
        code, rl_l1 = _http_json(
            f"{rob_url}/api/robot/rl_eval_load",
            "POST",
            {"rl_ckpt_path": best_rel, "ddim_steps": 2, "max_steps": 4},
        )
        assert code == 200 and rl_l1["ok"] is True
        assert rl_l1["meta"]["rl_downloaded"] is True
        assert rl_l1["meta"]["bc_downloaded"] is True
        assert rl_l1["meta"]["ddim_steps"] == 2
        assert (rob_root / best_rel).is_file()

        # 2nd load: hits local cache
        code, rl_l2 = _http_json(
            f"{rob_url}/api/robot/rl_eval_load",
            "POST",
            {"rl_ckpt_path": best_rel, "ddim_steps": 2, "max_steps": 4},
        )
        assert code == 200 and rl_l2["ok"] is True
        assert rl_l2["meta"]["rl_downloaded"] is False
        assert rl_l2["meta"]["bc_downloaded"] is False

        # Start standalone RL eval -> auto-pauses into AWAITING_JUDGMENT after 4 steps
        code, rl_s = _http_json(
            f"{rob_url}/api/robot/rl_eval_start",
            "POST",
            {"max_steps": 4, "record_video": True},
        )
        assert code == 200 and rl_s["state"] == "RL_EVAL_RUNNING"
        deadline = time.time() + 5.0
        st_mid = {}
        while time.time() < deadline:
            _, st_mid = _http_json(f"{rob_url}/api/state", "GET")
            if st_mid["robot"]["state"] == "AWAITING_JUDGMENT":
                break
            time.sleep(0.03)
        assert st_mid["robot"]["state"] == "AWAITING_JUDGMENT"
        re_mid = st_mid["robot"]["rl_eval"]
        assert re_mid["step"] == 4
        assert re_mid["avg_infer_ms"] is not None and re_mid["avg_infer_ms"] > 0
        assert re_mid["avg_res_ms"] is not None and re_mid["avg_res_ms"] > 0
        assert re_mid["avg_chunk_ms"] is not None and re_mid["avg_chunk_ms"] > 0

        # Mismatched judges rejected cleanly (400)
        for bad_ep in ("rl_judge", "base_eval_judge"):
            with pytest.raises(urllib.error.HTTPError) as exc_mm:
                _http_json(f"{rob_url}/api/robot/{bad_ep}", "POST", {"outcome": "success"})
            assert exc_mm.value.code == 400

        code, rl_j = _http_json(
            f"{rob_url}/api/robot/rl_eval_judge",
            "POST",
            {"outcome": "success"},
        )
        assert code == 200 and rl_j["ok"] is True and rl_j["state"] == "IDLE_READY"
        rl_vid_rel = rl_j["result"]["video_path"]
        assert rl_vid_rel == f"outputs/rl_eval_task/eval_videos/rl/{run_name}__best_actor/trial_001_success_4steps.mp4"
        rl_vid_abs = rob_root / rl_vid_rel
        v_dl = time.time() + 5.0
        while not rl_vid_abs.is_file() and time.time() < v_dl:
            time.sleep(0.05)
        assert rl_vid_abs.is_file() and rl_vid_abs.stat().st_size > 0
        cap = cv2.VideoCapture(str(rl_vid_abs))
        try:
            assert cap.isOpened()
            assert int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) > int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 4
        finally:
            cap.release()

        _, re_hist = _http_json(
            f"{rob_url}/api/robot/rl_eval_history?{urllib.parse.urlencode({'ckpt_path': best_rel})}"
        )
        assert re_hist["ok"] is True
        assert re_hist["num_episodes"] == 1
        assert re_hist["num_successes"] == 1
        assert re_hist["success_rate"] == pytest.approx(1.0)

        # Load legacy checkpoint (no eval_meta -> resolved via run_meta.json + dataset meta.json) and run 1 trial
        code, leg_l = _http_json(
            f"{rob_url}/api/robot/rl_eval_load",
            "POST",
            {"rl_ckpt_path": legacy_ckpt_rel, "max_steps": 4},
        )
        assert code == 200 and leg_l["ok"] is True and leg_l["meta"]["rl_downloaded"] is True
        code, _ = _http_json(f"{rob_url}/api/robot/rl_eval_start", "POST", {"max_steps": 4, "record_video": True})
        assert code == 200
        deadline = time.time() + 5.0
        while time.time() < deadline:
            _, st_leg = _http_json(f"{rob_url}/api/state", "GET")
            if st_leg["robot"]["state"] == "AWAITING_JUDGMENT":
                break
            time.sleep(0.03)
        code, leg_j = _http_json(f"{rob_url}/api/robot/rl_eval_judge", "POST", {"outcome": "failed"})
        assert code == 200 and leg_j["ok"] is True
        assert (
            leg_j["result"]["video_path"]
            == f"outputs/rl_eval_task/eval_videos/rl/{run_name}__agent_legacy/trial_001_failed_4steps.mp4"
        )
        leg_vid_abs = rob_root / leg_j["result"]["video_path"]
        v_dl = time.time() + 5.0
        while not leg_vid_abs.is_file() and time.time() < v_dl:
            time.sleep(0.05)
        assert leg_vid_abs.is_file() and leg_vid_abs.stat().st_size > 0

        # Restart simulation: fresh RobotSessionManager recovers standalone RL eval history from disk
        rm2 = RobotSessionManager(repo_root=rob_root, cfg=cfg, mock=True, device="cpu")
        try:
            st_restarted = rm2.get_state(rl_eval_ckpt=best_rel)["rl_eval"]
            assert st_restarted["num_episodes"] == 1
            assert st_restarted["num_successes"] == 1
            assert st_restarted["success_rate"] == pytest.approx(1.0)
            assert st_restarted["last_video_path"] == rl_vid_rel
        finally:
            rm2.shutdown()

        # Verify Web UI HTML/JS markers and ordered tabs
        _, html_b = _http_bytes(f"{rob_url}/")
        html = html_b.decode("utf-8")
        for marker in (
            "tab-rl-eval",
            "btn-rl-mid-eval",
            "rl-mid-eval-record-video",
            "rl-eval-ckpt",
            "rl-eval-bc-ckpt",
            "rl-eval-dataset-dir",
            "rl-eval-history-ckpt",
            "rl-eval-latency",
            "kpi-eval-sr-label",
        ):
            assert marker in html
        pos_data = html.index('data-tab="tab-data"')
        pos_viewer = html.index('data-tab="tab-viewer"')
        pos_pretrain = html.index('data-tab="tab-pretrain"')
        pos_base_eval = html.index('data-tab="tab-base-eval"')
        pos_rl = html.index('data-tab="tab-rl"')
        pos_rl_eval = html.index('data-tab="tab-rl-eval"')
        assert pos_data < pos_viewer < pos_pretrain < pos_base_eval < pos_rl < pos_rl_eval

        _, js_b = _http_bytes(f"{rob_url}/static/app.js")
        js = js_b.decode("utf-8")
        for marker in (
            "loadRlEval",
            "startRlEval",
            "judgeRlEval",
            "rlEvalIsActive",
            "refreshRlEvalHistory",
            "onRlEvalCkptChange",
            "eval_rounds",
        ):
            assert marker in js
    finally:
        rob_gui.shutdown()
        rm.shutdown()
        srv_gui.shutdown()
        cm.shutdown()
        ep_srv.stop()


def test_web_gui_rl_noise_and_policy_decorator_status_panel(tmp_path: Path):
    import yaml

    srv_root = tmp_path / "server"
    rob_root = tmp_path / "robot"
    srv_root.mkdir()
    rob_root.mkdir()
    (srv_root / "configs").mkdir()
    (rob_root / "configs").mkdir()

    cfg = load_yaml_config(Path("configs/piper_pico_vr.yaml"))
    cfg["task_name"] = "rl_noise_panel_task"
    cfg["control_freq"] = 100.0
    cfg["max_episode_steps"] = 20
    cfg.setdefault("safety", {})["reset_before_rl_episode"] = False
    cfg["agent"] = {
        "actor_lr": 1e-3,
        "critic_lr": 1e-3,
        "vit": {"depth": 1, "embed_dim": 32, "num_heads": 4},
        "critic": {"hidden_dim": 64, "spatial_emb": 64, "num_q": 4, "num_layers": 1},
        "actor": {
            "feature_dim": 32,
            "hidden_dim": 64,
            "num_layers": 1,
            "action_scale": 0.03,
            "mask_gripper_residual": True,
            "actor_last_layer_init_scale": 0.0,
        },
    }
    cfg["algo"]["batch_size"] = 4
    cfg["algo"]["learning_starts"] = 3000
    cfg["algo"]["critic_warmup_steps"] = 2
    cfg["algo"]["warmup_mode"] = "noisy_base"
    cfg["algo"]["random_action_noise_scale"] = 0.2
    cfg["algo"]["action_noise_space"] = "ee_ik"
    cfg["algo"]["stddev_max"] = 0.05
    cfg["algo"]["stddev_min"] = 0.05
    cfg["algo"]["progressive_exploration_enable"] = True
    cfg["algo"]["progressive_exploration_start_steps"] = 3000
    cfg["algo"]["progressive_exploration_end_steps"] = 20000
    cfg["algo"]["progressive_exploration_granularity"] = "episode"

    cfg_path = srv_root / "configs" / "noise_panel.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    ds_dir = srv_root / "data" / "rl_noise_panel_task"
    rec = EpisodeRecorder(ds_dir, robot_type="piper", fps=20.0, state_dim=PIPER_ACTION_DIM, action_dim=PIPER_ACTION_DIM)
    for _ in range(2):
        for t in range(4):
            rec.add_step(
                state=np.full(PIPER_ACTION_DIM, float(t), dtype=np.float32),
                main_img=np.full((3, *IMAGE_SIZE), 50, dtype=np.uint8),
                wrist_img=np.full((3, *IMAGE_SIZE), 90, dtype=np.uint8),
                action=np.full(PIPER_ACTION_DIM, float(t + 0.5), dtype=np.float32),
            )
        rec.save_episode()

    ds = EpisodeDataset(ds_dir, n_obs_steps=2, action_horizon=8)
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
    bc_ckpt = srv_root / "checkpoints" / "rl_noise_panel_task" / "base" / "bc_policy.pt"
    save_policy(DiffusionPolicy(bc_cfg, ds.stats), bc_ckpt)

    work_dir = srv_root / "outputs" / "rl_noise_panel_task" / "runs" / "20261206_150000_noise"
    ep_srv = EpisodeServer(host="127.0.0.1", port=0, broadcast_port=0)
    agent_cfg = QAgentConfig(
        device="cpu",
        vit=VitEncoderConfig(depth=1, embed_dim=32, num_heads=4),
        critic=CriticConfig(hidden_dim=64, spatial_emb=64, num_q=4, num_layers=1),
        actor=ActorConfig(
            feature_dim=32,
            hidden_dim=64,
            num_layers=1,
            action_scale=0.03,
            mask_gripper_residual=True,
            actor_last_layer_init_scale=0.0,
        ),
    )
    algo_cfg = RLAlgoConfig(
        batch_size=4,
        learning_starts=3000,
        critic_warmup_steps=2,
        warmup_mode="noisy_base",
        random_action_noise_scale=0.2,
        action_noise_space="ee_ik",
        stddev_max=0.05,
        stddev_min=0.05,
        progressive_exploration_enable=True,
        progressive_exploration_start_steps=3000,
        progressive_exploration_end_steps=20000,
        progressive_exploration_granularity="episode",
    )
    learner = LearnerEngine(
        dataset_dir=ds_dir,
        bc_ckpt_path=bc_ckpt,
        agent_cfg=agent_cfg,
        algo_cfg=algo_cfg,
        server=ep_srv,
        work_dir=work_dir,
        ddim_steps=2,
        embed_fn=_mock_dino_embed,
    )
    ep_srv.start()
    l_host, l_port = ep_srv.address
    cfg["ipc"]["host"] = l_host
    cfg["ipc"]["port"] = l_port
    cfg["ipc"]["broadcast_port"] = ep_srv.broadcast_port

    cm = ComputeJobManager(repo_root=srv_root, config_path=cfg_path, cfg=cfg, device="cpu")
    srv_gui = WebGuiServer(host="127.0.0.1", port=0, role="server", cfg=cfg, compute_manager=cm)
    srv_gui.start()
    srv_url = f"http://127.0.0.1:{srv_gui.address[1]}"

    rm = RobotSessionManager(
        repo_root=rob_root,
        cfg=cfg,
        mock=True,
        learner_host=l_host,
        server_url=srv_url,
        device="cpu",
    )
    rob_gui = WebGuiServer(host="127.0.0.1", port=0, role="robot", cfg=cfg, robot_manager=rm, server_url=srv_url)
    rob_gui.start()
    rob_url = f"http://127.0.0.1:{rob_gui.address[1]}"

    try:
        # 1) HTML / CSS / JS asset checks for enlarged sync box and noise + Policy Decorator panel
        _, html_b = _http_bytes(f"{rob_url}/")
        html = html_b.decode("utf-8")
        for marker in (
            "rl-sync-box",
            "rl-utd-bar",
            "rl-weight-sync-text",
            "rl-noise-pd-box",
            "rl-noise-mode-badge",
            "rl-live-noise-space",
            "rl-live-noise-level",
            "rl-pd-active-pill",
            "rl-live-pd-detail",
        ):
            assert marker in html

        _, css_b = _http_bytes(f"{rob_url}/static/styles.css")
        css = css_b.decode("utf-8")
        for marker in (".rl-sync-line", ".rl-noise-pd-box", ".rl-pd-pill"):
            assert marker in css

        _, js_b = _http_bytes(f"{rob_url}/static/app.js")
        assert "updateRlNoiseAndPolicyDecoratorBox" in js_b.decode("utf-8")

        # 2) Compute state exposes learner.action_scale
        _, comp_st = _http_json(f"{srv_url}/api/compute/state", "GET")
        assert comp_st["learner"]["ok"] is True
        assert comp_st["learner"]["connected"] is True
        assert comp_st["learner"]["action_scale"] == pytest.approx(0.03)

        # Connect robot & actor to Learner
        code, _ = _http_json(f"{rob_url}/api/robot/connect", "POST", {})
        assert code == 200
        code, _ = _http_json(f"{rob_url}/api/robot/rl_connect_learner", "POST", {"host": l_host, "port": l_port})
        assert code == 200

        # Idle preview during Phase 1 warmup_noisy (6D EE-IK)
        _, st_idle = _http_json(f"{rob_url}/api/state", "GET")
        rt_idle = st_idle["robot"]["actor"]["runtime_status"]
        assert rt_idle["active_episode"] is False
        assert rt_idle["episode_mode"] == "warmup_noisy"
        assert rt_idle["policy_decorator_state"] == "idle_preview"
        assert rt_idle["residual_active"] is False
        assert rt_idle["noise_active"] is True
        assert rt_idle["noise_space"] == "ee_ik"
        assert rt_idle["noise_distribution"] == "uniform"
        assert rt_idle["ee_pos_mm"] == pytest.approx(10.0)
        assert rt_idle["ee_rot_deg"] == pytest.approx(5.73, abs=0.02)

        # 3) Active warmup_noisy episode (6D EE-IK -> pos-only 3D EE-IK -> joint)
        code, _ = _http_json(f"{rob_url}/api/robot/rl_start_episode", "POST", {"rollout_kind": "train"})
        assert code == 200
        time.sleep(0.06)
        _, st_w6 = _http_json(f"{rob_url}/api/state", "GET")
        rt_w6 = st_w6["robot"]["actor"]["runtime_status"]
        assert rt_w6["active_episode"] is True
        assert rt_w6["policy_decorator_state"] == "warmup_noisy"
        assert rt_w6["residual_active"] is False
        assert rt_w6["noise_active"] is True
        assert rt_w6["noise_distribution"] == "uniform"
        assert rt_w6["ee_pos_mm"] == pytest.approx(10.0)
        assert rt_w6["ee_rot_deg"] == pytest.approx(5.73, abs=0.02)
        assert rt_w6["step_total_count"] >= 1
        assert rt_w6["step_res_active_count"] == 0
        assert rt_w6["last_step_use_residual"] is False

        _http_json(f"{rob_url}/api/robot/rl_stop_to_judge", "POST", {})
        _http_json(f"{rob_url}/api/robot/rl_judge", "POST", {"outcome": "success"})
        deadline = time.time() + 2.0
        while learner.online_episodes < 1 and time.time() < deadline:
            learner.drain_incoming()
            time.sleep(0.02)
        assert learner.online_episodes == 1

        # Finish Phase 1 warmup with pos-only EE-IK, then check idle + eval + PD episode granularity
        learner._rpc_set_warmup({"ee_noise_include_rotation": False})
        assert rm._actor is not None
        rm._actor.sync_weights(allow_rpc_fallback=True)
        rt_w3 = rm._actor.get_runtime_noise_status()
        assert rt_w3["ee_noise_include_rotation"] is False
        assert rt_w3["ee_pos_mm"] == pytest.approx(10.0)
        assert rt_w3["ee_rot_deg"] == pytest.approx(0.0)
        assert rt_w3["last_finished_ep_mode"] == "warmup_noisy"
        assert rt_w3["last_finished_ep_use_residual"] is False

        # Test joint noise space preview as well
        learner._rpc_set_warmup({"action_noise_space": "joint"})
        rm._actor.sync_weights(allow_rpc_fallback=True)
        rt_j = rm._actor.get_runtime_noise_status()
        assert rt_j["noise_space"] == "joint"
        assert rt_j["ee_pos_mm"] == 0.0
        assert rt_j["noise_scale"] == pytest.approx(0.2)

        # Switch back to 6D EE-IK and force finish warmup -> RL phase
        learner._rpc_set_warmup({"action_noise_space": "ee_ik", "ee_noise_include_rotation": True, "force_finish_warmup": True})
        assert learner.is_warmup_done is True

        # 4) Active Eval rollout during RL (eval_always_on, zero exploration noise)
        code, _ = _http_json(f"{rob_url}/api/robot/rl_start_episode", "POST", {"rollout_kind": "eval"})
        assert code == 200
        time.sleep(0.06)
        _, st_ev = _http_json(f"{rob_url}/api/state", "GET")
        rt_ev = st_ev["robot"]["actor"]["runtime_status"]
        assert rt_ev["active_episode"] is True
        assert rt_ev["episode_mode"] == "eval"
        assert rt_ev["policy_decorator_state"] == "eval_always_on"
        assert rt_ev["residual_active"] is True
        assert rt_ev["noise_active"] is False
        assert rt_ev["noise_distribution"] == "none"
        assert rt_ev["ee_pos_mm"] == 0.0
        assert rt_ev["step_res_active_count"] == rt_ev["step_total_count"] > 0
        _http_json(f"{rob_url}/api/robot/rl_stop_to_judge", "POST", {})
        _http_json(f"{rob_url}/api/robot/rl_judge", "POST", {"outcome": "discarded"})

        # 5) RL Policy Decorator episode granularity: ε=0 -> ep_pure_base; ε=1 -> ep_active
        learner.online_steps = 3000  # == start_steps -> eps=0.0
        learner._publish_weights()
        code, _ = _http_json(f"{rob_url}/api/robot/rl_start_episode", "POST", {"rollout_kind": "train"})
        assert code == 200
        time.sleep(0.06)
        _, st_pb = _http_json(f"{rob_url}/api/state", "GET")
        rt_pb = st_pb["robot"]["actor"]["runtime_status"]
        assert rt_pb["episode_mode"] == "rl"
        assert rt_pb["policy_decorator_state"] == "ep_pure_base"
        assert rt_pb["active_ep_use_residual"] is False
        assert rt_pb["residual_active"] is False
        assert rt_pb["noise_active"] is False
        assert rt_pb["noise_distribution"] == "none"
        assert rt_pb["ee_pos_mm"] == 0.0
        _http_json(f"{rob_url}/api/robot/rl_stop_to_judge", "POST", {})
        _http_json(f"{rob_url}/api/robot/rl_judge", "POST", {"outcome": "discarded"})
        assert rm._actor.get_runtime_noise_status()["last_finished_ep_use_residual"] is False

        learner.online_steps = 20000  # >= end_steps -> eps=1.0
        learner._publish_weights()
        code, _ = _http_json(f"{rob_url}/api/robot/rl_start_episode", "POST", {"rollout_kind": "train"})
        assert code == 200
        time.sleep(0.06)
        _, st_act = _http_json(f"{rob_url}/api/state", "GET")
        rt_act = st_act["robot"]["actor"]["runtime_status"]
        assert rt_act["episode_mode"] == "rl"
        assert rt_act["policy_decorator_state"] == "ep_active"
        assert rt_act["active_ep_use_residual"] is True
        assert rt_act["residual_active"] is True
        assert rt_act["noise_active"] is True
        assert rt_act["noise_distribution"] == "truncated_normal"
        assert rt_act["ee_pos_mm"] == pytest.approx(2.5)
        assert rt_act["ee_rot_deg"] == pytest.approx(1.432, abs=0.01)
        _http_json(f"{rob_url}/api/robot/rl_stop_to_judge", "POST", {})
        _http_json(f"{rob_url}/api/robot/rl_judge", "POST", {"outcome": "discarded"})
        assert rm._actor.get_runtime_noise_status()["last_finished_ep_use_residual"] is True

        # 6) RL Policy Decorator step granularity counters
        learner._rpc_set_warmup({"progressive_exploration_granularity": "step"})
        learner.online_steps = 20000
        learner._publish_weights()
        code, _ = _http_json(f"{rob_url}/api/robot/rl_start_episode", "POST", {"rollout_kind": "train"})
        assert code == 200
        time.sleep(0.06)
        _, st_step = _http_json(f"{rob_url}/api/state", "GET")
        rt_step = st_step["robot"]["actor"]["runtime_status"]
        assert rt_step["policy_decorator_state"] == "step_stochastic"
        assert rt_step["step_total_count"] >= 1
        assert rt_step["step_res_active_count"] == rt_step["step_total_count"]
        assert rt_step["last_step_use_residual"] is True
        _http_json(f"{rob_url}/api/robot/rl_stop_to_judge", "POST", {})
        _http_json(f"{rob_url}/api/robot/rl_judge", "POST", {"outcome": "discarded"})
    finally:
        rob_gui.shutdown()
        rm.shutdown()
        srv_gui.shutdown()
        cm.shutdown()
        ep_srv.stop()
