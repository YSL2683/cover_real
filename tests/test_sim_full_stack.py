from __future__ import annotations

import json
import math
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from cover_real.cameras import create_camera
from cover_real.config_loader import load_yaml_config
from cover_real.constants import (
    BASE_ACTION_KEY,
    IMAGE_SIZE,
    MAIN_CAM_KEY,
    PIPER_ACTION_DIM,
    STATE_KEY,
    WRIST_CAM_KEY,
)
from cover_real.data.episode_dataset import EpisodeDataset, EpisodeRecorder
from cover_real.envs.real_env import RealRobotEnv
from cover_real.lane import LaNERewardShaper, MLPE2C
from cover_real.policies import DiffusionConfig, DiffusionPolicy, save_policy
from cover_real.rl.buffers import make_replay_buffer, populate_offline_buffer
from cover_real.rl.config import ActorConfig, CriticConfig, QAgentConfig, RLAlgoConfig, VitEncoderConfig
from cover_real.rl.normalization import ActionScaler, StateStandardizer
from cover_real.robots import create_robot
from cover_real.runtime.ipc import EpisodeServer
from cover_real.runtime.learner_engine import LearnerEngine
from cover_real.sim import (
    AGX_URDF_ASSETS_DIR,
    OFFICIAL_PIPER_URDF_PATH,
    WRIST_CAM_FOVY_DEG,
    WRIST_CAM_OFFSET_IN_LINK6_M,
    WRIST_CAM_TILT_DEG,
    WRIST_MOUNT_FLANGE_Z_M,
    MuJoCoBoxCubeWorld,
    reset_sim_world,
)
from cover_real.teleop import create_teleop
from cover_real.web import ComputeJobManager, RobotSessionManager, WebGuiServer


def _http_json(url: str, method: str = "GET", payload: dict | None = None) -> tuple[int, dict]:
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=body,
        method=method,
        headers={"Content-Type": "application/json"} if body is not None else {},
    )
    with urllib.request.urlopen(req, timeout=15.0) as resp:
        return int(resp.status), json.loads(resp.read().decode("utf-8"))


def _mock_dino_embed(main_u8: torch.Tensor, wrist_u8: torch.Tensor) -> torch.Tensor:
    b = main_u8.shape[0]
    m = main_u8.float().mean(dim=(1, 2, 3)).unsqueeze(-1) / 255.0
    w = wrist_u8.float().mean(dim=(1, 2, 3)).unsqueeze(-1) / 255.0
    basis = torch.linspace(0.1, 1.0, 384, device=main_u8.device).unsqueeze(0)
    return torch.cat([m * basis, w * basis], dim=1).reshape(b, 768)


def _train_e2c_both_modes(offline_rb, e2c_dir: Path) -> None:
    """Train & save both decoupled (main+wrist) and unified LaNE MLPE2C encoders."""
    e2c_dir.mkdir(parents=True, exist_ok=True)
    storage = offline_rb._storage._storage
    n = len(offline_rb)
    dino_obs = storage["dino"][:n]
    dino_nxt = storage["next", "dino"][:n]
    acts = storage["action"][:n]

    # Decoupled: 384D main + 384D wrist
    m_enc = MLPE2C(obs_shape=(384,), action_dim=PIPER_ACTION_DIM, z_dimension=8)
    w_enc = MLPE2C(obs_shape=(384,), action_dim=PIPER_ACTION_DIM, z_dimension=8)
    opt_dec = torch.optim.Adam(list(m_enc.parameters()) + list(w_enc.parameters()), lr=1e-3)
    for _ in range(2):
        opt_dec.zero_grad()
        dkl_m, mse_m, rkl_m, _ = m_enc(dino_obs[:, :384], acts, dino_nxt[:, :384])
        dkl_w, mse_w, rkl_w, _ = w_enc(dino_obs[:, 384:], acts, dino_nxt[:, 384:])
        loss_dec = dkl_m + mse_m * 384 + rkl_m + dkl_w + mse_w * 384 + rkl_w
        assert torch.isfinite(loss_dec)
        loss_dec.backward()
        opt_dec.step()
    torch.save(m_enc.state_dict(), e2c_dir / "e2c_main.pt")
    torch.save(w_enc.state_dict(), e2c_dir / "e2c_wrist.pt")

    # Unified: 768D concatenated
    u_enc = MLPE2C(obs_shape=(768,), action_dim=PIPER_ACTION_DIM, z_dimension=8)
    opt_uni = torch.optim.Adam(u_enc.parameters(), lr=1e-3)
    for _ in range(2):
        opt_uni.zero_grad()
        dkl_u, mse_u, rkl_u, _ = u_enc(dino_obs, acts, dino_nxt)
        loss_uni = dkl_u + mse_u * 768 + rkl_u
        assert torch.isfinite(loss_uni)
        loss_uni.backward()
        opt_uni.step()
    torch.save(u_enc.state_dict(), e2c_dir / "e2c_unified.pt")


def test_sim_wrist_camera_mount_matches_cad_extrinsics():
    assert OFFICIAL_PIPER_URDF_PATH.exists()
    urdf_root = ET.parse(OFFICIAL_PIPER_URDF_PATH).getroot()
    mesh_tags = urdf_root.findall(".//mesh")
    assert len(mesh_tags) >= 11
    for m_el in mesh_tags:
        mesh_rel = m_el.attrib["filename"]
        assert (OFFICIAL_PIPER_URDF_PATH.parent / mesh_rel).exists()

    world = MuJoCoBoxCubeWorld(cube_noise_xy=0.0, seed=0)
    try:
        assert world.model.nmesh >= 11
        link6_id = world.model.body("link6").id
        flange_id = world.model.body("flange_link").id
        gbase_id = world.model.body("gripper_base").id
        mount_id = world.model.body("wrist_camera_mount").id
        housing_id = world.model.body("wrist_camera_housing").id
        cam_id = world.model.camera("wrist").id

        assert world.model.body_parentid[flange_id] == link6_id
        assert world.model.body_parentid[gbase_id] == flange_id
        assert world.model.body_parentid[mount_id] == gbase_id
        assert world.model.body_parentid[housing_id] == mount_id
        assert world.model.body_pos[mount_id, 2] == pytest.approx(WRIST_MOUNT_FLANGE_Z_M, abs=1e-4)

        R_link6 = world.data.xmat[link6_id].reshape(3, 3)
        p_link6 = world.data.xpos[link6_id]
        R_cam = world.data.cam_xmat[cam_id].reshape(3, 3)
        p_cam = world.data.cam_xpos[cam_id]

        offset_in_6 = R_link6.T @ (p_cam - p_link6)
        assert np.allclose(offset_in_6, np.array(WRIST_CAM_OFFSET_IN_LINK6_M), atol=1.5e-3)

        # MuJoCo camera views along -Z_cam and +X_cam is image right
        view_dir_in_6 = R_link6.T @ (-R_cam[:, 2])
        expected_tilt = math.radians(WRIST_CAM_TILT_DEG)
        expected_view = np.array([math.sin(expected_tilt), 0.0, math.cos(expected_tilt)])
        assert np.allclose(view_dir_in_6, expected_view, atol=2e-3)

        cam_right_in_6 = R_link6.T @ R_cam[:, 0]
        assert np.allclose(cam_right_in_6, np.array([0.0, -1.0, 0.0]), atol=2e-3)
        assert float(world.model.cam_fovy[cam_id]) == pytest.approx(WRIST_CAM_FOVY_DEG)

        plate_gid = mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_GEOM, "workspace_plate")
        assert plate_gid >= 0
        assert float(world.model.geom_pos[plate_gid, 2] + world.model.geom_size[plate_gid, 2]) == pytest.approx(0.0, abs=1e-6)
        plate_mat_id = int(world.model.geom_matid[plate_gid])
        assert plate_mat_id >= 0
        assert np.all(world.model.mat_rgba[plate_mat_id, :3] >= 0.9)

        assert int(world.model.vis.quality.shadowsize) == 0
        assert int(np.sum(world.model.light_castshadow)) == 0

        main_cid = world.model.camera("main").id
        main_pos = world.data.cam_xpos[main_cid]
        main_mat = world.data.cam_xmat[main_cid].reshape(3, 3)
        assert main_pos[0] > 0.5
        assert float(main_pos[1]) == pytest.approx(0.0, abs=1e-4)
        assert np.allclose(main_mat[:, 0], np.array([0.0, 1.0, 0.0]), atol=1e-3)
        assert float(world.model.cam_fovy[main_cid]) == pytest.approx(45.0)
    finally:
        world.close()


def test_sim_box_cube_expert_4_stages_and_dual_cameras():
    world_id = "test_sim_expert"
    reset_sim_world(world_id)
    cfg = load_yaml_config(Path("configs/piper_box_cube_sim.yaml"))
    cfg["robot"]["world_id"] = world_id
    cfg["teleop"]["world_id"] = world_id
    cfg["teleop"]["action_noise_std_deg"] = 0.0
    cfg["cameras"]["main"]["world_id"] = world_id
    cfg["cameras"]["wrist"]["world_id"] = world_id

    robot = create_robot(cfg["robot"])
    cams = {k: create_camera(v) for k, v in cfg["cameras"].items()}
    teleop = create_teleop(cfg["teleop"])
    limits = (np.array(cfg["joint_limits_min_deg"]), np.array(cfg["joint_limits_max_deg"]))
    env = RealRobotEnv(
        robot=robot,
        cameras=cams,
        control_freq=float(cfg["control_freq"]),
        max_step_delta_deg=float(cfg["max_step_delta_deg"]),
        joint_limits_deg=limits,
    )

    try:
        env.connect()
        teleop.connect()

        for _ in range(3):
            obs, info = env.safe_reset(open_gripper_first=True, move_to_init=True, duration=0.0)
            teleop.reset_reference()

            main_start = info["raw_display"]["main"].copy()
            wrist_start = info["raw_display"]["wrist"].copy()
            assert main_start.shape == (240, 320, 3) and main_start.dtype == np.uint8
            assert wrist_start.shape == (240, 320, 3) and wrist_start.dtype == np.uint8
            assert float(main_start.std()) > 1.0 and float(wrist_start.std()) > 1.0
            assert not np.array_equal(main_start, wrist_start)

            main_open = None
            wrist_open = None
            for _step in range(int(cfg["max_episode_steps"])):
                act = teleop.get_action(current_state=obs[STATE_KEY].numpy())
                obs, info = env.step(act, skip_sleep=True)
                metrics = robot.get_health()["task"]
                if metrics["lid_open_now"] and main_open is None:
                    main_open = info["raw_display"]["main"].copy()
                    wrist_open = info["raw_display"]["wrist"].copy()
                if teleop._done:
                    break

            assert teleop._done is True
            metrics = robot.get_health()["task"]
            assert metrics["lid_was_opened"] is True
            assert metrics["cube_in_box"] is True
            assert metrics["lid_closed"] is True
            assert metrics["task_success"] is True
            assert main_open is not None and wrist_open is not None

            main_end = info["raw_display"]["main"]
            wrist_end = info["raw_display"]["wrist"]
            assert np.abs(main_open.astype(np.float32) - main_start.astype(np.float32)).mean() > 0.5
            assert np.abs(main_end.astype(np.float32) - main_open.astype(np.float32)).mean() > 0.5
            assert np.abs(wrist_end.astype(np.float32) - wrist_start.astype(np.float32)).mean() > 0.5
    finally:
        teleop.disconnect()
        env.disconnect()
        reset_sim_world(world_id)


def test_sim_full_stack_2pc_data_lane_diffusion_actor_learner_and_human_judgment(tmp_path: Path):
    world_id = "test_sim_fullstack"
    reset_sim_world(world_id)
    cfg = load_yaml_config(Path("configs/piper_box_cube_sim.yaml"))
    cfg["task_name"] = "piper_box_cube_sim_test"
    cfg["control_freq"] = 50.0
    cfg["max_episode_steps"] = 260
    cfg["robot"]["world_id"] = world_id
    cfg["teleop"]["world_id"] = world_id
    cfg["teleop"]["action_noise_std_deg"] = 0.0
    cfg["cameras"]["main"]["world_id"] = world_id
    cfg["cameras"]["wrist"]["world_id"] = world_id
    cfg["agent"] = {
        "actor_lr": 1e-3,
        "critic_lr": 1e-3,
        "vit": {"depth": 1, "embed_dim": 32, "num_heads": 4},
        "critic": {"hidden_dim": 64, "spatial_emb": 64, "num_q": 4, "num_layers": 1},
        "actor": {"feature_dim": 32, "hidden_dim": 64, "num_layers": 1, "action_scale": 0.1},
    }
    cfg["algo"].update(
        {
            "batch_size": 4,
            "buffer_size": 500,
            "learning_starts": 4,
            "critic_warmup_steps": 2,
            "actor_lr_warmup_steps": 0,
            "target_utd": 2.0,
            "actor_update_cadence": 1,
            "weight_publish_interval": 1,
            "moving_avg_window": 4,
            "warmup_mode": "hybrid",
            "warmup_pure_base_episodes": 1,
            "checkpoint_interval": 100,
        }
    )

    # 1) Collect 2 MuJoCo demonstrations (Open Lid -> Pick Cube -> Place Cube -> Close Lid)
    server_data_dir = tmp_path / "data" / cfg["task_name"]
    robot = create_robot(cfg["robot"])
    cams = {k: create_camera(v) for k, v in cfg["cameras"].items()}
    teleop = create_teleop(cfg["teleop"])
    limits = (np.array(cfg["joint_limits_min_deg"]), np.array(cfg["joint_limits_max_deg"]))
    env = RealRobotEnv(
        robot=robot,
        cameras=cams,
        control_freq=float(cfg["control_freq"]),
        max_step_delta_deg=float(cfg["max_step_delta_deg"]),
        joint_limits_deg=limits,
    )
    recorder = EpisodeRecorder(
        server_data_dir,
        robot_type="piper",
        fps=float(cfg["control_freq"]),
        state_dim=PIPER_ACTION_DIM,
        action_dim=PIPER_ACTION_DIM,
    )
    try:
        env.connect()
        teleop.connect()
        for _ in range(2):
            obs, info = env.safe_reset(open_gripper_first=True, move_to_init=True, duration=0.0)
            teleop.reset_reference()
            for _step in range(int(cfg["max_episode_steps"])):
                act = teleop.get_action(current_state=obs[STATE_KEY].numpy())
                nxt_obs, nxt_info = env.step(act, skip_sleep=True)
                recorder.add_step(
                    state=obs[STATE_KEY].numpy(),
                    main_img=info["uint8_images"][MAIN_CAM_KEY],
                    wrist_img=info["uint8_images"][WRIST_CAM_KEY],
                    action=nxt_info["executed_action"],
                )
                obs, info = nxt_obs, nxt_info
                if teleop._done:
                    break
            assert robot.get_health()["task"]["task_success"] is True
            recorder.save_episode()
    finally:
        teleop.disconnect()
        env.disconnect()
        reset_sim_world(world_id)

    ds = EpisodeDataset(server_data_dir, n_obs_steps=2, action_horizon=8, squeeze_single_obs=False)
    sample = ds[0]
    assert sample[STATE_KEY].shape == (2, PIPER_ACTION_DIM)
    assert sample["action"].shape == (8, PIPER_ACTION_DIM)
    assert sample[MAIN_CAM_KEY].shape == (2, 3, *IMAGE_SIZE)
    assert sample[WRIST_CAM_KEY].shape == (2, 3, *IMAGE_SIZE)

    # 2) Train LaNE E2C in BOTH decoupled and unified modes & verify reward shaping
    e2c_dir = tmp_path / "checkpoints" / cfg["task_name"] / "e2c"
    action_scaler = ActionScaler.from_dataset_stats(ds.stats["action"], action_scale=0.1, device=torch.device("cpu"))
    state_std = StateStandardizer.from_dataset_stats(ds.stats[STATE_KEY], device=torch.device("cpu"))
    tmp_offline_rb = make_replay_buffer(max_size=max(8, len(ds)), batch_size=4)
    populate_offline_buffer(
        dataset=ds,
        rb=tmp_offline_rb,
        action_scaler=action_scaler,
        state_standardizer=state_std,
        n_steps=3,
        gamma=0.99,
        base_policy=None,
        device=torch.device("cpu"),
    )
    shaper_dec = LaNERewardShaper(
        device=torch.device("cpu"),
        action_dim=PIPER_ACTION_DIM,
        offline_rb=tmp_offline_rb,
        e2c_mode="decoupled",
        z_dim=8,
        embed_fn=_mock_dino_embed,
    )
    shaper_dec.precompute_buffer_dino(tmp_offline_rb)
    _train_e2c_both_modes(tmp_offline_rb, e2c_dir)

    shaper_dec.load_pretrained_e2c(e2c_dir)
    shaper_dec.initialize_demos()
    batch_d = tmp_offline_rb.sample(4)
    batch_d["obs", BASE_ACTION_KEY] = torch.zeros_like(batch_d["action"])
    assert "lane/PBRS_dense_avg" in shaper_dec.shape_reward(batch_d)

    shaper_uni = LaNERewardShaper(
        device=torch.device("cpu"),
        action_dim=PIPER_ACTION_DIM,
        offline_rb=tmp_offline_rb,
        e2c_mode="unified",
        z_dim=8,
        embed_fn=_mock_dino_embed,
    )
    shaper_uni.load_pretrained_e2c(e2c_dir)
    shaper_uni.initialize_demos()
    batch_u = tmp_offline_rb.sample(4)
    batch_u["obs", BASE_ACTION_KEY] = torch.zeros_like(batch_u["action"])
    assert "lane/PBRS_dense_avg" in shaper_uni.shape_reward(batch_u)

    # 3) Train Base Diffusion Policy on the collected MuJoCo dataset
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
    bc_opt = torch.optim.AdamW(bc_policy.parameters(), lr=1e-4)
    bc_loader = DataLoader(ds, batch_size=4, shuffle=True)
    bc_iter = iter(bc_loader)
    bc_policy.train()
    for _ in range(2):
        batch = next(bc_iter)
        loss, _ = bc_policy.compute_loss(batch)
        assert torch.isfinite(loss)
        bc_opt.zero_grad()
        loss.backward()
        bc_opt.step()
    bc_ckpt = tmp_path / "checkpoints" / cfg["task_name"] / "bc_policy.pt"
    save_policy(bc_policy, bc_ckpt)

    # 4) Boot 2-PC decoupled Server Learner + Server Web GUI and Robot MuJoCo Actor + Robot Web GUI
    ep_srv = EpisodeServer(host="127.0.0.1", port=0, broadcast_port=0)
    agent_cfg = QAgentConfig(
        device="cpu",
        actor_lr=1e-3,
        critic_lr=1e-3,
        vit=VitEncoderConfig(depth=1, embed_dim=32, num_heads=4),
        critic=CriticConfig(hidden_dim=64, spatial_emb=64, num_q=4, num_layers=1),
        actor=ActorConfig(feature_dim=32, hidden_dim=64, num_layers=1, action_scale=0.1),
    )
    algo_cfg = RLAlgoConfig(
        batch_size=4,
        buffer_size=500,
        learning_starts=4,
        critic_warmup_steps=2,
        actor_lr_warmup_steps=0,
        target_utd=2.0,
        actor_update_cadence=1,
        warmup_mode="hybrid",
        warmup_pure_base_episodes=1,
        random_action_noise_scale=0.04,
        moving_avg_window=4,
        weight_publish_interval=1,
        checkpoint_interval=100,
    )
    learner = LearnerEngine(
        dataset_dir=server_data_dir,
        bc_ckpt_path=bc_ckpt,
        agent_cfg=agent_cfg,
        algo_cfg=algo_cfg,
        server=ep_srv,
        work_dir=tmp_path / "outputs" / cfg["task_name"],
        e2c_dir=e2c_dir,
        ddim_steps=2,
        embed_fn=_mock_dino_embed,
    )
    ep_srv.start()
    l_host, l_port = ep_srv.address
    cfg["ipc"]["host"] = l_host
    cfg["ipc"]["port"] = l_port
    cfg["ipc"]["broadcast_port"] = ep_srv.broadcast_port

    cm = ComputeJobManager(repo_root=tmp_path, config_path=Path("configs/piper_box_cube_sim.yaml"), cfg=cfg, device="cpu")
    gui_server = WebGuiServer(
        host="127.0.0.1",
        port=0,
        role="server",
        cfg=cfg,
        robot_manager=None,
        compute_manager=cm,
        learner_host=l_host,
    )
    gui_server.start()
    server_url = f"http://127.0.0.1:{gui_server.address[1]}"

    rm_robot = RobotSessionManager(
        repo_root=tmp_path / "robot_pc",
        cfg=cfg,
        mock=False,
        learner_host=l_host,
        device="cpu",
    )
    gui_robot = WebGuiServer(
        host="127.0.0.1",
        port=0,
        role="robot",
        cfg=cfg,
        robot_manager=rm_robot,
        compute_manager=None,
        server_url=server_url,
        learner_host=l_host,
    )
    gui_robot.start()
    robot_url = f"http://127.0.0.1:{gui_robot.address[1]}"

    try:
        # Connect MuJoCo sim robot & cameras on Robot PC
        _, res = _http_json(f"{robot_url}/api/robot/connect", "POST", {})
        assert res["ok"] is True and res["state"] == "IDLE_READY"

        _, init_state = _http_json(f"{robot_url}/api/state", "GET")
        assert init_state["robot"]["health"]["robot"]["type"] == "sim_piper"
        assert "task" in init_state["robot"]["health"]["robot"]
        assert init_state["compute"]["artifacts"]["e2c_decoupled_ready"] is True
        assert init_state["compute"]["artifacts"]["e2c_unified_ready"] is True
        assert init_state["compute"]["artifacts"]["bc_ready"] is True

        # Trigger 1 Web-driven Sim Expert batch demo collection
        _, batch_res = _http_json(f"{robot_url}/api/robot/demo_collect_sim_batch", "POST", {"num_episodes": 1})
        assert batch_res["ok"] is True
        deadline = time.time() + 15.0
        while time.time() < deadline:
            _, st = _http_json(f"{robot_url}/api/state", "GET")
            if st["robot"]["state"] == "IDLE_READY" and st["robot"]["demo"]["num_saved_episodes"] == 1:
                break
            time.sleep(0.05)
        assert st["robot"]["state"] == "IDLE_READY"
        assert st["robot"]["demo"]["num_saved_episodes"] == 1

        # Connect Robot Actor to Server Learner
        _, rl_conn = _http_json(
            f"{robot_url}/api/robot/rl_connect_learner",
            "POST",
            {"host": l_host, "port": l_port},
        )
        assert rl_conn["ok"] is True
        _, st0 = _http_json(f"{robot_url}/api/state", "GET")
        wseq0 = st0["robot"]["actor"]["weight_seq"]

        # Episode 1: Pure base warmup episode judged 'success' by human
        _, go1 = _http_json(f"{robot_url}/api/robot/rl_start_episode", "POST", {"rollout_kind": "train"})
        assert go1["ok"] is True and go1["state"] == "RL_RUNNING"
        deadline = time.time() + 10.0
        while time.time() < deadline:
            _, st = _http_json(f"{robot_url}/api/state", "GET")
            if st["robot"]["rollout"]["step"] >= 5:
                break
            time.sleep(0.03)
        assert st["robot"]["rollout"]["step"] >= 5

        _, stop1 = _http_json(f"{robot_url}/api/robot/rl_stop_to_judge", "POST", {})
        assert stop1["state"] == "AWAITING_JUDGMENT"
        _, j1 = _http_json(f"{robot_url}/api/robot/rl_judge", "POST", {"outcome": "success"})
        assert j1["state"] == "IDLE_READY" and j1["result"]["outcome"] == "success"

        # Server Learner ingests episode, runs critic warmup + residual updates, publishes new weights
        deadline = time.time() + 5.0
        while learner.online_episodes < 1 and time.time() < deadline:
            learner.drain_incoming()
            time.sleep(0.02)
        assert learner.online_episodes == 1
        assert learner.online_steps >= 5

        for _ in range(4):
            learner.step_training()
        assert learner.critic_warmed_up is True
        assert learner.grad_steps >= 2

        # Verify boundary weight sync updates Robot Actor during IDLE_READY before Episode 2
        deadline = time.time() + 3.0
        synced = False
        while time.time() < deadline:
            _, st = _http_json(f"{robot_url}/api/state", "GET")
            if st["robot"]["actor"]["weight_seq"] > wseq0 and st["robot"]["actor"]["warmup_done"] is True:
                synced = True
                break
            time.sleep(0.05)
        assert synced is True

        # Episode 2: Residual RL mode active, judged 'failed' by human -> MA SR becomes 0.5
        _, go2 = _http_json(f"{robot_url}/api/robot/rl_start_episode", "POST", {"rollout_kind": "train"})
        assert go2["ok"] is True and go2["episode_mode"] == "rl"
        deadline = time.time() + 10.0
        while time.time() < deadline:
            _, st = _http_json(f"{robot_url}/api/state", "GET")
            if st["robot"]["rollout"]["step"] >= 5:
                break
            time.sleep(0.03)
        assert st["robot"]["rollout"]["step"] >= 5
        _, j2 = _http_json(f"{robot_url}/api/robot/rl_judge", "POST", {"outcome": "failed"})
        assert j2["state"] == "IDLE_READY" and j2["result"]["outcome"] == "failed"

        deadline = time.time() + 5.0
        while learner.online_episodes < 2 and time.time() < deadline:
            learner.drain_incoming()
            time.sleep(0.02)
        assert learner.online_episodes == 2
        for _ in range(4):
            learner.step_training()

        _, final_state = _http_json(f"{robot_url}/api/state", "GET")
        assert final_state["compute"]["learner"]["online_episodes"] == 2
        assert final_state["compute"]["learner"]["grad_steps"] >= 2
        assert final_state["compute"]["learner"]["moving_avg_sr"] == pytest.approx(0.5)
        assert final_state["robot"]["actor"]["weight_seq"] > wseq0
    finally:
        gui_robot.shutdown()
        rm_robot.shutdown()
        gui_server.shutdown()
        cm.shutdown()
        ep_srv.stop()
        reset_sim_world(world_id)
