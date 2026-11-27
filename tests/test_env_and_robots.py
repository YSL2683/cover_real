from __future__ import annotations

import numpy as np
import torch

from cover_real.cameras.mock_camera import MockCamera
from cover_real.constants import BASE_ACTION_KEY, IMAGE_SIZE, MAIN_CAM_KEY, STATE_KEY, WRIST_CAM_KEY
from cover_real.data.episode_dataset import IMAGENET_STATS
from cover_real.envs.real_env import RealRobotEnv
from cover_real.envs.residual_wrapper import ResidualEnvWrapper
from cover_real.policies.act import ACTConfig, ACTPolicy
from cover_real.rl.normalization import ActionScaler, StateStandardizer
from cover_real.robots.mock_robot import MockRobot
from cover_real.robots.nero_robot import NeroRobot, mirror_nero_pose
from cover_real.robots.piper_robot import TrajectoryStitcher


def test_trajectory_stitcher_continuity_and_reset():
    stitcher = TrajectoryStitcher(dim=7, vf_damping=1.0, deadline_scale=1.2)
    p0 = np.zeros(7)
    p1 = np.ones(7) * 10.0
    p2 = np.ones(7) * 20.0

    stitcher.set_target(prev=None, target=p0, next_target=p1, period=0.1, target_time=0.0, now=0.0)
    assert np.allclose(stitcher.sample(0.0), p0)

    stitcher.set_target(prev=p0, target=p1, next_target=p2, period=0.1, target_time=0.1, now=0.1)
    mid = stitcher.sample(0.16)
    assert np.all((mid > 0.0) & (mid < 10.0))

    stitcher.reset()
    assert stitcher.sample(0.2) is None


def test_nero_quintic_and_mirror():
    mirrored = mirror_nero_pose([10.0, 65.0, -90.0, 90.0, -20.0, 5.0, 3.0])
    assert mirrored == [-10.0, 65.0, 90.0, 90.0, 20.0, -5.0, 3.0]

    s0 = np.zeros(8)
    sf = np.ones(8) * 5.0
    v0 = np.zeros(8)
    vf = np.ones(8) * 2.0
    a0 = np.zeros(8)
    af = np.zeros(8)
    coeffs = NeroRobot._quintic_coeffs(s0, sf, v0, vf, a0, af, T=0.5)
    assert np.allclose(NeroRobot._quintic_eval(coeffs, 0.0), s0, atol=1e-6)
    assert np.allclose(NeroRobot._quintic_eval(coeffs, 0.5), sf, atol=1e-6)
    assert np.allclose(NeroRobot._quintic_vel(coeffs, 0.5), vf, atol=1e-6)


def test_real_env_formatting_and_safety_clamping():
    robot = MockRobot(action_dim=8, init_state=np.zeros(8, dtype=np.float32))
    cams = {
        "main": MockCamera(width=640, height=480, fill_value=120),
        "wrist": MockCamera(width=640, height=480, fill_value=200),
    }
    joint_min = np.array([-20.0] * 7 + [0.0], dtype=np.float32)
    joint_max = np.array([20.0] * 7 + [112.0], dtype=np.float32)

    env = RealRobotEnv(
        robot=robot,
        cameras=cams,
        control_freq=100.0,
        max_step_delta_deg=5.0,
        joint_limits_deg=(joint_min, joint_max),
        center_crop_aspect=True,
    )
    env.connect()
    obs, info = env.reset(move_to_init=False)
    assert obs[MAIN_CAM_KEY].shape == (3, *IMAGE_SIZE)
    assert obs[WRIST_CAM_KEY].shape == (3, *IMAGE_SIZE)
    assert obs[STATE_KEY].shape == (8,)
    assert info["uint8_images"][MAIN_CAM_KEY].dtype == np.uint8

    # Request +50 deg jump on arm joints and +200 deg on gripper:
    # Arm joints must clamp to +5.0 deg (delta clamp from 0), gripper must clamp to 112.0 (joint_max)
    raw_cmd = np.array([50.0] * 7 + [200.0], dtype=np.float32)
    next_obs, step_info = env.step(raw_cmd, skip_sleep=True)
    executed = step_info["executed_action"]
    assert np.allclose(executed[:7], 5.0)
    assert np.isclose(executed[7], 112.0)
    assert np.allclose(next_obs[STATE_KEY].numpy(), executed)
    env.disconnect()


def test_residual_wrapper_records_executed_clamped_action():
    robot = MockRobot(action_dim=7, init_state=np.zeros(7, dtype=np.float32))
    cams = {
        "main": MockCamera(width=320, height=240, fill_value=50),
        "wrist": MockCamera(width=320, height=240, fill_value=80),
    }
    joint_min = np.array([-90.0] * 6 + [0.0], dtype=np.float32)
    joint_max = np.array([90.0] * 6 + [70.0], dtype=np.float32)
    env = RealRobotEnv(
        robot=robot,
        cameras=cams,
        control_freq=100.0,
        max_step_delta_deg=2.0,  # Strict 2 deg step clamp
        joint_limits_deg=(joint_min, joint_max),
    )
    env.connect()

    stats = {
        STATE_KEY: {"min": [-50.0] * 7, "max": [50.0] * 7, "mean": [0.0] * 7, "std": [10.0] * 7},
        "action": {"min": [-50.0] * 7, "max": [50.0] * 7, "mean": [0.0] * 7, "std": [10.0] * 7},
        MAIN_CAM_KEY: IMAGENET_STATS,
        WRIST_CAM_KEY: IMAGENET_STATS,
    }
    cfg = ACTConfig(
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
    base_policy = ACTPolicy(cfg, stats)
    scaler = ActionScaler.from_dataset_stats(stats["action"], action_scale=0.1)
    stdizer = StateStandardizer.from_dataset_stats(stats[STATE_KEY])

    wrapped = ResidualEnvWrapper(
        env=env,
        base_policy=base_policy,
        action_scaler=scaler,
        state_standardizer=stdizer,
        device="cpu",
    )
    aug_obs, _ = wrapped.reset(move_to_init=False)
    assert BASE_ACTION_KEY in aug_obs
    assert aug_obs[BASE_ACTION_KEY].shape == (7,)

    # Apply large residual (+0.5 normalized -> ~27.5 deg) which will hit max_step_delta_deg=2.0 on arm joints
    res_act = torch.full((7,), 0.5, dtype=torch.float32)
    next_aug_obs, step_info = wrapped.step(res_act, skip_sleep=True)
    expected_scaled = scaler.scale(torch.from_numpy(step_info["executed_action"]))
    assert torch.allclose(step_info["scaled_action"], expected_scaled, atol=1e-5)
    assert next_aug_obs[BASE_ACTION_KEY].shape == (7,)
    wrapped.close()
