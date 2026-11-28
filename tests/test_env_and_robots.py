from __future__ import annotations

import numpy as np
import torch

from cover_real.cameras.mock_camera import MockCamera
from cover_real.constants import BASE_ACTION_KEY, IMAGE_SIZE, MAIN_CAM_KEY, PIPER_ACTION_DIM, STATE_KEY, WRIST_CAM_KEY
from cover_real.data.episode_dataset import IMAGENET_STATS
from cover_real.envs.real_env import RealRobotEnv
from cover_real.envs.residual_wrapper import ResidualEnvWrapper
from cover_real.policies.diffusion import DiffusionConfig, DiffusionPolicy
from cover_real.rl.normalization import ActionScaler, StateStandardizer
from cover_real.robots.mock_robot import MockRobot
from cover_real.robots.piper_robot import PiperRobot, TrajectoryStitcher


def test_trajectory_stitcher_continuity_and_reset():
    stitcher = TrajectoryStitcher(dim=PIPER_ACTION_DIM, vf_damping=1.0, deadline_scale=1.2)
    p0 = np.zeros(PIPER_ACTION_DIM)
    p1 = np.ones(PIPER_ACTION_DIM) * 10.0
    p2 = np.ones(PIPER_ACTION_DIM) * 20.0

    stitcher.set_target(prev=None, target=p0, next_target=p1, period=0.1, target_time=0.0, now=0.0)
    assert np.allclose(stitcher.sample(0.0), p0)

    stitcher.set_target(prev=p0, target=p1, next_target=p2, period=0.1, target_time=0.1, now=0.1)
    mid = stitcher.sample(0.16)
    assert np.all((mid > 0.0) & (mid < 10.0))

    stitcher.reset()
    assert stitcher.sample(0.2) is None


def test_piper_safe_reset_opens_gripper_before_joint_move(monkeypatch):
    calls: list[tuple[str, tuple]] = []

    class _FakePiperSDK:
        def MotionCtrl_2(self, *args):
            calls.append(("MotionCtrl_2", args))

        def JointCtrl(self, *args):
            calls.append(("JointCtrl", args))

        def GripperCtrl(self, *args):
            calls.append(("GripperCtrl", args))

    monkeypatch.setattr("cover_real.robots.piper_robot.time.sleep", lambda _s: None)
    robot = PiperRobot(gripper_mode="direct", idle_gripper_deg=101.4)
    robot._piper = _FakePiperSDK()
    robot._connected = True

    robot.safe_reset_pose(open_gripper_first=True, duration=0.1)
    op_names = [c[0] for c in calls]
    assert "GripperCtrl" in op_names and "JointCtrl" in op_names
    assert op_names.index("GripperCtrl") < op_names.index("JointCtrl")
    first_grip_call = calls[op_names.index("GripperCtrl")]
    assert first_grip_call[1][0] == int(101.4 * 1000)


def test_real_env_formatting_and_safety_clamping():
    robot = MockRobot(action_dim=PIPER_ACTION_DIM, init_state=np.zeros(PIPER_ACTION_DIM, dtype=np.float32))
    cams = {
        "main": MockCamera(width=640, height=480, fill_value=120),
        "wrist": MockCamera(width=640, height=480, fill_value=200),
    }
    joint_min = np.array([-20.0] * 6 + [0.0], dtype=np.float32)
    joint_max = np.array([20.0] * 6 + [105.0], dtype=np.float32)

    env = RealRobotEnv(
        robot=robot,
        cameras=cams,
        control_freq=100.0,
        max_step_delta_deg=5.0,
        joint_limits_deg=(joint_min, joint_max),
        center_crop_aspect=True,
    )
    env.connect()
    obs, info = env.safe_reset(open_gripper_first=True, move_to_init=True, duration=0.0)
    assert obs[MAIN_CAM_KEY].shape == (3, *IMAGE_SIZE)
    assert obs[WRIST_CAM_KEY].shape == (3, *IMAGE_SIZE)
    assert obs[STATE_KEY].shape == (PIPER_ACTION_DIM,)
    assert info["uint8_images"][MAIN_CAM_KEY].dtype == np.uint8

    raw_cmd = np.array([50.0] * 6 + [200.0], dtype=np.float32)
    next_obs, step_info = env.step(raw_cmd, skip_sleep=True)
    executed = step_info["executed_action"]
    assert np.allclose(executed[:6], 5.0)
    assert np.isclose(executed[6], 105.0)
    assert np.allclose(next_obs[STATE_KEY].numpy(), executed)
    env.disconnect()


def test_residual_wrapper_records_executed_clamped_action_with_diffusion():
    robot = MockRobot(action_dim=PIPER_ACTION_DIM, init_state=np.zeros(PIPER_ACTION_DIM, dtype=np.float32))
    cams = {
        "main": MockCamera(width=320, height=240, fill_value=50),
        "wrist": MockCamera(width=320, height=240, fill_value=80),
    }
    joint_min = np.array([-90.0] * 6 + [0.0], dtype=np.float32)
    joint_max = np.array([90.0] * 6 + [105.0], dtype=np.float32)
    env = RealRobotEnv(
        robot=robot,
        cameras=cams,
        control_freq=100.0,
        max_step_delta_deg=2.0,
        joint_limits_deg=(joint_min, joint_max),
    )
    env.connect()

    stats = {
        STATE_KEY: {"min": [-50.0] * 7, "max": [50.0] * 7, "mean": [0.0] * 7, "std": [10.0] * 7},
        "action": {"min": [-50.0] * 7, "max": [50.0] * 7, "mean": [0.0] * 7, "std": [10.0] * 7},
        MAIN_CAM_KEY: IMAGENET_STATS,
        WRIST_CAM_KEY: IMAGENET_STATS,
    }
    cfg = DiffusionConfig(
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
    base_policy = DiffusionPolicy(cfg, stats)
    scaler = ActionScaler.from_dataset_stats(stats["action"], action_scale=0.1)
    stdizer = StateStandardizer.from_dataset_stats(stats[STATE_KEY])

    wrapped = ResidualEnvWrapper(
        env=env,
        base_policy=base_policy,
        action_scaler=scaler,
        state_standardizer=stdizer,
        device="cpu",
    )
    aug_obs, _ = wrapped.safe_reset(open_gripper_first=True, move_to_init=False)
    assert BASE_ACTION_KEY in aug_obs
    assert aug_obs[BASE_ACTION_KEY].shape == (PIPER_ACTION_DIM,)

    res_act = torch.full((PIPER_ACTION_DIM,), 0.5, dtype=torch.float32)
    next_aug_obs, step_info = wrapped.step(res_act, skip_sleep=True)
    expected_scaled = scaler.scale(torch.from_numpy(step_info["executed_action"]))
    assert torch.allclose(step_info["scaled_action"], expected_scaled, atol=1e-5)
    assert next_aug_obs[BASE_ACTION_KEY].shape == (PIPER_ACTION_DIM,)
    wrapped.close()
