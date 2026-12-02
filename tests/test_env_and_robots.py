from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import numpy as np
import torch

from cover_real.cameras.mock_camera import MockCamera
from cover_real.constants import BASE_ACTION_KEY, IMAGE_SIZE, MAIN_CAM_KEY, PIPER_ACTION_DIM, STATE_KEY, WRIST_CAM_KEY
from cover_real.data.episode_dataset import IMAGENET_STATS
from cover_real.envs.real_env import RealRobotEnv
from cover_real.envs.residual_wrapper import ResidualEnvWrapper
from cover_real.policies.diffusion import DiffusionConfig, DiffusionPolicy
from cover_real.rl.normalization import ActionScaler, StateStandardizer
from cover_real.robots.kinematics import PiperKinematics, WorkspaceBounds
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


def test_piper_kinematics_matches_urdf_reference_poses():
    kin = PiperKinematics()
    refs = {
        "zero": ([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0561, 0.0, 0.2132], [0.1914, 0.0, 0.2250]),
        "eval_init": ([-3.98, 13.53, -20.23, 4.90, 38.22, -6.48], [0.0571, 0.0009, 0.2584], [0.1787, -0.0004, 0.1981]),
        "joints_init": ([-0.51, 0.49, 1.60, 3.96, 4.83, -8.33], [0.0582, 0.0, 0.1956], [0.1939, -0.0004, 0.1910]),
        "reach_down": ([0.0, 90.0, -70.0, 0.0, 50.0, 0.0], [0.3249, 0.0, 0.2792], [0.3822, 0.0, 0.1562]),
    }
    for _name, (deg, exp_link6, exp_tip) in refs.items():
        fk = kin.forward_kinematics(deg)
        assert np.allclose(fk["link6"], exp_link6, atol=1e-3)
        assert np.allclose(fk["tip"], exp_tip, atol=1e-3)


def test_workspace_bounds_z_min_clamps_and_allows_recovery():
    kin = PiperKinematics()
    # Start near valid reach-forward pose above z_min=0.18
    safe_start = np.array([0.0, 80.0, -70.0, 0.0, 45.0, 0.0, 101.4], dtype=np.float32)
    assert kin.forward_kinematics(safe_start)["tip"][2] > 0.18

    robot = MockRobot(action_dim=PIPER_ACTION_DIM, init_state=safe_start)
    cams = {"main": MockCamera(), "wrist": MockCamera()}
    ws = WorkspaceBounds(z_min=0.18, x_max=0.50, check_wrist_link=True)
    env = RealRobotEnv(
        robot=robot,
        cameras=cams,
        control_freq=100.0,
        max_step_delta_deg=30.0,
        workspace_bounds=ws,
    )
    env.connect()

    # Command dipping below z_min=0.18 (reach_down tip z = 0.1562m < 0.18m): must be clamped while preserving gripper=50
    dip_cmd = np.array([0.0, 90.0, -70.0, 0.0, 50.0, 0.0, 50.0], dtype=np.float32)
    _, step_info = env.step(dip_cmd, skip_sleep=True)
    assert step_info["workspace_clamped"] is True
    assert "z=" in (step_info["workspace_violation"] or "")
    executed = step_info["executed_action"]
    assert np.isclose(executed[6], 50.0)
    assert kin.forward_kinematics(executed)["tip"][2] >= 0.18 - 1e-3

    # If arm somehow starts outside bounds (z < 0.18), diving deeper is held, while moving back up recovers cleanly
    robot._state = np.array([0.0, 90.0, -70.0, 0.0, 50.0, 0.0, 50.0], dtype=np.float32)
    deeper_cmd = np.array([0.0, 98.0, -68.0, 0.0, 55.0, 0.0, 50.0], dtype=np.float32)
    _, hold_info = env.step(deeper_cmd, skip_sleep=True)
    assert hold_info["workspace_clamped"] is True
    assert np.allclose(hold_info["executed_action"][:6], [0.0, 90.0, -70.0, 0.0, 50.0, 0.0])

    _, rec_info = env.step(safe_start, skip_sleep=True)
    assert rec_info["workspace_clamped"] is False
    assert np.allclose(rec_info["executed_action"], safe_start)
    env.disconnect()


class _FakeWatchdogPiperSDK:
    def __init__(self):
        self.calls: list[tuple[str, tuple]] = []
        self.can_ts = 100.0
        self.connected = True
        self.fault_motor2_collision = False
        self.joints_raw = [0, 0, 0, 0, 0, 0]

    def ConnectPort(self):
        pass

    def DisconnectPort(self):
        pass

    def EnableArm(self, motor):
        self.calls.append(("EnableArm", (motor,)))

    def DisableArm(self, motor):
        self.calls.append(("DisableArm", (motor,)))

    def SetSDKJointLimitParam(self, *args):
        pass

    def EmergencyStop(self, code):
        self.calls.append(("EmergencyStop", (code,)))

    def MotionCtrl_2(self, *args):
        self.calls.append(("MotionCtrl_2", args))

    def JointCtrl(self, *args):
        self.calls.append(("JointCtrl", args))

    def GripperCtrl(self, *args):
        self.calls.append(("GripperCtrl", args))

    def get_connect_status(self):
        return self.connected

    def GetArmJointMsgs(self):
        js = SimpleNamespace(
            joint_1=self.joints_raw[0],
            joint_2=self.joints_raw[1],
            joint_3=self.joints_raw[2],
            joint_4=self.joints_raw[3],
            joint_5=self.joints_raw[4],
            joint_6=self.joints_raw[5],
        )
        return SimpleNamespace(time_stamp=self.can_ts, Hz=200.0, joint_state=js)

    def GetArmGripperMsgs(self):
        return SimpleNamespace(gripper_state=SimpleNamespace(grippers_angle=101400))

    def GetArmLowSpdInfoMsgs(self):
        motors = {}
        for i in range(1, 7):
            motors[f"motor_{i}"] = SimpleNamespace(
                foc_status=SimpleNamespace(
                    driver_enable_status=True,
                    collision_status=(i == 2 and self.fault_motor2_collision),
                    stall_status=False,
                    driver_overcurrent=False,
                    driver_overheating=False,
                    motor_overheating=False,
                    driver_error_status=False,
                    voltage_too_low=False,
                )
            )
        return SimpleNamespace(**motors)


def test_piper_hardware_estop_interrupts_reset_and_resumes():
    sdk = _FakeWatchdogPiperSDK()
    robot = PiperRobot(use_interpolation=False, joints_init=None, gripper_mode="direct")
    robot._piper = sdk
    robot._connected = True
    robot._last_can_update_mono = time.monotonic()

    t = threading.Thread(target=robot.safe_reset_pose, kwargs={"open_gripper_first": False, "duration": 4.0}, daemon=True)
    t.start()
    time.sleep(0.08)
    t0 = time.monotonic()
    robot.emergency_stop()
    t.join(timeout=0.5)
    elapsed = time.monotonic() - t0

    assert not t.is_alive()
    assert elapsed < 0.4
    assert ("EmergencyStop", (0x01,)) in sdk.calls
    assert robot.get_health()["estopped"] is True

    joint_cnt_before = sum(1 for name, _ in sdk.calls if name == "JointCtrl")
    robot.send_action(np.ones(7, dtype=np.float32))
    joint_cnt_after = sum(1 for name, _ in sdk.calls if name == "JointCtrl")
    assert joint_cnt_after == joint_cnt_before

    robot.resume_from_estop()
    assert ("EmergencyStop", (0x02,)) in sdk.calls
    assert ("EnableArm", (7,)) in sdk.calls
    assert ("MotionCtrl_2", (0x01, 0x01, 100, 0x00)) in sdk.calls
    assert robot.get_health()["estopped"] is False

    robot.send_action(np.ones(7, dtype=np.float32))
    assert sum(1 for name, _ in sdk.calls if name == "JointCtrl") == joint_cnt_before + 1


def test_sensor_and_can_watchdog_detection():
    sdk = _FakeWatchdogPiperSDK()
    robot = PiperRobot(use_interpolation=False, joints_init=None, gripper_mode="direct")
    robot._piper = sdk
    robot._connected = True

    cams = {"main": MockCamera(), "wrist": MockCamera()}
    for cam in cams.values():
        cam.connect()

    env = RealRobotEnv(
        robot=robot,
        cameras=cams,
        watchdog_cfg={"enabled": True, "max_camera_age_ms": 500.0, "max_can_age_ms": 40.0, "check_driver_faults": True},
    )

    sdk.can_ts = 101.0
    env.get_obs()
    healthy, reason = env.check_sensor_health()
    assert healthy is True and reason is None

    # Stale CAN timestamp (frozen while wall time advances past 40 ms)
    time.sleep(0.06)
    healthy, reason = env.check_sensor_health()
    assert healthy is False and "CAN feedback stale" in (reason or "")

    # Fresh CAN + driver collision fault
    sdk.can_ts = 102.0
    sdk.fault_motor2_collision = True
    healthy, reason = env.check_sensor_health()
    assert healthy is False and "motor_2.collision_status" in (reason or "")

    # Recover driver fault, stale main camera
    sdk.fault_motor2_collision = False
    sdk.can_ts = 103.0
    cams["main"].last_frame_ts = time.monotonic() - 1.0
    healthy, reason = env.check_sensor_health()
    assert healthy is False and "Camera 'main' stream stale" in (reason or "")
