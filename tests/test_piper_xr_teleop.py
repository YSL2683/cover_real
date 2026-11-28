from __future__ import annotations

import math
import sys
import types
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

import numpy as np

from cover_real.teleop import create_teleop
from cover_real.teleop.piper_xr import (
    DEFAULT_PIPER_URDF_PATH,
    R_HEADSET_TO_WORLD,
    OneEuroFilter,
    PiperXRTeleop,
    apply_delta_pose,
    quat_diff_as_angle_axis,
    quat_from_matrix,
    quat_to_matrix,
)


def test_piper_kinematics_urdf_valid_and_mesh_free():
    assert DEFAULT_PIPER_URDF_PATH.exists()
    root = ET.parse(DEFAULT_PIPER_URDF_PATH).getroot()
    assert root.attrib["name"] == "piper"
    assert len(root.findall(".//mesh")) == 0
    rev_joints = [j.attrib["name"] for j in root.findall("joint") if j.attrib.get("type") == "revolute"]
    assert rev_joints == ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]


def test_xr_quaternion_and_pose_delta_geometry():
    # 90 deg rotation around Z axis
    half = math.pi / 4.0
    R_z90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    q_z90 = quat_from_matrix(R_z90)  # [w, x, y, z]
    assert np.allclose(q_z90, [math.cos(half), 0.0, 0.0, math.sin(half)], atol=1e-6)
    assert np.allclose(quat_to_matrix(q_z90)[:3, :3], R_z90, atol=1e-6)

    q_id = np.array([1.0, 0.0, 0.0, 0.0])
    aa = quat_diff_as_angle_axis(q_id, q_z90)
    assert np.allclose(aa, [0.0, 0.0, math.pi / 2.0], atol=1e-6)

    tgt_pos, tgt_quat = apply_delta_pose(
        np.array([0.3, 0.0, 0.2]),
        q_id,
        np.array([0.05, -0.02, 0.01]),
        aa,
    )
    assert np.allclose(tgt_pos, [0.35, -0.02, 0.21], atol=1e-6)
    assert np.allclose(quat_to_matrix(tgt_quat)[:3, :3], R_z90, atol=1e-6)

    # OneEuroFilter converges smoothly toward target
    f = OneEuroFilter(dim=3, rate=30.0, min_cutoff=1.0, beta=0.01, d_cutoff=1.0)
    v0 = f.filter([0.0, 0.0, 0.0])
    assert np.allclose(v0, [0.0, 0.0, 0.0])
    v1 = f.filter([1.0, 0.0, 0.0])
    assert 0.0 < v1[0] < 1.0


class _FakeTask:
    def __init__(self, T=None):
        self.T_world_frame = T.copy() if T is not None else np.eye(4)
        self.target_world = np.zeros(3)
        self.joints = {}

    def configure(self, *_args):
        pass

    def set_joints(self, joints):
        self.joints = dict(joints)


class _FakePlacoRobot:
    def __init__(self, urdf_path, *_args):
        self.urdf_path = urdf_path
        self.state = types.SimpleNamespace(q=np.zeros(15, dtype=np.float64))
        self.model = types.SimpleNamespace(
            names=["universe", "f1", "f2", "f3", "f4", "f5", "f6"]
            + [f"joint{i}" for i in range(1, 9)]
        )
        self.ee_T = np.eye(4, dtype=np.float64)
        self.ee_T[:3, 3] = [0.25, 0.0, 0.30]

    def update_kinematics(self):
        pass

    def get_T_world_frame(self, _link_name: str) -> np.ndarray:
        return self.ee_T.copy()


class _FakePlacoSolver:
    def __init__(self, robot: _FakePlacoRobot):
        self.robot = robot
        self.dt = 0.02
        self.ee_task: _FakeTask | None = None

    def mask_fbase(self, _flag: bool):
        pass

    def add_frame_task(self, _link_name: str, T: np.ndarray) -> _FakeTask:
        self.ee_task = _FakeTask(T)
        return self.ee_task

    def add_manipulability_task(self, *_args) -> _FakeTask:
        return _FakeTask()

    def add_joints_task(self) -> _FakeTask:
        return _FakeTask()

    def add_position_task(self, _link: str, xyz: np.ndarray) -> _FakeTask:
        t = _FakeTask()
        t.target_world = xyz.copy()
        return t

    def add_kinetic_energy_regularization_task(self, _w: float):
        pass

    def solve(self, _flag: bool):
        # Move joint1 proportional to world X displacement for deterministic verification
        dx = self.ee_task.T_world_frame[0, 3] - 0.25
        self.robot.state.q[7] = dx  # radians


class _FakeXRT:
    def __init__(self):
        self.grip = 0.0
        self.trigger = 0.0
        # [x, y, z, qx, qy, qz, qw]
        self.pose = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
        self.axis = [0.0, 0.0]
        self.y_btn = False
        self.closed = False

    def init(self):
        pass

    def close(self):
        self.closed = True

    def get_right_grip(self):
        return self.grip

    def get_left_grip(self):
        return self.grip

    def get_right_trigger(self):
        return self.trigger

    def get_left_trigger(self):
        return self.trigger

    def get_right_controller_pose(self):
        return list(self.pose)

    def get_left_controller_pose(self):
        return list(self.pose)

    def get_right_axis(self):
        return list(self.axis)

    def get_left_axis(self):
        return list(self.axis)

    def get_Y_button(self):
        return self.y_btn

    def num_motion_data_available(self):
        return 0


def test_single_arm_piper_xr_teleop_clutch_deadzone_closed_loop_and_vr_buttons():
    fake_xrt = _FakeXRT()
    fake_placo = types.SimpleNamespace(
        RobotWrapper=_FakePlacoRobot,
        KinematicsSolver=_FakePlacoSolver,
        Flags=types.SimpleNamespace(ignore_collisions=1),
    )

    with patch.dict(sys.modules, {"xrobotoolkit_sdk": fake_xrt, "placo": fake_placo}):
        teleop = create_teleop(
            {
                "type": "piper_xr",
                "hand": "right",
                "gripper_open_pos": 101.4,
                "gripper_close_pos": 0.0,
                "gripper_trigger_deadzone": 0.1,
            }
        )
        assert isinstance(teleop, PiperXRTeleop)
        assert not teleop.is_connected()
        teleop.connect()
        assert teleop.is_connected()

        # 1) Clutch disengaged (grip=0.0 <= 0.9) + trigger inside deadzone (0.05 < 0.1)
        fake_xrt.grip = 0.0
        fake_xrt.trigger = 0.05
        cur_state = np.array([10.0, 20.0, -30.0, 5.0, 15.0, -5.0, 80.0], dtype=np.float32)
        act0 = teleop.get_action(current_state=cur_state)
        assert act0.shape == (7,)
        # Holds current physical arm joints when unclutched, gripper fully open (101.4)
        assert np.allclose(act0[:6], cur_state[:6], atol=1e-4)
        assert np.isclose(act0[6], 101.4)

        # 2) Engage clutch (grip=0.95): first frame anchors reference with zero delta
        fake_xrt.grip = 0.95
        fake_xrt.trigger = 0.5
        fake_xrt.pose = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
        act1 = teleop.get_action(current_state=cur_state)
        assert np.isclose(act1[0], 0.0, atol=1e-4)  # solver q[7] = dx = 0
        assert np.isclose(act1[6], 50.7, atol=1e-4)

        # 3) Move Pico controller along headset -Z (0, 0, -0.2) -> R_HEADSET_TO_WORLD maps -Z to +X (+0.2m)!
        assert np.allclose(R_HEADSET_TO_WORLD @ np.array([0.0, 0.0, -0.2]), [0.2, 0.0, 0.0])
        fake_xrt.pose = [0.0, 0.0, -0.2, 0.0, 0.0, 0.0, 1.0]
        act2 = teleop.get_action()
        assert act2[0] > 0.5  # Positive world X displacement solved into positive joint1 degrees
        status = teleop.get_status()
        assert status["connected"] is True
        assert status["clutch_engaged"] is True
        assert status["hand"] == "right"
        assert status["grip"] == 0.95
        assert status["trigger"] == 0.5

        # 4) VR Controller episode recording buttons (rising-edge detection)
        assert teleop.poll_event(recording=False) is None
        fake_xrt.axis = [0.9, 0.0]  # Stick right -> start ('c') when idle
        assert teleop.poll_event(recording=False) == "c"
        assert teleop.poll_event(recording=True) is None  # Held stick does not re-trigger!

        fake_xrt.axis = [0.0, 0.0]
        assert teleop.poll_event(recording=True) is None
        fake_xrt.axis = [0.9, 0.0]  # Stick right again -> save ('s') when recording!
        assert teleop.poll_event(recording=True) == "s"

        fake_xrt.axis = [-0.9, 0.0]  # Stick left -> discard ('x') when recording!
        assert teleop.poll_event(recording=True) == "x"

        fake_xrt.axis = [0.0, 0.0]
        fake_xrt.y_btn = True  # Y button -> quit ('q')
        assert teleop.poll_event(recording=False) == "q"

        teleop.disconnect()
        assert fake_xrt.closed is True
