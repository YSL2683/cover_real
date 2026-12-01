from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from cover_real.robots.piper_robot import PiperRobot
from cover_real.teleop.base_teleop import BaseTeleop

DEFAULT_PIPER_URDF_PATH = Path(__file__).resolve().parents[1] / "assets" / "piper_kinematics.urdf"

R_HEADSET_TO_WORLD = np.array(
    [
        [0.0, 0.0, -1.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)


def quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product of two quaternions in (w, x, y, z) order."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def quat_inverse(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    norm_sq = float(np.dot(q, q))
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64) / max(norm_sq, 1e-12)


def quat_from_matrix(M: np.ndarray) -> np.ndarray:
    """Convert 3x3 or 4x4 rotation matrix to unit quaternion (w, x, y, z)."""
    R = np.asarray(M, dtype=np.float64)[:3, :3]
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        q = np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        q = np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s])
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        q = np.array([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s])
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        q = np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s])
    q = q / max(np.linalg.norm(q), 1e-12)
    return q if q[0] >= 0.0 else -q


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    """Convert quaternion (w, x, y, z) to 4x4 homogeneous transform matrix."""
    q = np.asarray(q, dtype=np.float64)
    q = q / max(np.linalg.norm(q), 1e-12)
    w, x, y, z = q
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )
    return T


def quat_to_rotvec(q: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Convert quaternion (w, x, y, z) to canonical angle-axis vector [ax*angle, ay*angle, az*angle]."""
    q = np.asarray(q, dtype=np.float64).copy()
    q = q / max(np.linalg.norm(q), 1e-12)
    if q[0] < 0.0:
        q = -q
    vec = q[1:]
    sin_half = float(np.linalg.norm(vec))
    if sin_half < eps:
        return np.zeros(3, dtype=np.float64)
    angle = 2.0 * math.atan2(sin_half, float(np.clip(q[0], -1.0, 1.0)))
    return (vec / sin_half) * angle


def rotvec_to_quat(rotvec: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Convert angle-axis vector to unit quaternion (w, x, y, z)."""
    rv = np.asarray(rotvec, dtype=np.float64)
    angle = float(np.linalg.norm(rv))
    if angle < eps:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    half = 0.5 * angle
    axis = rv / angle
    return np.array([math.cos(half), *(axis * math.sin(half))], dtype=np.float64)


def quat_diff_as_angle_axis(q1: np.ndarray, q2: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Rotation from q1 to q2 (w, x, y, z) as world-frame angle-axis vector: q2 = DeltaQ * q1."""
    delta_q = quat_multiply(np.asarray(q2, dtype=np.float64), quat_inverse(q1))
    return quat_to_rotvec(delta_q, eps=eps)


def apply_delta_pose(
    source_pos: np.ndarray,
    source_quat: np.ndarray,
    delta_pos: np.ndarray,
    delta_rot: np.ndarray,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    target_pos = np.asarray(source_pos, dtype=np.float64) + np.asarray(delta_pos, dtype=np.float64)
    rot_delta_quat = rotvec_to_quat(delta_rot, eps=eps)
    target_quat = quat_multiply(rot_delta_quat, np.asarray(source_quat, dtype=np.float64))
    return target_pos, target_quat


class OneEuroFilter:
    """1-Euro low-latency adaptive filter matching manipulation_pipeline's BiPiperXRTeleop."""

    def __init__(self, dim: int, rate: float, min_cutoff: float = 1.0, beta: float = 0.01, d_cutoff: float = 1.0):
        self.rate = float(rate)
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.x_prev: np.ndarray | None = None
        self.dx_prev = np.zeros(dim, dtype=np.float64)

    def _alpha(self, cutoff: float) -> float:
        te = 1.0 / self.rate
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / te)

    def filter(self, x: np.ndarray | list[float]) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        if self.x_prev is None:
            self.x_prev = arr.copy()
            return arr.copy()
        a_d = self._alpha(self.d_cutoff)
        dx = (arr - self.x_prev) * self.rate
        dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        alpha = np.array([self._alpha(float(c)) for c in cutoff], dtype=np.float64)
        x_hat = alpha * arr + (1.0 - alpha) * self.x_prev
        self.x_prev = x_hat.copy()
        self.dx_prev = dx_hat.copy()
        return x_hat


class PiperXRTeleop(BaseTeleop):
    """Single-arm AgileX PiPER Pico VR teleoperator (xrobotoolkit_sdk + Placo 6-DoF IK, 7D degrees).

    Ported from SEOULTECH-MoAI-Lab/manipulation_pipeline (`BiPiperXRTeleop` + `XrIKController`)
    adapted cleanly for single-arm PiPER data collection and HIL intervention.
    """

    def __init__(
        self,
        hand: str = "right",
        urdf_path: str | Path = DEFAULT_PIPER_URDF_PATH,
        ee_link_name: str = "link6",
        dt: float = 1.0 / 30.0,
        joints_init_deg: list[float] | None = None,
        position_scale: float = 1.0,
        rotation_scale: float = 1.0,
        clutch_threshold: float = 0.9,
        euro_min_cutoff: float = 1.0,
        euro_beta: float = 0.01,
        euro_d_cutoff: float = 1.0,
        gripper_open_pos: float = 101.4,
        gripper_close_pos: float = 0.0,
        gripper_trigger_deadzone: float = 0.1,
        motion_tracker_serial: str | None = None,
        motion_tracker_link: str = "link3",
        R_headset_world: list[float] | None = None,
        enable_vr_buttons: bool = True,
    ):
        if hand not in ("left", "right"):
            raise ValueError(f"hand must be 'left' or 'right', got {hand!r}")
        self.hand = hand
        self.urdf_path = str(urdf_path)
        self.ee_link_name = ee_link_name
        self.dt = float(dt)
        self.joints_init_rad = np.radians(joints_init_deg or PiperRobot.EVAL_INIT_JOINT_DEG)
        self.position_scale = float(position_scale)
        self.rotation_scale = float(rotation_scale)
        self.clutch_threshold = float(clutch_threshold)
        self.euro_min_cutoff = float(euro_min_cutoff)
        self.euro_beta = float(euro_beta)
        self.euro_d_cutoff = float(euro_d_cutoff)
        self.gripper_open_pos = float(gripper_open_pos)
        self.gripper_close_pos = float(gripper_close_pos)
        self.gripper_trigger_deadzone = float(gripper_trigger_deadzone)
        self.motion_tracker_serial = motion_tracker_serial or None
        self.motion_tracker_link = motion_tracker_link
        self.R_headset_world = (
            np.asarray(R_headset_world, dtype=np.float64).reshape(3, 3)
            if R_headset_world is not None
            else R_HEADSET_TO_WORLD.copy()
        )
        self._R_quat = quat_from_matrix(self.R_headset_world)
        self._R_quat_conj = quat_inverse(self._R_quat)
        self.enable_vr_buttons = bool(enable_vr_buttons)

        self._xrt = None
        self._robot = None
        self._solver = None
        self._ee_task = None
        self._tracker_task = None

        self._ref_ctrl_xyz: np.ndarray | None = None
        self._ref_ctrl_quat: np.ndarray | None = None
        self._ref_ee_xyz: np.ndarray | None = None
        self._ref_ee_quat: np.ndarray | None = None
        self._ref_tracker_xyz: np.ndarray | None = None
        self._ref_robot_link_xyz: np.ndarray | None = None
        self._pos_filter: OneEuroFilter | None = None
        self._rot_filter: OneEuroFilter | None = None
        self._btn_prev: dict[str, bool] = {}
        self._last_grip: float = 0.0
        self._last_trig: float = 0.0
        self._clutch_engaged: bool = False

    def _reset_filters(self) -> None:
        rate = 1.0 / max(self.dt, 1e-4)
        self._pos_filter = OneEuroFilter(3, rate, self.euro_min_cutoff, self.euro_beta, self.euro_d_cutoff)
        self._rot_filter = OneEuroFilter(3, rate, self.euro_min_cutoff, self.euro_beta, self.euro_d_cutoff)

    def reset_reference(self) -> None:
        self._ref_ctrl_xyz = None
        self._ref_ctrl_quat = None
        self._ref_tracker_xyz = None
        self._ref_robot_link_xyz = None

    def connect(self) -> None:
        import placo
        import xrobotoolkit_sdk as xrt

        xrt.init()
        self._xrt = xrt

        self._robot = placo.RobotWrapper(self.urdf_path, placo.Flags.ignore_collisions)
        self._solver = placo.KinematicsSolver(self._robot)
        self._solver.dt = self.dt
        self._solver.mask_fbase(True)

        self._robot.state.q[:7] = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        self._robot.state.q[7:13] = self.joints_init_rad[:6]
        self._robot.update_kinematics()

        ee_T = self._robot.get_T_world_frame(self.ee_link_name)
        self._ref_ee_xyz = ee_T[:3, 3].copy()
        self._ref_ee_quat = quat_from_matrix(ee_T)

        self._ee_task = self._solver.add_frame_task(self.ee_link_name, ee_T)
        self._ee_task.configure("ee", "soft", 1.0)

        manip = self._solver.add_manipulability_task(self.ee_link_name, "both", 1.0)
        manip.configure("manipulability", "soft", 1e-2)

        joints_task = self._solver.add_joints_task()
        default_joints = {
            self._robot.model.names[7 + i]: float(self.joints_init_rad[i])
            for i in range(6)
            if 7 + i < len(self._robot.model.names)
        }
        joints_task.set_joints(default_joints)
        joints_task.configure("joints_regularization", "soft", 1e-3)

        if self.motion_tracker_serial:
            link_xyz = self._robot.get_T_world_frame(self.motion_tracker_link)[:3, 3]
            self._tracker_task = self._solver.add_position_task(self.motion_tracker_link, link_xyz)
            self._tracker_task.configure("tracker", "soft", 0.05)

        self._solver.add_kinetic_energy_regularization_task(1e-6)
        self._robot.update_kinematics()
        self.reset_reference()
        self._btn_prev.clear()

    def _read_tracker_pose(self) -> np.ndarray | None:
        if not self.motion_tracker_serial or self._xrt is None:
            return None
        try:
            if hasattr(self._xrt, "num_motion_data_available"):
                num = self._xrt.num_motion_data_available()
                if num > 0:
                    poses = self._xrt.get_motion_tracker_pose()
                    serials = self._xrt.get_motion_tracker_serial_numbers()
                    if self.motion_tracker_serial == "auto":
                        return np.asarray(poses[0], dtype=np.float64)
                    for i in range(num):
                        if serials[i] == self.motion_tracker_serial:
                            return np.asarray(poses[i], dtype=np.float64)
        except Exception:
            pass
        return None

    def get_action(self, current_state: np.ndarray | None = None) -> np.ndarray:
        if current_state is not None and len(current_state) >= 6:
            self._robot.state.q[7:13] = np.radians(current_state[:6])
            self._robot.update_kinematics()

        is_left = self.hand == "left"
        grip_val = float(self._xrt.get_left_grip() if is_left else self._xrt.get_right_grip())
        self._last_grip = grip_val
        self._clutch_engaged = grip_val > self.clutch_threshold
        if self._clutch_engaged:
            xr_pose = (
                self._xrt.get_left_controller_pose()
                if is_left
                else self._xrt.get_right_controller_pose()
            )
            ctrl_xyz = self.R_headset_world @ np.asarray(xr_pose[:3], dtype=np.float64)
            raw_quat = np.array([xr_pose[6], xr_pose[3], xr_pose[4], xr_pose[5]], dtype=np.float64)
            ctrl_quat = quat_multiply(quat_multiply(self._R_quat, raw_quat), self._R_quat_conj)
            rot_vec = quat_to_rotvec(ctrl_quat)
            tracker_pose = self._read_tracker_pose()

            if self._ref_ctrl_xyz is None:
                self._reset_filters()
                self._pos_filter.filter(ctrl_xyz)
                self._rot_filter.filter(rot_vec)

                self._ref_ctrl_xyz = ctrl_xyz.copy()
                self._ref_ctrl_quat = ctrl_quat.copy()
                ee_T = self._robot.get_T_world_frame(self.ee_link_name)
                self._ref_ee_xyz = ee_T[:3, 3].copy()
                self._ref_ee_quat = quat_from_matrix(ee_T)

                if self._tracker_task is not None and tracker_pose is not None:
                    self._ref_tracker_xyz = (self.R_headset_world @ tracker_pose[:3]).copy()
                    self._ref_robot_link_xyz = self._robot.get_T_world_frame(self.motion_tracker_link)[:3, 3].copy()

                delta_xyz = np.zeros(3, dtype=np.float64)
                delta_rot = np.zeros(3, dtype=np.float64)
            else:
                filt_pos = self._pos_filter.filter(ctrl_xyz)
                filt_rotvec = self._rot_filter.filter(rot_vec)
                filt_quat = rotvec_to_quat(filt_rotvec)
                delta_xyz = (filt_pos - self._ref_ctrl_xyz) * self.position_scale
                delta_rot = quat_diff_as_angle_axis(self._ref_ctrl_quat, filt_quat) * self.rotation_scale

            target_xyz, target_quat = apply_delta_pose(self._ref_ee_xyz, self._ref_ee_quat, delta_xyz, delta_rot)
            target_T = quat_to_matrix(target_quat)
            target_T[:3, 3] = target_xyz
            self._ee_task.T_world_frame = target_T

            if self._tracker_task is not None and tracker_pose is not None:
                trk_xyz = self.R_headset_world @ tracker_pose[:3]
                if self._ref_tracker_xyz is None:
                    self._ref_tracker_xyz = trk_xyz.copy()
                    self._ref_robot_link_xyz = self._robot.get_T_world_frame(self.motion_tracker_link)[:3, 3].copy()
                self._tracker_task.target_world = (
                    self._ref_robot_link_xyz + (trk_xyz - self._ref_tracker_xyz) * self.position_scale
                )

            self._solver.solve(True)
            self._robot.update_kinematics()
        else:
            self.reset_reference()

        joints_deg = np.degrees(self._robot.state.q[7:13])

        raw_trig = float(self._xrt.get_left_trigger() if is_left else self._xrt.get_right_trigger())
        self._last_trig = raw_trig
        trig = 0.0 if raw_trig < self.gripper_trigger_deadzone else min(raw_trig, 1.0)
        gripper_deg = self.gripper_open_pos + trig * (self.gripper_close_pos - self.gripper_open_pos)
        return np.array([*joints_deg, gripper_deg], dtype=np.float32)

    def is_connected(self) -> bool:
        return self._xrt is not None

    def get_status(self) -> dict[str, Any]:
        return {
            "connected": self.is_connected(),
            "type": "piper_xr",
            "hand": self.hand,
            "clutch_engaged": self._clutch_engaged,
            "grip": self._last_grip,
            "trigger": self._last_trig,
        }

    def poll_event(self, *, recording: bool = False) -> str | None:
        """Map Pico VR controller inputs to demo recording events (matches manipulation_pipeline):
        - Right thumbstick right (`> 0.8`): start ('c') when idle, save ('s') when recording
        - Right thumbstick left (`< -0.8`): discard ('x') when recording
        - Y button: quit ('q')
        """
        if not self.enable_vr_buttons or self._xrt is None:
            return None
        try:
            axis = self._xrt.get_right_axis()
            stick_r = float(axis[0]) > 0.8
            stick_l = float(axis[0]) < -0.8
            y_down = bool(self._xrt.get_Y_button())
        except Exception:
            return None

        cur = {"r": stick_r, "l": stick_l, "y": y_down}
        prev = self._btn_prev
        self._btn_prev = cur

        if y_down and not prev.get("y", False):
            return "q"
        if stick_r and not prev.get("r", False):
            return "s" if recording else "c"
        if stick_l and not prev.get("l", False) and recording:
            return "x"
        return None

    def disconnect(self) -> None:
        if self._xrt is not None and hasattr(self._xrt, "close"):
            try:
                self._xrt.close()
            except Exception:
                pass
        self._xrt = None
        self._clutch_engaged = False
        self._last_grip = 0.0
        self._last_trig = 0.0
