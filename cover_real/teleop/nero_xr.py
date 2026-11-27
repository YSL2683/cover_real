from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from cover_real.robots.nero_robot import GRIPPER_OPEN_DEG, NeroRobot
from cover_real.teleop.piper_leader import BaseTeleop

DEFAULT_URDF_PATH = Path(__file__).resolve().parents[1] / "assets" / "nero_kinematics.urdf"


class NeroXRTeleop(BaseTeleop):
    """Single-arm AgileX Nero XR teleoperator using xrobotoolkit_sdk + placo IK (8D degrees)."""

    def __init__(
        self,
        hand: str = "left",
        urdf_path: str | Path = DEFAULT_URDF_PATH,
        ee_link_name: str = "link7",
        dt: float = 1.0 / 30.0,
        joints_init_deg: list[float] | None = None,
        pos_scale: float = 1.0,
    ):
        if hand not in ("left", "right"):
            raise ValueError("hand must be 'left' or 'right'")
        self.hand = hand
        self.urdf_path = str(urdf_path)
        self.ee_link_name = ee_link_name
        self.dt = float(dt)
        self.pos_scale = float(pos_scale)
        self.joints_init_rad = np.radians(joints_init_deg or NeroRobot.DEFAULT_JOINTS_INIT)

        self._xrt = None
        self._robot = None
        self._solver = None
        self._ee_task = None
        self._ref_ctrl_pos: np.ndarray | None = None
        self._ref_ee_T: np.ndarray | None = None

    def connect(self) -> None:
        import placo
        import xrobotoolkit_sdk as xrt

        xrt.init()
        self._xrt = xrt

        self._robot = placo.RobotWrapper(self.urdf_path, placo.Flags.ignore_collisions)
        self._solver = placo.KinematicsSolver(self._robot)
        self._solver.dt = self.dt
        self._solver.mask_fbase(True)
        self._robot.state.q[:7] = np.array([0, 0, 0, 0, 0, 0, 1], dtype=np.float64)
        self._robot.state.q[7:14] = self.joints_init_rad
        self._robot.update_kinematics()

        ee_T = self._robot.get_T_world_frame(self.ee_link_name)
        self._ee_task = self._solver.add_frame_task(self.ee_link_name, ee_T)
        self._ee_task.configure("ee", "soft", 1.0)
        self._solver.add_kinetic_energy_regularization_task(1e-6)
        self._ref_ctrl_pos = None
        self._ref_ee_T = None

    def reset_reference(self) -> None:
        self._ref_ctrl_pos = None
        self._ref_ee_T = None

    def get_action(self, current_state: np.ndarray | None = None) -> np.ndarray:
        if current_state is not None and len(current_state) >= 7:
            self._robot.state.q[7:14] = np.radians(current_state[:7])
            self._robot.update_kinematics()

        pose = (
            self._xrt.get_left_controller_pose()
            if self.hand == "left"
            else self._xrt.get_right_controller_pose()
        )
        grip_trigger = (
            self._xrt.get_left_trigger() if self.hand == "left" else self._xrt.get_right_trigger()
        )
        clutch = (
            self._xrt.get_left_grip() > 0.5 if self.hand == "left" else self._xrt.get_right_grip() > 0.5
        )

        ctrl_pos = np.asarray(pose[:3], dtype=np.float64)
        if not clutch:
            self._ref_ctrl_pos = None
            joints_deg = np.degrees(self._robot.state.q[7:14])
        else:
            if self._ref_ctrl_pos is None:
                self._ref_ctrl_pos = ctrl_pos.copy()
                self._ref_ee_T = self._robot.get_T_world_frame(self.ee_link_name).copy()
            target_T = self._ref_ee_T.copy()
            target_T[:3, 3] = self._ref_ee_T[:3, 3] + (ctrl_pos - self._ref_ctrl_pos) * self.pos_scale
            self._ee_task.T_world_frame = target_T
            self._solver.solve(True)
            self._robot.update_kinematics()
            joints_deg = np.degrees(self._robot.state.q[7:14])

        gripper_deg = float((1.0 - np.clip(grip_trigger, 0.0, 1.0)) * GRIPPER_OPEN_DEG)
        return np.array([*joints_deg, gripper_deg], dtype=np.float32)

    def disconnect(self) -> None:
        if self._xrt is not None and hasattr(self._xrt, "close"):
            self._xrt.close()
        self._xrt = None
