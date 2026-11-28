from __future__ import annotations

from typing import Any
import numpy as np

from cover_real.constants import PIPER_ACTION_DIM
from cover_real.sim.box_cube_world import (
    BOX_CENTER,
    LID_HINGE_POS,
    SIM_IDLE_GRIPPER_DEG,
    MuJoCoBoxCubeWorld,
    get_or_create_sim_world,
)
from cover_real.teleop.base_teleop import BaseTeleop


class SimBoxCubeExpertTeleop(BaseTeleop):
    """Scripted Jacobian-IK expert for the 4-stage Box-Lid + Cube MuJoCo task:
    1. Open Box Lid (approach handle -> grasp -> sweep open ~105 deg -> release)
    2. Pick Cube (approach cube -> descend -> grasp -> lift)
    3. Place Cube in Box (move over cavity -> lower -> release -> lift)
    4. Close Box Lid (move behind open lid -> sweep forward & press down -> retract)
    """

    def __init__(
        self,
        world_id: str = "default",
        max_joint_step_deg: float = 8.0,
        action_noise_std_deg: float = 0.0,
        auto_save_on_complete: bool = False,
        seed: int | None = None,
    ):
        self.world_id = str(world_id)
        self.max_joint_step_deg = float(max_joint_step_deg)
        self.action_noise_std_deg = float(action_noise_std_deg)
        self.auto_save_on_complete = bool(auto_save_on_complete)
        self._rng = np.random.default_rng(seed)
        self._world: MuJoCoBoxCubeWorld | None = None
        self._connected = False
        self._waypoints: list[dict[str, Any]] = []
        self._wp_idx = 0
        self._hold_left = 0
        self._step_in_wp = 0
        self._done = False
        self._last_phase = "READY"

    def connect(self) -> None:
        self._world = get_or_create_sim_world(self.world_id)
        self._connected = True
        self.reset_reference()

    def disconnect(self) -> None:
        self._connected = False

    def is_connected(self) -> bool:
        return self._connected

    def reset_reference(self) -> None:
        if self._world is None:
            return
        handle_pos = self._world.get_lid_handle_world_pos()
        cube_pos = self._world.get_cube_world_pos()
        bx, by = float(BOX_CENTER[0]), float(BOX_CENTER[1])
        hx, hy, hz = float(handle_pos[0]), float(handle_pos[1]), float(handle_pos[2])
        cx, cy, cz = float(cube_pos[0]), float(cube_pos[1]), float(cube_pos[2])
        hinge_x, hinge_z = float(LID_HINGE_POS[0]), float(LID_HINGE_POS[2])

        # Compute handle arc points from closed to open (~106 deg) with gradual wrist tilt
        radius = abs(hx - hinge_x)
        h_z_off = hz - hinge_z
        arc_wps = []
        for ang in np.linspace(0.30, 1.85, 6):
            ax = hinge_x - radius * np.cos(ang) + h_z_off * np.sin(ang)
            az = hinge_z + radius * np.sin(ang) + h_z_off * np.cos(ang) + 0.005
            tilt = min(0.55, 0.35 * float(ang))
            z_axis = np.array([np.sin(tilt), 0.0, -np.cos(tilt)], dtype=np.float64)
            arc_wps.append(
                {
                    "label": "1_swing_lid_open",
                    "pos": np.array([ax, hy, az], dtype=np.float64),
                    "z_axis": z_axis,
                    "grip": 0.0,
                    "hold": 1,
                    "tol": 0.018,
                    "max_steps": 18,
                }
            )

        open_g = SIM_IDLE_GRIPPER_DEG
        close_g = 0.0
        down = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        transit_z = np.array([0.22, 0.0, -0.975], dtype=np.float64)
        transit_z /= np.linalg.norm(transit_z)

        self._waypoints = [
            # Stage 1: Open Box Lid
            {"label": "1_approach_lid_handle", "pos": np.array([hx, hy, hz + 0.060]), "z_axis": transit_z, "grip": open_g, "hold": 2, "tol": 0.012, "max_steps": 30},
            {"label": "1_descend_lid_handle", "pos": np.array([hx, hy, hz]), "z_axis": down, "grip": open_g, "hold": 2, "tol": 0.010, "max_steps": 25},
            {"label": "1_grasp_lid_handle", "pos": np.array([hx, hy, hz]), "z_axis": down, "grip": close_g, "hold": 6, "tol": 0.012, "max_steps": 15},
            *arc_wps,
            {"label": "1_release_lid_handle", "pos": arc_wps[-1]["pos"], "z_axis": arc_wps[-1]["z_axis"], "grip": open_g, "hold": 5, "tol": 0.018, "max_steps": 15},
            {"label": "1_retract_from_lid", "pos": np.array([bx - 0.03, hy, 0.195]), "z_axis": transit_z, "grip": open_g, "hold": 2, "tol": 0.018, "max_steps": 25},
            # Stage 2: Pick Cube
            {"label": "2_approach_cube", "pos": np.array([cx, cy, cz + 0.080]), "z_axis": down, "grip": open_g, "hold": 2, "tol": 0.012, "max_steps": 35},
            {"label": "2_descend_cube", "pos": np.array([cx, cy, cz]), "z_axis": down, "grip": open_g, "hold": 2, "tol": 0.011, "max_steps": 25},
            {"label": "2_grasp_cube", "pos": np.array([cx, cy, cz]), "z_axis": down, "grip": close_g, "hold": 8, "tol": 0.010, "max_steps": 15},
            {"label": "2_lift_cube", "pos": np.array([cx, cy, 0.145]), "z_axis": transit_z, "grip": close_g, "hold": 2, "tol": 0.015, "max_steps": 25},
            # Stage 3: Place Cube inside Box
            {"label": "3_move_above_box", "pos": np.array([bx - 0.004, by, 0.145]), "z_axis": transit_z, "grip": close_g, "hold": 2, "tol": 0.015, "max_steps": 30},
            {"label": "3_lower_into_box", "pos": np.array([bx - 0.004, by, 0.048]), "z_axis": down, "grip": close_g, "hold": 2, "tol": 0.012, "max_steps": 25},
            {"label": "3_release_cube", "pos": np.array([bx - 0.004, by, 0.048]), "z_axis": down, "grip": open_g, "hold": 6, "tol": 0.012, "max_steps": 15},
            {"label": "3_lift_out_box", "pos": np.array([bx - 0.004, by, 0.165]), "z_axis": transit_z, "grip": open_g, "hold": 2, "tol": 0.015, "max_steps": 25},
            # Stage 4: Close Box Lid (move behind open lid -> sweep horizontally forward -> press flat)
            {"label": "4_close_behind_lid", "pos": np.array([hinge_x + 0.045, by, 0.115]), "z_axis": np.array([0.15, 0.0, -0.98]), "grip": 15.0, "hold": 2, "tol": 0.018, "max_steps": 30},
            {"label": "4_push_lid_fwd_1", "pos": np.array([hinge_x + 0.008, by, 0.115]), "z_axis": np.array([0.10, 0.0, -0.99]), "grip": 15.0, "hold": 1, "tol": 0.020, "max_steps": 18},
            {"label": "4_push_lid_fwd_2", "pos": np.array([bx - 0.005, by, 0.105]), "z_axis": down, "grip": 15.0, "hold": 1, "tol": 0.020, "max_steps": 18},
            {"label": "4_press_lid_shut", "pos": np.array([bx - 0.012, by, 0.072]), "z_axis": down, "grip": 15.0, "hold": 8, "tol": 0.015, "max_steps": 22},
            {"label": "4_retract_home", "pos": np.array([bx - 0.01, 0.0, 0.180]), "z_axis": transit_z, "grip": open_g, "hold": 4, "tol": 0.020, "max_steps": 25},
        ]
        self._wp_idx = 0
        self._hold_left = self._waypoints[0]["hold"]
        self._step_in_wp = 0
        self._done = False
        self._last_phase = self._waypoints[0]["label"]

    def get_action(self, current_state: np.ndarray | None = None) -> np.ndarray:
        if self._world is None:
            raise RuntimeError("SimBoxCubeExpertTeleop is not connected.")
        cur = np.asarray(current_state, dtype=np.float32) if current_state is not None else self._world.get_joint_state_deg()

        if not self._waypoints:
            self.reset_reference()

        if self._wp_idx >= len(self._waypoints):
            self._done = True
            return cur.copy()

        wp = self._waypoints[self._wp_idx]
        self._last_phase = wp["label"]
        self._step_in_wp += 1
        tcp_pos, _ = self._world.get_tcp_pose()
        pos_dist = float(np.linalg.norm(wp["pos"] - tcp_pos))

        target_joints = self._world.solve_ik(wp["pos"], wp["z_axis"])
        delta = np.clip(target_joints - cur[:6], -self.max_joint_step_deg, self.max_joint_step_deg)
        cmd_joints = cur[:6] + delta

        if self.action_noise_std_deg > 0.0 and not self._done:
            cmd_joints = cmd_joints + self._rng.normal(0.0, self.action_noise_std_deg, size=6).astype(np.float32)

        reached = (pos_dist <= wp["tol"] and float(np.max(np.abs(target_joints - cur[:6]))) <= 5.0)
        timed_out = self._step_in_wp >= wp["max_steps"]
        if reached or timed_out:
            self._hold_left -= 1
            if self._hold_left <= 0 or timed_out:
                self._wp_idx += 1
                self._step_in_wp = 0
                if self._wp_idx < len(self._waypoints):
                    self._hold_left = self._waypoints[self._wp_idx]["hold"]
                else:
                    self._done = True

        cmd = np.empty(PIPER_ACTION_DIM, dtype=np.float32)
        cmd[:6] = cmd_joints
        cmd[6] = float(wp["grip"])
        return cmd

    def poll_event(self, *, recording: bool = False) -> str | None:
        if self.auto_save_on_complete and recording and self._done:
            return "s"
        return None

    def get_status(self) -> dict[str, Any]:
        task = self._world.get_task_metrics() if self._world is not None else {}
        return {
            "connected": self._connected,
            "type": "sim_expert",
            "phase": self._last_phase,
            "waypoint": f"{min(self._wp_idx, len(self._waypoints))}/{len(self._waypoints)}",
            "done": self._done,
            "clutch_engaged": self._connected,
            **task,
        }
