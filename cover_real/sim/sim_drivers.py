from __future__ import annotations

import threading
import time
from typing import Any
import numpy as np

from cover_real.cameras.base_camera import BaseCamera
from cover_real.constants import PIPER_ACTION_DIM
from cover_real.robots.base_robot import BaseRobot
from cover_real.sim.box_cube_world import (
    SIM_EVAL_INIT_JOINTS_DEG,
    SIM_IDLE_GRIPPER_DEG,
    MuJoCoBoxCubeWorld,
    get_or_create_sim_world,
)


class SimPiperRobot(BaseRobot):
    """Simulated AgileX PiPER (7D degrees) backed by MuJoCo Box-Lid + Cube physics."""

    ACTION_DIM = PIPER_ACTION_DIM
    IDLE_GRIPPER_DEG = SIM_IDLE_GRIPPER_DEG

    def __init__(
        self,
        world_id: str = "default",
        control_freq: float = 20.0,
        cube_noise_xy: float = 0.015,
        seed: int | None = None,
    ):
        self.world_id = str(world_id)
        self.control_freq = float(control_freq)
        self.cube_noise_xy = float(cube_noise_xy)
        self.seed = seed
        self._world: MuJoCoBoxCubeWorld | None = None
        self._connected = False
        self.eval_init = list(SIM_EVAL_INIT_JOINTS_DEG)

    def connect(self) -> None:
        self._world = get_or_create_sim_world(
            self.world_id,
            cube_noise_xy=self.cube_noise_xy,
            seed=self.seed,
        )
        self._connected = True

    def disconnect(self) -> None:
        self._connected = False

    def get_state(self) -> np.ndarray:
        if self._world is None:
            raise RuntimeError("SimPiperRobot is not connected.")
        return self._world.get_joint_state_deg()

    def send_action(self, action: np.ndarray, next_action: np.ndarray | None = None) -> None:
        del next_action
        if self._world is None:
            raise RuntimeError("SimPiperRobot is not connected.")
        self._world.step_action_deg(action, control_freq=self.control_freq)

    def move_to_eval_pose(self, duration: float = 0.0) -> None:
        del duration
        if self._world is not None:
            self._world.reset()

    def safe_reset_pose(
        self,
        open_gripper_first: bool = True,
        duration: float = 0.0,
        cancel_event: threading.Event | None = None,
    ) -> None:
        del open_gripper_first, duration
        if cancel_event is not None and cancel_event.is_set():
            return
        if self._world is not None:
            self._world.reset()

    def is_connected(self) -> bool:
        return self._connected

    def get_health(self) -> dict[str, Any]:
        info: dict[str, Any] = {
            "connected": self._connected,
            "type": "sim_piper",
            "world_id": self.world_id,
            "action_dim": self.ACTION_DIM,
        }
        if self._world is not None:
            info["renderer"] = self._world._gl_backend_mode
            info["task"] = self._world.get_task_metrics()
        return info


class SimCamera(BaseCamera):
    """Simulated InnoMaker RGB camera rendering from the shared MuJoCoBoxCubeWorld."""

    def __init__(
        self,
        camera_name: str = "main",
        world_id: str = "default",
        width: int = 640,
        height: int = 480,
        fps: int = 30,
    ):
        self.camera_name = str(camera_name)
        self.world_id = str(world_id)
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self._world: MuJoCoBoxCubeWorld | None = None
        self._connected = False
        self.last_frame_ts: float = 0.0

    def connect(self) -> None:
        self._world = get_or_create_sim_world(self.world_id)
        self._connected = True
        self.last_frame_ts = time.monotonic()

    def disconnect(self) -> None:
        self._connected = False

    def get_image(self) -> np.ndarray:
        if not self._connected or self._world is None:
            raise RuntimeError(f"SimCamera({self.camera_name}) is not connected.")
        img = self._world.render_camera(self.camera_name, width=self.width, height=self.height)
        self.last_frame_ts = time.monotonic()
        return img

    def is_connected(self) -> bool:
        return self._connected

    def get_health(self) -> dict[str, Any]:
        age_ms = round((time.monotonic() - self.last_frame_ts) * 1000.0, 1) if self.last_frame_ts > 0 else None
        return {
            "connected": self._connected,
            "type": "sim",
            "camera_name": self.camera_name,
            "world_id": self.world_id,
            "frame_age_ms": age_ms,
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
        }
