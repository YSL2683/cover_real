from __future__ import annotations

from typing import Any
import numpy as np

from cover_real.robots.base_robot import BaseRobot


class MockRobot(BaseRobot):
    """Deterministic in-memory mock robot for dry-run verification and automated tests."""

    def __init__(self, action_dim: int = 7, init_state: np.ndarray | None = None):
        self.ACTION_DIM = int(action_dim)
        self.IDLE_GRIPPER_DEG = 101.4
        self._init_state = (
            np.asarray(init_state, dtype=np.float32).copy()
            if init_state is not None
            else np.zeros(self.ACTION_DIM, dtype=np.float32)
        )
        self._state = self._init_state.copy()
        self._connected = False
        self.reset_count = 0

    def connect(self) -> None:
        self._connected = True

    def disconnect(self) -> None:
        self._connected = False

    def get_state(self) -> np.ndarray:
        return self._state.copy()

    def send_action(self, action: np.ndarray, next_action: np.ndarray | None = None) -> None:
        self._state = np.asarray(action, dtype=np.float32).reshape(self.ACTION_DIM).copy()

    def reset_filter(self) -> None:
        self.reset_count += 1

    def move_to_eval_pose(self, duration: float = 0.0) -> None:
        del duration
        self.reset_filter()
        self._state = self._init_state.copy()

    def safe_reset_pose(self, open_gripper_first: bool = True, duration: float = 0.0) -> None:
        del duration
        if open_gripper_first:
            self._state[-1] = self.IDLE_GRIPPER_DEG
        self.move_to_eval_pose(duration=0.0)

    def is_connected(self) -> bool:
        return self._connected

    def get_health(self) -> dict[str, Any]:
        return {
            "connected": self._connected,
            "type": "mock",
            "action_dim": self.ACTION_DIM,
        }
