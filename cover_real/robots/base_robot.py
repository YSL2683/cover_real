from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from typing import Any
import numpy as np


class BaseRobot(ABC):
    """Unified hardware interface for single-arm AgileX PiPER."""

    ACTION_DIM: int = 7
    IDLE_GRIPPER_DEG: float = 101.4

    @abstractmethod
    def connect(self) -> None:
        pass

    @abstractmethod
    def disconnect(self) -> None:
        pass

    @abstractmethod
    def get_state(self) -> np.ndarray:
        """Return (ACTION_DIM,) float32 [joint_1..joint_6, gripper] in degrees."""
        pass

    @abstractmethod
    def send_action(self, action: np.ndarray, next_action: np.ndarray | None = None) -> None:
        pass

    def reset_filter(self) -> None:
        pass

    def emergency_stop(self) -> None:
        """Immediately halt robot motion and block further commands until resumed."""
        self.reset_filter()

    def resume_from_estop(self) -> None:
        """Recover robot from hardware E-STOP back into position control."""
        pass

    def move_to_eval_pose(self, duration: float = 4.0) -> None:
        pass

    def safe_reset_pose(
        self,
        open_gripper_first: bool = True,
        duration: float = 4.0,
        cancel_event: threading.Event | None = None,
    ) -> None:
        """Return arm safely to eval_init (opening gripper first if supported)."""
        del open_gripper_first, cancel_event
        self.move_to_eval_pose(duration=duration)

    @abstractmethod
    def is_connected(self) -> bool:
        pass

    def get_health(self) -> dict[str, Any]:
        return {
            "connected": self.is_connected(),
            "type": self.__class__.__name__,
            "action_dim": self.ACTION_DIM,
        }
