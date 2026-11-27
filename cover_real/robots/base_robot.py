from __future__ import annotations

from abc import ABC, abstractmethod
import numpy as np


class BaseRobot(ABC):
    """Unified hardware interface for AgileX single-arm robots."""

    ACTION_DIM: int = 7
    IDLE_GRIPPER_DEG: float = 70.0

    @abstractmethod
    def connect(self) -> None:
        pass

    @abstractmethod
    def disconnect(self) -> None:
        pass

    @abstractmethod
    def get_state(self) -> np.ndarray:
        """Return (ACTION_DIM,) float32 [joint_1..joint_N, gripper] in degrees."""
        pass

    @abstractmethod
    def send_action(self, action: np.ndarray, next_action: np.ndarray | None = None) -> None:
        pass

    def reset_filter(self) -> None:
        pass

    def move_to_eval_pose(self, duration: float = 4.0) -> None:
        pass

    @abstractmethod
    def is_connected(self) -> bool:
        pass
