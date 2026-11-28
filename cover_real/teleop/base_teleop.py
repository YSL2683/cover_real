from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any
import numpy as np


class BaseTeleop(ABC):
    """Base teleoperator interface producing raw action degrees (joint1..6 + gripper)."""

    @abstractmethod
    def connect(self) -> None:
        pass

    @abstractmethod
    def disconnect(self) -> None:
        pass

    @abstractmethod
    def get_action(self, current_state: np.ndarray | None = None) -> np.ndarray:
        pass

    def is_connected(self) -> bool:
        return False

    def get_status(self) -> dict[str, Any]:
        return {"connected": self.is_connected(), "type": self.__class__.__name__}


class MockTeleop(BaseTeleop):
    """Sinusoidal synthetic teleop for dry-run verification and headless tests."""

    def __init__(self, action_dim: int = 7):
        self.action_dim = int(action_dim)
        self._step = 0
        self._connected = False
        self._last_action = np.zeros(self.action_dim, dtype=np.float32)

    def connect(self) -> None:
        self._step = 0
        self._connected = True

    def disconnect(self) -> None:
        self._connected = False

    def is_connected(self) -> bool:
        return self._connected

    def get_action(self, current_state: np.ndarray | None = None) -> np.ndarray:
        del current_state
        t = self._step * 0.05
        self._step += 1
        out = np.zeros(self.action_dim, dtype=np.float32)
        out[:-1] = 5.0 * np.sin(t + np.arange(self.action_dim - 1, dtype=np.float32) * 0.3)
        out[-1] = 50.0
        self._last_action = out.copy()
        return out

    def get_status(self) -> dict[str, Any]:
        return {
            "connected": self._connected,
            "type": "mock",
            "clutch_engaged": self._connected,
            "grip": 1.0 if self._connected else 0.0,
            "trigger": 0.5 if self._connected else 0.0,
        }
