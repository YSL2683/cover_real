from __future__ import annotations

from abc import ABC, abstractmethod
import numpy as np


class BaseTeleop(ABC):
    """Base teleoperator interface producing raw action degrees (joint + gripper)."""

    @abstractmethod
    def connect(self) -> None:
        pass

    @abstractmethod
    def disconnect(self) -> None:
        pass

    @abstractmethod
    def get_action(self, current_state: np.ndarray | None = None) -> np.ndarray:
        pass


class PiperLeaderTeleop(BaseTeleop):
    """AgileX PiPER master/leader arm via piper_sdk on can_master (7D degrees)."""

    def __init__(self, can_name: str = "can_master"):
        self.can_name = can_name
        self._piper = None

    def connect(self) -> None:
        from piper_sdk import C_PiperInterface_V2

        self._piper = C_PiperInterface_V2(can_name=self.can_name)
        self._piper.ConnectPort()
        self._piper.EnableArm(7)

    def get_action(self, current_state: np.ndarray | None = None) -> np.ndarray:
        js = self._piper.GetArmJointMsgs().joint_state
        gs = self._piper.GetArmGripperMsgs().gripper_state
        return np.array(
            [
                js.joint_1 * 0.001,
                js.joint_2 * 0.001,
                js.joint_3 * 0.001,
                js.joint_4 * 0.001,
                js.joint_5 * 0.001,
                js.joint_6 * 0.001,
                gs.grippers_angle * 0.001,
            ],
            dtype=np.float32,
        )

    def disconnect(self) -> None:
        if self._piper is not None:
            self._piper.DisconnectPort()
            self._piper = None


class MockTeleop(BaseTeleop):
    """Sinusoidal synthetic teleop for dry-run demo recording tests."""

    def __init__(self, action_dim: int = 7):
        self.action_dim = int(action_dim)
        self._step = 0

    def connect(self) -> None:
        self._step = 0

    def disconnect(self) -> None:
        pass

    def get_action(self, current_state: np.ndarray | None = None) -> np.ndarray:
        t = self._step * 0.05
        self._step += 1
        out = np.zeros(self.action_dim, dtype=np.float32)
        out[:-1] = 5.0 * np.sin(t + np.arange(self.action_dim - 1, dtype=np.float32) * 0.3)
        out[-1] = 50.0
        return out
