from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any
import numpy as np


class BaseCamera(ABC):
    """Unified RGB camera interface returning (H, W, 3) uint8 RGB frames."""

    @abstractmethod
    def connect(self) -> None:
        pass

    @abstractmethod
    def disconnect(self) -> None:
        pass

    @abstractmethod
    def get_image(self) -> np.ndarray:
        pass

    @abstractmethod
    def is_connected(self) -> bool:
        pass

    def get_health(self) -> dict[str, Any]:
        return {
            "connected": self.is_connected(),
            "type": self.__class__.__name__,
        }
