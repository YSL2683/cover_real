from __future__ import annotations

from abc import ABC, abstractmethod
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
