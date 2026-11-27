from __future__ import annotations

import numpy as np

from cover_real.cameras.base_camera import BaseCamera


class MockCamera(BaseCamera):
    """Synthetic RGB camera for headless testing and dry-run pipeline checks."""

    def __init__(self, width: int = 640, height: int = 480, fill_value: int = 128):
        self.width = int(width)
        self.height = int(height)
        self.fill_value = int(fill_value)
        self._connected = False

    def connect(self) -> None:
        self._connected = True

    def disconnect(self) -> None:
        self._connected = False

    def get_image(self) -> np.ndarray:
        return np.full((self.height, self.width, 3), self.fill_value, dtype=np.uint8)

    def is_connected(self) -> bool:
        return self._connected
