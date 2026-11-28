from __future__ import annotations

import time
from typing import Any
import numpy as np

from cover_real.cameras.base_camera import BaseCamera


class MockCamera(BaseCamera):
    """Synthetic RGB camera for headless testing and dry-run pipeline checks."""

    def __init__(self, width: int = 640, height: int = 480, fill_value: int = 128):
        self.width = int(width)
        self.height = int(height)
        self.fill_value = int(fill_value)
        self._connected = False
        self.last_frame_ts: float = 0.0

    def connect(self) -> None:
        self._connected = True
        self.last_frame_ts = time.monotonic()

    def disconnect(self) -> None:
        self._connected = False

    def get_image(self) -> np.ndarray:
        self.last_frame_ts = time.monotonic()
        return np.full((self.height, self.width, 3), self.fill_value, dtype=np.uint8)

    def is_connected(self) -> bool:
        return self._connected

    def get_health(self) -> dict[str, Any]:
        age_ms = round((time.monotonic() - self.last_frame_ts) * 1000.0, 1) if self.last_frame_ts > 0 else None
        return {
            "connected": self._connected,
            "type": "mock",
            "frame_age_ms": age_ms,
            "width": self.width,
            "height": self.height,
            "fps": 30,
        }
