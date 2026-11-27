from __future__ import annotations

import threading
import time

import cv2
import numpy as np

from cover_real.cameras.base_camera import BaseCamera


class OpenCVCamera(BaseCamera):
    """V4L2 / OpenCV RGB camera with background latest-frame reader and optional crop (Nero rig)."""

    def __init__(
        self,
        index_or_path: int | str = 0,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        fourcc: str = "MJPG",
        crop: list[int] | tuple[int, int, int, int] | None = None,
        rotation: int = 0,
    ):
        self.index_or_path = index_or_path
        self.width = width
        self.height = height
        self.fps = fps
        self.fourcc = fourcc
        self.crop = tuple(crop) if crop is not None else None  # (x0, y0, x1, y1)
        self.rotation = rotation
        self._cap: cv2.VideoCapture | None = None
        self._connected = False
        self._latest_frame: np.ndarray | None = None
        self._read_thread: threading.Thread | None = None
        self._stop_event: threading.Event | None = None
        self._lock = threading.Lock()

    def connect(self) -> None:
        backend = cv2.CAP_V4L2 if isinstance(self.index_or_path, str) else cv2.CAP_ANY
        self._cap = cv2.VideoCapture(self.index_or_path, backend)
        if not self._cap.isOpened():
            raise RuntimeError(f"Failed to open OpenCVCamera at {self.index_or_path!r}")
        if self.fourcc:
            self._cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.fourcc))
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self._cap.set(cv2.CAP_PROP_FPS, self.fps)
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self._stop_event = threading.Event()
        self._read_thread = threading.Thread(target=self._read_loop, daemon=True)
        self._read_thread.start()

        deadline = time.time() + 3.0
        while time.time() < deadline:
            with self._lock:
                if self._latest_frame is not None:
                    self._connected = True
                    return
            time.sleep(0.02)
        raise RuntimeError(f"OpenCVCamera({self.index_or_path!r}) produced no frames within 3s")

    def _read_loop(self) -> None:
        while not self._stop_event.is_set():
            ok, bgr = self._cap.read()
            if not ok or bgr is None:
                time.sleep(0.005)
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if self.crop is not None:
                x0, y0, x1, y1 = self.crop
                rgb = rgb[y0:y1, x0:x1]
            if self.rotation == 180:
                rgb = cv2.rotate(rgb, cv2.ROTATE_180)
            with self._lock:
                self._latest_frame = rgb.copy()

    def disconnect(self) -> None:
        if self._stop_event is not None:
            self._stop_event.set()
        if self._read_thread is not None:
            self._read_thread.join(timeout=2.0)
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._connected = False

    def get_image(self) -> np.ndarray:
        with self._lock:
            if self._latest_frame is None:
                raise RuntimeError("OpenCVCamera: no frame available")
            return self._latest_frame.copy()

    def is_connected(self) -> bool:
        return self._connected
