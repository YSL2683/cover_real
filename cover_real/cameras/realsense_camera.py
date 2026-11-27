from __future__ import annotations

import threading
import time

import cv2
import numpy as np

from cover_real.cameras.base_camera import BaseCamera


class RealSenseCamera(BaseCamera):
    """Intel RealSense (e.g. D405 wrist camera) with depth-enabled AE/AWB and async frame reader."""

    def __init__(
        self,
        serial_number: str = "",
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        warmup_s: float = 2.0,
        rotation: int = 180,
        use_depth: bool = True,
    ):
        self.serial_number = serial_number
        self.width = width
        self.height = height
        self.fps = fps
        self.warmup_s = warmup_s
        self.rotation = rotation
        self.use_depth = use_depth
        self._pipeline = None
        self._connected = False
        self._latest_frame: np.ndarray | None = None
        self._read_thread: threading.Thread | None = None
        self._stop_event: threading.Event | None = None
        self._lock = threading.Lock()

    def connect(self) -> None:
        import pyrealsense2 as rs

        self._pipeline = rs.pipeline()
        config = rs.config()
        if self.serial_number:
            config.enable_device(str(self.serial_number))
        config.enable_stream(rs.stream.color, self.width, self.height, rs.format.rgb8, self.fps)
        if self.use_depth:
            # D405 AE/AWB requires depth stream active to match training brightness
            config.enable_stream(rs.stream.depth, self.width, self.height, rs.format.z16, self.fps)

        self._pipeline.start(config)
        if self.warmup_s > 0:
            t0 = time.time()
            while time.time() - t0 < self.warmup_s:
                self._pipeline.wait_for_frames(timeout_ms=5000)

        self._stop_event = threading.Event()
        self._read_thread = threading.Thread(target=self._read_loop, daemon=True)
        self._read_thread.start()
        time.sleep(0.1)
        self._connected = True

    def _read_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                frames = self._pipeline.wait_for_frames(timeout_ms=200)
                cf = frames.get_color_frame()
                if not cf:
                    continue
                img = np.asanyarray(cf.get_data()).copy()
                if self.rotation == 180:
                    img = cv2.rotate(img, cv2.ROTATE_180)
                elif self.rotation == 90:
                    img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
                elif self.rotation == 270:
                    img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
                with self._lock:
                    self._latest_frame = img
            except Exception:
                continue

    def disconnect(self) -> None:
        if self._stop_event is not None:
            self._stop_event.set()
        if self._read_thread is not None:
            self._read_thread.join(timeout=2.0)
        if self._pipeline is not None:
            self._pipeline.stop()
            self._pipeline = None
        self._connected = False

    def get_image(self) -> np.ndarray:
        with self._lock:
            if self._latest_frame is None:
                raise RuntimeError("RealSenseCamera: no frame received yet")
            return self._latest_frame.copy()

    def is_connected(self) -> bool:
        return self._connected
