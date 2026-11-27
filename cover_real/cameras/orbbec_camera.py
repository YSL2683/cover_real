from __future__ import annotations

import threading
import time

import numpy as np

from cover_real.cameras.base_camera import BaseCamera


class OrbbecCamera(BaseCamera):
    """Orbbec Femto Bolt RGB camera via pyorbbecsdk with background reader thread."""

    def __init__(
        self,
        serial_number_or_index: str = "",
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        warmup_s: float = 2.0,
    ):
        self.serial_number_or_index = serial_number_or_index
        self.width = width
        self.height = height
        self.fps = fps
        self.warmup_s = warmup_s
        self._pipeline = None
        self._connected = False
        self._latest_frame: np.ndarray | None = None
        self._read_thread: threading.Thread | None = None
        self._stop_event: threading.Event | None = None
        self._lock = threading.Lock()

    def connect(self) -> None:
        import pyorbbecsdk as ob

        ctx = ob.Context()
        device_list = ctx.query_devices()
        device = None
        if self.serial_number_or_index:
            for i in range(device_list.get_count()):
                dev = device_list.get_device_by_index(i)
                serial = dev.get_device_info().get_serial_number()
                if serial == self.serial_number_or_index or str(i) == self.serial_number_or_index:
                    device = dev
                    break
            if device is None:
                raise RuntimeError(f"Orbbec device {self.serial_number_or_index!r} not found")
        else:
            device = device_list.get_device_by_index(0)

        self._pipeline = ob.Pipeline(device)
        config = ob.Config()
        profile_list = self._pipeline.get_stream_profile_list(ob.OBSensorType.COLOR_SENSOR)
        profile = profile_list.get_video_stream_profile(self.width, self.height, ob.OBFormat.RGB, self.fps)
        config.enable_stream(profile)
        self._pipeline.start(config)

        self._stop_event = threading.Event()
        self._read_thread = threading.Thread(target=self._read_loop, daemon=True)
        self._read_thread.start()
        if self.warmup_s > 0:
            time.sleep(self.warmup_s)
        self._connected = True

    def _read_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                frames = self._pipeline.wait_for_frames(100)
                if frames is None:
                    continue
                cf = frames.get_color_frame()
                if cf is None:
                    continue
                data = np.frombuffer(cf.get_data(), dtype=np.uint8).reshape(cf.get_height(), cf.get_width(), 3).copy()
                with self._lock:
                    self._latest_frame = data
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
                raise RuntimeError("OrbbecCamera: no frame received yet")
            return self._latest_frame.copy()

    def is_connected(self) -> bool:
        return self._connected
