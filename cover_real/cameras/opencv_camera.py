from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from cover_real.cameras.base_camera import BaseCamera


def discover_v4l2_cameras(
    dev_root: str | Path = "/dev",
    sysfs_root: str | Path = "/sys/class/video4linux",
) -> list[dict[str, str | int]]:
    """Discover connected UVC/V4L2 cameras (e.g. InnoMaker USB cameras) preferring stable USB port paths."""
    dev_root = Path(dev_root)
    sysfs_root = Path(sysfs_root)
    found: list[dict[str, str | int]] = []
    seen_realpaths: set[str] = set()

    by_path = dev_root / "v4l" / "by-path"
    candidates: list[str] = []
    if by_path.exists():
        candidates.extend(str(p) for p in sorted(by_path.glob("*-video-index0")))
    candidates.extend(str(p) for p in sorted(dev_root.glob("video*")))

    for cand in candidates:
        real_path = Path(cand).resolve()
        real = str(real_path)
        if real in seen_realpaths:
            continue
        cap = cv2.VideoCapture(cand, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap.release()
            continue
        ok, frame = cap.read()
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        cap.release()
        if ok and frame is not None:
            seen_realpaths.add(real)
            name_file = sysfs_root / real_path.name / "name"
            cam_name = name_file.read_text(encoding="utf-8").strip() if name_file.exists() else "UVC Camera"
            found.append(
                {
                    "path": cand,
                    "device": real,
                    "name": cam_name,
                    "width": w,
                    "height": h,
                    "fps": fps,
                }
            )
    return found


class OpenCVCamera(BaseCamera):
    """UVC / V4L2 RGB camera (e.g. InnoMaker USB camera) with async reader and manual exposure/WB lock."""

    def __init__(
        self,
        index_or_path: int | str = 0,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        fourcc: str = "MJPG",
        crop: list[int] | tuple[int, int, int, int] | None = None,
        rotation: int = 0,
        auto_exposure: bool | None = None,
        exposure: int | None = None,
        auto_wb: bool | None = None,
        wb_temperature: int | None = None,
        power_line_frequency: int | None = None,
        gain: int | None = None,
        brightness: int | None = None,
    ):
        # Convert numeric string ("0", "2") to int index automatically if passed via CLI/env
        if isinstance(index_or_path, str) and index_or_path.isdigit():
            index_or_path = int(index_or_path)
        self.index_or_path = index_or_path
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.fourcc = fourcc
        self.crop = tuple(crop) if crop is not None else None  # (x0, y0, x1, y1)
        self.rotation = int(rotation)
        self.auto_exposure = auto_exposure
        self.exposure = exposure
        self.auto_wb = auto_wb
        self.wb_temperature = wb_temperature
        self.power_line_frequency = power_line_frequency  # anti-flicker: 50 or 60 (Hz); 0 = off
        self.gain = gain
        self.brightness = brightness

        self._cap: cv2.VideoCapture | None = None
        self._connected = False
        self._latest_frame: np.ndarray | None = None
        self.last_frame_ts: float = 0.0
        self._read_thread: threading.Thread | None = None
        self._stop_event: threading.Event | None = None
        self._lock = threading.Lock()

    def _select_backend(self) -> int:
        if sys.platform.startswith("linux"):
            if isinstance(self.index_or_path, int) or str(self.index_or_path).startswith("/dev/"):
                return cv2.CAP_V4L2
        return cv2.CAP_ANY

    def _apply_v4l2_controls(self) -> None:
        # V4L2 standard: CAP_PROP_AUTO_EXPOSURE: 1 = Manual Mode, 3 = Aperture Priority Auto
        if self.auto_exposure is not None:
            self._cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 3 if self.auto_exposure else 1)
        if self.exposure is not None:
            self._cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)
            self._cap.set(cv2.CAP_PROP_EXPOSURE, float(self.exposure))
        if self.auto_wb is not None:
            self._cap.set(cv2.CAP_PROP_AUTO_WB, 1 if self.auto_wb else 0)
        if self.wb_temperature is not None and not self.auto_wb:
            self._cap.set(cv2.CAP_PROP_AUTO_WB, 0)
            self._cap.set(cv2.CAP_PROP_WB_TEMPERATURE, float(self.wb_temperature))
        if self.gain is not None:
            self._cap.set(cv2.CAP_PROP_GAIN, float(self.gain))
        if self.brightness is not None:
            self._cap.set(cv2.CAP_PROP_BRIGHTNESS, float(self.brightness))
        self._apply_power_line_frequency()

    def _apply_power_line_frequency(self) -> None:
        """Set UVC power_line_frequency (0=off, 1=50Hz, 2=60Hz) via v4l2-ctl to suppress mains flicker banding."""
        if self.power_line_frequency is None or not isinstance(self.index_or_path, (str, int)):
            return
        menu = {0: 0, 50: 1, 60: 2}.get(int(self.power_line_frequency))
        if menu is None:
            return
        dev = self.index_or_path if isinstance(self.index_or_path, str) else f"/dev/video{self.index_or_path}"
        try:
            import subprocess

            subprocess.run(
                ["v4l2-ctl", "-d", dev, f"--set-ctrl=power_line_frequency={menu}"],
                check=False,
                timeout=3.0,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except Exception:
            pass
    def _process_bgr(self, bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if self.crop is not None:
            x0, y0, x1, y1 = self.crop
            rgb = rgb[y0:y1, x0:x1]
        if self.rotation == 180:
            rgb = cv2.rotate(rgb, cv2.ROTATE_180)
        elif self.rotation == 90:
            rgb = cv2.rotate(rgb, cv2.ROTATE_90_CLOCKWISE)
        elif self.rotation == 270:
            rgb = cv2.rotate(rgb, cv2.ROTATE_90_COUNTERCLOCKWISE)
        return rgb

    def connect(self) -> None:
        cv2.setNumThreads(1)
        backend = self._select_backend()
        self._cap = cv2.VideoCapture(self.index_or_path, backend)
        if not self._cap.isOpened():
            raise RuntimeError(f"Failed to open OpenCVCamera at {self.index_or_path!r}")
        if self.fourcc:
            self._cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.fourcc))
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self._cap.set(cv2.CAP_PROP_FPS, self.fps)
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
        self._apply_v4l2_controls()

        # Read warmup frame synchronously and re-apply manual V4L2 exposure/WB after STREAMON
        ok, bgr = self._cap.read()
        if ok and bgr is not None:
            self._apply_v4l2_controls()
            with self._lock:
                self._latest_frame = self._process_bgr(bgr)
                self.last_frame_ts = time.monotonic()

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
        self.disconnect()
        raise RuntimeError(f"OpenCVCamera({self.index_or_path!r}) produced no frames within 3s")

    def _read_loop(self) -> None:
        while self._stop_event is not None and not self._stop_event.is_set():
            cap = self._cap
            if cap is None:
                break
            ok, bgr = cap.read()
            if not ok or bgr is None:
                time.sleep(0.005)
                continue
            rgb = self._process_bgr(bgr)
            with self._lock:
                self._latest_frame = rgb.copy()
                self.last_frame_ts = time.monotonic()

    def disconnect(self) -> None:
        if self._stop_event is not None:
            self._stop_event.set()
        if self._read_thread is not None and self._read_thread.is_alive():
            self._read_thread.join(timeout=2.0)
        self._read_thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._connected = False

    def __del__(self) -> None:
        try:
            self.disconnect()
        except Exception:
            pass

    def get_image(self) -> np.ndarray:
        with self._lock:
            if self._latest_frame is None:
                raise RuntimeError("OpenCVCamera: no frame available")
            return self._latest_frame.copy()

    def is_connected(self) -> bool:
        return self._connected

    def get_health(self) -> dict[str, Any]:
        with self._lock:
            ts = self.last_frame_ts
        age_ms = round((time.monotonic() - ts) * 1000.0, 1) if ts > 0 else None
        return {
            "connected": self._connected,
            "type": "innomaker",
            "index_or_path": str(self.index_or_path),
            "frame_age_ms": age_ms,
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
        }
