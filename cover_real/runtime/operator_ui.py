from __future__ import annotations

import queue
import select
import sys
import threading
import cv2
import numpy as np


class KeyListener:
    """Non-blocking terminal single-key listener restoring termios cleanly on stop()."""

    def __init__(self):
        self.latest_key: str | None = None
        self._stop = False
        self._old_settings = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        import termios

        if not sys.stdin.isatty():
            return
        self._old_settings = termios.tcgetattr(sys.stdin.fileno())
        self._stop = False
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        import tty

        try:
            tty.setcbreak(sys.stdin.fileno())
            while not self._stop:
                if select.select([sys.stdin], [], [], 0.05)[0]:
                    self.latest_key = sys.stdin.read(1)
        except Exception:
            pass

    def poll(self) -> str | None:
        k = self.latest_key
        self.latest_key = None
        return k

    def stop(self) -> None:
        self._stop = True
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self._old_settings is not None:
            import termios

            termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, self._old_settings)
            self._old_settings = None


class CameraDisplay:
    """Background OpenCV side-by-side main + wrist live viewer."""

    def __init__(self, enabled: bool = True, window_name: str = "cover_real Operator View"):
        self.enabled = enabled
        self.window_name = window_name
        self._q: queue.Queue = queue.Queue(maxsize=2)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        if self.enabled:
            self._thread = threading.Thread(target=self._worker, daemon=True)
            self._thread.start()

    def update(self, raw_images: dict[str, np.ndarray], step: int, status: str) -> None:
        if not self.enabled:
            return
        try:
            self._q.put_nowait((raw_images, step, status))
        except queue.Full:
            pass

    def _worker(self) -> None:
        target_h = 360
        while not self._stop.is_set():
            try:
                imgs, step, status = self._q.get(timeout=0.05)
            except queue.Empty:
                continue
            panels = []
            for name in ("main", "wrist"):
                if name not in imgs:
                    continue
                im = imgs[name].copy()
                cv2.putText(
                    im, f"{name} | {status} | step:{step}", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2,
                )
                h, w = im.shape[:2]
                panels.append(cv2.resize(im, (int(w * target_h / h), target_h)))
            if panels:
                cv2.imshow(self.window_name, cv2.cvtColor(np.hstack(panels), cv2.COLOR_RGB2BGR))
                cv2.waitKey(1)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
        if self.enabled:
            cv2.destroyAllWindows()
