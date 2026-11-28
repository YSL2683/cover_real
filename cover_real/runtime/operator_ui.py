from __future__ import annotations

import select
import sys
import threading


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
