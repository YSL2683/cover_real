from __future__ import annotations

import os
import queue
import socket
import threading
from collections import deque
from multiprocessing.connection import Client, Listener
from pathlib import Path
from typing import Any

import torch

DEFAULT_AUTHKEY = b"cover_real_ipc_v1"


class EpisodeServer:
    """Non-blocking localhost IPC server receiving completed episodes & status events from Actor."""

    def __init__(self, host: str = "127.0.0.1", port: int = 6120, authkey: bytes = DEFAULT_AUTHKEY):
        self.host = host
        self.port = int(port)
        self.authkey = authkey
        self._listener: Listener | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._queue: queue.Queue[dict[str, Any]] = queue.Queue()

    @property
    def address(self) -> tuple[str, int]:
        if self._listener is None:
            return (self.host, self.port)
        addr = self._listener.address
        return (str(addr[0]), int(addr[1]))

    def start(self) -> None:
        self._listener = Listener((self.host, self.port), authkey=self.authkey)
        self._stop.clear()
        self._thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._thread.start()

    def _accept_loop(self) -> None:
        while not self._stop.is_set():
            try:
                conn = self._listener.accept()
            except Exception:
                break
            threading.Thread(target=self._handle_conn, args=(conn,), daemon=True).start()

    def _handle_conn(self, conn) -> None:
        try:
            while not self._stop.is_set():
                try:
                    msg = conn.recv()
                except EOFError:
                    break
                if isinstance(msg, dict):
                    if msg.get("type") == "_shutdown":
                        break
                    self._queue.put(msg)
        except Exception:
            pass
        finally:
            try:
                conn.close()
            except Exception:
                pass

    def pop_all(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        while True:
            try:
                items.append(self._queue.get_nowait())
            except queue.Empty:
                break
        return items

    def stop(self) -> None:
        self._stop.set()
        if self._listener is not None:
            # Wake up blocking accept() cleanly
            try:
                host, port = self.address
                with socket.create_connection((host, port), timeout=0.2):
                    pass
            except Exception:
                pass
            try:
                self._listener.close()
            except Exception:
                pass
            self._listener = None
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None


class EpisodeClient:
    """Reconnect-tolerant IPC client on Actor that buffers unsent episodes if Learner is temporarily offline."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 6120,
        authkey: bytes = DEFAULT_AUTHKEY,
        max_pending: int = 64,
    ):
        self.host = host
        self.port = int(port)
        self.authkey = authkey
        self._pending: deque[dict[str, Any]] = deque(maxlen=max_pending)

    def send(self, msg: dict[str, Any], *, buffer_on_fail: bool = True) -> bool:
        try:
            conn = Client((self.host, self.port), authkey=self.authkey)
            try:
                while self._pending:
                    conn.send(self._pending[0])
                    self._pending.popleft()
                conn.send(msg)
            finally:
                conn.close()
            return True
        except Exception:
            if buffer_on_fail:
                self._pending.append(msg)
            return False


class AtomicWeightStore:
    """Lock-free atomic weight & Learner-status exchange on single-PC filesystem via os.replace."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._publish_seq = 0

    def publish(
        self,
        actor_state: dict[str, dict],
        *,
        online_steps: int,
        grad_steps: int,
        warmup_done: bool,
    ) -> None:
        self._publish_seq += 1
        tmp = self.path.with_suffix(self.path.suffix + f".tmp.{os.getpid()}")
        prev_ns = self.path.stat().st_mtime_ns if self.path.exists() else 0
        payload = {
            "seq": self._publish_seq,
            "actor_state": actor_state,
            "online_steps": int(online_steps),
            "grad_steps": int(grad_steps),
            "warmup_done": bool(warmup_done),
        }
        torch.save(payload, tmp)
        os.replace(tmp, self.path)
        cur_st = self.path.stat()
        if cur_st.st_mtime_ns <= prev_ns:
            os.utime(self.path, ns=(cur_st.st_atime_ns, prev_ns + 1_000_000))

    def maybe_load_newer(self, last_mtime_ns: int) -> tuple[dict[str, Any] | None, int]:
        if not self.path.exists():
            return None, last_mtime_ns
        try:
            st = self.path.stat()
            if st.st_mtime_ns <= last_mtime_ns:
                return None, last_mtime_ns
            payload = torch.load(self.path, map_location="cpu", weights_only=False)
            return payload, st.st_mtime_ns
        except Exception:
            return None, last_mtime_ns
