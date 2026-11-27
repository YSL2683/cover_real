from __future__ import annotations

import os
import queue
import socket
import threading
from collections import deque
from multiprocessing.connection import Client, Listener
from pathlib import Path
from typing import Any, Callable

import torch

DEFAULT_AUTHKEY = b"cover_real_ipc_v1"


class EpisodeServer:
    """Bidirectional TCP IPC server supporting async episode ingestion + synchronous RPC handlers."""

    def __init__(self, host: str = "0.0.0.0", port: int = 6120, authkey: bytes = DEFAULT_AUTHKEY):
        self.host = host
        self.port = int(port)
        self.authkey = authkey
        self._listener: Listener | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._queue: queue.Queue[dict[str, Any]] = queue.Queue()
        self._rpc_handlers: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
            "ping": lambda _: {"ok": True},
        }
        self._rpc_lock = threading.Lock()

    def set_rpc_handler(self, msg_type: str, handler: Callable[[dict[str, Any]], dict[str, Any]]) -> None:
        with self._rpc_lock:
            self._rpc_handlers[msg_type] = handler

    @property
    def address(self) -> tuple[str, int]:
        if self._listener is None:
            return (self.host, self.port)
        addr = self._listener.address
        return (str(addr[0]), int(addr[1]))

    def start(self) -> None:
        if self._listener is not None:
            return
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
                if not isinstance(msg, dict):
                    continue
                mtype = msg.get("type")
                if mtype == "_shutdown":
                    break
                with self._rpc_lock:
                    handler = self._rpc_handlers.get(mtype)
                if handler is not None:
                    try:
                        resp = handler(msg)
                    except Exception as e:
                        resp = {"ok": False, "error": str(e)}
                    conn.send(resp)
                else:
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
            try:
                host, port = self.address
                connect_host = "127.0.0.1" if host in ("0.0.0.0", "") else host
                with socket.create_connection((connect_host, port), timeout=0.2):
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
    """Reconnect-tolerant TCP IPC client supporting async episode streaming + synchronous RPC calls."""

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

    def request(self, msg: dict[str, Any]) -> dict[str, Any]:
        conn = Client((self.host, self.port), authkey=self.authkey)
        try:
            conn.send(msg)
            resp = conn.recv()
            if isinstance(resp, dict) and resp.get("ok") is False and "error" in resp:
                raise RuntimeError(f"Remote RPC error: {resp['error']}")
            return resp
        finally:
            conn.close()


class AtomicWeightStore:
    """Lock-free atomic weight & Learner-status exchange on local filesystem via os.replace."""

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
        seq: int | None = None,
    ) -> None:
        self._publish_seq = int(seq) if seq is not None else (self._publish_seq + 1)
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
