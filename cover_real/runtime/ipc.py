from __future__ import annotations

import hmac
import io
import pickle
import queue
import sys
import threading
import time
import zlib
from collections import deque
from typing import Any, Callable

import zmq

try:
    import lz4.frame as _lz4_frame
except ImportError:  # pragma: no cover
    _lz4_frame = None

DEFAULT_AUTHKEY = b"cover_real_ipc_v2"
_HMAC_LEN = 32
_MAGIC_LZ4 = b"\x01"
_MAGIC_ZLIB = b"\x02"
_WEIGHTS_TOPIC = b"weights"
_UNREADY_RPC_TYPES = frozenset({"get_bootstrap", "get_weights", "get_status", "set_warmup"})


def pack_payload(obj: Any, authkey: bytes = DEFAULT_AUTHKEY) -> bytes:
    """Serialize with Pickle + LZ4 frame compression + 0-RTT SHA256 HMAC authentication."""
    raw = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    if _lz4_frame is not None:
        body = _MAGIC_LZ4 + _lz4_frame.compress(raw)
    else:
        body = _MAGIC_ZLIB + zlib.compress(raw, level=1)
    mac = hmac.digest(authkey, body, "sha256")
    return mac + body


class _CompatUnpickler(pickle.Unpickler):
    """Unpickler supporting cross-version NumPy module moves (`numpy._core` <-> `numpy.core`)."""

    def _find_global(self, module: str, name: str) -> Any:
        return super().find_class(module, name)

    def find_class(self, module: str, name: str) -> Any:
        try:
            return self._find_global(module, name)
        except ModuleNotFoundError:
            if module == "numpy._core" or module.startswith("numpy._core."):
                return self._find_global("numpy.core" + module[len("numpy._core") :], name)
            if module == "numpy.core" or module.startswith("numpy.core."):
                return self._find_global("numpy._core" + module[len("numpy.core") :], name)
            raise


def unpack_payload(wire: bytes, authkey: bytes = DEFAULT_AUTHKEY) -> Any:
    """Verify 0-RTT SHA256 HMAC, decompress LZ4/zlib frame, and unpickle."""
    if len(wire) <= _HMAC_LEN + 1:
        raise ValueError("Malformed IPC frame (too short)")
    mac = wire[:_HMAC_LEN]
    body = wire[_HMAC_LEN:]
    expected = hmac.digest(authkey, body, "sha256")
    if not hmac.compare_digest(mac, expected):
        raise ValueError("IPC HMAC verification failed (mismatched authkey)")
    magic = body[:1]
    comp = body[1:]
    if magic == _MAGIC_LZ4:
        if _lz4_frame is None:
            raise RuntimeError("Received LZ4 frame but lz4 package is not installed")
        raw = _lz4_frame.decompress(comp)
    elif magic == _MAGIC_ZLIB:
        raw = zlib.decompress(comp)
    else:
        raise ValueError(f"Unknown IPC compression header {magic!r}")
    return _CompatUnpickler(io.BytesIO(raw)).load()


def _parse_bound_endpoint(endpoint: str, fallback_host: str) -> tuple[str, int]:
    addr = endpoint.split("://", 1)[-1]
    host_part, port_str = addr.rsplit(":", 1)
    return (host_part or fallback_host), int(port_str)


class EpisodeServer:
    """Dual-Socket ZeroMQ Server (ResFiT + AgentLace Hybrid):
    - Channel 1 (`port`, ZMQ ROUTER): Reliable ACKed episodic ingestion + stateless RPCs
    - Channel 2 (`broadcast_port`, ZMQ PUB): Non-blocking LZ4 weight broadcasts (`publish_weights`)
    """

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = 6120,
        broadcast_port: int | None = None,
        authkey: bytes = DEFAULT_AUTHKEY,
    ):
        self.host = host
        self.port = int(port)
        if broadcast_port is None:
            self._requested_pub_port = 0 if self.port == 0 else (self.port + 1)
        else:
            self._requested_pub_port = int(broadcast_port)
        self.authkey = authkey

        self._ctx: zmq.Context | None = None
        self._router: zmq.Socket | None = None
        self._pub: zmq.Socket | None = None
        self._pub_lock = threading.Lock()
        self._bound_addr: tuple[str, int] = (self.host, self.port)
        self._bound_pub_port: int = self._requested_pub_port

        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._queue: queue.Queue[dict[str, Any]] = queue.Queue()
        self._rpc_lock = threading.Lock()
        self._rpc_handlers: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
            "ping": lambda _: {"ok": True},
        }

    def set_rpc_handler(self, msg_type: str, handler: Callable[[dict[str, Any]], dict[str, Any]]) -> None:
        with self._rpc_lock:
            self._rpc_handlers[msg_type] = handler

    @property
    def address(self) -> tuple[str, int]:
        return self._bound_addr

    @property
    def broadcast_port(self) -> int:
        return self._bound_pub_port

    def start(self) -> None:
        if self._ctx is not None:
            return
        self._ctx = zmq.Context()

        self._router = self._ctx.socket(zmq.ROUTER)
        self._router.setsockopt(zmq.LINGER, 0)
        self._router.setsockopt(zmq.RCVHWM, 256)
        self._router.setsockopt(zmq.SNDHWM, 256)
        self._router.bind(f"tcp://{self.host}:{self.port}")
        ep = self._router.getsockopt_string(zmq.LAST_ENDPOINT)
        self._bound_addr = _parse_bound_endpoint(ep, self.host)

        with self._pub_lock:
            self._pub = self._ctx.socket(zmq.PUB)
            self._pub.setsockopt(zmq.LINGER, 0)
            self._pub.setsockopt(zmq.SNDHWM, 64)
            self._pub.bind(f"tcp://{self.host}:{self._requested_pub_port}")
            pub_ep = self._pub.getsockopt_string(zmq.LAST_ENDPOINT)
            _, self._bound_pub_port = _parse_bound_endpoint(pub_ep, self.host)

        self._stop.clear()
        self._thread = threading.Thread(target=self._router_loop, daemon=True)
        self._thread.start()

    def publish_weights(self, payload: dict[str, Any]) -> None:
        """Broadcast updated Actor weights non-blockingly over ZMQ PUB."""
        with self._pub_lock:
            if self._pub is None:
                return
            wire = pack_payload(payload, self.authkey)
            try:
                self._pub.send_multipart([_WEIGHTS_TOPIC, wire], flags=zmq.NOBLOCK)
            except zmq.ZMQError:
                pass

    def _router_loop(self) -> None:
        poller = zmq.Poller()
        poller.register(self._router, zmq.POLLIN)
        while not self._stop.is_set():
            try:
                events = dict(poller.poll(50))
            except zmq.ZMQError:
                break
            if self._router not in events:
                continue
            while not self._stop.is_set():
                try:
                    frames = self._router.recv_multipart(flags=zmq.NOBLOCK)
                except zmq.Again:
                    break
                except zmq.ZMQError:
                    return
                if len(frames) < 3:
                    continue
                identity, empty, wire = frames[0], frames[1], frames[-1]
                try:
                    msg = unpack_payload(wire, self.authkey)
                except Exception as e:
                    sys.stderr.write(f"[EpisodeServer] Failed to unpack incoming frame ({len(wire)} bytes): {e}\n")
                    sys.stderr.flush()
                    err_wire = pack_payload({"ok": False, "error": str(e)}, self.authkey)
                    try:
                        self._router.send_multipart([identity, empty, err_wire])
                    except zmq.ZMQError:
                        break
                    continue

                if not isinstance(msg, dict):
                    continue
                mtype = msg.get("type")
                with self._rpc_lock:
                    handler = self._rpc_handlers.get(mtype)
                if handler is not None:
                    try:
                        resp = dict(handler(msg))
                        resp.setdefault("broadcast_port", self._bound_pub_port)
                    except Exception as e:
                        resp = {"ok": False, "error": str(e)}
                elif mtype in _UNREADY_RPC_TYPES:
                    resp = {"ok": False, "error": f"RPC handler {mtype!r} not ready yet (Learner initializing)"}
                else:
                    self._queue.put(msg)
                    resp = {"ok": True}
                try:
                    self._router.send_multipart([identity, empty, pack_payload(resp, self.authkey)])
                except zmq.ZMQError:
                    break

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
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None
        with self._pub_lock:
            if self._pub is not None:
                try:
                    self._pub.close(0)
                except Exception:
                    pass
                self._pub = None
        if self._router is not None:
            try:
                self._router.close(0)
            except Exception:
                pass
            self._router = None
        if self._ctx is not None:
            try:
                self._ctx.term()
            except Exception:
                pass
            self._ctx = None


class EpisodeClient:
    """Dual-Socket ZeroMQ Client:
    - Persistent Lazy-Pirate ZMQ REQ socket for synchronous RPC (`request`)
    - Non-blocking background queue + sender thread for episodic online buffer dispatch (`send`)
    - Background ZMQ SUB weight listener thread coalescing to newest weights (`pop_latest_weights`)
    """

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 6120,
        broadcast_port: int | None = None,
        authkey: bytes = DEFAULT_AUTHKEY,
        max_pending: int = 256,
    ):
        self.host = "127.0.0.1" if host in ("0.0.0.0", "") else host
        self.port = int(port)
        self.broadcast_port = int(broadcast_port) if broadcast_port is not None else None
        self.authkey = authkey

        self._ctx = zmq.Context()
        self._closed = threading.Event()

        self._rpc_lock = threading.Lock()
        self._rpc_sock: zmq.Socket | None = None

        self._q_cond = threading.Condition()
        self._send_queue: deque[tuple[dict[str, Any], bool]] = deque(maxlen=max_pending)
        self._inflight = False
        self._sender_thread = threading.Thread(target=self._sender_loop, daemon=True)
        self._sender_thread.start()

        self._weights_lock = threading.Lock()
        self._latest_weights: dict[str, Any] | None = None
        self._sub_thread: threading.Thread | None = None
        self._sub_port_active: int | None = None
        if self.broadcast_port is not None and self.broadcast_port > 0:
            self.start_weight_subscriber(self.broadcast_port)

    def _make_req_socket(self, timeout_ms: int) -> zmq.Socket:
        sock = self._ctx.socket(zmq.REQ)
        sock.setsockopt(zmq.LINGER, 0)
        sock.setsockopt(zmq.RCVTIMEO, timeout_ms)
        sock.setsockopt(zmq.SNDTIMEO, timeout_ms)
        sock.connect(f"tcp://{self.host}:{self.port}")
        return sock

    def request(self, msg: dict[str, Any], timeout_ms: int = 15000) -> dict[str, Any]:
        wire = pack_payload(msg, self.authkey)
        with self._rpc_lock:
            if self._closed.is_set():
                raise RuntimeError("EpisodeClient is closed")
            if self._rpc_sock is None:
                self._rpc_sock = self._make_req_socket(timeout_ms)
            self._rpc_sock.setsockopt(zmq.RCVTIMEO, int(timeout_ms))
            self._rpc_sock.setsockopt(zmq.SNDTIMEO, int(timeout_ms))
            try:
                self._rpc_sock.send(wire)
                resp_wire = self._rpc_sock.recv()
            except zmq.ZMQError as e:
                try:
                    self._rpc_sock.close(0)
                except Exception:
                    pass
                self._rpc_sock = None
                raise TimeoutError(f"ZMQ RPC to {self.host}:{self.port} failed: {e}") from e

        resp = unpack_payload(resp_wire, self.authkey)
        if isinstance(resp, dict):
            if resp.get("ok") is False and "error" in resp:
                raise RuntimeError(f"Remote RPC error: {resp['error']}")
            bport = resp.get("broadcast_port")
            if isinstance(bport, int) and bport > 0 and self._sub_port_active != bport:
                self.start_weight_subscriber(bport)
        return resp

    def send(self, msg: dict[str, Any], *, buffer_on_fail: bool = True) -> bool:
        """Enqueue message for background LZ4 compression + ZMQ delivery (< 5us on caller thread)."""
        if self._closed.is_set():
            return False
        with self._q_cond:
            self._send_queue.append((msg, buffer_on_fail))
            self._q_cond.notify()
        return True

    def flush(self, timeout: float = 5.0) -> bool:
        """Block until all queued async messages have been delivered and ACKed."""
        deadline = time.monotonic() + timeout
        with self._q_cond:
            while (self._send_queue or self._inflight) and not self._closed.is_set():
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return False
                self._q_cond.wait(timeout=min(rem, 0.05))
            return not self._send_queue and not self._inflight

    def _sender_loop(self) -> None:
        sock: zmq.Socket | None = None
        last_err_msg: str | None = None
        last_err_ts: float = 0.0
        try:
            while not self._closed.is_set():
                with self._q_cond:
                    while not self._send_queue and not self._closed.is_set():
                        self._q_cond.wait(timeout=0.1)
                    if self._closed.is_set():
                        break
                    msg, buffer_on_fail = self._send_queue[0]
                    self._inflight = True

                delivered = False
                err_detail: str | None = None
                try:
                    wire = pack_payload(msg, self.authkey)
                    if sock is None:
                        sock = self._make_req_socket(timeout_ms=15000)
                    sock.send(wire)
                    ack_wire = sock.recv()
                    ack = unpack_payload(ack_wire, self.authkey)
                    delivered = bool(isinstance(ack, dict) and ack.get("ok", True))
                    if not delivered:
                        err_detail = f"server rejected {msg.get('type', '?')!r}: {ack.get('error', ack) if isinstance(ack, dict) else ack!r}"
                except Exception as e:
                    err_detail = f"send {msg.get('type', '?')!r} failed: {e}"
                    if sock is not None:
                        try:
                            sock.close(0)
                        except Exception:
                            pass
                        sock = None

                if err_detail is not None:
                    now = time.monotonic()
                    if err_detail != last_err_msg or (now - last_err_ts) >= 2.0:
                        sys.stderr.write(f"[EpisodeClient] {err_detail}\n")
                        sys.stderr.flush()
                        last_err_msg = err_detail
                        last_err_ts = now
                else:
                    last_err_msg = None

                with self._q_cond:
                    if delivered or not buffer_on_fail:
                        if self._send_queue and self._send_queue[0][0] is msg:
                            self._send_queue.popleft()
                    self._inflight = False
                    self._q_cond.notify_all()

                if not delivered and buffer_on_fail and not self._closed.is_set():
                    time.sleep(0.05)
        finally:
            if sock is not None:
                try:
                    sock.close(0)
                except Exception:
                    pass

    def start_weight_subscriber(self, broadcast_port: int) -> None:
        if self._closed.is_set() or broadcast_port <= 0:
            return
        if self._sub_port_active == broadcast_port and self._sub_thread is not None and self._sub_thread.is_alive():
            return
        self._sub_port_active = int(broadcast_port)
        self._sub_thread = threading.Thread(
            target=self._sub_loop, args=(self._sub_port_active,), daemon=True
        )
        self._sub_thread.start()

    def _sub_loop(self, pub_port: int) -> None:
        sub = self._ctx.socket(zmq.SUB)
        sub.setsockopt(zmq.LINGER, 0)
        sub.setsockopt(zmq.RCVHWM, 64)
        sub.setsockopt(zmq.SUBSCRIBE, _WEIGHTS_TOPIC)
        sub.connect(f"tcp://{self.host}:{pub_port}")
        poller = zmq.Poller()
        poller.register(sub, zmq.POLLIN)
        try:
            while not self._closed.is_set() and self._sub_port_active == pub_port:
                try:
                    ev = dict(poller.poll(50))
                except zmq.ZMQError:
                    break
                if sub not in ev:
                    continue
                latest_wire: bytes | None = None
                while True:
                    try:
                        frames = sub.recv_multipart(flags=zmq.NOBLOCK)
                        if len(frames) >= 2:
                            latest_wire = frames[-1]
                    except zmq.Again:
                        break
                    except zmq.ZMQError:
                        return
                if latest_wire is not None:
                    try:
                        payload = unpack_payload(latest_wire, self.authkey)
                        with self._weights_lock:
                            self._latest_weights = payload
                    except Exception:
                        pass
        finally:
            try:
                sub.close(0)
            except Exception:
                pass

    def peek_latest_weight_seq(self) -> int | None:
        """Non-destructive O(1) peek at the sequence number buffered in the 1-slot weight buffer."""
        with self._weights_lock:
            if self._latest_weights is None:
                return None
            seq = self._latest_weights.get("seq")
            return int(seq) if seq is not None else None

    def pop_latest_weights(self) -> dict[str, Any] | None:
        """O(1) non-blocking read of newest PUB/SUB weight broadcast."""
        with self._weights_lock:
            w = self._latest_weights
            self._latest_weights = None
            return w

    def close(self) -> None:
        if self._closed.is_set():
            return
        self.flush(timeout=1.0)
        self._closed.set()
        with self._q_cond:
            self._q_cond.notify_all()
        if self._sender_thread.is_alive():
            self._sender_thread.join(timeout=1.0)
        if self._sub_thread is not None and self._sub_thread.is_alive():
            self._sub_thread.join(timeout=1.0)
        with self._rpc_lock:
            if self._rpc_sock is not None:
                try:
                    self._rpc_sock.close(0)
                except Exception:
                    pass
                self._rpc_sock = None
        try:
            self._ctx.term()
        except Exception:
            pass

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
