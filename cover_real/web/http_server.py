from __future__ import annotations

import json
import mimetypes
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import torch

from cover_real.web.compute_manager import ComputeJobManager
from cover_real.web.dataset_viewer import DatasetViewerService
from cover_real.web.robot_manager import RobotSessionManager

STATIC_DIR = Path(__file__).resolve().parent / "static"


def _resolve_safe_bc_ckpt(repo_root: Path, rel_path: str) -> tuple[int, Path | None, str | None]:
    raw_str = (rel_path or "").strip()
    if not raw_str:
        return 400, None, "Missing 'path' parameter"
    raw_p = Path(raw_str)
    if raw_p.is_absolute():
        return 403, None, "Absolute checkpoint paths are forbidden"
    ckpt_root = (repo_root / "checkpoints").resolve()
    resolved = (repo_root / raw_p).resolve()
    if ckpt_root not in resolved.parents:
        return 403, None, "Checkpoint path must reside under checkpoints/"
    if resolved.suffix != ".pt" or resolved.stem.endswith("_train_state"):
        return 400, None, "Invalid checkpoint file"
    if not resolved.is_file():
        return 404, None, f"Checkpoint not found: {raw_str}"
    return 200, resolved, None


def _normalize_recorded_rel_path(repo_root: Path, raw: Any) -> str:
    s = str(raw or "").strip()
    if not s:
        return ""
    p = Path(s)
    if p.is_absolute():
        try:
            return p.resolve().relative_to(repo_root.resolve()).as_posix()
        except ValueError:
            if s.startswith("/workspace/"):
                return s[len("/workspace/") :]
    return s.replace("\\", "/")


def _resolve_safe_rl_ckpt(repo_root: Path, rel_path: str) -> tuple[int, Path | None, str | None]:
    raw_str = (rel_path or "").strip()
    if not raw_str:
        return 400, None, "Missing 'path' parameter"
    raw_p = Path(raw_str)
    if raw_p.is_absolute():
        return 403, None, "Absolute checkpoint paths are forbidden"
    out_root = (repo_root / "outputs").resolve()
    resolved = (repo_root / raw_p).resolve()
    if out_root not in resolved.parents:
        return 403, None, "RL checkpoint path must reside under outputs/"
    rel_parts = resolved.relative_to(out_root).parts
    if ".offline_rb_cache" in rel_parts or any(part.startswith(".") for part in rel_parts):
        return 403, None, "Access to internal cache directory is forbidden"
    if resolved.suffix != ".pt" or ".tmp" in resolved.name:
        return 400, None, "Invalid RL checkpoint file"
    if not resolved.is_file():
        return 404, None, f"RL checkpoint not found: {raw_str}"
    return 200, resolved, None


def _extract_rl_ckpt_meta(repo_root: Path, resolved: Path) -> dict[str, Any]:
    st = resolved.stat()
    rel_str = resolved.relative_to(repo_root.resolve()).as_posix()
    run_dir = resolved.parent.parent if resolved.parent.name == "checkpoints" else resolved.parent
    run_meta: dict[str, Any] = {}
    meta_file = run_dir / "run_meta.json"
    if meta_file.is_file():
        try:
            loaded = json.loads(meta_file.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                run_meta = loaded
        except Exception:
            pass

    bc_ckpt = _normalize_recorded_rel_path(repo_root, run_meta.get("bc_ckpt")) or None
    dataset_dir = _normalize_recorded_rel_path(repo_root, run_meta.get("dataset_dir")) or None
    ddim_steps = run_meta.get("ddim_steps")
    action_scale = run_meta.get("action_scale")
    mask_gripper_residual = run_meta.get("mask_gripper_residual")
    agent_cfg = None
    dataset_stats = None
    online_steps = None
    grad_steps = None
    best_ma_sr = None

    if dataset_dir:
        ds_p = Path(dataset_dir)
        ds_abs = ds_p if ds_p.is_absolute() else (repo_root / ds_p)
        ds_meta_p = ds_abs / "meta.json"
        if ds_meta_p.is_file():
            try:
                ds_meta = json.loads(ds_meta_p.read_text(encoding="utf-8"))
                if isinstance(ds_meta, dict) and isinstance(ds_meta.get("stats"), dict):
                    dataset_stats = ds_meta["stats"]
            except Exception:
                pass

    if dataset_stats is None or int(st.st_size) <= 40 * 1024 * 1024:
        try:
            payload = torch.load(resolved, map_location="cpu", weights_only=False)
            if isinstance(payload, dict):
                if payload.get("online_steps") is not None:
                    online_steps = int(payload["online_steps"])
                if payload.get("grad_steps") is not None:
                    grad_steps = int(payload["grad_steps"])
                if payload.get("best_ma_sr") is not None:
                    best_ma_sr = float(payload["best_ma_sr"])
                em = payload.get("eval_meta")
                if isinstance(em, dict):
                    if isinstance(em.get("dataset_stats"), dict):
                        dataset_stats = em["dataset_stats"]
                    if em.get("bc_ckpt"):
                        bc_ckpt = _normalize_recorded_rel_path(repo_root, em["bc_ckpt"]) or bc_ckpt
                    if em.get("ddim_steps") is not None:
                        ddim_steps = int(em["ddim_steps"])
                    if em.get("action_scale") is not None:
                        action_scale = float(em["action_scale"])
                    if em.get("mask_gripper_residual") is not None:
                        mask_gripper_residual = bool(em["mask_gripper_residual"])
                    if isinstance(em.get("agent_cfg"), dict):
                        agent_cfg = em["agent_cfg"]
        except Exception:
            pass

    return {
        "ok": True,
        "rel_path": rel_str,
        "size": int(st.st_size),
        "mtime_ns": int(st.st_mtime_ns),
        "run_name": str(run_meta.get("run_name") or run_dir.name),
        "bc_ckpt": bc_ckpt,
        "dataset_dir": dataset_dir,
        "dataset_stats": dataset_stats,
        "ddim_steps": ddim_steps,
        "action_scale": action_scale,
        "mask_gripper_residual": mask_gripper_residual,
        "agent_cfg": agent_cfg,
        "online_steps": online_steps,
        "grad_steps": grad_steps,
        "best_ma_sr": best_ma_sr,
    }


class WebGuiServer:
    """Unified multi-role HTTP + MJPEG Web GUI server (`standalone` | `robot` | `server`)."""

    def __init__(
        self,
        *,
        host: str = "0.0.0.0",
        port: int = 8080,
        role: str = "standalone",
        cfg: dict[str, Any],
        robot_manager: RobotSessionManager | None = None,
        compute_manager: ComputeJobManager | None = None,
        server_url: str | None = None,
        learner_host: str = "127.0.0.1",
        repo_root: str | Path | None = None,
    ):
        if role not in ("standalone", "robot", "server"):
            raise ValueError(f"role must be 'standalone', 'robot', or 'server', got {role!r}")
        self.host = host
        self.port = int(port)
        self.role = role
        self.cfg = cfg
        self.robot_manager = robot_manager
        self.compute_manager = compute_manager
        self.server_url = server_url.rstrip("/") if server_url else None
        self.learner_host = learner_host
        if repo_root is not None:
            resolved_root = Path(repo_root)
        elif robot_manager is not None:
            resolved_root = robot_manager.repo_root
        elif compute_manager is not None:
            resolved_root = compute_manager.repo_root
        else:
            resolved_root = Path(__file__).resolve().parents[2]
        self.dataset_viewer = DatasetViewerService(
            repo_root=resolved_root,
            default_fps=float(cfg.get("control_freq", 20.0)),
        )

        self._httpd = ThreadingHTTPServer((self.host, self.port), self._make_handler())
        self._httpd.daemon_threads = True
        self._thread: threading.Thread | None = None

    @property
    def address(self) -> tuple[str, int]:
        addr = self._httpd.server_address
        return str(addr[0]), int(addr[1])

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def serve_forever(self) -> None:
        self._httpd.serve_forever()

    def shutdown(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def _proxy_request(self, method: str, path: str, body: bytes | None = None) -> tuple[int, dict[str, Any]]:
        if not self.server_url:
            return 503, {"ok": False, "error": "Remote --server-url is not configured on Robot PC."}
        url = f"{self.server_url}{path}"
        req = urllib.request.Request(
            url,
            data=body if method == "POST" else None,
            method=method,
            headers={"Content-Type": "application/json"} if body is not None else {},
        )
        try:
            with urllib.request.urlopen(req, timeout=8.0) as resp:
                raw = resp.read().decode("utf-8")
                return int(resp.status), json.loads(raw)
        except urllib.error.HTTPError as e:
            try:
                return int(e.code), json.loads(e.read().decode("utf-8"))
            except Exception:
                return int(e.code), {"ok": False, "error": str(e)}
        except Exception as e:
            return 502, {"ok": False, "error": f"Server PC unreachable ({url}): {e}"}

    def _handle_compute_get_state(self) -> dict[str, Any]:
        if self.compute_manager is not None:
            return self.compute_manager.get_state(learner_host="127.0.0.1")
        if self.role == "robot":
            code, data = self._proxy_request("GET", "/api/compute/state")
            if code == 200:
                return data
            return {
                "remote_connected": False,
                "error": data.get("error", "Server PC unavailable"),
                "learner": {"connected": False, "episode_history": []},
            }
        return {"learner": {"connected": False, "episode_history": []}}

    def _make_handler(self):
        gui = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                del format, args

            def _send_json(self, code: int, payload: dict[str, Any]) -> None:
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(raw)

            def _read_json(self) -> tuple[dict[str, Any], bytes]:
                length = int(self.headers.get("Content-Length", "0") or "0")
                raw = self.rfile.read(length) if length > 0 else b"{}"
                if not raw:
                    return {}, b"{}"
                return json.loads(raw.decode("utf-8")), raw

            def _serve_file(self, path: Path) -> None:
                if not path.exists() or not path.is_file():
                    self.send_error(404, "Not Found")
                    return
                ctype, _ = mimetypes.guess_type(str(path))
                raw = path.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", f"{ctype or 'application/octet-stream'}; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(raw)

            def _serve_ckpt_download(self, resolved: Path) -> None:
                st = resolved.stat()
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(int(st.st_size)))
                self.send_header("X-File-Size", str(int(st.st_size)))
                self.send_header("X-File-Mtime-Ns", str(int(st.st_mtime_ns)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                with open(resolved, "rb") as fp:
                    while True:
                        chunk = fp.read(1024 * 1024)
                        if not chunk:
                            break
                        self.wfile.write(chunk)

            def _serve_mjpeg(self, cam_name: str) -> None:
                if gui.robot_manager is None:
                    self.send_error(404, "No robot camera on server-only role")
                    return
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                last_seq = -1
                try:
                    while True:
                        jpg, last_seq = gui.robot_manager.wait_next_jpeg(cam_name, last_seq, timeout=1.0)
                        if not jpg:
                            continue
                        header = (
                            f"--frame\r\n"
                            f"Content-Type: image/jpeg\r\n"
                            f"Content-Length: {len(jpg)}\r\n\r\n"
                        ).encode("ascii")
                        self.wfile.write(header + jpg + b"\r\n")
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass

            def do_GET(self) -> None:  # noqa: N802
                parsed = urlparse(self.path)
                path = parsed.path

                if path == "/" or path == "/index.html":
                    self._serve_file(STATIC_DIR / "index.html")
                    return
                if path.startswith("/static/"):
                    rel = path[len("/static/") :]
                    safe = (STATIC_DIR / rel).resolve()
                    if STATIC_DIR.resolve() not in safe.parents and safe != STATIC_DIR.resolve():
                        self.send_error(403)
                        return
                    self._serve_file(safe)
                    return
                if path == "/api/state":
                    qs = parse_qs(parsed.query)
                    base_eval_ckpt = (qs.get("base_eval_ckpt") or [""])[0].strip() or None
                    rl_eval_ckpt = (qs.get("rl_eval_ckpt") or [""])[0].strip() or None
                    robot_st = (
                        gui.robot_manager.get_state(base_eval_ckpt=base_eval_ckpt, rl_eval_ckpt=rl_eval_ckpt)
                        if gui.robot_manager is not None
                        else None
                    )
                    compute_st = gui._handle_compute_get_state()
                    active_cfg = gui.compute_manager.cfg if gui.compute_manager is not None else gui.cfg
                    comp_cfg = compute_st.get("config") if isinstance(compute_st, dict) else None
                    cfg_path_rel = (
                        gui.compute_manager._rel_path(gui.compute_manager.config_path)
                        if gui.compute_manager is not None
                        else (compute_st.get("config_path") if isinstance(compute_st, dict) else None)
                    )
                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "role": gui.role,
                            "task_name": (
                                gui.compute_manager.task_name
                                if gui.compute_manager is not None
                                else (compute_st.get("task_name") if isinstance(compute_st, dict) and compute_st.get("task_name") else active_cfg.get("task_name", "piper_task"))
                            ),
                            "config_path": cfg_path_rel,
                            "default_hf_repo": active_cfg.get("hf", {}).get("repo_id", ""),
                            "learner_host": gui.learner_host,
                            "server_url": gui.server_url,
                            "config": {
                                "bc": (comp_cfg.get("bc") if comp_cfg else None) or active_cfg.get("bc", {}),
                                "e2c": (comp_cfg.get("e2c") if comp_cfg else None) or active_cfg.get("e2c", {}),
                                "algo": (comp_cfg.get("algo") if comp_cfg else None) or active_cfg.get("algo", {}),
                                "ipc": active_cfg.get("ipc", {}),
                                "safety": active_cfg.get("safety", {}),
                                "wandb": (comp_cfg.get("wandb") if comp_cfg else None) or active_cfg.get("wandb", {}),
                            },
                            "robot": robot_st,
                            "compute": compute_st,
                        },
                    )
                    return
                if path == "/api/robot/base_eval_history":
                    if gui.robot_manager is None:
                        self._send_json(404, {"ok": False, "error": "Robot manager unavailable"})
                        return
                    qs = parse_qs(parsed.query)
                    ckpt_path = (qs.get("ckpt_path") or qs.get("base_eval_ckpt") or [""])[0].strip() or None
                    self._send_json(200, gui.robot_manager.get_base_eval_history(ckpt_path))
                    return
                if path == "/api/robot/rl_eval_history":
                    if gui.robot_manager is None:
                        self._send_json(404, {"ok": False, "error": "Robot manager unavailable"})
                        return
                    qs = parse_qs(parsed.query)
                    ckpt_path = (qs.get("ckpt_path") or qs.get("rl_eval_ckpt") or [""])[0].strip() or None
                    self._send_json(200, gui.robot_manager.get_rl_eval_history(ckpt_path))
                    return
                if path == "/api/compute/state":
                    if gui.compute_manager is None:
                        self._send_json(404, {"ok": False, "error": "Compute manager unavailable"})
                        return
                    self._send_json(200, gui.compute_manager.get_state(learner_host="127.0.0.1"))
                    return
                if path == "/api/compute/bc_ckpt_meta":
                    if gui.compute_manager is None:
                        self._send_json(404, {"ok": False, "error": "Compute manager unavailable"})
                        return
                    qs = parse_qs(parsed.query)
                    req_path = (qs.get("path") or [""])[0]
                    code, resolved, err = _resolve_safe_bc_ckpt(gui.compute_manager.repo_root, req_path)
                    if code != 200 or resolved is None:
                        self._send_json(code, {"ok": False, "error": err or "Invalid checkpoint path"})
                        return
                    st = resolved.stat()
                    rel_str = str(resolved.relative_to(gui.compute_manager.repo_root.resolve()))
                    self._send_json(
                        200,
                        {"ok": True, "rel_path": rel_str, "size": int(st.st_size), "mtime_ns": int(st.st_mtime_ns)},
                    )
                    return
                if path == "/api/compute/download_bc_ckpt":
                    if gui.compute_manager is None:
                        self._send_json(404, {"ok": False, "error": "Compute manager unavailable"})
                        return
                    qs = parse_qs(parsed.query)
                    req_path = (qs.get("path") or [""])[0]
                    code, resolved, err = _resolve_safe_bc_ckpt(gui.compute_manager.repo_root, req_path)
                    if code != 200 or resolved is None:
                        self._send_json(code, {"ok": False, "error": err or "Invalid checkpoint path"})
                        return
                    self._serve_ckpt_download(resolved)
                    return
                if path == "/api/compute/rl_ckpt_meta":
                    if gui.compute_manager is None:
                        self._send_json(404, {"ok": False, "error": "Compute manager unavailable"})
                        return
                    qs = parse_qs(parsed.query)
                    req_path = (qs.get("path") or [""])[0]
                    code, resolved, err = _resolve_safe_rl_ckpt(gui.compute_manager.repo_root, req_path)
                    if code != 200 or resolved is None:
                        self._send_json(code, {"ok": False, "error": err or "Invalid RL checkpoint path"})
                        return
                    self._send_json(200, _extract_rl_ckpt_meta(gui.compute_manager.repo_root, resolved))
                    return
                if path == "/api/compute/download_rl_ckpt":
                    if gui.compute_manager is None:
                        self._send_json(404, {"ok": False, "error": "Compute manager unavailable"})
                        return
                    qs = parse_qs(parsed.query)
                    req_path = (qs.get("path") or [""])[0]
                    code, resolved, err = _resolve_safe_rl_ckpt(gui.compute_manager.repo_root, req_path)
                    if code != 200 or resolved is None:
                        self._send_json(code, {"ok": False, "error": err or "Invalid RL checkpoint path"})
                        return
                    self._serve_ckpt_download(resolved)
                    return
                if path in ("/api/video/main", "/api/video/wrist"):
                    self._serve_mjpeg(path.rsplit("/", 1)[-1])
                    return
                if path in ("/api/frame/main.jpg", "/api/frame/wrist.jpg"):
                    if gui.robot_manager is None:
                        self.send_error(404)
                        return
                    cam = "main" if "main" in path else "wrist"
                    jpg = gui.robot_manager.get_latest_jpeg(cam)
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(jpg)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(jpg)
                    return

                if path.startswith("/api/data_viewer/"):
                    qs = parse_qs(parsed.query)
                    first = lambda k, d="": (qs.get(k) or [d])[0]  # noqa: E731
                    sub = path[len("/api/data_viewer/") :]
                    if sub == "datasets":
                        preferred = (
                            gui.robot_manager._rel_path(gui.robot_manager.dataset_dir)
                            if gui.robot_manager is not None
                            else None
                        )
                        res = gui.dataset_viewer.list_datasets(
                            preferred_dir=preferred,
                            default_task=str(gui.cfg.get("task_name", "piper_task")),
                        )
                        self._send_json(200, res)
                        return
                    if sub == "episodes":
                        code, res = gui.dataset_viewer.list_episodes(first("dir"))
                        self._send_json(code, res)
                        return
                    if sub == "episode":
                        code, res = gui.dataset_viewer.get_episode_data(first("dir"), first("episode"))
                        self._send_json(code, res)
                        return
                    if sub == "frame":
                        try:
                            step = int(first("step", "0"))
                        except ValueError:
                            self._send_json(400, {"ok": False, "error": "Invalid integer 'step' parameter"})
                            return
                        code, jpg, err = gui.dataset_viewer.get_frame_jpeg(
                            first("dir"), first("episode"), first("cam", "main"), step
                        )
                        if code != 200 or jpg is None:
                            self._send_json(code, {"ok": False, "error": err or "Frame unavailable"})
                            return
                        self.send_response(200)
                        self.send_header("Content-Type", "image/jpeg")
                        self.send_header("Content-Length", str(len(jpg)))
                        self.send_header("Cache-Control", "no-store")
                        self.end_headers()
                        self.wfile.write(jpg)
                        return
                    self._send_json(404, {"ok": False, "error": f"Unknown data_viewer endpoint: {sub}"})
                    return

                self.send_error(404, "Not Found")

            def do_POST(self) -> None:  # noqa: N802
                parsed = urlparse(self.path)
                path = parsed.path
                try:
                    data, raw_body = self._read_json()
                except Exception as e:
                    self._send_json(400, {"ok": False, "error": f"Invalid JSON: {e}"})
                    return

                if path.startswith("/api/robot/"):
                    if gui.robot_manager is None:
                        self._send_json(400, {"ok": False, "error": "Robot manager not active in server-only role"})
                        return
                    action = path[len("/api/robot/") :]
                    rm = gui.robot_manager
                    if action == "discover_cameras":
                        res = rm.discover_cameras()
                    elif action == "update_camera_config":
                        res = rm.update_camera_config(data["cam_key"], data.get("updates", {}))
                    elif action == "connect":
                        res = rm.connect()
                    elif action == "disconnect":
                        res = rm.disconnect()
                    elif action == "teleop_start":
                        res = rm.teleop_start()
                    elif action == "teleop_stop":
                        res = rm.teleop_stop()
                    elif action == "demo_start":
                        res = rm.demo_start()
                    elif action == "demo_save":
                        res = rm.demo_save()
                    elif action == "demo_discard":
                        res = rm.demo_discard()
                    elif action == "demo_delete_last":
                        res = rm.demo_delete_last()
                    elif action == "demo_collect_sim_batch":
                        res = rm.demo_collect_sim_batch(num_episodes=int(data.get("num_episodes", 10)))
                    elif action == "set_dataset_dir":
                        res = rm.set_dataset_dir(str(data.get("dataset_dir", "")))
                    elif action == "hf_upload":
                        res = rm.hf_upload(
                            data.get("repo_id", ""),
                            private=bool(data.get("private", False)),
                            token=data.get("token"),
                        )
                    elif action == "rl_connect_learner":
                        res = rm.rl_connect_learner(host=data.get("host"), port=data.get("port"))
                    elif action == "rl_start_episode":
                        res = rm.rl_start_episode(
                            rollout_kind=data.get("rollout_kind", "train"),
                            record_video=data.get("record_video"),
                        )
                    elif action == "rl_stop_to_judge":
                        res = rm.rl_stop_to_judge()
                    elif action == "rl_judge":
                        res = rm.rl_judge(data.get("outcome", ""))
                    elif action == "rl_eval_load":
                        res = rm.rl_eval_load(
                            rl_ckpt_path=data.get("rl_ckpt_path", ""),
                            bc_ckpt_path=data.get("bc_ckpt_path"),
                            dataset_dir=data.get("dataset_dir"),
                            ddim_steps=int(data["ddim_steps"]) if data.get("ddim_steps") is not None else None,
                            max_steps=int(data["max_steps"]) if data.get("max_steps") is not None else None,
                            fp16=data.get("fp16"),
                        )
                    elif action == "rl_eval_unload":
                        res = rm.rl_eval_unload()
                    elif action == "rl_eval_start":
                        res = rm.rl_eval_start(
                            max_steps=int(data["max_steps"]) if data.get("max_steps") is not None else None,
                            record_video=data.get("record_video"),
                        )
                    elif action == "rl_eval_stop_to_judge":
                        res = rm.rl_eval_stop_to_judge()
                    elif action == "rl_eval_judge":
                        res = rm.rl_eval_judge(data.get("outcome", ""))
                    elif action == "base_eval_load":
                        res = rm.base_eval_load(
                            ckpt_path=data.get("ckpt_path", ""),
                            ddim_steps=int(data["ddim_steps"]) if data.get("ddim_steps") is not None else None,
                            max_steps=int(data["max_steps"]) if data.get("max_steps") is not None else None,
                            fp16=data.get("fp16"),
                        )
                    elif action == "base_eval_unload":
                        res = rm.base_eval_unload()
                    elif action == "base_eval_start":
                        res = rm.base_eval_start(
                            max_steps=int(data["max_steps"]) if data.get("max_steps") is not None else None,
                            record_video=data.get("record_video"),
                        )
                    elif action == "base_eval_stop_to_judge":
                        res = rm.base_eval_stop_to_judge()
                    elif action == "base_eval_judge":
                        res = rm.base_eval_judge(data.get("outcome", ""))
                    elif action == "safe_reset":
                        res = rm.safe_reset()
                    elif action == "estop":
                        res = rm.estop()
                    elif action == "clear_estop":
                        res = rm.clear_estop()
                    elif action == "pose_guide_set":
                        res = rm.set_pose_guide(
                            enabled=data.get("enabled"),
                            cx=float(data["cx"]) if data.get("cx") is not None else None,
                            cy=float(data["cy"]) if data.get("cy") is not None else None,
                            length=float(data["length"]) if data.get("length") is not None else None,
                            width=float(data["width"]) if data.get("width") is not None else None,
                            angle_deg=float(data["angle_deg"]) if data.get("angle_deg") is not None else None,
                            alpha=float(data["alpha"]) if data.get("alpha") is not None else None,
                            auto_randomize=data.get("auto_randomize"),
                        )
                    elif action == "pose_guide_randomize":
                        res = rm.randomize_pose_guide()
                    else:
                        self._send_json(404, {"ok": False, "error": f"Unknown robot action: {action}"})
                        return
                    self._send_json(200 if res.get("ok", True) else 400, res)
                    return

                if path.startswith("/api/compute/"):
                    if gui.compute_manager is None:
                        if gui.role == "robot":
                            code, res = gui._proxy_request("POST", path, raw_body)
                            self._send_json(code, res)
                            return
                        self._send_json(400, {"ok": False, "error": "Compute manager unavailable"})
                        return
                    action = path[len("/api/compute/") :]
                    cm = gui.compute_manager
                    if action == "set_config":
                        res = cm.set_config(str(data.get("config_path", "")))
                    elif action == "hf_download":
                        res = cm.hf_download(
                            data.get("repo_id", ""),
                            token=data.get("token"),
                            revision=data.get("revision"),
                        )
                    elif action == "hf_upload":
                        res = cm.hf_upload(
                            data.get("repo_id", ""),
                            private=bool(data.get("private", False)),
                            token=data.get("token"),
                        )
                    elif action == "hf_upload_online":
                        res = cm.hf_upload_online(
                            data.get("repo_id", ""),
                            private=bool(data.get("private", False)),
                            token=data.get("token"),
                        )
                    elif action == "train_lane_start":
                        res = cm.train_lane_start(
                            mode=data.get("mode", "decoupled"),
                            z_dim=int(data.get("z_dim", 8)),
                            epochs=int(data.get("epochs", 500)),
                            device=data.get("device"),
                            dataset_dir=data.get("dataset_dir"),
                            save_dir=data.get("save_dir"),
                            config_path=data.get("config_path"),
                            wandb_project=data.get("wandb_project"),
                            wandb_name=data.get("wandb_name"),
                            wandb_enable=data.get("wandb_enable"),
                        )
                    elif action == "train_bc_start":
                        res = cm.train_bc_start(
                            steps=int(data.get("steps", 50000)),
                            batch_size=int(data.get("batch_size", 64)),
                            device=data.get("device"),
                            dataset_dir=data.get("dataset_dir"),
                            output_path=data.get("output_path"),
                            config_path=data.get("config_path"),
                            wandb_project=data.get("wandb_project"),
                            wandb_name=data.get("wandb_name"),
                            wandb_enable=data.get("wandb_enable"),
                        )
                    elif action == "job_stop":
                        res = cm.stop_job()
                    elif action == "learner_start":
                        res = cm.learner_start(
                            resume=bool(data.get("resume", False)),
                            run_mode=data.get("run_mode"),
                            run_label=data.get("run_label"),
                            force_overwrite=bool(data.get("force_overwrite", False)),
                            warmup_mode=data.get("warmup_mode", "noisy_base"),
                            warmup_pure_base_episodes=int(data.get("warmup_pure_base_episodes", 3)),
                            noise_scale=float(data.get("random_action_noise_scale", 0.04)),
                            action_noise_space=data.get("action_noise_space"),
                            ee_warmup_pos_noise_m=(
                                float(data["ee_warmup_pos_noise_m"])
                                if data.get("ee_warmup_pos_noise_m") is not None
                                else None
                            ),
                            ee_warmup_rot_noise_deg=(
                                float(data["ee_warmup_rot_noise_deg"])
                                if data.get("ee_warmup_rot_noise_deg") is not None
                                else None
                            ),
                            ee_rl_pos_noise_std_m=(
                                float(data["ee_rl_pos_noise_std_m"])
                                if data.get("ee_rl_pos_noise_std_m") is not None
                                else None
                            ),
                            ee_rl_rot_noise_std_deg=(
                                float(data["ee_rl_rot_noise_std_deg"])
                                if data.get("ee_rl_rot_noise_std_deg") is not None
                                else None
                            ),
                            learning_starts=int(data.get("learning_starts", 3000)),
                            target_utd=float(data.get("target_utd", 4.0)),
                            e2c_mode=data.get("e2c_mode", "decoupled"),
                            moving_avg_window=int(data.get("moving_avg_window", 50)),
                            progressive_exploration_enable=data.get("progressive_exploration_enable"),
                            progressive_exploration_start_steps=(
                                int(data["progressive_exploration_start_steps"])
                                if data.get("progressive_exploration_start_steps") is not None
                                else None
                            ),
                            progressive_exploration_end_steps=(
                                int(data["progressive_exploration_end_steps"])
                                if data.get("progressive_exploration_end_steps") is not None
                                else None
                            ),
                            progressive_exploration_granularity=data.get("progressive_exploration_granularity"),
                            device=data.get("device"),
                            dataset_dir=data.get("dataset_dir"),
                            bc_ckpt=data.get("bc_ckpt"),
                            e2c_dir=data.get("e2c_dir"),
                            work_dir=data.get("work_dir"),
                            config_path=data.get("config_path"),
                            wandb_project=data.get("wandb_project"),
                            wandb_name=data.get("wandb_name"),
                            wandb_enable=data.get("wandb_enable"),
                        )
                    elif action == "learner_stop":
                        res = cm.learner_stop()
                    elif action == "learner_set_warmup":
                        res = cm.learner_set_warmup(
                            warmup_mode=data.get("warmup_mode"),
                            warmup_pure_base_episodes=data.get("warmup_pure_base_episodes"),
                            random_action_noise_scale=data.get("random_action_noise_scale"),
                            action_noise_space=data.get("action_noise_space"),
                            ee_warmup_pos_noise_m=data.get("ee_warmup_pos_noise_m"),
                            ee_warmup_rot_noise_deg=data.get("ee_warmup_rot_noise_deg"),
                            ee_rl_pos_noise_std_m=data.get("ee_rl_pos_noise_std_m"),
                            ee_rl_rot_noise_std_deg=data.get("ee_rl_rot_noise_std_deg"),
                            progressive_exploration_enable=data.get("progressive_exploration_enable"),
                            progressive_exploration_start_steps=data.get("progressive_exploration_start_steps"),
                            progressive_exploration_end_steps=data.get("progressive_exploration_end_steps"),
                            progressive_exploration_granularity=data.get("progressive_exploration_granularity"),
                            force_finish_warmup=bool(data.get("force_finish_warmup", False)),
                            learner_host="127.0.0.1",
                        )
                    else:
                        self._send_json(404, {"ok": False, "error": f"Unknown compute action: {action}"})
                        return
                    self._send_json(200 if res.get("ok", True) else 400, res)
                    return

                if path == "/api/data_viewer/delete_episodes":
                    ds_dir_raw = str(data.get("dir", "")) if isinstance(data, dict) else ""
                    episodes = data.get("episodes", []) if isinstance(data, dict) else []
                    if gui.robot_manager is not None:
                        target_dir = gui.dataset_viewer.resolve_dataset_dir(ds_dir_raw)
                        if (
                            gui.robot_manager.state == "DEMO_RECORDING"
                            and target_dir.exists()
                            and target_dir.resolve() == gui.robot_manager.dataset_dir.resolve()
                        ):
                            self._send_json(
                                409,
                                {
                                    "ok": False,
                                    "error": "현재 해당 데이터셋에 녹화 중입니다. 녹화를 저장하거나 폐기한 뒤 삭제하세요.",
                                },
                            )
                            return
                    code, res = gui.dataset_viewer.delete_episodes(ds_dir_raw, episodes)
                    if code == 200 and gui.robot_manager is not None:
                        try:
                            if (
                                gui.dataset_viewer.resolve_dataset_dir(ds_dir_raw).resolve()
                                == gui.robot_manager.dataset_dir.resolve()
                            ):
                                gui.robot_manager._append_demo_log(
                                    f"Data Viewer 에피소드 삭제: {', '.join(res['deleted'])} — 남은 {res['num_episodes']}개"
                                )
                        except OSError:
                            pass
                    self._send_json(code, res)
                    return

                self.send_error(404, "Not Found")

        return _Handler
