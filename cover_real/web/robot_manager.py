from __future__ import annotations

import copy
import json
import os
import queue
import re
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from cover_real.cameras import MockCamera, create_camera, discover_v4l2_cameras
from cover_real.config_loader import build_rl_configs
from cover_real.constants import (
    DINO_CROP_SIZE,
    IMAGE_SIZE,
    MAIN_CAM_KEY,
    PIPER_ACTION_DIM,
    STATE_KEY,
    WRIST_CAM_KEY,
)
from cover_real.data.episode_dataset import EpisodeRecorder
from cover_real.data.hf_hub import upload_dataset_to_hub
from cover_real.envs.real_env import RealRobotEnv, build_safety_from_config
from cover_real.policies import load_policy
from cover_real.robots import MockRobot, create_robot
from cover_real.runtime.actor_runner import ActorRunner
from cover_real.teleop import MockTeleop, create_teleop

VALID_ROBOT_STATES = (
    "DISCONNECTED",
    "IDLE_READY",
    "TELEOP_FREE",
    "DEMO_RECORDING",
    "RL_RUNNING",
    "BASE_EVAL_RUNNING",
    "AWAITING_JUDGMENT",
    "RESETTING",
    "ESTOP",
)


def _draw_crop_guides(bgr: np.ndarray, cam_label: str | None = None) -> np.ndarray:
    """Overlay display-only Dataset (128x128) and Policy/LaNE (112x112) crop boxes on BGR frame."""
    h, w = bgr.shape[:2]
    side = min(h, w)
    # Guide 1 (Green): centered square -> Dataset 128x128 & RL ViT 84x84
    gx0 = (w - side) // 2
    gy0 = (h - side) // 2
    gx1 = min(w - 1, gx0 + side)
    gy1 = min(h - 1, gy0 + side)

    # Guide 2 (Yellow): inner 112/128 center crop -> Diffusion & LaNE DINOv2 112x112
    inner = max(1, int(round(side * (DINO_CROP_SIZE / IMAGE_SIZE[0]))))
    yx0 = (w - inner) // 2
    yy0 = (h - inner) // 2
    yx1 = min(w - 1, yx0 + inner)
    yy1 = min(h - 1, yy0 + inner)

    thickness = 2 if side >= 400 else 1
    font_scale = 0.65 if side >= 400 else 0.4
    text_y = 26 if side >= 400 else 16

    cv2.rectangle(bgr, (gx0, gy0), (gx1, gy1), (0, 255, 0), thickness)
    cv2.rectangle(bgr, (yx0, yy0), (yx1, yy1), (0, 255, 255), thickness)
    tag = f"{cam_label} (G:{IMAGE_SIZE[0]} Y:{DINO_CROP_SIZE})" if cam_label else f"G:{IMAGE_SIZE[0]} Y:{DINO_CROP_SIZE}"
    cv2.putText(bgr, tag, (10, text_y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 255, 0), thickness)
    return bgr


def _encode_rgb_jpeg(
    rgb: np.ndarray,
    quality: int = 75,
    *,
    draw_crop_guides: bool = False,
    cam_label: str | None = None,
) -> bytes:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if draw_crop_guides:
        _draw_crop_guides(bgr, cam_label=cam_label)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    return buf.tobytes() if ok else b""


def _make_placeholder_jpeg(label: str) -> bytes:
    img = np.zeros((240, 320, 3), dtype=np.uint8)
    img[:] = (24, 28, 36)
    cv2.putText(img, label, (22, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (148, 163, 184), 2)
    return _encode_rgb_jpeg(img, quality=70)


_EVAL_VIDEO_TRIAL_RE = re.compile(r"^trial_(\d+)_")
_EVAL_VIDEO_FILE_RE = re.compile(r"^trial_(\d+)_(success|failed)_(\d+)steps\.mp4$")


def _sanitize_ckpt_dir_name(ckpt_path: str | Path) -> str:
    stem = Path(ckpt_path).stem.strip()
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._")
    return cleaned or "base_policy"


def _resize_to_max_height(rgb: np.ndarray, max_height: int = 360) -> np.ndarray:
    h, w = rgb.shape[:2]
    if h <= max_height:
        return rgb.copy()
    scale = max_height / float(h)
    new_w = max(2, int(round(w * scale)))
    return cv2.resize(rgb, (new_w, max_height), interpolation=cv2.INTER_AREA)


def _find_ffmpeg_exe() -> str | None:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg  # type: ignore

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _save_side_by_side_video(
    frames: list[tuple[np.ndarray, np.ndarray]],
    out_path: Path,
    fps: float,
    *,
    header_label: str = "",
) -> Path | None:
    if not frames:
        return None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    m0, w0 = frames[0]
    target_h = int(m0.shape[0])
    if target_h % 2 == 1:
        target_h = max(2, target_h - 1)

    def _concat_bgr(m_rgb: np.ndarray, w_rgb: np.ndarray, step_idx: int) -> np.ndarray:
        if m_rgb.shape[0] != target_h:
            mw = max(2, int(round(m_rgb.shape[1] * (target_h / float(m_rgb.shape[0])))))
            m_rgb = cv2.resize(m_rgb, (mw, target_h), interpolation=cv2.INTER_AREA)
        if w_rgb.shape[0] != target_h:
            ww = max(2, int(round(w_rgb.shape[1] * (target_h / float(w_rgb.shape[0])))))
            w_rgb = cv2.resize(w_rgb, (ww, target_h), interpolation=cv2.INTER_AREA)
        m_bgr = cv2.cvtColor(m_rgb, cv2.COLOR_RGB2BGR)
        w_bgr = cv2.cvtColor(w_rgb, cv2.COLOR_RGB2BGR)
        cv2.putText(m_bgr, "MAIN", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
        cv2.putText(w_bgr, "WRIST", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        combined = np.hstack([m_bgr, w_bgr])
        if combined.shape[1] % 2 == 1:
            combined = combined[:, :-1, :]
        tag = f"{header_label} | step {step_idx + 1}/{len(frames)}" if header_label else f"step {step_idx + 1}/{len(frames)}"
        cv2.putText(
            combined,
            tag,
            (8, max(20, target_h - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        return np.ascontiguousarray(combined)

    first_frame = _concat_bgr(m0, w0, 0)
    out_h, out_w = first_frame.shape[:2]
    eff_fps = max(1.0, float(fps))
    tmp_path = out_path.with_name(f".{out_path.stem}.tmp.{os.getpid()}{out_path.suffix}")

    # Prefer standard H.264 (yuv420p, +faststart) via ffmpeg for universal player/browser compatibility
    ffmpeg_exe = _find_ffmpeg_exe()
    if ffmpeg_exe:
        cmd = [
            ffmpeg_exe,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{out_w}x{out_h}",
            "-r",
            f"{eff_fps:.3f}",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "23",
            "-threads",
            "2",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(tmp_path),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        try:
            assert proc.stdin is not None
            proc.stdin.write(first_frame.tobytes())
            for idx in range(1, len(frames)):
                proc.stdin.write(_concat_bgr(frames[idx][0], frames[idx][1], idx).tobytes())
            proc.stdin.close()
            proc.wait(timeout=60.0)
            if proc.returncode == 0 and tmp_path.is_file() and tmp_path.stat().st_size > 0:
                os.replace(tmp_path, out_path)
                return out_path
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        finally:
            if proc.stderr is not None:
                proc.stderr.close()
        tmp_path.unlink(missing_ok=True)

    writer = None
    for codec in ("avc1", "mp4v", "MJPG"):
        cand = cv2.VideoWriter(str(tmp_path), cv2.VideoWriter_fourcc(*codec), eff_fps, (out_w, out_h))
        if cand.isOpened():
            writer = cand
            break
        cand.release()
    if writer is None:
        tmp_path.unlink(missing_ok=True)
        return None

    try:
        writer.write(first_frame)
        for idx in range(1, len(frames)):
            writer.write(_concat_bgr(frames[idx][0], frames[idx][1], idx))
    finally:
        writer.release()

    os.replace(tmp_path, out_path)
    return out_path


@dataclass
class _Command:
    name: str
    kwargs: dict[str, Any] = field(default_factory=dict)
    done: threading.Event = field(default_factory=threading.Event)
    result: dict[str, Any] = field(default_factory=dict)


class RobotSessionManager:
    """Single-thread hardware & state-machine manager for PiPER + Dual InnoMaker + Pico VR + RL Actor."""

    def __init__(
        self,
        *,
        repo_root: str | Path,
        cfg: dict[str, Any],
        mock: bool = False,
        learner_host: str = "127.0.0.1",
        server_url: str | None = None,
        device: str = "cpu",
        fp16_base: bool = False,
    ):
        self.repo_root = Path(repo_root)
        self.cfg = copy.deepcopy(cfg)
        self.mock = bool(mock)
        self.learner_host = learner_host
        self.server_url = server_url.rstrip("/") if server_url else None
        self.device = device
        self.fp16_base = bool(fp16_base or cfg.get("fp16_base", False))
        self.task_name = str(cfg.get("task_name", "piper_task"))
        self._dataset_dir: Path = self.repo_root / "data" / self.task_name

        self.state = "DISCONNECTED"
        self._state_lock = threading.Lock()
        self._estop_event = threading.Event()
        self._stop_event = threading.Event()
        self._cmd_q: queue.Queue[_Command] = queue.Queue()

        self._env: RealRobotEnv | None = None
        self._teleop: Any | None = None
        self._recorder: EpisodeRecorder | None = None
        self._actor: ActorRunner | None = None

        self._discovered_cameras: list[dict[str, Any]] = []
        self._latest_state_deg: list[float] = [0.0] * PIPER_ACTION_DIM
        self._latest_ee_pos: list[float] | None = None
        self._last_ws_violation: str | None = None
        self._watchdog_status: dict[str, Any] = {"ok": True, "reason": None}
        self._last_error: str | None = None
        self._last_event: str = "Initialized"
        self._rl_step: int = 0
        self._rl_max_steps: int = int(self.cfg.get("max_episode_steps", 450))
        self._rl_mode: str = "rl"
        self._rl_rollout_kind: str = "train"
        self._demo_step: int = 0
        self._demo_logs: deque[str] = deque(maxlen=100)
        self._sim_batch_remaining: int = 0
        self._sim_batch_target: int = 0
        self._sim_batch_attempts_left: int = 0
        self._local_rl_history: list[dict[str, Any]] = []

        self._base_eval_policy: Any | None = None
        self._base_eval_meta: dict[str, Any] = {}
        self._base_eval_step: int = 0
        self._base_eval_max_steps: int = int(self.cfg.get("max_episode_steps", 450))
        self._base_eval_infer_ms_list: list[float] = []
        self._base_eval_chunk_ms_list: list[float] = []
        self._base_eval_last_infer_ms: float | None = None
        self._base_eval_record_video: bool = True
        self._base_eval_frames: list[tuple[np.ndarray, np.ndarray]] = []
        self._base_eval_ckpt_dir_name: str = ""
        self._base_eval_video_threads: list[threading.Thread] = []
        self._base_eval_video_lock = threading.Lock()
        self._base_eval_inflight_records: dict[Path, dict[str, Any]] = {}
        self._base_eval_session_meta: dict[Path, dict[str, Any]] = {}
        self._active_eval_kind: str = "rl"

        self._hf_lock = threading.Lock()
        self._hf_status: dict[str, Any] = {"state": "idle", "message": "", "error": None}

        self._frame_lock = threading.Lock()
        self._frame_cond = threading.Condition(self._frame_lock)
        self._placeholder_jpegs = {
            "main": _make_placeholder_jpeg("MAIN CAM OFFLINE"),
            "wrist": _make_placeholder_jpeg("WRIST CAM OFFLINE"),
        }
        self._latest_jpegs: dict[str, bytes] = dict(self._placeholder_jpegs)
        self._last_jpeg_encode_ts: float = 0.0
        self._frame_seq: int = 0

        self._init_recorder()
        self._thread = threading.Thread(target=self._control_loop, daemon=True)
        self._thread.start()

    @property
    def dataset_dir(self) -> Path:
        return self._dataset_dir

    def _rel_path(self, p: Path) -> str:
        try:
            return str(p.relative_to(self.repo_root))
        except ValueError:
            return str(p)

    def _list_available_local_bc_ckpts(self) -> list[str]:
        found: set[str] = set()
        roots = [
            (self.repo_root / "checkpoints", self.repo_root),
            (self.repo_root / "data" / ".bc_eval_cache" / "checkpoints", self.repo_root / "data" / ".bc_eval_cache"),
        ]
        for scan_root, rel_base in roots:
            if not scan_root.exists():
                continue
            for pt in scan_root.rglob("*.pt"):
                if not pt.is_file() or pt.name.startswith("e2c_") or pt.stem.endswith("_train_state"):
                    continue
                try:
                    found.add(pt.relative_to(rel_base).as_posix())
                except ValueError:
                    pass
        return sorted(found)

    def _writable_base_eval_cache_path(self, rel_ckpt: str) -> Path:
        dst = self.repo_root / rel_ckpt
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            probe = dst.parent / f".write_probe.{os.getpid()}"
            probe.write_bytes(b"ok")
            probe.unlink(missing_ok=True)
            return dst
        except OSError:
            fallback = self.repo_root / "data" / ".bc_eval_cache" / rel_ckpt
            fallback.parent.mkdir(parents=True, exist_ok=True)
            return fallback

    def _resolve_or_download_bc_ckpt(self, ckpt_path: str) -> tuple[Path, bool]:
        raw_str = (ckpt_path or "").strip() or f"checkpoints/{self.task_name}/base/bc_policy.pt"
        raw_p = Path(raw_str).expanduser()
        if raw_p.is_absolute():
            if raw_p.is_file():
                return raw_p, False
            raise FileNotFoundError(f"Base BC checkpoint not found: {raw_p}")

        cand_primary = self.repo_root / raw_p
        cand_cache = self.repo_root / "data" / ".bc_eval_cache" / raw_p

        if self.server_url:
            q_path = urllib.parse.quote(raw_p.as_posix())
            meta_url = f"{self.server_url}/api/compute/bc_ckpt_meta?path={q_path}"
            meta: dict[str, Any] | None = None
            try:
                with urllib.request.urlopen(meta_url, timeout=10.0) as resp:
                    meta = json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                try:
                    err_body = json.loads(e.read().decode("utf-8"))
                    err_msg = err_body.get("error", str(e))
                except Exception:
                    err_msg = str(e)
                if cand_primary.is_file():
                    return cand_primary, False
                if cand_cache.is_file():
                    return cand_cache, False
                raise RuntimeError(f"Server checkpoint query failed ({meta_url}): {err_msg}") from e
            except Exception as exc:
                if cand_primary.is_file():
                    return cand_primary, False
                if cand_cache.is_file():
                    return cand_cache, False
                raise RuntimeError(f"Failed to contact Server PC for checkpoint metadata ({meta_url}): {exc}") from exc

            if meta and meta.get("ok"):
                rel_ckpt = str(meta["rel_path"])
                r_size = int(meta["size"])
                r_mtime_ns = int(meta["mtime_ns"])

                def _matches_remote(local_p: Path) -> bool:
                    if not local_p.is_file():
                        return False
                    sidecar = local_p.with_name(f".{local_p.name}.meta.json")
                    if sidecar.is_file():
                        try:
                            sc = json.loads(sidecar.read_text(encoding="utf-8"))
                            if int(sc.get("size", -1)) == r_size and int(sc.get("mtime_ns", -1)) == r_mtime_ns:
                                return True
                        except Exception:
                            pass
                    try:
                        st = local_p.stat()
                        return int(st.st_size) == r_size and abs(int(st.st_mtime_ns) - r_mtime_ns) <= 1000
                    except OSError:
                        return False

                for existing in (self.repo_root / rel_ckpt, self.repo_root / "data" / ".bc_eval_cache" / rel_ckpt):
                    if _matches_remote(existing):
                        return existing, False

                dl_dst = self._writable_base_eval_cache_path(rel_ckpt)
                dl_url = f"{self.server_url}/api/compute/download_bc_ckpt?path={urllib.parse.quote(rel_ckpt)}"
                tmp_dst = dl_dst.with_name(f".{dl_dst.name}.tmp.{os.getpid()}")
                try:
                    with urllib.request.urlopen(dl_url, timeout=120.0) as resp, open(tmp_dst, "wb") as fp:
                        while True:
                            chunk = resp.read(1024 * 1024)
                            if not chunk:
                                break
                            fp.write(chunk)
                    os.replace(tmp_dst, dl_dst)
                    sidecar = dl_dst.with_name(f".{dl_dst.name}.meta.json")
                    sidecar.write_text(
                        json.dumps({"size": r_size, "mtime_ns": r_mtime_ns}),
                        encoding="utf-8",
                    )
                    return dl_dst, True
                except Exception:
                    tmp_dst.unlink(missing_ok=True)
                    raise

        if cand_primary.is_file():
            return cand_primary, False
        if cand_cache.is_file():
            return cand_cache, False
        raise FileNotFoundError(f"Base BC checkpoint not found locally: {cand_primary}")

    def _resolve_dataset_dir(self, raw: str | None) -> Path:
        s = (raw or "").strip()
        if not s:
            return self.repo_root / "data" / self.task_name
        p = Path(s).expanduser()
        if p.is_absolute():
            return p
        if "/" not in s and "\\" not in s:
            return self.repo_root / "data" / s
        return self.repo_root / p

    def _list_available_datasets(self) -> list[dict[str, Any]]:
        data_root = self.repo_root / "data"
        seen: dict[str, dict[str, Any]] = {}
        if data_root.exists():
            dirs: list[Path] = [d for d in sorted(data_root.iterdir()) if d.is_dir()]
            for meta_p in sorted(data_root.rglob("meta.json")):
                if meta_p.parent not in dirs:
                    dirs.append(meta_p.parent)
            for ds_dir in sorted(set(dirs), key=lambda d: self._rel_path(d)):
                rel = self._rel_path(ds_dir)
                item: dict[str, Any] = {"path": rel, "num_episodes": 0, "total_frames": 0}
                meta_p = ds_dir / "meta.json"
                if meta_p.exists():
                    try:
                        meta = json.loads(meta_p.read_text(encoding="utf-8"))
                        item["num_episodes"] = int(meta.get("num_episodes", 0))
                        item["total_frames"] = int(meta.get("total_frames", 0))
                    except Exception:
                        pass
                else:
                    item["num_episodes"] = len(list(ds_dir.glob("episode_*.npz")))
                seen[rel] = item
        cur_rel = self._rel_path(self.dataset_dir)
        if cur_rel not in seen:
            seen[cur_rel] = {
                "path": cur_rel,
                "num_episodes": self._recorder.num_saved_episodes if self._recorder is not None else 0,
                "total_frames": 0,
            }
        return [seen[k] for k in sorted(seen.keys())]

    def _init_recorder(self) -> None:
        self._recorder = EpisodeRecorder(
            self.dataset_dir,
            robot_type=str(self.cfg["robot"]["type"]),
            fps=float(self.cfg["control_freq"]),
            state_dim=PIPER_ACTION_DIM,
            action_dim=PIPER_ACTION_DIM,
        )

    def _append_demo_log(self, message: str) -> None:
        ts = time.strftime("%H:%M:%S")
        with self._state_lock:
            self._demo_logs.append(f"[{ts}] {message}")

    def _list_saved_episodes(self) -> tuple[list[dict[str, Any]], int]:
        if not self.dataset_dir.exists():
            return [], 0
        ep_files = sorted(self.dataset_dir.glob("episode_*.npz"))
        if not ep_files:
            return [], 0
        ep_lengths: list[int] = []
        fps = float(self.cfg.get("control_freq", 20.0))
        meta_path = self.dataset_dir / "meta.json"
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                ep_lengths = [int(x) for x in meta.get("episode_lengths", [])]
                fps = float(meta.get("fps", fps))
            except Exception:
                ep_lengths = []
        episodes: list[dict[str, Any]] = []
        for idx, f in enumerate(ep_files):
            try:
                size_mb = round(f.stat().st_size / (1024 * 1024), 2)
            except OSError:
                size_mb = 0.0
            steps = ep_lengths[idx] if idx < len(ep_lengths) else None
            duration_s = round(steps / fps, 1) if (steps is not None and fps > 0) else None
            episodes.append(
                {
                    "index": idx,
                    "filename": f.name,
                    "steps": steps,
                    "duration_s": duration_s,
                    "size_mb": size_mb,
                }
            )
        total_frames = int(sum(ep_lengths)) if ep_lengths else 0
        return episodes, total_frames

    def _set_state(self, new_state: str, event: str | None = None, error: str | None = None) -> None:
        assert new_state in VALID_ROBOT_STATES
        with self._state_lock:
            self.state = new_state
            if event is not None:
                self._last_event = event
            if error is not None:
                self._last_error = error

    def _update_frames(self, raw_display: dict[str, np.ndarray], *, force: bool = False) -> None:
        now = time.monotonic()
        if not force and (now - self._last_jpeg_encode_ts) < 0.066:
            return
        encoded = {}
        for k in ("main", "wrist"):
            if k in raw_display:
                encoded[k] = _encode_rgb_jpeg(raw_display[k], draw_crop_guides=True, cam_label=k)
        if encoded:
            with self._frame_cond:
                self._latest_jpegs.update(encoded)
                self._last_jpeg_encode_ts = now
                self._frame_seq += 1
                self._frame_cond.notify_all()

    def get_latest_jpeg(self, cam_name: str) -> bytes:
        with self._frame_lock:
            return self._latest_jpegs.get(cam_name, self._placeholder_jpegs.get(cam_name, b""))

    def wait_next_jpeg(self, cam_name: str, last_seq: int, timeout: float = 1.0) -> tuple[bytes, int]:
        with self._frame_cond:
            self._frame_cond.wait_for(lambda: self._frame_seq > last_seq or self._stop_event.is_set(), timeout=timeout)
            return self._latest_jpegs.get(cam_name, self._placeholder_jpegs.get(cam_name, b"")), self._frame_seq

    def _enqueue(self, name: str, timeout: float = 30.0, **kwargs) -> dict[str, Any]:
        cmd = _Command(name=name, kwargs=kwargs)
        self._cmd_q.put(cmd)
        if not cmd.done.wait(timeout=timeout):
            return {"ok": False, "error": f"Command '{name}' timed out after {timeout}s"}
        return cmd.result

    def discover_cameras(self) -> dict[str, Any]:
        if self.mock:
            cams = [
                {"path": "mock://main", "device": "mock0", "name": "Mock InnoMaker Main", "width": 640, "height": 480, "fps": 30},
                {"path": "mock://wrist", "device": "mock1", "name": "Mock InnoMaker Wrist", "width": 640, "height": 480, "fps": 30},
            ]
        else:
            cams = discover_v4l2_cameras()
        with self._state_lock:
            self._discovered_cameras = cams
        return {"ok": True, "cameras": cams}

    def update_camera_config(self, cam_key: str, updates: dict[str, Any]) -> dict[str, Any]:
        return self._enqueue("update_camera_config", cam_key=cam_key, updates=updates)

    def connect(self) -> dict[str, Any]:
        return self._enqueue("connect")

    def disconnect(self) -> dict[str, Any]:
        return self._enqueue("disconnect")

    def teleop_start(self) -> dict[str, Any]:
        return self._enqueue("teleop_start")

    def teleop_stop(self) -> dict[str, Any]:
        return self._enqueue("teleop_stop")

    def demo_start(self) -> dict[str, Any]:
        return self._enqueue("demo_start")

    def demo_save(self) -> dict[str, Any]:
        return self._enqueue("demo_save")

    def demo_discard(self) -> dict[str, Any]:
        return self._enqueue("demo_discard")

    def demo_delete_last(self) -> dict[str, Any]:
        return self._enqueue("demo_delete_last")

    def demo_collect_sim_batch(self, num_episodes: int = 10) -> dict[str, Any]:
        return self._enqueue("demo_collect_sim_batch", num_episodes=num_episodes)

    def set_dataset_dir(self, dataset_dir: str) -> dict[str, Any]:
        return self._enqueue("set_dataset_dir", dataset_dir=dataset_dir)

    def rl_connect_learner(self, host: str | None = None, port: int | None = None) -> dict[str, Any]:
        return self._enqueue("rl_connect_learner", timeout=90.0, host=host, port=port)

    def rl_start_episode(self, rollout_kind: str = "train") -> dict[str, Any]:
        return self._enqueue("rl_start_episode", rollout_kind=rollout_kind)

    def rl_stop_to_judge(self) -> dict[str, Any]:
        return self._enqueue("rl_stop_to_judge")

    def rl_judge(self, outcome: str) -> dict[str, Any]:
        return self._enqueue("rl_judge", outcome=outcome)

    def base_eval_load(
        self,
        *,
        ckpt_path: str = "",
        ddim_steps: int | None = None,
        max_steps: int | None = None,
        fp16: bool | None = None,
    ) -> dict[str, Any]:
        return self._enqueue(
            "base_eval_load",
            timeout=150.0,
            ckpt_path=ckpt_path,
            ddim_steps=ddim_steps,
            max_steps=max_steps,
            fp16=fp16,
        )

    def base_eval_unload(self) -> dict[str, Any]:
        return self._enqueue("base_eval_unload")

    def _writable_eval_video_dir(self, ckpt_dir_name: str) -> Path:
        rel_dir = Path("outputs") / self.task_name / "eval_videos" / "base" / ckpt_dir_name
        dst_dir = self.repo_root / rel_dir
        try:
            dst_dir.mkdir(parents=True, exist_ok=True)
            probe = dst_dir / f".write_probe.{os.getpid()}"
            probe.write_bytes(b"ok")
            probe.unlink(missing_ok=True)
            return dst_dir
        except OSError:
            fallback = self.repo_root / "data" / ".eval_videos" / self.task_name / "base" / ckpt_dir_name
            fallback.mkdir(parents=True, exist_ok=True)
            return fallback

    def _next_eval_video_trial_index(self, out_dir: Path) -> int:
        max_idx = 0
        if out_dir.exists():
            try:
                for entry in out_dir.iterdir():
                    m = _EVAL_VIDEO_TRIAL_RE.match(entry.name)
                    if m:
                        max_idx = max(max_idx, int(m.group(1)))
            except OSError:
                pass
        with self._base_eval_video_lock:
            for p in self._base_eval_inflight_records.keys():
                if p.parent == out_dir:
                    m = _EVAL_VIDEO_TRIAL_RE.match(p.name)
                    if m:
                        max_idx = max(max_idx, int(m.group(1)))
        return max_idx + 1

    def _scan_base_eval_history(
        self, ckpt_path: str | None
    ) -> tuple[list[dict[str, Any]], str | None, str | None]:
        raw_ckpt = (ckpt_path or "").strip()
        if not raw_ckpt:
            return [], None, None
        stem = Path(raw_ckpt).stem.strip()
        ckpt_dir_name = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._")
        if not ckpt_dir_name:
            return [], None, None

        primary_dir = self.repo_root / "outputs" / self.task_name / "eval_videos" / "base" / ckpt_dir_name
        fallback_dir = self.repo_root / "data" / ".eval_videos" / self.task_name / "base" / ckpt_dir_name

        with self._base_eval_video_lock:
            inflight = {
                p: dict(r)
                for p, r in self._base_eval_inflight_records.items()
                if p.parent in (primary_dir, fallback_dir)
            }
            session_meta = {
                p: dict(r)
                for p, r in self._base_eval_session_meta.items()
                if p.parent in (primary_dir, fallback_dir)
            }

        by_key: dict[tuple[int, str], dict[str, Any]] = {}
        primary_has_items = False
        fallback_has_items = False
        for scan_dir in (fallback_dir, primary_dir):
            if not scan_dir.is_dir():
                continue
            try:
                with os.scandir(scan_dir) as it:
                    for entry in it:
                        try:
                            if not entry.is_file():
                                continue
                        except OSError:
                            continue
                        m = _EVAL_VIDEO_FILE_RE.match(entry.name)
                        if not m:
                            continue
                        trial_num = int(m.group(1))
                        outcome = m.group(2)
                        steps = int(m.group(3))
                        p = scan_dir / entry.name
                        meta = session_meta.get(p)
                        item = {
                            "trial": trial_num,
                            "ckpt_trial": trial_num,
                            "outcome": outcome,
                            "success": outcome == "success",
                            "steps": steps,
                            "avg_infer_ms": meta.get("avg_infer_ms") if meta else None,
                            "avg_chunk_ms": meta.get("avg_chunk_ms") if meta else None,
                            "ckpt": (meta.get("ckpt") if meta and meta.get("ckpt") else raw_ckpt),
                            "ddim_steps": meta.get("ddim_steps") if meta else None,
                            "video_path": self._rel_path(p),
                        }
                        by_key[(trial_num, entry.name)] = item
                        if scan_dir == primary_dir:
                            primary_has_items = True
                        else:
                            fallback_has_items = True
            except OSError:
                pass

        for p, rec in inflight.items():
            trial_num = rec.get("trial")
            if trial_num is None:
                continue
            key = (int(trial_num), p.name)
            if key not in by_key:
                by_key[key] = dict(rec)
                if p.parent == primary_dir:
                    primary_has_items = True
                elif p.parent == fallback_dir:
                    fallback_has_items = True

        items = sorted(by_key.values(), key=lambda x: (int(x["trial"]), str(x.get("video_path") or "")))
        last_video_path = items[-1]["video_path"] if items else None
        if not primary_has_items and fallback_has_items:
            active_dir = fallback_dir
        elif primary_dir.exists() or not fallback_dir.exists():
            active_dir = primary_dir
        else:
            active_dir = fallback_dir
        return items, last_video_path, self._rel_path(active_dir)

    def _list_available_eval_video_ckpts(self) -> list[str]:
        found: set[str] = set()
        roots = (
            self.repo_root / "outputs" / self.task_name / "eval_videos" / "base",
            self.repo_root / "data" / ".eval_videos" / self.task_name / "base",
        )
        for root in roots:
            if not root.is_dir():
                continue
            try:
                with os.scandir(root) as it:
                    for sub in it:
                        try:
                            if not sub.is_dir():
                                continue
                            with os.scandir(sub.path) as files:
                                if any(f.is_file() and _EVAL_VIDEO_FILE_RE.match(f.name) for f in files):
                                    found.add(sub.name)
                        except OSError:
                            continue
            except OSError:
                continue
        return sorted(found)

    def get_base_eval_history(self, ckpt_path: str | None = None) -> dict[str, Any]:
        with self._state_lock:
            loaded_ckpt = str(self._base_eval_meta.get("ckpt_path") or "").strip()
        effective_ckpt = (ckpt_path or "").strip() or loaded_ckpt
        hist, last_vid, hist_dir = self._scan_base_eval_history(effective_ckpt)
        be_trials = len(hist)
        be_succ = sum(1 for x in hist if x.get("success"))
        return {
            "ok": True,
            "ckpt_path": effective_ckpt or None,
            "history_ckpt": effective_ckpt or None,
            "history_dir": hist_dir,
            "num_episodes": be_trials,
            "num_successes": be_succ,
            "success_rate": round(be_succ / be_trials, 4) if be_trials > 0 else 0.0,
            "last_video_path": last_vid,
            "history": hist,
        }

    def base_eval_start(self, max_steps: int | None = None, record_video: bool | None = None) -> dict[str, Any]:
        return self._enqueue("base_eval_start", max_steps=max_steps, record_video=record_video)

    def base_eval_stop_to_judge(self) -> dict[str, Any]:
        return self._enqueue("base_eval_stop_to_judge")

    def base_eval_judge(self, outcome: str) -> dict[str, Any]:
        return self._enqueue("base_eval_judge", outcome=outcome)

    def safe_reset(self) -> dict[str, Any]:
        return self._enqueue("safe_reset")

    def _reset_duration(self) -> float:
        return 0.0 if (self.mock or self.cfg.get("robot", {}).get("type") == "sim_piper") else 4.0

    def _trigger_watchdog_stop(self, reason: str) -> None:
        self._estop_event.set()
        self._sim_batch_remaining = 0
        self._sim_batch_target = 0
        self._sim_batch_attempts_left = 0
        if self._env is not None:
            self._env.robot.emergency_stop()
        if self._recorder is not None and self.state == "DEMO_RECORDING":
            self._recorder.discard_episode()
            self._append_demo_log(f"WATCHDOG 중단 및 녹화 폐기: {reason}")
        if self._actor is not None and self._actor._active_ep is not None:
            self._actor.finalize_episode("discarded")
        with self._state_lock:
            self._watchdog_status = {"ok": False, "reason": reason}
        self._set_state("ESTOP", event=f"WATCHDOG STOP: {reason}", error=f"Watchdog triggered: {reason}")

    def estop(self) -> dict[str, Any]:
        self._estop_event.set()
        env = self._env
        if env is not None:
            env.robot.emergency_stop()
        res = self._enqueue("estop", timeout=5.0)
        if not res.get("ok") and self.state != "ESTOP":
            self._set_state("ESTOP", event="EMERGENCY STOP ACTIVATED")
        return res

    def clear_estop(self) -> dict[str, Any]:
        return self._enqueue("clear_estop")

    def hf_upload(self, repo_id: str, *, private: bool = False, token: str | None = None) -> dict[str, Any]:
        if not repo_id:
            return {"ok": False, "error": "repo_id is required"}
        with self._hf_lock:
            if self._hf_status.get("state") == "running":
                return {"ok": False, "error": "Upload already running"}
            self._hf_status = {"state": "running", "action": "upload", "repo_id": repo_id, "message": "Uploading...", "error": None}

        def _worker():
            try:
                res = upload_dataset_to_hub(self.dataset_dir, repo_id, token=token or None, private=private)
                with self._hf_lock:
                    self._hf_status = {
                        "state": "done",
                        "action": "upload",
                        "repo_id": repo_id,
                        "url": res["url"],
                        "message": f"Uploaded {res['num_episodes']} episodes -> {res['url']}",
                        "error": None,
                    }
            except Exception as e:
                with self._hf_lock:
                    self._hf_status = {"state": "error", "action": "upload", "repo_id": repo_id, "message": "", "error": str(e)}

        threading.Thread(target=_worker, daemon=True).start()
        return {"ok": True, "started": True}

    def _exec_cmd(self, cmd: _Command) -> dict[str, Any]:
        name = cmd.name
        kw = cmd.kwargs

        if name == "update_camera_config":
            cam_key = kw["cam_key"]
            if cam_key not in self.cfg["cameras"]:
                return {"ok": False, "error": f"Unknown camera key {cam_key!r}"}
            if self.state != "DISCONNECTED":
                return {"ok": False, "error": "Disconnect hardware before editing camera parameters."}
            cam_cfg = self.cfg["cameras"][cam_key]
            for k in ("index_or_path", "exposure", "wb_temperature", "rotation"):
                if k in kw["updates"] and kw["updates"][k] is not None:
                    cam_cfg[k] = kw["updates"][k]
            return {"ok": True, "camera": cam_cfg}

        if name == "set_dataset_dir":
            if self.state == "DEMO_RECORDING":
                return {"ok": False, "error": "Cannot change dataset path while recording."}
            target = self._resolve_dataset_dir(kw.get("dataset_dir"))
            self._dataset_dir = target
            self._init_recorder()
            self._demo_step = 0
            rel = self._rel_path(self._dataset_dir)
            self._append_demo_log(f"저장 경로 변경: {rel} (기존 에피소드 {self._recorder.num_saved_episodes}개)")
            self._set_state(self.state, event=f"Dataset dir -> {rel}")
            return {
                "ok": True,
                "dataset_dir": str(self._dataset_dir),
                "dataset_dir_rel": rel,
                "num_saved_episodes": self._recorder.num_saved_episodes,
            }

        if name == "connect":
            if self._env is not None:
                return {"ok": True, "state": self.state}
            if self.mock:
                robot = MockRobot(action_dim=PIPER_ACTION_DIM)
                cams = {"main": MockCamera(640, 480, 90), "wrist": MockCamera(640, 480, 145)}
                teleop = MockTeleop(action_dim=PIPER_ACTION_DIM)
            else:
                robot = create_robot(self.cfg["robot"])
                cams = {k: create_camera(v) for k, v in self.cfg["cameras"].items()}
                teleop = create_teleop(self.cfg["teleop"])

            limits = None
            if "joint_limits_min_deg" in self.cfg and "joint_limits_max_deg" in self.cfg:
                limits = (np.array(self.cfg["joint_limits_min_deg"]), np.array(self.cfg["joint_limits_max_deg"]))
            ws_bounds, watchdog_cfg = build_safety_from_config(self.cfg)
            env = RealRobotEnv(
                robot=robot,
                cameras=cams,
                control_freq=float(self.cfg["control_freq"]),
                max_step_delta_deg=self.cfg.get("max_step_delta_deg", 12.0),
                joint_limits_deg=limits,
                workspace_bounds=ws_bounds,
                watchdog_cfg=watchdog_cfg,
            )
            env.connect()
            teleop.connect()
            self._estop_event.clear()
            obs, info = env.safe_reset(
                open_gripper_first=True,
                move_to_init=not self.mock,
                duration=self._reset_duration(),
                cancel_event=self._estop_event,
            )
            self._env = env
            self._teleop = teleop
            self._latest_state_deg = obs[STATE_KEY].numpy().tolist()
            self._latest_ee_pos = info.get("ee_pos")
            self._last_ws_violation = None
            self._watchdog_status = {"ok": True, "reason": None}
            self._update_frames(info["raw_display"], force=True)
            if self._estop_event.is_set():
                self._set_state("ESTOP", event="EMERGENCY STOP ACTIVATED")
                return {"ok": False, "error": "Aborted by E-STOP during connect", "state": self.state}
            self._set_state("IDLE_READY", event="Hardware connected & ready", error=None)
            return {"ok": True, "state": self.state}

        if name == "disconnect":
            self._sim_batch_remaining = 0
            self._sim_batch_target = 0
            self._sim_batch_attempts_left = 0
            self._cleanup_hardware()
            self._set_state("DISCONNECTED", event="Hardware disconnected")
            return {"ok": True, "state": self.state}

        if name == "estop":
            self._estop_event.set()
            self._sim_batch_remaining = 0
            self._sim_batch_target = 0
            self._sim_batch_attempts_left = 0
            if self._env is not None:
                self._env.robot.emergency_stop()
            if self._recorder is not None:
                self._recorder.discard_episode()
            if self._actor is not None and self._actor._active_ep is not None:
                self._actor.finalize_episode("discarded")
            self._set_state("ESTOP", event="EMERGENCY STOP ACTIVATED")
            return {"ok": True, "state": self.state}

        if name == "clear_estop":
            if self.state != "ESTOP":
                return {"ok": True, "state": self.state}
            if self._env is not None:
                try:
                    self._env.robot.resume_from_estop()
                except Exception as e:
                    self._estop_event.set()
                    self._set_state("ESTOP", error=f"Failed to resume from E-STOP: {e}")
                    return {"ok": False, "error": f"Failed to resume from E-STOP: {e}", "state": self.state}
                self._estop_event.clear()
                self._watchdog_status = {"ok": True, "reason": None}
                self._set_state("IDLE_READY", event="E-STOP cleared", error=None)
            else:
                self._estop_event.clear()
                self._set_state("DISCONNECTED", event="E-STOP cleared", error=None)
            return {"ok": True, "state": self.state}

        if self._estop_event.is_set() or self.state == "ESTOP":
            return {"ok": False, "error": "System is in ESTOP state. Clear E-STOP first."}

        if self._env is None:
            return {"ok": False, "error": "Hardware is not connected."}

        if name == "safe_reset":
            if self.state in ("DEMO_RECORDING", "RL_RUNNING"):
                return {"ok": False, "error": f"Stop active episode before resetting (state={self.state})"}
            prev = self.state
            self._set_state("RESETTING", event="Safe reset in progress...")
            obs, info = self._env.safe_reset(
                open_gripper_first=True,
                move_to_init=True,
                duration=self._reset_duration(),
                cancel_event=self._estop_event,
            )
            self._latest_state_deg = obs[STATE_KEY].numpy().tolist()
            self._latest_ee_pos = info.get("ee_pos")
            self._last_ws_violation = None
            self._update_frames(info["raw_display"], force=True)
            if self._estop_event.is_set():
                self._set_state("ESTOP", event="EMERGENCY STOP ACTIVATED")
                return {"ok": False, "error": "Safe reset aborted by E-STOP", "state": self.state}
            self._set_state("IDLE_READY", event=f"Safe reset completed (from {prev})")
            return {"ok": True, "state": self.state}

        if name == "teleop_start":
            if self.state != "IDLE_READY":
                return {"ok": False, "error": f"Cannot start teleop from {self.state}"}
            if hasattr(self._teleop, "reset_reference"):
                self._teleop.reset_reference()
            self._set_state("TELEOP_FREE", event="Pico VR free teleop active")
            return {"ok": True, "state": self.state}

        if name == "teleop_stop":
            if self.state != "TELEOP_FREE":
                return {"ok": False, "error": f"Not in TELEOP_FREE (state={self.state})"}
            self._env.robot.reset_filter()
            self._set_state("IDLE_READY", event="Pico VR teleop stopped")
            return {"ok": True, "state": self.state}

        if name == "demo_start":
            if self.state not in ("IDLE_READY", "TELEOP_FREE"):
                return {"ok": False, "error": f"Cannot start demo recording from {self.state}"}
            healthy, reason = self._env.check_sensor_health()
            if not healthy:
                return {"ok": False, "error": f"Sensor watchdog blocked demo start: {reason}"}
            self._recorder.discard_episode()
            reset_before_demo = bool(self.cfg.get("safety", {}).get("reset_before_demo_episode", True))
            if reset_before_demo:
                self._set_state("RESETTING", event="Moving to eval_init before demo recording...")
                obs, info = self._env.safe_reset(
                    open_gripper_first=True,
                    move_to_init=True,
                    duration=self._reset_duration(),
                    cancel_event=self._estop_event,
                )
                self._latest_state_deg = obs[STATE_KEY].numpy().tolist()
                self._latest_ee_pos = info.get("ee_pos")
                self._last_ws_violation = None
                self._update_frames(info["raw_display"], force=True)
                if self._estop_event.is_set():
                    self._set_state("ESTOP", event="EMERGENCY STOP ACTIVATED")
                    return {"ok": False, "error": "Aborted by E-STOP during pre-episode reset", "state": self.state}
            if hasattr(self._teleop, "reset_reference"):
                self._teleop.reset_reference()
            self._demo_step = 0
            next_id = self._recorder.num_saved_episodes
            self._append_demo_log(f"녹화 시작: episode_{next_id:04d}.npz")
            self._set_state("DEMO_RECORDING", event=f"Recording demo episode #{next_id}")
            return {"ok": True, "state": self.state}

        if name == "demo_save":
            if self.state != "DEMO_RECORDING":
                return {"ok": False, "error": f"Not recording (state={self.state})"}
            self._sim_batch_remaining = 0
            self._sim_batch_target = 0
            self._sim_batch_attempts_left = 0
            self._set_state("RESETTING", event="Saving demo & resetting arm...")
            if self._recorder.current_length >= 2:
                ep_id = self._recorder.save_episode()
                ep_file = self.dataset_dir / f"episode_{ep_id:04d}.npz"
                size_mb = (ep_file.stat().st_size / (1024 * 1024)) if ep_file.exists() else 0.0
                ev = f"Saved demo episode #{ep_id} ({self._demo_step} steps)"
                self._append_demo_log(
                    f"저장 완료: episode_{ep_id:04d}.npz ({self._demo_step} steps, {size_mb:.2f} MB) — 총 {self._recorder.num_saved_episodes}개"
                )
            else:
                self._recorder.discard_episode()
                ep_id = None
                ev = "Demo too short (<2 steps), discarded"
                self._append_demo_log(f"저장 취소: 스텝 부족 ({self._demo_step} steps < 2), 폐기됨")
            self._demo_step = 0
            obs, info = self._env.safe_reset(
                open_gripper_first=True,
                move_to_init=True,
                duration=self._reset_duration(),
                cancel_event=self._estop_event,
            )
            self._latest_state_deg = obs[STATE_KEY].numpy().tolist()
            self._latest_ee_pos = info.get("ee_pos")
            self._last_ws_violation = None
            self._update_frames(info["raw_display"], force=True)
            if self._estop_event.is_set():
                self._set_state("ESTOP", event="EMERGENCY STOP ACTIVATED")
                return {"ok": False, "error": "Aborted by E-STOP during reset", "state": self.state}
            self._set_state("IDLE_READY", event=ev)
            return {"ok": True, "episode_id": ep_id, "num_saved_episodes": self._recorder.num_saved_episodes}

        if name == "demo_discard":
            if self.state != "DEMO_RECORDING":
                return {"ok": False, "error": f"Not recording (state={self.state})"}
            self._sim_batch_remaining = 0
            self._sim_batch_target = 0
            self._sim_batch_attempts_left = 0
            discarded_steps = self._demo_step
            self._recorder.discard_episode()
            self._demo_step = 0
            self._append_demo_log(f"녹화 폐기됨 ({discarded_steps} steps)")
            self._set_state("RESETTING", event="Discarded demo & resetting arm...")
            obs, info = self._env.safe_reset(
                open_gripper_first=True,
                move_to_init=True,
                duration=self._reset_duration(),
                cancel_event=self._estop_event,
            )
            self._latest_state_deg = obs[STATE_KEY].numpy().tolist()
            self._latest_ee_pos = info.get("ee_pos")
            self._last_ws_violation = None
            self._update_frames(info["raw_display"], force=True)
            if self._estop_event.is_set():
                self._set_state("ESTOP", event="EMERGENCY STOP ACTIVATED")
                return {"ok": False, "error": "Aborted by E-STOP during reset", "state": self.state}
            self._set_state("IDLE_READY", event="Discarded current demo episode")
            return {"ok": True, "state": self.state}

        if name == "demo_delete_last":
            if self.state != "IDLE_READY":
                return {"ok": False, "error": f"Delete allowed only in IDLE_READY (state={self.state})"}
            deleted = self._recorder.delete_last_episode()
            if deleted is not None:
                self._append_demo_log(
                    f"마지막 에피소드 삭제: episode_{deleted:04d}.npz — 남은 에피소드 {self._recorder.num_saved_episodes}개"
                )
            else:
                self._append_demo_log("삭제할 에피소드가 없습니다.")
            return {"ok": True, "deleted_episode": deleted, "num_saved_episodes": self._recorder.num_saved_episodes}

        if name == "demo_collect_sim_batch":
            if self.state != "IDLE_READY":
                return {"ok": False, "error": f"Batch collection allowed only in IDLE_READY (state={self.state})"}
            if self.mock or self.cfg.get("robot", {}).get("type") != "sim_piper":
                return {"ok": False, "error": "demo_collect_sim_batch requires robot.type == 'sim_piper' (non-mock)"}
            num_episodes = int(kw.get("num_episodes", 10))
            if num_episodes < 1:
                return {"ok": False, "error": "num_episodes must be >= 1"}
            self._recorder.discard_episode()
            obs, info = self._env.safe_reset(open_gripper_first=True, move_to_init=True, duration=0.0)
            self._latest_state_deg = obs[STATE_KEY].numpy().tolist()
            self._update_frames(info["raw_display"], force=True)
            if hasattr(self._teleop, "reset_reference"):
                self._teleop.reset_reference()
            self._demo_step = 0
            self._sim_batch_target = num_episodes
            self._sim_batch_remaining = num_episodes
            self._sim_batch_attempts_left = max(num_episodes * 3, num_episodes + 5)
            self._set_state("DEMO_RECORDING", event=f"Sim batch demo collection started (0/{num_episodes})")
            return {"ok": True, "state": self.state, "target_episodes": num_episodes}

        if name == "rl_connect_learner":
            if self.state != "IDLE_READY":
                return {"ok": False, "error": f"Connect to Learner only in IDLE_READY (state={self.state})"}
            target_host = kw.get("host") or self.learner_host or self.cfg.get("ipc", {}).get("host", "127.0.0.1")
            if target_host == "0.0.0.0":
                target_host = "127.0.0.1"
            self.learner_host = target_host
            ipc_cfg = self.cfg.get("ipc", {})
            port = int(kw.get("port") or ipc_cfg.get("port", 6120))
            bport = ipc_cfg.get("broadcast_port")
            agent_cfg, algo_cfg = build_rl_configs(self.cfg, device=self.device)
            if self._actor is not None:
                self._actor.close()
                self._actor = None
            self._actor = ActorRunner.from_remote_learner(
                real_env=self._env,
                host=target_host,
                port=port,
                broadcast_port=bport,
                agent_cfg=agent_cfg,
                algo_cfg=algo_cfg,
                device=self.device,
                ddim_steps=self.cfg.get("bc", {}).get("ddim_steps"),
                fp16_base=self.fp16_base,
                connect_timeout_s=60.0,
                bootstrap_timeout_ms=60_000,
            )
            self._set_state("IDLE_READY", event=f"Connected to Learner at {target_host}:{port}")
            return {"ok": True, "weight_seq": self._actor.weight_seq, "warmup_done": self._actor.warmup_done}

        if name == "rl_start_episode":
            if self.state != "IDLE_READY":
                return {"ok": False, "error": f"Cannot start RL rollout from {self.state}"}
            if self._actor is None:
                return {"ok": False, "error": "Connect to RL Learner first."}
            healthy, reason = self._env.check_sensor_health()
            if not healthy:
                return {"ok": False, "error": f"Sensor watchdog blocked start: {reason}"}
            rollout_kind = str(kw.get("rollout_kind", "train"))
            reset_before_rl = bool(self.cfg.get("safety", {}).get("reset_before_rl_episode", True))
            if reset_before_rl:
                self._set_state("RESETTING", event="Moving to eval_init before RL episode...")
            started = self._actor.begin_episode(
                rollout_kind=rollout_kind,
                move_to_init=reset_before_rl,
                reset_duration=self._reset_duration(),
                cancel_event=self._estop_event,
            )
            if self._estop_event.is_set():
                if self._actor._active_ep is not None:
                    self._actor.finalize_episode("discarded")
                self._set_state("ESTOP", event="EMERGENCY STOP ACTIVATED")
                return {"ok": False, "error": "Aborted by E-STOP during pre-episode reset", "state": self.state}
            self._latest_state_deg = started["info"]["raw_state"].tolist()
            self._latest_ee_pos = started["info"].get("ee_pos")
            self._last_ws_violation = None
            self._update_frames(started["info"]["raw_display"], force=True)
            self._rl_step = 0
            self._rl_max_steps = int(self.cfg.get("max_episode_steps", 450))
            self._rl_mode = started["episode_mode"]
            self._rl_rollout_kind = rollout_kind
            self._active_eval_kind = "rl"
            self._set_state("RL_RUNNING", event=f"Rollout started ({self._rl_mode})")
            return {"ok": True, "state": self.state, "episode_mode": self._rl_mode}

        if name == "rl_stop_to_judge":
            if self.state != "RL_RUNNING":
                return {"ok": False, "error": f"Not in RL_RUNNING (state={self.state})"}
            self._env.robot.reset_filter()
            self._set_state("AWAITING_JUDGMENT", event="Rollout paused — awaiting human judgment")
            return {"ok": True, "state": self.state}

        if name == "rl_judge":
            if self.state not in ("RL_RUNNING", "AWAITING_JUDGMENT"):
                return {"ok": False, "error": f"No episode awaiting judgment (state={self.state})"}
            if self._active_eval_kind != "rl":
                return {
                    "ok": False,
                    "error": "Active episode is standalone Base Policy Eval; judge it in the Base Policy Eval tab.",
                }
            outcome = str(kw.get("outcome", ""))
            if outcome not in ("success", "failed", "discarded"):
                return {"ok": False, "error": f"Invalid judgment outcome {outcome!r}"}
            self._set_state("RESETTING", event=f"Applying judgment '{outcome}' & resetting arm...")
            res = self._actor.finalize_episode(outcome)
            if outcome != "discarded" and res.get("steps", 0) > 0:
                self._local_rl_history.append(
                    {
                        "mode": res["episode_mode"],
                        "outcome": outcome,
                        "success": outcome == "success",
                        "steps": res["steps"],
                    }
                )
            obs, info = self._env.safe_reset(
                open_gripper_first=True,
                move_to_init=True,
                duration=self._reset_duration(),
                cancel_event=self._estop_event,
            )
            self._latest_state_deg = obs[STATE_KEY].numpy().tolist()
            self._latest_ee_pos = info.get("ee_pos")
            self._last_ws_violation = None
            self._update_frames(info["raw_display"], force=True)
            if self._estop_event.is_set():
                self._set_state("ESTOP", event="EMERGENCY STOP ACTIVATED")
                return {"ok": False, "error": "Aborted by E-STOP during reset", "state": self.state}
            self._actor.sync_weights(allow_rpc_fallback=True)
            self._set_state("IDLE_READY", event=f"Episode judged '{outcome}' ({res.get('steps', 0)} steps)")
            return {"ok": True, "result": res, "state": self.state}

        if name == "base_eval_load":
            if self.state not in ("DISCONNECTED", "IDLE_READY"):
                return {"ok": False, "error": f"Load Base Policy only in DISCONNECTED/IDLE_READY (state={self.state})"}
            ckpt_req = str(kw.get("ckpt_path") or "")
            ckpt_file, downloaded = self._resolve_or_download_bc_ckpt(ckpt_req)
            raw_ddim = kw.get("ddim_steps")
            eff_ddim = int(raw_ddim) if raw_ddim is not None else self.cfg.get("bc", {}).get("ddim_steps")
            raw_fp16 = kw.get("fp16")
            eff_fp16 = (
                bool(self.fp16_base if raw_fp16 is None else raw_fp16)
                and torch.device(self.device).type == "cuda"
            )
            policy = load_policy(ckpt_file, device=self.device, ddim_steps=eff_ddim)
            policy.eval()
            policy.reset()
            self._base_eval_policy = policy
            raw_max = kw.get("max_steps")
            if raw_max is not None and int(raw_max) > 0:
                self._base_eval_max_steps = int(raw_max)
            self._base_eval_step = 0
            self._base_eval_infer_ms_list = []
            self._base_eval_chunk_ms_list = []
            self._base_eval_last_infer_ms = None
            self._base_eval_frames = []
            self._base_eval_ckpt_dir_name = _sanitize_ckpt_dir_name(ckpt_file)
            self._base_eval_meta = {
                "ckpt_path": ckpt_req or self._rel_path(ckpt_file),
                "resolved_path": str(ckpt_file),
                "downloaded": downloaded,
                "ddim_steps": int(getattr(policy.diffusion, "num_inference_steps", eff_ddim or 0)),
                "n_obs_steps": int(policy.config.n_obs_steps),
                "n_action_steps": int(policy.config.n_action_steps),
                "horizon": int(policy.config.horizon),
                "fp16": eff_fp16,
                "device": str(self.device),
            }
            self._set_state(
                self.state,
                event=(
                    f"Loaded Base Policy ({Path(ckpt_file).name}, ddim={self._base_eval_meta['ddim_steps']}, "
                    f"{'downloaded' if downloaded else 'local'})"
                ),
            )
            return {"ok": True, "meta": dict(self._base_eval_meta)}

        if name == "base_eval_unload":
            if self.state == "BASE_EVAL_RUNNING" or (
                self.state == "AWAITING_JUDGMENT" and self._active_eval_kind == "base_standalone"
            ):
                return {"ok": False, "error": f"Cannot unload Base Policy during active eval (state={self.state})"}
            self._base_eval_policy = None
            self._base_eval_meta = {}
            self._base_eval_ckpt_dir_name = ""
            self._base_eval_step = 0
            self._base_eval_infer_ms_list = []
            self._base_eval_chunk_ms_list = []
            self._base_eval_last_infer_ms = None
            self._set_state(self.state, event="Unloaded standalone Base Policy")
            return {"ok": True}

        if name == "base_eval_start":
            if self.state != "IDLE_READY":
                return {"ok": False, "error": f"Cannot start Base Policy Eval from {self.state}"}
            if self._base_eval_policy is None:
                return {"ok": False, "error": "Load a Base BC checkpoint first."}
            healthy, reason = self._env.check_sensor_health()
            if not healthy:
                return {"ok": False, "error": f"Sensor watchdog blocked start: {reason}"}
            raw_max = kw.get("max_steps")
            if raw_max is not None and int(raw_max) > 0:
                self._base_eval_max_steps = int(raw_max)
            raw_rec = kw.get("record_video")
            if raw_rec is not None:
                self._base_eval_record_video = bool(raw_rec)
            reset_before_rl = bool(self.cfg.get("safety", {}).get("reset_before_rl_episode", True))
            if reset_before_rl:
                self._set_state("RESETTING", event="Moving to eval_init before Base Policy Eval...")
            obs, info = self._env.safe_reset(
                open_gripper_first=True,
                move_to_init=reset_before_rl,
                duration=self._reset_duration(),
                cancel_event=self._estop_event,
            )
            if self._estop_event.is_set():
                self._set_state("ESTOP", event="EMERGENCY STOP ACTIVATED")
                return {"ok": False, "error": "Aborted by E-STOP during pre-eval reset", "state": self.state}
            self._base_eval_policy.reset()
            self._base_eval_step = 0
            self._base_eval_infer_ms_list = []
            self._base_eval_chunk_ms_list = []
            self._base_eval_last_infer_ms = None
            self._base_eval_frames = []
            self._active_eval_kind = "base_standalone"
            self._latest_state_deg = obs[STATE_KEY].numpy().tolist()
            self._latest_ee_pos = info.get("ee_pos")
            self._last_ws_violation = None
            self._update_frames(info["raw_display"], force=True)
            self._set_state("BASE_EVAL_RUNNING", event="Standalone Base Policy Eval started")
            return {"ok": True, "state": self.state, "max_steps": self._base_eval_max_steps}

        if name == "base_eval_stop_to_judge":
            if self.state != "BASE_EVAL_RUNNING":
                return {"ok": False, "error": f"Not in BASE_EVAL_RUNNING (state={self.state})"}
            self._env.robot.reset_filter()
            self._set_state("AWAITING_JUDGMENT", event="Base Policy Eval paused — awaiting judgment")
            return {"ok": True, "state": self.state}

        if name == "base_eval_judge":
            if self.state not in ("BASE_EVAL_RUNNING", "AWAITING_JUDGMENT") or self._active_eval_kind != "base_standalone":
                return {"ok": False, "error": f"No Base Policy Eval awaiting judgment (state={self.state})"}
            outcome = str(kw.get("outcome", ""))
            if outcome not in ("success", "failed", "discarded"):
                return {"ok": False, "error": f"Invalid judgment outcome {outcome!r}"}
            steps = int(self._base_eval_step)
            avg_inf = (
                round(sum(self._base_eval_infer_ms_list) / len(self._base_eval_infer_ms_list), 2)
                if self._base_eval_infer_ms_list
                else None
            )
            avg_chk = (
                round(sum(self._base_eval_chunk_ms_list) / len(self._base_eval_chunk_ms_list), 2)
                if self._base_eval_chunk_ms_list
                else None
            )
            rec = {
                "trial": None,
                "ckpt_trial": None,
                "outcome": outcome,
                "success": outcome == "success",
                "steps": steps,
                "avg_infer_ms": avg_inf,
                "avg_chunk_ms": avg_chk,
                "ckpt": self._base_eval_meta.get("ckpt_path", ""),
                "ddim_steps": self._base_eval_meta.get("ddim_steps"),
                "video_path": None,
            }
            frames_to_save = self._base_eval_frames
            self._base_eval_frames = []
            if outcome != "discarded" and steps > 0:
                if self._base_eval_record_video and frames_to_save:
                    ckpt_dir_name = self._base_eval_ckpt_dir_name or _sanitize_ckpt_dir_name(
                        rec["ckpt"] or "base_policy"
                    )
                    out_dir = self._writable_eval_video_dir(ckpt_dir_name)
                    vid_idx = self._next_eval_video_trial_index(out_dir)
                    vid_path = out_dir / f"trial_{vid_idx:03d}_{outcome}_{steps}steps.mp4"
                    rec["trial"] = vid_idx
                    rec["ckpt_trial"] = vid_idx
                    rec["video_path"] = self._rel_path(vid_path)
                    with self._base_eval_video_lock:
                        self._base_eval_inflight_records[vid_path] = dict(rec)
                        self._base_eval_session_meta[vid_path] = dict(rec)
                    ckpt_name = Path(rec["ckpt"]).name if rec["ckpt"] else "base_policy"
                    hdr = f"{ckpt_name} | ddim={rec['ddim_steps']} | {outcome.upper()}"
                    fps_val = float(self.cfg.get("control_freq", 20.0))

                    def _bg_save(flist=frames_to_save, dst=vid_path, f=fps_val, h=hdr) -> None:
                        try:
                            _save_side_by_side_video(flist, dst, f, header_label=h)
                        except Exception as exc:
                            self._set_state(self.state, error=f"Eval video save failed: {exc}")
                        finally:
                            with self._base_eval_video_lock:
                                self._base_eval_inflight_records.pop(dst, None)

                    self._base_eval_video_threads = [t for t in self._base_eval_video_threads if t.is_alive()]
                    vt = threading.Thread(target=_bg_save, daemon=True)
                    vt.start()
                    self._base_eval_video_threads.append(vt)

            self._set_state("RESETTING", event=f"Applying Base Eval '{outcome}' & resetting arm...")
            obs, info = self._env.safe_reset(
                open_gripper_first=True,
                move_to_init=True,
                duration=self._reset_duration(),
                cancel_event=self._estop_event,
            )
            self._latest_state_deg = obs[STATE_KEY].numpy().tolist()
            self._latest_ee_pos = info.get("ee_pos")
            self._last_ws_violation = None
            self._update_frames(info["raw_display"], force=True)
            self._active_eval_kind = "rl"
            if self._base_eval_policy is not None:
                self._base_eval_policy.reset()
            if self._estop_event.is_set():
                self._set_state("ESTOP", event="EMERGENCY STOP ACTIVATED")
                return {"ok": False, "error": "Aborted by E-STOP during reset", "state": self.state}
            self._set_state("IDLE_READY", event=f"Base Eval '{outcome}' ({steps} steps)")
            return {"ok": True, "result": rec, "state": self.state}

        return {"ok": False, "error": f"Unknown command {name!r}"}

    def _cleanup_hardware(self) -> None:
        if self._actor is not None:
            try:
                if self._actor._active_ep is not None:
                    self._actor.finalize_episode("discarded")
                self._actor.close()
            except Exception:
                pass
            self._actor = None
        if self._teleop is not None:
            try:
                self._teleop.disconnect()
            except Exception:
                pass
            self._teleop = None
        if self._env is not None:
            try:
                self._env.disconnect()
            except Exception:
                pass
            self._env = None
        with self._frame_cond:
            self._latest_jpegs = dict(self._placeholder_jpegs)
            self._frame_seq += 1
            self._frame_cond.notify_all()

    def _control_loop(self) -> None:
        dt = 1.0 / float(self.cfg.get("control_freq", 30.0))
        last_idle_sync = 0.0

        while not self._stop_event.is_set():
            t0 = time.perf_counter()

            # Drain pending control commands synchronously in the hardware thread
            while True:
                try:
                    cmd = self._cmd_q.get_nowait()
                except queue.Empty:
                    break
                try:
                    cmd.result = self._exec_cmd(cmd)
                except Exception as e:
                    self._set_state(self.state, error=str(e))
                    cmd.result = {"ok": False, "error": str(e)}
                finally:
                    cmd.done.set()

            if self._estop_event.is_set() and self.state not in ("DISCONNECTED", "ESTOP"):
                self._sim_batch_remaining = 0
                self._sim_batch_target = 0
                self._sim_batch_attempts_left = 0
                if self._env is not None:
                    self._env.robot.emergency_stop()
                if self._recorder is not None:
                    self._recorder.discard_episode()
                if self._actor is not None and self._actor._active_ep is not None:
                    self._actor.finalize_episode("discarded")
                if self._base_eval_policy is not None and self.state == "BASE_EVAL_RUNNING":
                    self._base_eval_policy.reset()
                self._base_eval_frames = []
                if self._active_eval_kind == "base_standalone":
                    self._active_eval_kind = "rl"
                self._set_state("ESTOP", event="EMERGENCY STOP ACTIVATED")

            try:
                if self._env is not None and self.state == "IDLE_READY":
                    obs, info = self._env.get_obs()
                    self._latest_state_deg = obs[STATE_KEY].numpy().tolist()
                    self._latest_ee_pos = info.get("ee_pos")
                    self._update_frames(info["raw_display"])
                    healthy, reason = self._env.check_sensor_health()
                    with self._state_lock:
                        self._watchdog_status = {"ok": healthy, "reason": reason}
                    if self._teleop is not None and hasattr(self._teleop, "poll_event"):
                        ev = self._teleop.poll_event(recording=False)
                        if ev == "c":
                            res = self._exec_cmd(_Command("demo_start"))
                            if not res.get("ok") and res.get("error"):
                                self._set_state(self.state, error=res["error"])
                            continue
                    now_m = time.monotonic()
                    if self._actor is not None and (now_m - last_idle_sync) >= 0.5:
                        self._actor.sync_weights(allow_rpc_fallback=True)
                        last_idle_sync = now_m
                    time.sleep(max(0.0, min(dt, 0.05) - (time.perf_counter() - t0)))
                    continue

                if self._env is not None and self.state == "TELEOP_FREE":
                    obs, info = self._env.get_obs()
                    act_deg = self._teleop.get_action(current_state=obs[STATE_KEY].numpy())
                    next_obs, next_info = self._env.step(act_deg, obs_at=t0 + dt)
                    self._latest_state_deg = next_obs[STATE_KEY].numpy().tolist()
                    self._latest_ee_pos = next_info.get("ee_pos")
                    self._last_ws_violation = next_info.get("workspace_violation")
                    self._update_frames(next_info["raw_display"])
                    healthy, reason = self._env.check_sensor_health()
                    if not healthy:
                        self._trigger_watchdog_stop(reason or "sensor unhealthy")
                        continue

                    if hasattr(self._teleop, "poll_event"):
                        ev = self._teleop.poll_event(recording=False)
                        if ev == "c":
                            res = self._exec_cmd(_Command("demo_start"))
                            if not res.get("ok") and res.get("error"):
                                self._set_state(self.state, error=res["error"])
                    continue

                if self._env is not None and self.state == "DEMO_RECORDING":
                    in_sim_batch = self._sim_batch_remaining > 0
                    obs, info = self._env.get_obs()
                    act_deg = self._teleop.get_action(current_state=obs[STATE_KEY].numpy())
                    if in_sim_batch:
                        next_obs, next_info = self._env.step(act_deg, skip_sleep=True)
                    else:
                        next_obs, next_info = self._env.step(act_deg, obs_at=t0 + dt)
                    self._recorder.add_step(
                        state=obs[STATE_KEY].numpy(),
                        main_img=info["uint8_images"][MAIN_CAM_KEY],
                        wrist_img=info["uint8_images"][WRIST_CAM_KEY],
                        action=next_info["executed_action"],
                    )
                    self._demo_step += 1
                    self._latest_state_deg = next_obs[STATE_KEY].numpy().tolist()
                    self._latest_ee_pos = next_info.get("ee_pos")
                    self._last_ws_violation = next_info.get("workspace_violation")
                    self._update_frames(next_info["raw_display"])

                    if not in_sim_batch:
                        healthy, reason = self._env.check_sensor_health()
                        if not healthy:
                            self._trigger_watchdog_stop(reason or "sensor unhealthy")
                            continue

                    if in_sim_batch:
                        max_demo_steps = int(self.cfg.get("max_episode_steps", 260))
                        ep_done = bool(getattr(self._teleop, "_done", False)) or (self._demo_step >= max_demo_steps)
                        if ep_done:
                            health = self._env.robot.get_health()
                            task_ok = bool(health.get("task", {}).get("task_success", False))
                            if task_ok and self._recorder.current_length >= 2:
                                ep_id = self._recorder.save_episode()
                                self._sim_batch_remaining -= 1
                                done_cnt = self._sim_batch_target - self._sim_batch_remaining
                                ev = f"Sim batch saved ep #{ep_id} ({done_cnt}/{self._sim_batch_target}, {self._demo_step} steps)"
                                self._append_demo_log(ev)
                            else:
                                self._recorder.discard_episode()
                                done_cnt = self._sim_batch_target - self._sim_batch_remaining
                                ev = f"Sim batch discarded ep ({self._demo_step} steps, retrying; {done_cnt}/{self._sim_batch_target})"
                                self._append_demo_log(ev)
                            self._sim_batch_attempts_left -= 1
                            obs, info = self._env.safe_reset(open_gripper_first=True, move_to_init=True, duration=0.0)
                            self._latest_state_deg = obs[STATE_KEY].numpy().tolist()
                            self._update_frames(info["raw_display"], force=True)
                            if self._sim_batch_remaining <= 0 or self._sim_batch_attempts_left <= 0:
                                finished_ok = self._sim_batch_remaining <= 0
                                self._sim_batch_remaining = 0
                                self._sim_batch_target = 0
                                self._sim_batch_attempts_left = 0
                                err = None if finished_ok else "Sim batch stopped: retry limit exceeded"
                                self._set_state("IDLE_READY", event=ev, error=err)
                            else:
                                if hasattr(self._teleop, "reset_reference"):
                                    self._teleop.reset_reference()
                                self._demo_step = 0
                                self._set_state("DEMO_RECORDING", event=ev)
                    elif hasattr(self._teleop, "poll_event"):
                        ev = self._teleop.poll_event(recording=True)
                        if ev == "s":
                            self._exec_cmd(_Command("demo_save"))
                        elif ev == "x":
                            self._exec_cmd(_Command("demo_discard"))
                    continue

                if self._env is not None and self._actor is not None and self.state == "RL_RUNNING":
                    next_obs, next_info, step_cnt = self._actor.step_once(obs_at=t0 + dt)
                    self._rl_step = step_cnt
                    self._latest_state_deg = next_info["raw_state"].tolist()
                    self._latest_ee_pos = next_info.get("ee_pos")
                    self._last_ws_violation = next_info.get("workspace_violation")
                    self._update_frames(next_info["raw_display"])
                    healthy, reason = self._env.check_sensor_health()
                    if not healthy:
                        self._trigger_watchdog_stop(reason or "sensor unhealthy")
                        continue
                    if step_cnt >= self._rl_max_steps:
                        self._env.robot.reset_filter()
                        self._set_state("AWAITING_JUDGMENT", event=f"Reached max steps ({step_cnt}) — awaiting judgment")
                    continue

                if self._env is not None and self._base_eval_policy is not None and self.state == "BASE_EVAL_RUNNING":
                    obs, info = self._env.get_obs()
                    # RealRobotEnv.get_obs() already outputs [0, 1] float32 camera tensors
                    batched = {
                        STATE_KEY: obs[STATE_KEY].unsqueeze(0).to(self.device),
                        MAIN_CAM_KEY: obs[MAIN_CAM_KEY].unsqueeze(0).to(self.device),
                        WRIST_CAM_KEY: obs[WRIST_CAM_KEY].unsqueeze(0).to(self.device),
                    }
                    policy = self._base_eval_policy
                    is_chunk_step = hasattr(policy, "peek_next_action") and policy.peek_next_action(0) is None
                    use_fp16 = (
                        bool(self._base_eval_meta.get("fp16", False))
                        and torch.device(self.device).type == "cuda"
                    )
                    t_inf0 = time.perf_counter()
                    with torch.no_grad():
                        if use_fp16:
                            with torch.autocast(device_type="cuda", dtype=torch.float16):
                                target_deg = policy.select_action(batched).squeeze(0).float().cpu().numpy()
                        else:
                            target_deg = policy.select_action(batched).squeeze(0).cpu().numpy()
                    infer_ms = (time.perf_counter() - t_inf0) * 1000.0
                    self._base_eval_infer_ms_list.append(infer_ms)
                    if is_chunk_step:
                        self._base_eval_chunk_ms_list.append(infer_ms)
                    self._base_eval_last_infer_ms = infer_ms

                    next_obs, next_info = self._env.step(target_deg, obs_at=t0 + dt)
                    self._base_eval_step += 1
                    if self._base_eval_record_video:
                        rd = next_info.get("raw_display") or {}
                        if "main" in rd and "wrist" in rd:
                            self._base_eval_frames.append(
                                (_resize_to_max_height(rd["main"]), _resize_to_max_height(rd["wrist"]))
                            )
                    self._latest_state_deg = next_obs[STATE_KEY].numpy().tolist()
                    self._latest_ee_pos = next_info.get("ee_pos")
                    self._last_ws_violation = next_info.get("workspace_violation")
                    self._update_frames(next_info["raw_display"])
                    healthy, reason = self._env.check_sensor_health()
                    if not healthy:
                        self._trigger_watchdog_stop(reason or "sensor unhealthy")
                        continue
                    if self._base_eval_step >= self._base_eval_max_steps:
                        self._env.robot.reset_filter()
                        self._set_state(
                            "AWAITING_JUDGMENT",
                            event=f"Base Eval reached max steps ({self._base_eval_step}) — awaiting judgment",
                        )
                    continue

                if self._env is not None and self.state in ("AWAITING_JUDGMENT", "ESTOP"):
                    obs, info = self._env.get_obs()
                    self._latest_state_deg = obs[STATE_KEY].numpy().tolist()
                    self._latest_ee_pos = info.get("ee_pos")
                    self._update_frames(info["raw_display"])
                    time.sleep(0.05)
                    continue
            except Exception as e:
                self._set_state(self.state, error=f"Control loop error: {e}")

            time.sleep(0.05)

        self._cleanup_hardware()

    def get_state(self, *, base_eval_ckpt: str | None = None) -> dict[str, Any]:
        with self._state_lock:
            state = self.state
            last_error = self._last_error
            last_event = self._last_event
            joints = list(self._latest_state_deg)
            ee_pos = list(self._latest_ee_pos) if self._latest_ee_pos is not None else None
            ws_violation = self._last_ws_violation
            watchdog = dict(self._watchdog_status)
            discovered = list(self._discovered_cameras)
            rl_step = self._rl_step
            rl_max = self._rl_max_steps
            rl_mode = self._rl_mode
            rl_kind = self._rl_rollout_kind
            demo_step = self._demo_step
            demo_logs = list(self._demo_logs)
            sim_batch_remaining = self._sim_batch_remaining
            sim_batch_target = self._sim_batch_target
            local_rl_hist = list(self._local_rl_history[-50:])
            base_eval_meta = dict(self._base_eval_meta)
            base_eval_loaded = self._base_eval_policy is not None
            base_eval_step = self._base_eval_step
            base_eval_max = self._base_eval_max_steps
            base_eval_last_inf = self._base_eval_last_infer_ms
            base_eval_inf_list = list(self._base_eval_infer_ms_list)
            base_eval_chk_list = list(self._base_eval_chunk_ms_list)
            base_eval_rec_vid = self._base_eval_record_video
            active_eval_kind = self._active_eval_kind

        robot_health = self._env.robot.get_health() if self._env is not None else {"connected": False, "type": self.cfg["robot"]["type"]}
        cam_health = (
            {k: cam.get_health() for k, cam in self._env.cameras.items()}
            if self._env is not None
            else {"main": {"connected": False}, "wrist": {"connected": False}}
        )
        teleop_health = self._teleop.get_status() if self._teleop is not None else {"connected": False}

        actor_info = {
            "connected": self._actor is not None,
            "learner_host": self.learner_host,
            "weight_seq": self._actor.weight_seq if self._actor is not None else 0,
            "pending_weight_seq": (
                self._actor.client.peek_latest_weight_seq()
                if self._actor is not None and getattr(self._actor, "client", None) is not None
                else None
            ),
            "warmup_done": self._actor.warmup_done if self._actor is not None else False,
            "warmup_mode": self._actor.warmup_mode if self._actor is not None else self.cfg.get("algo", {}).get("warmup_mode", "noisy_base"),
            "warmup_pure_base_episodes": self._actor.warmup_pure_base_episodes if self._actor is not None else self.cfg.get("algo", {}).get("warmup_pure_base_episodes", 3),
            "random_action_noise_scale": self._actor.random_action_noise_scale if self._actor is not None else self.cfg.get("algo", {}).get("random_action_noise_scale", 0.04),
            "learner_online_steps": self._actor.learner_online_steps if self._actor is not None else 0,
            "learner_online_episodes": self._actor.learner_online_episodes if self._actor is not None else 0,
            "learner_grad_steps": self._actor.learner_grad_steps if self._actor is not None else 0,
            "moving_avg_sr": self._actor.moving_avg_sr if self._actor is not None else 0.0,
            "best_ma_sr": self._actor.best_ma_sr if self._actor is not None else 0.0,
        }
        episodes, total_frames = self._list_saved_episodes()
        demo_info = {
            "dataset_dir": str(self.dataset_dir),
            "dataset_dir_rel": self._rel_path(self.dataset_dir),
            "available_datasets": self._list_available_datasets(),
            "num_saved_episodes": self._recorder.num_saved_episodes if self._recorder is not None else len(episodes),
            "total_frames": total_frames,
            "current_length": self._recorder.current_length if self._recorder is not None else 0,
            "recording_step": demo_step,
            "episodes": episodes,
            "logs": demo_logs,
            "sim_batch_remaining": sim_batch_remaining,
            "sim_batch_target": sim_batch_target,
        }
        with self._hf_lock:
            hf_status = dict(self._hf_status)

        effective_ckpt = (base_eval_ckpt or "").strip() or str(base_eval_meta.get("ckpt_path") or "").strip()
        base_eval_hist, base_eval_last_vid, base_eval_hist_dir = self._scan_base_eval_history(effective_ckpt)
        be_trials = len(base_eval_hist)
        be_succ = sum(1 for x in base_eval_hist if x.get("success"))
        base_eval_info = {
            "loaded": base_eval_loaded,
            "meta": base_eval_meta,
            "step": base_eval_step,
            "max_steps": base_eval_max,
            "last_infer_ms": round(base_eval_last_inf, 2) if base_eval_last_inf is not None else None,
            "avg_infer_ms": (
                round(sum(base_eval_inf_list) / len(base_eval_inf_list), 2) if base_eval_inf_list else None
            ),
            "avg_chunk_ms": (
                round(sum(base_eval_chk_list) / len(base_eval_chk_list), 2) if base_eval_chk_list else None
            ),
            "num_episodes": be_trials,
            "num_successes": be_succ,
            "success_rate": round(be_succ / be_trials, 4) if be_trials > 0 else 0.0,
            "history": base_eval_hist,
            "history_ckpt": effective_ckpt or None,
            "history_dir": base_eval_hist_dir,
            "available_local_ckpts": self._list_available_local_bc_ckpts(),
            "available_eval_video_ckpts": self._list_available_eval_video_ckpts(),
            "record_video": base_eval_rec_vid,
            "last_video_path": base_eval_last_vid,
            "active_eval_kind": active_eval_kind,
        }

        return {
            "mock": self.mock,
            "state": state,
            "estop": self._estop_event.is_set(),
            "last_error": last_error,
            "last_event": last_event,
            "joints_deg": [round(x, 2) for x in joints],
            "ee_pos": [round(x, 3) for x in ee_pos] if ee_pos is not None else None,
            "workspace_violation": ws_violation,
            "watchdog": watchdog,
            "cameras_config": self.cfg.get("cameras", {}),
            "discovered_cameras": discovered,
            "health": {
                "robot": robot_health,
                "cameras": cam_health,
                "teleop": teleop_health,
            },
            "demo": demo_info,
            "hf_status": hf_status,
            "actor": actor_info,
            "base_eval": base_eval_info,
            "rollout": {
                "step": rl_step,
                "max_steps": rl_max,
                "episode_mode": rl_mode,
                "rollout_kind": rl_kind,
            },
            "local_rl_history": local_rl_hist,
        }

    def shutdown(self) -> None:
        self._stop_event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=3.0)
        for vt in list(self._base_eval_video_threads):
            if vt.is_alive():
                vt.join(timeout=5.0)
