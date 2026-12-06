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
    CAMERA_KEYS,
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
from cover_real.envs.residual_wrapper import ResidualEnvWrapper
from cover_real.policies import load_policy
from cover_real.rl.normalization import ActionScaler, StateStandardizer
from cover_real.rl.q_agent import (
    ActorInferenceAgent,
    build_agent_cfg_from_dict,
    extract_actor_state_from_checkpoint,
)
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
    "RL_EVAL_RUNNING",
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


def _draw_pose_guide(bgr: np.ndarray, pose_guide: dict[str, Any] | None) -> np.ndarray:
    """Overlay display-only 50%-transparent rotated purple pose guide box on main camera BGR frame."""
    if not pose_guide or not pose_guide.get("enabled", False):
        return bgr
    h, w = bgr.shape[:2]
    side = min(h, w)
    gx0 = (w - side) // 2
    gy0 = (h - side) // 2
    scale = side / float(IMAGE_SIZE[0])

    cx = gx0 + float(pose_guide.get("cx", 100.0)) * scale
    cy = gy0 + float(pose_guide.get("cy", 75.0)) * scale
    length_px = max(2.0, float(pose_guide.get("length", 20.0)) * scale)
    width_px = max(2.0, float(pose_guide.get("width", 10.0)) * scale)
    angle_deg = float(pose_guide.get("angle_deg", 0.0)) % 360.0
    alpha = float(np.clip(float(pose_guide.get("alpha", 0.5)), 0.0, 1.0))

    theta = np.deg2rad(angle_deg)
    c, s = float(np.cos(theta)), float(np.sin(theta))
    hl, hw = length_px * 0.5, width_px * 0.5
    local_pts = np.array([[hl, -hw], [hl, hw], [-hl, hw], [-hl, -hw]], dtype=np.float32)
    rot = np.array([[c, -s], [s, c]], dtype=np.float32)
    pts = (local_pts @ rot.T) + np.array([cx, cy], dtype=np.float32)
    poly = np.round(pts).astype(np.int32)

    overlay = bgr.copy()
    cv2.fillPoly(overlay, [poly], (220, 60, 180))  # Vivid purple in BGR
    cv2.addWeighted(overlay, alpha, bgr, 1.0 - alpha, 0.0, dst=bgr)
    thickness = 2 if side >= 400 else 1
    cv2.polylines(bgr, [poly], True, (235, 90, 210), thickness, cv2.LINE_AA)
    # Highlight front short edge (poly[0] -> poly[1]) + center dot for orientation clarity
    cv2.line(bgr, tuple(poly[0]), tuple(poly[1]), (255, 195, 250), thickness, cv2.LINE_AA)
    cv2.circle(bgr, (int(round(cx)), int(round(cy))), max(2, thickness), (245, 95, 225), -1, cv2.LINE_AA)
    font_scale = 0.48 if side >= 400 else 0.35
    lbl_x = int(np.clip(round(cx - length_px * 0.4), 6, max(6, w - 65)))
    lbl_y = int(np.clip(round(cy - max(hl, hw) - 6), 14, max(14, h - 6)))
    cv2.putText(bgr, f"{angle_deg:.0f}deg", (lbl_x, lbl_y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (240, 140, 240), thickness, cv2.LINE_AA)
    return bgr


def _encode_rgb_jpeg(
    rgb: np.ndarray,
    quality: int = 75,
    *,
    draw_crop_guides: bool = False,
    cam_label: str | None = None,
    pose_guide: dict[str, Any] | None = None,
) -> bytes:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if draw_crop_guides:
        _draw_crop_guides(bgr, cam_label=cam_label)
    if pose_guide is not None and pose_guide.get("enabled", False):
        _draw_pose_guide(bgr, pose_guide)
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


def _sanitize_rl_ckpt_dir_name(ckpt_path: str | Path) -> str:
    raw = str(ckpt_path or "").strip()
    if not raw:
        return "rl_policy"
    if "/" not in raw and "\\" not in raw:
        stem = Path(raw).stem.strip() if raw.endswith(".pt") else raw
        cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._")
        return cleaned or "rl_policy"
    p = Path(raw.replace("\\", "/"))
    stem = p.stem.strip()
    parent = p.parent
    if parent.name == "checkpoints" and parent.parent.name not in ("", "."):
        label = f"{parent.parent.name}__{stem}"
    elif parent.name not in ("", "."):
        label = f"{parent.name}__{stem}"
    else:
        label = stem
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", label).strip("._")
    return cleaned or "rl_policy"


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
        self._rl_mid_eval_record_video: bool = False
        self._rl_mid_eval_frames: list[tuple[np.ndarray, np.ndarray]] = []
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

        self._rl_eval_base_policy: Any | None = None
        self._rl_eval_agent: ActorInferenceAgent | None = None
        self._rl_eval_action_scaler: ActionScaler | None = None
        self._rl_eval_state_stdizer: StateStandardizer | None = None
        self._rl_eval_wrapper: ResidualEnvWrapper | None = None
        self._rl_eval_obs: dict[str, torch.Tensor] | None = None
        self._rl_eval_meta: dict[str, Any] = {}
        self._rl_eval_step: int = 0
        self._rl_eval_max_steps: int = int(self.cfg.get("max_episode_steps", 450))
        self._rl_eval_infer_ms_list: list[float] = []
        self._rl_eval_res_ms_list: list[float] = []
        self._rl_eval_chunk_ms_list: list[float] = []
        self._rl_eval_last_infer_ms: float | None = None
        self._rl_eval_record_video: bool = True
        self._rl_eval_frames: list[tuple[np.ndarray, np.ndarray]] = []
        self._rl_eval_ckpt_dir_name: str = ""
        self._rl_eval_video_lock = threading.Lock()
        self._rl_eval_inflight_records: dict[Path, dict[str, Any]] = {}
        self._rl_eval_session_meta: dict[Path, dict[str, Any]] = {}
        self._active_eval_kind: str = "rl"

        self._hf_lock = threading.Lock()
        self._hf_status: dict[str, Any] = {"state": "idle", "message": "", "error": None}

        self._frame_lock = threading.Lock()
        self._frame_cond = threading.Condition(self._frame_lock)
        self._pose_guide_lock = threading.Lock()
        self._pose_guide_rng = np.random.default_rng()
        self._pose_guide: dict[str, Any] = {
            "enabled": True,
            "cx": 100.0,
            "cy": 75.0,
            "length": 20.0,
            "width": 10.0,
            "angle_deg": round(float(self._pose_guide_rng.uniform(0.0, 360.0)), 1),
            "alpha": 0.5,
            "auto_randomize": True,
        }
        self._latest_raw_main: np.ndarray | None = None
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

    def _writable_eval_cache_path(self, cache_subdir: str, rel_ckpt: str) -> Path:
        dst = self.repo_root / rel_ckpt
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            probe = dst.parent / f".write_probe.{os.getpid()}"
            probe.write_bytes(b"ok")
            probe.unlink(missing_ok=True)
            return dst
        except OSError:
            fallback = self.repo_root / "data" / cache_subdir / rel_ckpt
            fallback.parent.mkdir(parents=True, exist_ok=True)
            return fallback

    def _writable_base_eval_cache_path(self, rel_ckpt: str) -> Path:
        return self._writable_eval_cache_path(".bc_eval_cache", rel_ckpt)

    def _writable_rl_eval_cache_path(self, rel_ckpt: str) -> Path:
        return self._writable_eval_cache_path(".rl_eval_cache", rel_ckpt)

    def _normalize_recorded_rel_path(self, raw: Any) -> str:
        s = str(raw or "").strip()
        if not s:
            return ""
        p = Path(s)
        if p.is_absolute():
            try:
                return p.resolve().relative_to(self.repo_root.resolve()).as_posix()
            except ValueError:
                if s.startswith("/workspace/"):
                    return s[len("/workspace/") :]
        return s.replace("\\", "/")

    @staticmethod
    def _matches_remote_ckpt(local_p: Path, r_size: int, r_mtime_ns: int) -> bool:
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

    def _download_remote_ckpt(
        self,
        dl_url: str,
        dl_dst: Path,
        *,
        r_size: int,
        r_mtime_ns: int,
        extra_sidecar: dict[str, Any] | None = None,
        timeout: float = 180.0,
    ) -> Path:
        tmp_dst = dl_dst.with_name(f".{dl_dst.name}.tmp.{os.getpid()}")
        try:
            with urllib.request.urlopen(dl_url, timeout=timeout) as resp, open(tmp_dst, "wb") as fp:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    fp.write(chunk)
            os.replace(tmp_dst, dl_dst)
            sidecar_data: dict[str, Any] = {"size": r_size, "mtime_ns": r_mtime_ns}
            if extra_sidecar:
                sidecar_data.update(extra_sidecar)
            sidecar = dl_dst.with_name(f".{dl_dst.name}.meta.json")
            sidecar.write_text(json.dumps(sidecar_data), encoding="utf-8")
            return dl_dst
        except Exception:
            tmp_dst.unlink(missing_ok=True)
            raise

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

                for existing in (self.repo_root / rel_ckpt, self.repo_root / "data" / ".bc_eval_cache" / rel_ckpt):
                    if self._matches_remote_ckpt(existing, r_size, r_mtime_ns):
                        return existing, False

                dl_dst = self._writable_base_eval_cache_path(rel_ckpt)
                dl_url = f"{self.server_url}/api/compute/download_bc_ckpt?path={urllib.parse.quote(rel_ckpt)}"
                return self._download_remote_ckpt(dl_url, dl_dst, r_size=r_size, r_mtime_ns=r_mtime_ns, timeout=120.0), True

        if cand_primary.is_file():
            return cand_primary, False
        if cand_cache.is_file():
            return cand_cache, False
        raise FileNotFoundError(f"Base BC checkpoint not found locally: {cand_primary}")

    def _list_available_local_rl_ckpts(self) -> list[dict[str, Any]]:
        by_path: dict[str, dict[str, Any]] = {}
        roots = [
            (self.repo_root / "outputs", self.repo_root),
            (self.repo_root / "data" / ".rl_eval_cache" / "outputs", self.repo_root / "data" / ".rl_eval_cache"),
        ]
        for scan_root, rel_base in roots:
            if not scan_root.exists():
                continue
            for pt in sorted(scan_root.rglob("*.pt")):
                if not pt.is_file() or pt.name.startswith(".") or ".tmp" in pt.name:
                    continue
                if pt.parent.name != "checkpoints":
                    continue
                try:
                    rel_parts = pt.relative_to(scan_root).parts
                    if any(part.startswith(".") for part in rel_parts):
                        continue
                    rel_path = pt.relative_to(rel_base).as_posix()
                except ValueError:
                    continue
                if rel_path in by_path:
                    continue
                run_dir = pt.parent.parent
                task_name = run_dir.parent.parent.name if run_dir.parent.name == "runs" else run_dir.name
                rmeta: dict[str, Any] = {}
                rmeta_p = run_dir / "run_meta.json"
                if rmeta_p.is_file():
                    try:
                        loaded = json.loads(rmeta_p.read_text(encoding="utf-8"))
                        if isinstance(loaded, dict):
                            rmeta = loaded
                    except Exception:
                        pass
                bc_rel = self._normalize_recorded_rel_path(rmeta.get("bc_ckpt"))
                ds_rel = self._normalize_recorded_rel_path(rmeta.get("dataset_dir"))
                by_path[rel_path] = {
                    "path": rel_path,
                    "ckpt_name": pt.name,
                    "run_name": str(rmeta.get("run_name") or run_dir.name),
                    "task_name": task_name,
                    "bc_ckpt": bc_rel,
                    "bc_ckpt_name": str(rmeta.get("bc_ckpt_name") or (Path(bc_rel).name if bc_rel else "")),
                    "dataset_dir": ds_rel,
                    "dataset_name": str(rmeta.get("dataset_name") or (Path(ds_rel).name if ds_rel else task_name)),
                }
        return [by_path[k] for k in sorted(by_path.keys())]

    def _resolve_or_download_rl_ckpt(self, ckpt_path: str) -> tuple[Path, bool, dict[str, Any]]:
        raw_str = (ckpt_path or "").strip()
        if not raw_str:
            raise ValueError("rl_ckpt_path is required")
        raw_p = Path(raw_str).expanduser()
        if raw_p.is_absolute():
            if raw_p.is_file():
                return raw_p, False, {}
            raise FileNotFoundError(f"RL checkpoint not found: {raw_p}")

        cand_primary = self.repo_root / raw_p
        cand_cache = self.repo_root / "data" / ".rl_eval_cache" / raw_p

        if self.server_url:
            q_path = urllib.parse.quote(raw_p.as_posix())
            meta_url = f"{self.server_url}/api/compute/rl_ckpt_meta?path={q_path}"
            meta: dict[str, Any] | None = None
            try:
                with urllib.request.urlopen(meta_url, timeout=15.0) as resp:
                    meta = json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                try:
                    err_body = json.loads(e.read().decode("utf-8"))
                    err_msg = err_body.get("error", str(e))
                except Exception:
                    err_msg = str(e)
                if cand_primary.is_file():
                    return cand_primary, False, {}
                if cand_cache.is_file():
                    return cand_cache, False, {}
                raise RuntimeError(f"Server RL checkpoint query failed ({meta_url}): {err_msg}") from e
            except Exception as exc:
                if cand_primary.is_file():
                    return cand_primary, False, {}
                if cand_cache.is_file():
                    return cand_cache, False, {}
                raise RuntimeError(f"Failed to contact Server PC for RL checkpoint metadata ({meta_url}): {exc}") from exc

            if meta and meta.get("ok"):
                rel_ckpt = str(meta["rel_path"])
                r_size = int(meta["size"])
                r_mtime_ns = int(meta["mtime_ns"])

                for existing in (self.repo_root / rel_ckpt, self.repo_root / "data" / ".rl_eval_cache" / rel_ckpt):
                    if self._matches_remote_ckpt(existing, r_size, r_mtime_ns):
                        return existing, False, meta

                dl_dst = self._writable_rl_eval_cache_path(rel_ckpt)
                dl_url = f"{self.server_url}/api/compute/download_rl_ckpt?path={urllib.parse.quote(rel_ckpt)}"
                return (
                    self._download_remote_ckpt(dl_url, dl_dst, r_size=r_size, r_mtime_ns=r_mtime_ns, timeout=180.0),
                    True,
                    meta,
                )

        if cand_primary.is_file():
            return cand_primary, False, {}
        if cand_cache.is_file():
            return cand_cache, False, {}
        raise FileNotFoundError(f"RL checkpoint not found locally: {cand_primary}")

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

    def get_pose_guide(self) -> dict[str, Any]:
        with self._pose_guide_lock:
            return dict(self._pose_guide)

    def _reroll_pose_guide(self, *, force: bool = False) -> dict[str, Any]:
        with self._pose_guide_lock:
            if force or self._pose_guide.get("auto_randomize", True):
                self._pose_guide["angle_deg"] = round(float(self._pose_guide_rng.uniform(0.0, 360.0)), 1)
            return dict(self._pose_guide)

    def _rerender_main_preview(self) -> None:
        pose_guide = self.get_pose_guide()
        with self._frame_lock:
            raw_main = self._latest_raw_main.copy() if self._latest_raw_main is not None else None
        if raw_main is None:
            return
        jpg = _encode_rgb_jpeg(
            raw_main,
            draw_crop_guides=True,
            cam_label="main",
            pose_guide=pose_guide,
        )
        with self._frame_cond:
            self._latest_jpegs["main"] = jpg
            self._frame_seq += 1
            self._frame_cond.notify_all()

    def set_pose_guide(
        self,
        *,
        enabled: bool | None = None,
        cx: float | None = None,
        cy: float | None = None,
        length: float | None = None,
        width: float | None = None,
        angle_deg: float | None = None,
        alpha: float | None = None,
        auto_randomize: bool | None = None,
    ) -> dict[str, Any]:
        with self._pose_guide_lock:
            if enabled is not None:
                self._pose_guide["enabled"] = bool(enabled)
            if cx is not None:
                self._pose_guide["cx"] = float(np.clip(cx, 0.0, float(IMAGE_SIZE[0])))
            if cy is not None:
                self._pose_guide["cy"] = float(np.clip(cy, 0.0, float(IMAGE_SIZE[1])))
            if length is not None:
                self._pose_guide["length"] = float(np.clip(length, 2.0, float(IMAGE_SIZE[0])))
            if width is not None:
                self._pose_guide["width"] = float(np.clip(width, 2.0, float(IMAGE_SIZE[1])))
            if angle_deg is not None:
                self._pose_guide["angle_deg"] = round(float(angle_deg) % 360.0, 1)
            if alpha is not None:
                self._pose_guide["alpha"] = float(np.clip(alpha, 0.0, 1.0))
            if auto_randomize is not None:
                self._pose_guide["auto_randomize"] = bool(auto_randomize)
            snap = dict(self._pose_guide)
        self._rerender_main_preview()
        return {"ok": True, "pose_guide": snap}

    def randomize_pose_guide(self) -> dict[str, Any]:
        snap = self._reroll_pose_guide(force=True)
        self._rerender_main_preview()
        return {"ok": True, "pose_guide": snap}

    def _update_frames(self, raw_display: dict[str, np.ndarray], *, force: bool = False) -> None:
        now = time.monotonic()
        if not force and (now - self._last_jpeg_encode_ts) < 0.066:
            return
        pose_guide = self.get_pose_guide()
        encoded = {}
        for k in ("main", "wrist"):
            if k in raw_display:
                encoded[k] = _encode_rgb_jpeg(
                    raw_display[k],
                    draw_crop_guides=True,
                    cam_label=k,
                    pose_guide=pose_guide if k == "main" else None,
                )
        if encoded:
            raw_main = raw_display["main"].copy() if "main" in raw_display else None
            with self._frame_cond:
                if raw_main is not None:
                    self._latest_raw_main = raw_main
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

    def rl_start_episode(self, rollout_kind: str = "train", record_video: bool | None = None) -> dict[str, Any]:
        return self._enqueue("rl_start_episode", rollout_kind=rollout_kind, record_video=record_video)

    def rl_stop_to_judge(self) -> dict[str, Any]:
        return self._enqueue("rl_stop_to_judge")

    def rl_judge(self, outcome: str) -> dict[str, Any]:
        return self._enqueue("rl_judge", outcome=outcome)

    def rl_eval_load(
        self,
        *,
        rl_ckpt_path: str = "",
        bc_ckpt_path: str | None = None,
        dataset_dir: str | None = None,
        ddim_steps: int | None = None,
        max_steps: int | None = None,
        fp16: bool | None = None,
    ) -> dict[str, Any]:
        return self._enqueue(
            "rl_eval_load",
            timeout=180.0,
            rl_ckpt_path=rl_ckpt_path,
            bc_ckpt_path=bc_ckpt_path,
            dataset_dir=dataset_dir,
            ddim_steps=ddim_steps,
            max_steps=max_steps,
            fp16=fp16,
        )

    def rl_eval_unload(self) -> dict[str, Any]:
        return self._enqueue("rl_eval_unload")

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

    def _writable_eval_video_dir(self, ckpt_dir_name: str, *, eval_kind: str = "base") -> Path:
        rel_dir = Path("outputs") / self.task_name / "eval_videos" / eval_kind / ckpt_dir_name
        dst_dir = self.repo_root / rel_dir
        try:
            dst_dir.mkdir(parents=True, exist_ok=True)
            probe = dst_dir / f".write_probe.{os.getpid()}"
            probe.write_bytes(b"ok")
            probe.unlink(missing_ok=True)
            return dst_dir
        except OSError:
            fallback = self.repo_root / "data" / ".eval_videos" / self.task_name / eval_kind / ckpt_dir_name
            fallback.mkdir(parents=True, exist_ok=True)
            return fallback

    def _writable_rl_eval_video_dir(self, ckpt_dir_name: str) -> Path:
        return self._writable_eval_video_dir(ckpt_dir_name, eval_kind="rl")

    def _next_eval_video_trial_index(self, out_dir: Path, *, lock: threading.Lock | None = None, inflight_map: dict[Path, dict[str, Any]] | None = None) -> int:
        max_idx = 0
        if out_dir.exists():
            try:
                for entry in out_dir.iterdir():
                    m = _EVAL_VIDEO_TRIAL_RE.match(entry.name)
                    if m:
                        max_idx = max(max_idx, int(m.group(1)))
            except OSError:
                pass
        use_lock = lock if lock is not None else self._base_eval_video_lock
        use_map = inflight_map if inflight_map is not None else self._base_eval_inflight_records
        with use_lock:
            for p in use_map.keys():
                if p.parent == out_dir:
                    m = _EVAL_VIDEO_TRIAL_RE.match(p.name)
                    if m:
                        max_idx = max(max_idx, int(m.group(1)))
        return max_idx + 1

    def _next_rl_eval_video_trial_index(self, out_dir: Path) -> int:
        return self._next_eval_video_trial_index(
            out_dir, lock=self._rl_eval_video_lock, inflight_map=self._rl_eval_inflight_records
        )

    def _save_eval_trial_video(
        self,
        *,
        eval_kind: str,
        ckpt_dir_name: str,
        rec: dict[str, Any],
        frames: list[tuple[np.ndarray, np.ndarray]],
        header_label: str,
    ) -> Path:
        lock = self._rl_eval_video_lock if eval_kind == "rl" else self._base_eval_video_lock
        inflight_map = self._rl_eval_inflight_records if eval_kind == "rl" else self._base_eval_inflight_records
        session_meta_map = self._rl_eval_session_meta if eval_kind == "rl" else self._base_eval_session_meta

        out_dir = self._writable_eval_video_dir(ckpt_dir_name, eval_kind=eval_kind)
        vid_idx = self._next_eval_video_trial_index(out_dir, lock=lock, inflight_map=inflight_map)
        vid_path = out_dir / f"trial_{vid_idx:03d}_{rec['outcome']}_{rec['steps']}steps.mp4"
        rec["trial"] = vid_idx
        rec["ckpt_trial"] = vid_idx
        rec["video_path"] = self._rel_path(vid_path)
        with lock:
            inflight_map[vid_path] = dict(rec)
            session_meta_map[vid_path] = dict(rec)
        fps_val = float(self.cfg.get("control_freq", 20.0))

        def _bg_save(flist=frames, dst=vid_path, f=fps_val, h=header_label, lk=lock, inf=inflight_map) -> None:
            try:
                _save_side_by_side_video(flist, dst, f, header_label=h)
            except Exception as exc:
                self._set_state(self.state, error=f"Eval video save failed: {exc}")
            finally:
                with lk:
                    inf.pop(dst, None)

        self._base_eval_video_threads = [t for t in self._base_eval_video_threads if t.is_alive()]
        vt = threading.Thread(target=_bg_save, daemon=True)
        vt.start()
        self._base_eval_video_threads.append(vt)
        return vid_path

    def _collect_eval_dir_items(
        self,
        scan_dir: Path,
        *,
        raw_ckpt: str,
        session_meta: dict[Path, dict[str, Any]],
        by_key: dict[tuple[int, str], dict[str, Any]],
    ) -> int:
        if not scan_dir.is_dir():
            return 0
        count = 0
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
                        "avg_res_ms": meta.get("avg_res_ms") if meta else None,
                        "avg_chunk_ms": meta.get("avg_chunk_ms") if meta else None,
                        "ckpt": (meta.get("ckpt") if meta and meta.get("ckpt") else raw_ckpt),
                        "ddim_steps": meta.get("ddim_steps") if meta else None,
                        "video_path": self._rel_path(p),
                    }
                    by_key[(trial_num, entry.name)] = item
                    count += 1
        except OSError:
            pass
        return count

    def _scan_eval_history(
        self,
        ckpt_path: str | None,
        *,
        eval_kind: str,
    ) -> tuple[list[dict[str, Any]], str | None, str | None]:
        raw_ckpt = (ckpt_path or "").strip()
        if not raw_ckpt:
            return [], None, None
        if eval_kind == "rl":
            ckpt_dir_name = _sanitize_rl_ckpt_dir_name(raw_ckpt)
            lock = self._rl_eval_video_lock
            inflight_src = self._rl_eval_inflight_records
            meta_src = self._rl_eval_session_meta
            hint_marker = "outputs"
        else:
            stem = Path(raw_ckpt).stem.strip()
            ckpt_dir_name = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._")
            lock = self._base_eval_video_lock
            inflight_src = self._base_eval_inflight_records
            meta_src = self._base_eval_session_meta
            hint_marker = "checkpoints"
        if not ckpt_dir_name:
            return [], None, None

        primary_dir = self.repo_root / "outputs" / self.task_name / "eval_videos" / eval_kind / ckpt_dir_name
        fallback_dir = self.repo_root / "data" / ".eval_videos" / self.task_name / eval_kind / ckpt_dir_name

        with lock:
            inflight = {
                p: dict(r)
                for p, r in inflight_src.items()
                if p.parent in (primary_dir, fallback_dir)
            }
            session_meta = {
                p: dict(r)
                for p, r in meta_src.items()
                if p.parent in (primary_dir, fallback_dir)
            }

        by_key: dict[tuple[int, str], dict[str, Any]] = {}
        fallback_has_items = self._collect_eval_dir_items(
            fallback_dir, raw_ckpt=raw_ckpt, session_meta=session_meta, by_key=by_key
        ) > 0
        primary_has_items = self._collect_eval_dir_items(
            primary_dir, raw_ckpt=raw_ckpt, session_meta=session_meta, by_key=by_key
        ) > 0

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

        chosen_dir: Path | None = None
        if not by_key:
            hint_task: str | None = None
            ckpt_parts = Path(raw_ckpt.replace("\\", "/")).parts
            if hint_marker in ckpt_parts:
                idx = ckpt_parts.index(hint_marker)
                if idx + 1 < len(ckpt_parts):
                    hint_task = ckpt_parts[idx + 1]
            checked = {primary_dir, fallback_dir}
            candidates: list[tuple[int, int, str, Path]] = []
            for parent_root, rel_base in (
                (self.repo_root / "outputs", Path("eval_videos") / eval_kind / ckpt_dir_name),
                (self.repo_root / "data" / ".eval_videos", Path(eval_kind) / ckpt_dir_name),
            ):
                if not parent_root.is_dir():
                    continue
                try:
                    with os.scandir(parent_root) as it:
                        for task_entry in it:
                            try:
                                if not task_entry.is_dir():
                                    continue
                            except OSError:
                                continue
                            cand_dir = Path(task_entry.path) / rel_base
                            if cand_dir in checked or not cand_dir.is_dir():
                                continue
                            checked.add(cand_dir)
                            n_files = 0
                            try:
                                with os.scandir(cand_dir) as files:
                                    for f in files:
                                        try:
                                            if f.is_file() and _EVAL_VIDEO_FILE_RE.match(f.name):
                                                n_files += 1
                                        except OSError:
                                            continue
                            except OSError:
                                continue
                            if n_files > 0:
                                matches_hint = 1 if (hint_task and task_entry.name == hint_task) else 0
                                candidates.append((matches_hint, n_files, str(cand_dir), cand_dir))
                except OSError:
                    continue
            if candidates:
                candidates.sort(key=lambda t: (t[0], t[1], t[2]), reverse=True)
                chosen_dir = candidates[0][3]
                self._collect_eval_dir_items(
                    chosen_dir,
                    raw_ckpt=raw_ckpt,
                    session_meta=session_meta,
                    by_key=by_key,
                )

        items = sorted(by_key.values(), key=lambda x: (int(x["trial"]), str(x.get("video_path") or "")))
        last_video_path = items[-1]["video_path"] if items else None
        if chosen_dir is not None:
            active_dir = chosen_dir
        elif not primary_has_items and fallback_has_items:
            active_dir = fallback_dir
        elif primary_dir.exists() or not fallback_dir.exists():
            active_dir = primary_dir
        else:
            active_dir = fallback_dir
        return items, last_video_path, self._rel_path(active_dir)

    def _scan_base_eval_history(
        self, ckpt_path: str | None
    ) -> tuple[list[dict[str, Any]], str | None, str | None]:
        return self._scan_eval_history(ckpt_path, eval_kind="base")

    def _scan_rl_eval_history(
        self, ckpt_path: str | None
    ) -> tuple[list[dict[str, Any]], str | None, str | None]:
        return self._scan_eval_history(ckpt_path, eval_kind="rl")

    def _list_available_eval_video_ckpts(self, *, eval_kind: str = "base") -> list[str]:
        found: set[str] = set()
        roots: list[Path] = [
            self.repo_root / "outputs" / self.task_name / "eval_videos" / eval_kind,
            self.repo_root / "data" / ".eval_videos" / self.task_name / eval_kind,
        ]
        for parent_root, rel_base in (
            (self.repo_root / "outputs", Path("eval_videos") / eval_kind),
            (self.repo_root / "data" / ".eval_videos", Path(eval_kind)),
        ):
            if not parent_root.is_dir():
                continue
            try:
                with os.scandir(parent_root) as it:
                    for task_entry in it:
                        try:
                            if task_entry.is_dir():
                                roots.append(Path(task_entry.path) / rel_base)
                        except OSError:
                            continue
            except OSError:
                continue

        for root in dict.fromkeys(roots):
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

    def _list_available_rl_eval_video_ckpts(self) -> list[str]:
        return self._list_available_eval_video_ckpts(eval_kind="rl")

    def get_base_eval_summaries_by_ckpt(self) -> dict[str, dict[str, Any]]:
        ckpt_names: set[str] = set(self._list_available_eval_video_ckpts(eval_kind="base"))
        with self._base_eval_video_lock:
            for p in self._base_eval_inflight_records.keys():
                ckpt_names.add(p.parent.name)
        summaries: dict[str, dict[str, Any]] = {}
        for ckpt_dir_name in sorted(ckpt_names):
            hist, _, hist_dir = self._scan_base_eval_history(ckpt_dir_name)
            if not hist:
                continue
            succ = sum(1 for x in hist if x.get("success"))
            summaries[ckpt_dir_name] = {
                "ckpt_dir_name": ckpt_dir_name,
                "num_episodes": len(hist),
                "num_successes": succ,
                "success_rate": round(succ / len(hist), 4),
                "history_dir": hist_dir,
            }
        return summaries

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

    def get_rl_eval_history(self, ckpt_path: str | None = None) -> dict[str, Any]:
        with self._state_lock:
            loaded_ckpt = str(self._rl_eval_meta.get("rl_ckpt_path") or "").strip()
        effective_ckpt = (ckpt_path or "").strip() or loaded_ckpt
        hist, last_vid, hist_dir = self._scan_rl_eval_history(effective_ckpt)
        re_trials = len(hist)
        re_succ = sum(1 for x in hist if x.get("success"))
        return {
            "ok": True,
            "ckpt_path": effective_ckpt or None,
            "history_ckpt": effective_ckpt or None,
            "history_dir": hist_dir,
            "num_episodes": re_trials,
            "num_successes": re_succ,
            "success_rate": round(re_succ / re_trials, 4) if re_trials > 0 else 0.0,
            "last_video_path": last_vid,
            "history": hist,
        }

    def base_eval_start(self, max_steps: int | None = None, record_video: bool | None = None) -> dict[str, Any]:
        return self._enqueue("base_eval_start", max_steps=max_steps, record_video=record_video)

    def base_eval_stop_to_judge(self) -> dict[str, Any]:
        return self._enqueue("base_eval_stop_to_judge")

    def base_eval_judge(self, outcome: str) -> dict[str, Any]:
        return self._enqueue("base_eval_judge", outcome=outcome)

    def rl_eval_start(self, max_steps: int | None = None, record_video: bool | None = None) -> dict[str, Any]:
        return self._enqueue("rl_eval_start", max_steps=max_steps, record_video=record_video)

    def rl_eval_stop_to_judge(self) -> dict[str, Any]:
        return self._enqueue("rl_eval_stop_to_judge")

    def rl_eval_judge(self, outcome: str) -> dict[str, Any]:
        return self._enqueue("rl_eval_judge", outcome=outcome)

    def safe_reset(self) -> dict[str, Any]:
        return self._enqueue("safe_reset")

    def _reset_duration(self) -> float:
        return 0.0 if (self.mock or self.cfg.get("robot", {}).get("type") == "sim_piper") else 4.0

    def _reset_standalone_eval_rollout_state(self) -> None:
        self._base_eval_frames = []
        self._rl_mid_eval_record_video = False
        self._rl_mid_eval_frames = []
        if self._base_eval_policy is not None and self.state == "BASE_EVAL_RUNNING":
            self._base_eval_policy.reset()
        if self._rl_eval_base_policy is not None and self.state == "RL_EVAL_RUNNING":
            self._rl_eval_base_policy.reset()
        self._rl_eval_wrapper = None
        self._rl_eval_obs = None
        self._rl_eval_frames = []
        if self._active_eval_kind in ("base_standalone", "rl_standalone"):
            self._active_eval_kind = "rl"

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
        self._reset_standalone_eval_rollout_state()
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
            self._reset_standalone_eval_rollout_state()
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
            if self.state in ("DEMO_RECORDING", "RL_RUNNING", "BASE_EVAL_RUNNING", "RL_EVAL_RUNNING"):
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
            self._reroll_pose_guide()
            self._rerender_main_preview()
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
            self._reroll_pose_guide()
            self._rerender_main_preview()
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
            self._reroll_pose_guide()
            self._rerender_main_preview()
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
            self._rl_mid_eval_record_video = bool(kw.get("record_video", False)) and (rollout_kind == "eval")
            self._rl_mid_eval_frames = []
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
                label = "standalone RL Policy Eval" if self._active_eval_kind == "rl_standalone" else "standalone Base Policy Eval"
                return {
                    "ok": False,
                    "error": f"Active episode is {label}; judge it in that tab.",
                }
            outcome = str(kw.get("outcome", ""))
            if outcome not in ("success", "failed", "discarded"):
                return {"ok": False, "error": f"Invalid judgment outcome {outcome!r}"}
            self._set_state("RESETTING", event=f"Applying judgment '{outcome}' & resetting arm...")
            mid_eval_frames = self._rl_mid_eval_frames
            record_mid_vid = self._rl_mid_eval_record_video
            self._rl_mid_eval_frames = []
            self._rl_mid_eval_record_video = False
            run_tag = _sanitize_rl_ckpt_dir_name((self._actor.learner_run_name if self._actor is not None else "") or "live_rl")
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
                if res.get("episode_mode") == "eval" and record_mid_vid and mid_eval_frames:
                    ckpt_dir_name = f"{run_tag}__live_eval"
                    vid_rec = {
                        "trial": None,
                        "ckpt_trial": None,
                        "outcome": outcome,
                        "success": outcome == "success",
                        "steps": int(res["steps"]),
                        "avg_infer_ms": None,
                        "avg_res_ms": None,
                        "avg_chunk_ms": None,
                        "ckpt": ckpt_dir_name,
                        "ddim_steps": getattr(getattr(self._actor.env.base_policy, "diffusion", None), "num_inference_steps", None),
                        "video_path": None,
                    }
                    vid_path = self._save_eval_trial_video(
                        eval_kind="rl",
                        ckpt_dir_name=ckpt_dir_name,
                        rec=vid_rec,
                        frames=mid_eval_frames,
                        header_label=f"{run_tag} | LIVE EVAL | {outcome.upper()}",
                    )
                    res["video_path"] = self._rel_path(vid_path)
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
            self._reroll_pose_guide()
            self._rerender_main_preview()
            self._set_state("IDLE_READY", event=f"Episode judged '{outcome}' ({res.get('steps', 0)} steps)")
            return {"ok": True, "result": res, "state": self.state}

        if name == "rl_eval_load":
            if self.state not in ("DISCONNECTED", "IDLE_READY"):
                return {"ok": False, "error": f"Load RL Policy only in DISCONNECTED/IDLE_READY (state={self.state})"}
            rl_ckpt_req = str(kw.get("rl_ckpt_path") or "").strip()
            rl_ckpt_file, rl_downloaded, remote_meta = self._resolve_or_download_rl_ckpt(rl_ckpt_req)
            ckpt_payload = torch.load(rl_ckpt_file, map_location="cpu", weights_only=False)
            actor_state = extract_actor_state_from_checkpoint(ckpt_payload)
            eval_meta = ckpt_payload.get("eval_meta") if isinstance(ckpt_payload.get("eval_meta"), dict) else {}

            local_run_meta: dict[str, Any] = {}
            for cand_meta in (rl_ckpt_file.parent.parent / "run_meta.json", rl_ckpt_file.parent / "run_meta.json"):
                if cand_meta.is_file():
                    try:
                        loaded = json.loads(cand_meta.read_text(encoding="utf-8"))
                        if isinstance(loaded, dict):
                            local_run_meta = loaded
                            break
                    except Exception:
                        pass

            eff_bc_ckpt = ""
            bc_cands = [
                self._normalize_recorded_rel_path(c)
                for c in (
                    kw.get("bc_ckpt_path"),
                    eval_meta.get("bc_ckpt"),
                    remote_meta.get("bc_ckpt"),
                    local_run_meta.get("bc_ckpt"),
                )
            ]
            # Prefer repo-relative paths before falling back to foreign absolute paths in 2-PC mode
            for norm_bc in bc_cands:
                if norm_bc and (not Path(norm_bc).is_absolute() or (kw.get("bc_ckpt_path") and norm_bc == bc_cands[0])):
                    eff_bc_ckpt = norm_bc
                    break
            if not eff_bc_ckpt:
                eff_bc_ckpt = next((c for c in bc_cands if c), "")
            bc_ckpt_file, bc_downloaded = self._resolve_or_download_bc_ckpt(eff_bc_ckpt)

            dataset_stats = None
            if isinstance(eval_meta.get("dataset_stats"), dict):
                dataset_stats = eval_meta["dataset_stats"]
            elif isinstance(remote_meta.get("dataset_stats"), dict):
                dataset_stats = remote_meta["dataset_stats"]
            else:
                for cand_ds in (
                    kw.get("dataset_dir"),
                    local_run_meta.get("dataset_dir"),
                    remote_meta.get("dataset_dir"),
                    self.dataset_dir,
                ):
                    if not cand_ds:
                        continue
                    ds_str = (
                        str(cand_ds)
                        if isinstance(cand_ds, Path)
                        else self._normalize_recorded_rel_path(cand_ds)
                    )
                    if not ds_str:
                        continue
                    ds_p = Path(ds_str).expanduser()
                    ds_abs = ds_p if ds_p.is_absolute() else (self.repo_root / ds_p)
                    ds_meta_p = ds_abs / "meta.json"
                    if ds_meta_p.is_file():
                        try:
                            loaded_ds = json.loads(ds_meta_p.read_text(encoding="utf-8"))
                            if isinstance(loaded_ds, dict) and isinstance(loaded_ds.get("stats"), dict):
                                dataset_stats = loaded_ds["stats"]
                                break
                        except Exception:
                            pass
            if (
                not isinstance(dataset_stats, dict)
                or "action" not in dataset_stats
                or STATE_KEY not in dataset_stats
            ):
                raise FileNotFoundError(
                    "Dataset normalization stats not found in checkpoint eval_meta, Server metadata, or local dataset meta.json."
                )

            raw_agent_cfg = eval_meta.get("agent_cfg") or remote_meta.get("agent_cfg")
            if isinstance(raw_agent_cfg, dict):
                agent_cfg = build_agent_cfg_from_dict(raw_agent_cfg, device=self.device)
            else:
                agent_cfg, _ = build_rl_configs(self.cfg, device=self.device)
                for src in (remote_meta, local_run_meta):
                    if isinstance(src, dict) and src.get("action_scale") is not None:
                        agent_cfg.actor.action_scale = float(src["action_scale"])
                        break
                for src in (remote_meta, local_run_meta):
                    if isinstance(src, dict) and src.get("mask_gripper_residual") is not None:
                        agent_cfg.actor.mask_gripper_residual = bool(src["mask_gripper_residual"])
                        break

            eff_ddim = self.cfg.get("bc", {}).get("ddim_steps")
            for cand_ddim in (
                kw.get("ddim_steps"),
                eval_meta.get("ddim_steps"),
                remote_meta.get("ddim_steps"),
                local_run_meta.get("ddim_steps"),
            ):
                if cand_ddim is not None:
                    eff_ddim = int(cand_ddim)
                    break

            raw_fp16 = kw.get("fp16")
            eff_fp16 = (
                bool(self.fp16_base if raw_fp16 is None else raw_fp16)
                and torch.device(self.device).type == "cuda"
            )

            base_policy = load_policy(bc_ckpt_file, device=self.device, ddim_steps=eff_ddim)
            base_policy.eval()
            base_policy.reset()

            state_dim = int(eval_meta.get("state_dim") or len(dataset_stats[STATE_KEY]["mean"]))
            action_dim = int(eval_meta.get("action_dim") or len(dataset_stats["action"]["min"]))
            action_scaler = ActionScaler.from_dataset_stats(
                dataset_stats["action"],
                action_scale=agent_cfg.actor.action_scale,
                device=self.device,
            )
            state_stdizer = StateStandardizer.from_dataset_stats(dataset_stats[STATE_KEY], device=self.device)
            rl_agent = ActorInferenceAgent(
                obs_shape=(3, *IMAGE_SIZE),
                prop_shape=(state_dim,),
                action_dim=action_dim,
                rl_cameras=list(CAMERA_KEYS),
                cfg=agent_cfg,
                residual_actor=True,
            )
            rl_agent.load_actor_state_dict(actor_state)
            rl_agent.actor.set_mask_gripper_residual(agent_cfg.actor.mask_gripper_residual)
            rl_agent.eval()

            self._rl_eval_base_policy = base_policy
            self._rl_eval_agent = rl_agent
            self._rl_eval_action_scaler = action_scaler
            self._rl_eval_state_stdizer = state_stdizer
            self._rl_eval_wrapper = None
            self._rl_eval_obs = None
            raw_max = kw.get("max_steps")
            if raw_max is not None and int(raw_max) > 0:
                self._rl_eval_max_steps = int(raw_max)
            self._rl_eval_step = 0
            self._rl_eval_infer_ms_list = []
            self._rl_eval_res_ms_list = []
            self._rl_eval_chunk_ms_list = []
            self._rl_eval_last_infer_ms = None
            self._rl_eval_frames = []
            self._rl_eval_ckpt_dir_name = _sanitize_rl_ckpt_dir_name(rl_ckpt_req or self._rel_path(rl_ckpt_file))
            self._rl_eval_meta = {
                "rl_ckpt_path": rl_ckpt_req or self._rel_path(rl_ckpt_file),
                "resolved_rl_path": str(rl_ckpt_file),
                "bc_ckpt_path": eff_bc_ckpt or self._rel_path(bc_ckpt_file),
                "resolved_bc_path": str(bc_ckpt_file),
                "rl_downloaded": rl_downloaded,
                "bc_downloaded": bc_downloaded,
                "ddim_steps": int(getattr(base_policy.diffusion, "num_inference_steps", eff_ddim or 0)),
                "action_scale": float(agent_cfg.actor.action_scale),
                "mask_gripper_residual": bool(agent_cfg.actor.mask_gripper_residual),
                "online_steps": (
                    int(ckpt_payload["online_steps"])
                    if ckpt_payload.get("online_steps") is not None
                    else remote_meta.get("online_steps")
                ),
                "grad_steps": (
                    int(ckpt_payload["grad_steps"])
                    if ckpt_payload.get("grad_steps") is not None
                    else remote_meta.get("grad_steps")
                ),
                "best_ma_sr": (
                    float(ckpt_payload["best_ma_sr"])
                    if ckpt_payload.get("best_ma_sr") is not None
                    else remote_meta.get("best_ma_sr")
                ),
                "fp16": eff_fp16,
                "device": str(self.device),
            }
            self._set_state(
                self.state,
                event=(
                    f"Loaded RL Policy ({Path(rl_ckpt_file).name} + {Path(bc_ckpt_file).name}, "
                    f"ddim={self._rl_eval_meta['ddim_steps']}, {'downloaded' if rl_downloaded else 'local'})"
                ),
            )
            return {"ok": True, "meta": dict(self._rl_eval_meta)}

        if name == "rl_eval_unload":
            if self.state == "RL_EVAL_RUNNING" or (
                self.state == "AWAITING_JUDGMENT" and self._active_eval_kind == "rl_standalone"
            ):
                return {"ok": False, "error": f"Cannot unload RL Policy during active eval (state={self.state})"}
            self._rl_eval_base_policy = None
            self._rl_eval_agent = None
            self._rl_eval_action_scaler = None
            self._rl_eval_state_stdizer = None
            self._rl_eval_wrapper = None
            self._rl_eval_obs = None
            self._rl_eval_meta = {}
            self._rl_eval_ckpt_dir_name = ""
            self._rl_eval_step = 0
            self._rl_eval_infer_ms_list = []
            self._rl_eval_res_ms_list = []
            self._rl_eval_chunk_ms_list = []
            self._rl_eval_last_infer_ms = None
            self._set_state(self.state, event="Unloaded standalone RL Policy")
            return {"ok": True}

        if name == "rl_eval_start":
            if self.state != "IDLE_READY":
                return {"ok": False, "error": f"Cannot start RL Policy Eval from {self.state}"}
            if (
                self._rl_eval_agent is None
                or self._rl_eval_base_policy is None
                or self._rl_eval_action_scaler is None
                or self._rl_eval_state_stdizer is None
            ):
                return {"ok": False, "error": "Load an RL Policy checkpoint first."}
            healthy, reason = self._env.check_sensor_health()
            if not healthy:
                return {"ok": False, "error": f"Sensor watchdog blocked start: {reason}"}
            raw_max = kw.get("max_steps")
            if raw_max is not None and int(raw_max) > 0:
                self._rl_eval_max_steps = int(raw_max)
            raw_rec = kw.get("record_video")
            if raw_rec is not None:
                self._rl_eval_record_video = bool(raw_rec)
            reset_before_rl = bool(self.cfg.get("safety", {}).get("reset_before_rl_episode", True))
            if reset_before_rl:
                self._set_state("RESETTING", event="Moving to eval_init before RL Policy Eval...")
            wrapper = ResidualEnvWrapper(
                env=self._env,
                base_policy=self._rl_eval_base_policy,
                action_scaler=self._rl_eval_action_scaler,
                state_standardizer=self._rl_eval_state_stdizer,
                device=self.device,
                fp16_base=bool(self._rl_eval_meta.get("fp16", False)),
            )
            obs, info = self._env.safe_reset(
                open_gripper_first=True,
                move_to_init=reset_before_rl,
                duration=self._reset_duration(),
                cancel_event=self._estop_event,
            )
            if self._estop_event.is_set():
                self._set_state("ESTOP", event="EMERGENCY STOP ACTIVATED")
                return {"ok": False, "error": "Aborted by E-STOP during pre-eval reset", "state": self.state}
            self._rl_eval_base_policy.reset()
            base_naction = wrapper._infer_base_naction(obs)
            wrapper._last_base_naction = base_naction
            self._rl_eval_wrapper = wrapper
            self._rl_eval_obs = wrapper._augment_obs(obs, base_naction)
            self._rl_eval_step = 0
            self._rl_eval_infer_ms_list = []
            self._rl_eval_res_ms_list = []
            self._rl_eval_chunk_ms_list = []
            self._rl_eval_last_infer_ms = None
            self._rl_eval_frames = []
            self._active_eval_kind = "rl_standalone"
            self._latest_state_deg = obs[STATE_KEY].numpy().tolist()
            self._latest_ee_pos = info.get("ee_pos")
            self._last_ws_violation = None
            self._update_frames(info["raw_display"], force=True)
            self._set_state("RL_EVAL_RUNNING", event="Standalone RL Policy Eval started (deterministic)")
            return {"ok": True, "state": self.state, "max_steps": self._rl_eval_max_steps}

        if name == "rl_eval_stop_to_judge":
            if self.state != "RL_EVAL_RUNNING":
                return {"ok": False, "error": f"Not in RL_EVAL_RUNNING (state={self.state})"}
            self._env.robot.reset_filter()
            self._set_state("AWAITING_JUDGMENT", event="RL Policy Eval paused — awaiting judgment")
            return {"ok": True, "state": self.state}

        if name == "rl_eval_judge":
            if self.state not in ("RL_EVAL_RUNNING", "AWAITING_JUDGMENT") or self._active_eval_kind != "rl_standalone":
                return {"ok": False, "error": f"No RL Policy Eval awaiting judgment (state={self.state})"}
            outcome = str(kw.get("outcome", ""))
            if outcome not in ("success", "failed", "discarded"):
                return {"ok": False, "error": f"Invalid judgment outcome {outcome!r}"}
            steps = int(self._rl_eval_step)
            avg_inf = (
                round(sum(self._rl_eval_infer_ms_list) / len(self._rl_eval_infer_ms_list), 2)
                if self._rl_eval_infer_ms_list
                else None
            )
            avg_res = (
                round(sum(self._rl_eval_res_ms_list) / len(self._rl_eval_res_ms_list), 2)
                if self._rl_eval_res_ms_list
                else None
            )
            avg_chk = (
                round(sum(self._rl_eval_chunk_ms_list) / len(self._rl_eval_chunk_ms_list), 2)
                if self._rl_eval_chunk_ms_list
                else None
            )
            rec = {
                "trial": None,
                "ckpt_trial": None,
                "outcome": outcome,
                "success": outcome == "success",
                "steps": steps,
                "avg_infer_ms": avg_inf,
                "avg_res_ms": avg_res,
                "avg_chunk_ms": avg_chk,
                "ckpt": self._rl_eval_meta.get("rl_ckpt_path", ""),
                "ddim_steps": self._rl_eval_meta.get("ddim_steps"),
                "video_path": None,
            }
            frames_to_save = self._rl_eval_frames
            self._rl_eval_frames = []
            if outcome != "discarded" and steps > 0 and self._rl_eval_record_video and frames_to_save:
                ckpt_dir_name = self._rl_eval_ckpt_dir_name or _sanitize_rl_ckpt_dir_name(
                    rec["ckpt"] or "rl_policy"
                )
                ckpt_name = Path(rec["ckpt"]).name if rec["ckpt"] else "rl_policy"
                hdr = f"{ckpt_name} | ddim={rec['ddim_steps']} | {outcome.upper()}"
                self._save_eval_trial_video(
                    eval_kind="rl",
                    ckpt_dir_name=ckpt_dir_name,
                    rec=rec,
                    frames=frames_to_save,
                    header_label=hdr,
                )

            self._set_state("RESETTING", event=f"Applying RL Eval '{outcome}' & resetting arm...")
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
            self._rl_eval_wrapper = None
            self._rl_eval_obs = None
            self._active_eval_kind = "rl"
            if self._rl_eval_base_policy is not None:
                self._rl_eval_base_policy.reset()
            if self._estop_event.is_set():
                self._set_state("ESTOP", event="EMERGENCY STOP ACTIVATED")
                return {"ok": False, "error": "Aborted by E-STOP during reset", "state": self.state}
            self._reroll_pose_guide()
            self._rerender_main_preview()
            self._set_state("IDLE_READY", event=f"RL Eval '{outcome}' ({steps} steps)")
            return {"ok": True, "result": rec, "state": self.state}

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
                    ckpt_name = Path(rec["ckpt"]).name if rec["ckpt"] else "base_policy"
                    hdr = f"{ckpt_name} | ddim={rec['ddim_steps']} | {outcome.upper()}"
                    self._save_eval_trial_video(
                        eval_kind="base",
                        ckpt_dir_name=ckpt_dir_name,
                        rec=rec,
                        frames=frames_to_save,
                        header_label=hdr,
                    )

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
            self._reroll_pose_guide()
            self._rerender_main_preview()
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
            self._latest_raw_main = None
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
                self._reset_standalone_eval_rollout_state()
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
                    if self._rl_rollout_kind == "eval" and self._rl_mid_eval_record_video:
                        rd = next_info.get("raw_display") or {}
                        if "main" in rd and "wrist" in rd:
                            self._rl_mid_eval_frames.append(
                                (_resize_to_max_height(rd["main"]), _resize_to_max_height(rd["wrist"]))
                            )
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

                if (
                    self._env is not None
                    and self._rl_eval_wrapper is not None
                    and self._rl_eval_agent is not None
                    and self._rl_eval_obs is not None
                    and self.state == "RL_EVAL_RUNNING"
                ):
                    policy = self._rl_eval_base_policy
                    t_res0 = time.perf_counter()
                    res_act = self._rl_eval_agent.act(self._rl_eval_obs, eval_mode=True, stddev=0.0, cpu=True)
                    res_ms = (time.perf_counter() - t_res0) * 1000.0

                    if self._rl_eval_wrapper._last_base_naction is None:
                        raise RuntimeError("ResidualEnvWrapper not initialized before step().")
                    res_cpu = res_act.detach().cpu().reshape(self._rl_eval_wrapper.action_dim)
                    combined_naction = torch.clamp(self._rl_eval_wrapper._last_base_naction + res_cpu, -1.0, 1.0)
                    target_deg = (
                        self._rl_eval_wrapper.action_scaler.unscale(
                            combined_naction.to(self._rl_eval_wrapper.device)
                        )
                        .cpu()
                        .numpy()
                    )
                    raw_next_obs, next_info = self._env.step(target_deg, obs_at=t0 + dt)

                    executed_deg_t = torch.from_numpy(next_info["executed_action"]).to(self._rl_eval_wrapper.device)
                    next_info["scaled_action"] = self._rl_eval_wrapper.action_scaler.scale(executed_deg_t).cpu()
                    next_info["raw_state"] = raw_next_obs[STATE_KEY].numpy()

                    is_chunk_step = hasattr(policy, "peek_next_action") and policy.peek_next_action(0) is None
                    t_base0 = time.perf_counter()
                    next_base_naction = self._rl_eval_wrapper._infer_base_naction(raw_next_obs)
                    base_ms = (time.perf_counter() - t_base0) * 1000.0
                    self._rl_eval_wrapper._last_base_naction = next_base_naction
                    self._rl_eval_obs = self._rl_eval_wrapper._augment_obs(raw_next_obs, next_base_naction)

                    total_ms = res_ms + base_ms
                    self._rl_eval_res_ms_list.append(res_ms)
                    self._rl_eval_infer_ms_list.append(total_ms)
                    if is_chunk_step:
                        self._rl_eval_chunk_ms_list.append(total_ms)
                    self._rl_eval_last_infer_ms = total_ms

                    self._rl_eval_step += 1
                    if self._rl_eval_record_video:
                        rd = next_info.get("raw_display") or {}
                        if "main" in rd and "wrist" in rd:
                            self._rl_eval_frames.append(
                                (_resize_to_max_height(rd["main"]), _resize_to_max_height(rd["wrist"]))
                            )
                    self._latest_state_deg = raw_next_obs[STATE_KEY].numpy().tolist()
                    self._latest_ee_pos = next_info.get("ee_pos")
                    self._last_ws_violation = next_info.get("workspace_violation")
                    self._update_frames(next_info["raw_display"])
                    healthy, reason = self._env.check_sensor_health()
                    if not healthy:
                        self._trigger_watchdog_stop(reason or "sensor unhealthy")
                        continue
                    if self._rl_eval_step >= self._rl_eval_max_steps:
                        self._env.robot.reset_filter()
                        self._set_state(
                            "AWAITING_JUDGMENT",
                            event=f"RL Eval reached max steps ({self._rl_eval_step}) — awaiting judgment",
                        )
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

    def get_state(
        self,
        *,
        base_eval_ckpt: str | None = None,
        rl_eval_ckpt: str | None = None,
    ) -> dict[str, Any]:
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
            rl_eval_meta = dict(self._rl_eval_meta)
            rl_eval_loaded = self._rl_eval_agent is not None and self._rl_eval_base_policy is not None
            rl_eval_step = self._rl_eval_step
            rl_eval_max = self._rl_eval_max_steps
            rl_eval_last_inf = self._rl_eval_last_infer_ms
            rl_eval_inf_list = list(self._rl_eval_infer_ms_list)
            rl_eval_res_list = list(self._rl_eval_res_ms_list)
            rl_eval_chk_list = list(self._rl_eval_chunk_ms_list)
            rl_eval_rec_vid = self._rl_eval_record_video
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
            "random_action_noise_scale": self._actor.random_action_noise_scale if self._actor is not None else self.cfg.get("algo", {}).get("random_action_noise_scale", 0.2),
            "learner_online_steps": self._actor.learner_online_steps if self._actor is not None else 0,
            "learner_online_episodes": self._actor.learner_online_episodes if self._actor is not None else 0,
            "learner_grad_steps": self._actor.learner_grad_steps if self._actor is not None else 0,
            "moving_avg_sr": self._actor.moving_avg_sr if self._actor is not None else 0.0,
            "best_ma_sr": self._actor.best_ma_sr if self._actor is not None else 0.0,
            "runtime_status": self._actor.get_runtime_noise_status() if self._actor is not None else None,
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
            "summaries_by_ckpt": self.get_base_eval_summaries_by_ckpt(),
            "record_video": base_eval_rec_vid,
            "last_video_path": base_eval_last_vid,
            "active_eval_kind": active_eval_kind,
        }

        effective_rl_ckpt = (rl_eval_ckpt or "").strip() or str(rl_eval_meta.get("rl_ckpt_path") or "").strip()
        rl_eval_hist, rl_eval_last_vid, rl_eval_hist_dir = self._scan_rl_eval_history(effective_rl_ckpt)
        re_trials = len(rl_eval_hist)
        re_succ = sum(1 for x in rl_eval_hist if x.get("success"))
        rl_eval_info = {
            "loaded": rl_eval_loaded,
            "meta": rl_eval_meta,
            "step": rl_eval_step,
            "max_steps": rl_eval_max,
            "last_infer_ms": round(rl_eval_last_inf, 2) if rl_eval_last_inf is not None else None,
            "avg_infer_ms": (
                round(sum(rl_eval_inf_list) / len(rl_eval_inf_list), 2) if rl_eval_inf_list else None
            ),
            "avg_res_ms": (
                round(sum(rl_eval_res_list) / len(rl_eval_res_list), 2) if rl_eval_res_list else None
            ),
            "avg_chunk_ms": (
                round(sum(rl_eval_chk_list) / len(rl_eval_chk_list), 2) if rl_eval_chk_list else None
            ),
            "num_episodes": re_trials,
            "num_successes": re_succ,
            "success_rate": round(re_succ / re_trials, 4) if re_trials > 0 else 0.0,
            "history": rl_eval_hist,
            "history_ckpt": effective_rl_ckpt or None,
            "history_dir": rl_eval_hist_dir,
            "available_local_ckpts": self._list_available_local_rl_ckpts(),
            "available_eval_video_ckpts": self._list_available_rl_eval_video_ckpts(),
            "record_video": rl_eval_rec_vid,
            "last_video_path": rl_eval_last_vid,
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
            "rl_eval": rl_eval_info,
            "rollout": {
                "step": rl_step,
                "max_steps": rl_max,
                "episode_mode": rl_mode,
                "rollout_kind": rl_kind,
            },
            "local_rl_history": local_rl_hist,
            "pose_guide": self.get_pose_guide(),
        }

    def shutdown(self) -> None:
        self._stop_event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=3.0)
        for vt in list(self._base_eval_video_threads):
            if vt.is_alive():
                vt.join(timeout=5.0)
