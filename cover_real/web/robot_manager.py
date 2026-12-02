from __future__ import annotations

import copy
import json
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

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
from cover_real.robots import MockRobot, create_robot
from cover_real.runtime.actor_runner import ActorRunner
from cover_real.teleop import MockTeleop, create_teleop

VALID_ROBOT_STATES = (
    "DISCONNECTED",
    "IDLE_READY",
    "TELEOP_FREE",
    "DEMO_RECORDING",
    "RL_RUNNING",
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
        device: str = "cpu",
        fp16_base: bool = False,
    ):
        self.repo_root = Path(repo_root)
        self.cfg = copy.deepcopy(cfg)
        self.mock = bool(mock)
        self.learner_host = learner_host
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
        return self._enqueue("rl_connect_learner", timeout=35.0, host=host, port=port)

    def rl_start_episode(self, rollout_kind: str = "train") -> dict[str, Any]:
        return self._enqueue("rl_start_episode", rollout_kind=rollout_kind)

    def rl_stop_to_judge(self) -> dict[str, Any]:
        return self._enqueue("rl_stop_to_judge")

    def rl_judge(self, outcome: str) -> dict[str, Any]:
        return self._enqueue("rl_judge", outcome=outcome)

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
                connect_timeout_s=10.0,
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

    def get_state(self) -> dict[str, Any]:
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
            "warmup_done": self._actor.warmup_done if self._actor is not None else False,
            "warmup_mode": self._actor.warmup_mode if self._actor is not None else self.cfg.get("algo", {}).get("warmup_mode", "hybrid"),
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
