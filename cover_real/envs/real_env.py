from __future__ import annotations

import threading
import time
from typing import Any

import cv2
import numpy as np
import torch

from cover_real.cameras.base_camera import BaseCamera
from cover_real.constants import IMAGE_SIZE, MAIN_CAM_KEY, STATE_KEY, WRIST_CAM_KEY
from cover_real.robots.base_robot import BaseRobot
from cover_real.robots.kinematics import PiperKinematics, WorkspaceBounds


def build_safety_from_config(cfg: dict[str, Any]) -> tuple[WorkspaceBounds | None, dict[str, Any] | None]:
    """Extract optional 3D workspace bounds and sensor/CAN watchdog settings from YAML config."""
    safety = cfg.get("safety") or {}
    ws_bounds = WorkspaceBounds.from_dict(safety.get("workspace_bounds"))
    wd_raw = safety.get("watchdog")
    watchdog_cfg = dict(wd_raw) if wd_raw else None
    return ws_bounds, watchdog_cfg


def format_camera_image(
    rgb_hwc: np.ndarray,
    image_size: tuple[int, int] = IMAGE_SIZE,
    center_crop_aspect: bool = True,
) -> tuple[torch.Tensor, np.ndarray]:
    """Convert raw HWC uint8 RGB camera image into (3, H, W) float32 [0,1] tensor and (3, H, W) uint8."""
    h, w, _ = rgb_hwc.shape
    target_h, target_w = image_size
    if center_crop_aspect:
        target_aspect = target_w / target_h
        cur_aspect = w / h
        if abs(cur_aspect - target_aspect) > 1e-3:
            if cur_aspect > target_aspect:
                new_w = int(round(h * target_aspect))
                x0 = (w - new_w) // 2
                rgb_hwc = rgb_hwc[:, x0 : x0 + new_w]
            else:
                new_h = int(round(w / target_aspect))
                y0 = (h - new_h) // 2
                rgb_hwc = rgb_hwc[y0 : y0 + new_h, :]

    if rgb_hwc.shape[:2] != (target_h, target_w):
        resized = cv2.resize(rgb_hwc, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    else:
        resized = rgb_hwc

    chw_uint8 = np.transpose(resized, (2, 0, 1)).astype(np.uint8).copy()
    chw_float = torch.from_numpy(chw_uint8).float() / 255.0
    return chw_float, chw_uint8


class RealRobotEnv:
    """Single-arm AgileX real-robot environment with 2 cameras and joint safety clamping."""

    def __init__(
        self,
        robot: BaseRobot,
        cameras: dict[str, BaseCamera],
        image_size: tuple[int, int] = IMAGE_SIZE,
        control_freq: float = 20.0,
        max_step_delta_deg: float | None = 15.0,
        joint_limits_deg: tuple[np.ndarray, np.ndarray] | None = None,
        center_crop_aspect: bool = True,
        workspace_bounds: WorkspaceBounds | dict[str, Any] | None = None,
        kinematics: PiperKinematics | None = None,
        watchdog_cfg: dict[str, Any] | None = None,
    ):
        if "main" not in cameras or "wrist" not in cameras:
            raise ValueError("RealRobotEnv requires 'main' and 'wrist' cameras.")
        self.robot = robot
        self.cameras = cameras
        self.image_size = image_size
        self.control_freq = float(control_freq)
        self.dt = 1.0 / self.control_freq
        self.max_step_delta_deg = max_step_delta_deg
        self.joint_limits_deg = (
            (np.asarray(joint_limits_deg[0], dtype=np.float32), np.asarray(joint_limits_deg[1], dtype=np.float32))
            if joint_limits_deg is not None
            else None
        )
        self.center_crop_aspect = center_crop_aspect
        self.workspace_bounds = (
            WorkspaceBounds.from_dict(workspace_bounds)
            if isinstance(workspace_bounds, dict)
            else workspace_bounds
        )
        self._kinematics = (
            kinematics
            if kinematics is not None
            else (PiperKinematics(tip_offset_z=self.workspace_bounds.tip_offset_z) if self.workspace_bounds is not None else None)
        )
        self.watchdog_cfg: dict[str, Any] = dict(watchdog_cfg) if watchdog_cfg is not None else {}
        self.action_dim = self.robot.ACTION_DIM

    def connect(self) -> None:
        self.robot.connect()
        for cam in self.cameras.values():
            cam.connect()

    def disconnect(self) -> None:
        for cam in self.cameras.values():
            cam.disconnect()
        self.robot.disconnect()

    def close(self) -> None:
        self.disconnect()

    def _clamp_action(self, target_deg: np.ndarray, current_state: np.ndarray) -> np.ndarray:
        safe = np.asarray(target_deg, dtype=np.float32).reshape(self.action_dim).copy()
        if self.max_step_delta_deg is not None and self.max_step_delta_deg > 0:
            arm_cur = current_state[:-1]
            safe[:-1] = np.clip(safe[:-1], arm_cur - self.max_step_delta_deg, arm_cur + self.max_step_delta_deg)
        if self.joint_limits_deg is not None:
            lo, hi = self.joint_limits_deg
            safe = np.clip(safe, lo, hi)
        return safe

    def get_obs(self) -> tuple[dict[str, torch.Tensor], dict]:
        raw_main = self.cameras["main"].get_image()
        raw_wrist = self.cameras["wrist"].get_image()

        main_f, main_u8 = format_camera_image(raw_main, self.image_size, self.center_crop_aspect)
        wrist_f, wrist_u8 = format_camera_image(raw_wrist, self.image_size, self.center_crop_aspect)
        state = self.robot.get_state()

        obs = {
            MAIN_CAM_KEY: main_f,
            WRIST_CAM_KEY: wrist_f,
            STATE_KEY: torch.from_numpy(state),
        }
        info = {
            "raw_display": {"main": raw_main, "wrist": raw_wrist},
            "uint8_images": {MAIN_CAM_KEY: main_u8, WRIST_CAM_KEY: wrist_u8},
        }
        if self._kinematics is not None:
            info["ee_pos"] = self._kinematics.forward_kinematics(state)["tip"].tolist()
        return obs, info

    def reset(self, move_to_init: bool = True, duration: float = 4.0) -> tuple[dict[str, torch.Tensor], dict]:
        self.robot.reset_filter()
        if move_to_init:
            self.robot.move_to_eval_pose(duration=duration)
            self.robot.reset_filter()
        return self.get_obs()

    def safe_reset(
        self,
        open_gripper_first: bool = True,
        move_to_init: bool = True,
        duration: float = 4.0,
        cancel_event: threading.Event | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict]:
        self.robot.reset_filter()
        if move_to_init:
            self.robot.safe_reset_pose(
                open_gripper_first=open_gripper_first,
                duration=duration,
                cancel_event=cancel_event,
            )
            self.robot.reset_filter()
        return self.get_obs()

    def check_sensor_health(
        self,
        *,
        max_camera_age_ms: float | None = None,
        max_can_age_ms: float | None = None,
        check_driver_faults: bool | None = None,
    ) -> tuple[bool, str | None]:
        """Verify robot CAN freshness/faults and camera stream freshness."""
        cfg = self.watchdog_cfg
        if not bool(cfg.get("enabled", True)):
            return True, None
        cam_limit = float(max_camera_age_ms if max_camera_age_ms is not None else cfg.get("max_camera_age_ms", 500.0))
        can_limit = float(max_can_age_ms if max_can_age_ms is not None else cfg.get("max_can_age_ms", 500.0))
        fault_chk = bool(check_driver_faults if check_driver_faults is not None else cfg.get("check_driver_faults", True))

        r_health = self.robot.get_health()
        if not r_health.get("connected", False):
            return False, "Robot disconnected"
        if r_health.get("estopped", False):
            return False, "Robot is in hardware E-STOP"
        can_age = r_health.get("can_age_ms")
        if can_age is not None and float(can_age) > can_limit:
            return False, f"CAN feedback stale ({float(can_age):.0f}ms > {can_limit:.0f}ms)"
        if fault_chk:
            faults = r_health.get("driver_faults") or []
            if faults:
                return False, f"Robot driver fault(s): {', '.join(faults)}"

        for cam_key, cam in self.cameras.items():
            c_health = cam.get_health()
            if not c_health.get("connected", False):
                return False, f"Camera '{cam_key}' disconnected"
            age = c_health.get("frame_age_ms")
            if age is not None and float(age) > cam_limit:
                return False, f"Camera '{cam_key}' stream stale ({float(age):.0f}ms > {cam_limit:.0f}ms)"
        return True, None

    def step(
        self,
        action_deg: np.ndarray | torch.Tensor,
        *,
        next_action_deg: np.ndarray | None = None,
        skip_sleep: bool = False,
        obs_at: float | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict]:
        if isinstance(action_deg, torch.Tensor):
            action_np = action_deg.detach().cpu().numpy()
        else:
            action_np = np.asarray(action_deg, dtype=np.float32)
        action_np = action_np.reshape(self.action_dim)

        cur_state = self.robot.get_state()
        safe_action = self._clamp_action(action_np, cur_state)
        safe_next = self._clamp_action(next_action_deg, safe_action) if next_action_deg is not None else None

        ws_clamped = False
        ws_reason: str | None = None
        ee_pos: list[float] | None = None
        if self.workspace_bounds is not None and self._kinematics is not None:
            safe_action, ws_clamped, ws_reason, fk_out = self.workspace_bounds.enforce(
                safe_action, cur_state, self._kinematics
            )
            ee_pos = fk_out["tip"].tolist()
            if safe_next is not None:
                safe_next, _, _, _ = self.workspace_bounds.enforce(
                    safe_next, safe_action, self._kinematics
                )

        self.robot.send_action(safe_action, next_action=safe_next)
        if obs_at is not None:
            rem = obs_at - time.perf_counter()
            if rem > 0:
                time.sleep(rem)
        elif not skip_sleep:
            time.sleep(self.dt)

        obs, info = self.get_obs()
        info["executed_action"] = safe_action
        info["workspace_clamped"] = ws_clamped
        info["workspace_violation"] = ws_reason
        if ee_pos is not None and "ee_pos" not in info:
            info["ee_pos"] = ee_pos
        return obs, info
