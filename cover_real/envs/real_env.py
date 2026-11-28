from __future__ import annotations

import time

import cv2
import numpy as np
import torch

from cover_real.cameras.base_camera import BaseCamera
from cover_real.constants import IMAGE_SIZE, MAIN_CAM_KEY, STATE_KEY, WRIST_CAM_KEY
from cover_real.robots.base_robot import BaseRobot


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
    ) -> tuple[dict[str, torch.Tensor], dict]:
        self.robot.reset_filter()
        if move_to_init:
            self.robot.safe_reset_pose(open_gripper_first=open_gripper_first, duration=duration)
            self.robot.reset_filter()
        return self.get_obs()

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

        self.robot.send_action(safe_action, next_action=safe_next)
        if obs_at is not None:
            rem = obs_at - time.perf_counter()
            if rem > 0:
                time.sleep(rem)
        elif not skip_sleep:
            time.sleep(self.dt)

        obs, info = self.get_obs()
        info["executed_action"] = safe_action
        return obs, info
