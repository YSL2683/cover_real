from __future__ import annotations

STATE_KEY = "observation.state"
BASE_ACTION_KEY = "observation.base_action"
MAIN_CAM_KEY = "observation.images.main"
WRIST_CAM_KEY = "observation.images.wrist"
CAMERA_KEYS: tuple[str, str] = (MAIN_CAM_KEY, WRIST_CAM_KEY)

IMAGE_SIZE: tuple[int, int] = (128, 128)
DINO_CROP_SIZE: int = 112
RL_VIT_IMAGE_SIZE: tuple[int, int] = (84, 84)

ROBOT_DIMS: dict[str, int] = {
    "piper": 7,  # 6 joints + 1 gripper (degrees)
    "nero": 8,   # 7 joints + 1 gripper (degrees)
}
