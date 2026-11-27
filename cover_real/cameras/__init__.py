from cover_real.cameras.base_camera import BaseCamera
from cover_real.cameras.mock_camera import MockCamera
from cover_real.cameras.opencv_camera import OpenCVCamera, discover_v4l2_cameras
from cover_real.cameras.orbbec_camera import OrbbecCamera
from cover_real.cameras.realsense_camera import RealSenseCamera

CAMERA_REGISTRY = {
    "opencv": OpenCVCamera,
    "innomaker": OpenCVCamera,  # Alias for InnoMaker UVC USB cameras
    "orbbec": OrbbecCamera,
    "realsense": RealSenseCamera,
    "mock": MockCamera,
}


def create_camera(config: dict) -> BaseCamera:
    cfg = dict(config)
    cam_type = cfg.pop("type")
    if cam_type not in CAMERA_REGISTRY:
        raise ValueError(f"Unknown camera type {cam_type!r}. Available: {list(CAMERA_REGISTRY)}")
    return CAMERA_REGISTRY[cam_type](**cfg)


__all__ = [
    "BaseCamera",
    "MockCamera",
    "OpenCVCamera",
    "OrbbecCamera",
    "RealSenseCamera",
    "create_camera",
    "discover_v4l2_cameras",
]
