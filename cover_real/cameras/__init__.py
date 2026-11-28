from cover_real.cameras.base_camera import BaseCamera
from cover_real.cameras.mock_camera import MockCamera
from cover_real.cameras.opencv_camera import OpenCVCamera, discover_v4l2_cameras

CAMERA_REGISTRY = {
    "innomaker": OpenCVCamera,
    "opencv": OpenCVCamera,
    "mock": MockCamera,
}


def create_camera(config: dict) -> BaseCamera:
    cfg = dict(config)
    cam_type = cfg.pop("type")
    if cam_type == "sim":
        from cover_real.sim.sim_drivers import SimCamera

        return SimCamera(**cfg)
    if cam_type not in CAMERA_REGISTRY:
        raise ValueError(f"Unknown camera type {cam_type!r}. Available: {[*CAMERA_REGISTRY, 'sim']}")
    return CAMERA_REGISTRY[cam_type](**cfg)


__all__ = [
    "BaseCamera",
    "MockCamera",
    "OpenCVCamera",
    "create_camera",
    "discover_v4l2_cameras",
]
