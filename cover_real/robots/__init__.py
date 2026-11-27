from cover_real.robots.base_robot import BaseRobot
from cover_real.robots.mock_robot import MockRobot
from cover_real.robots.nero_robot import NeroRobot, mirror_nero_pose
from cover_real.robots.piper_robot import PiperRobot, TrajectoryStitcher

ROBOT_REGISTRY = {
    "piper": PiperRobot,
    "nero": NeroRobot,
    "mock": MockRobot,
}


def create_robot(config: dict) -> BaseRobot:
    cfg = dict(config)
    robot_type = cfg.pop("type")
    if robot_type not in ROBOT_REGISTRY:
        raise ValueError(f"Unknown robot type {robot_type!r}. Available: {list(ROBOT_REGISTRY)}")
    return ROBOT_REGISTRY[robot_type](**cfg)


__all__ = [
    "BaseRobot",
    "MockRobot",
    "NeroRobot",
    "PiperRobot",
    "TrajectoryStitcher",
    "create_robot",
    "mirror_nero_pose",
]
