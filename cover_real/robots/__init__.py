from cover_real.robots.base_robot import BaseRobot
from cover_real.robots.kinematics import DEFAULT_PIPER_URDF_PATH, PiperKinematics, WorkspaceBounds
from cover_real.robots.mock_robot import MockRobot
from cover_real.robots.piper_robot import PiperRobot, TrajectoryStitcher

ROBOT_REGISTRY = {
    "piper": PiperRobot,
    "mock": MockRobot,
}


def create_robot(config: dict) -> BaseRobot:
    cfg = dict(config)
    robot_type = cfg.pop("type")
    if robot_type == "sim_piper":
        from cover_real.sim.sim_drivers import SimPiperRobot

        return SimPiperRobot(**cfg)
    if robot_type not in ROBOT_REGISTRY:
        raise ValueError(f"Unknown robot type {robot_type!r}. Available: {[*ROBOT_REGISTRY, 'sim_piper']}")
    return ROBOT_REGISTRY[robot_type](**cfg)


__all__ = [
    "BaseRobot",
    "DEFAULT_PIPER_URDF_PATH",
    "MockRobot",
    "PiperKinematics",
    "PiperRobot",
    "TrajectoryStitcher",
    "WorkspaceBounds",
    "create_robot",
]
