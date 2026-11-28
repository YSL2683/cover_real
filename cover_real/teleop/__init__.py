from cover_real.teleop.base_teleop import BaseTeleop, MockTeleop
from cover_real.teleop.piper_xr import PiperXRTeleop

TELEOP_REGISTRY = {
    "piper_xr": PiperXRTeleop,
    "mock": MockTeleop,
}


def create_teleop(config: dict) -> BaseTeleop:
    cfg = dict(config)
    t_type = cfg.pop("type")
    if t_type == "sim_expert":
        from cover_real.sim.sim_teleop import SimBoxCubeExpertTeleop

        return SimBoxCubeExpertTeleop(**cfg)
    if t_type not in TELEOP_REGISTRY:
        raise ValueError(f"Unknown teleop type {t_type!r}. Available: {[*TELEOP_REGISTRY, 'sim_expert']}")
    return TELEOP_REGISTRY[t_type](**cfg)


__all__ = [
    "BaseTeleop",
    "MockTeleop",
    "PiperXRTeleop",
    "create_teleop",
]
