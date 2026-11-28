from cover_real.teleop.nero_xr import NeroXRTeleop
from cover_real.teleop.piper_leader import BaseTeleop, MockTeleop, PiperLeaderTeleop
from cover_real.teleop.piper_xr import PiperXRTeleop

TELEOP_REGISTRY = {
    "piper_leader": PiperLeaderTeleop,
    "piper_xr": PiperXRTeleop,
    "nero_xr": NeroXRTeleop,
    "mock": MockTeleop,
}


def create_teleop(config: dict) -> BaseTeleop:
    cfg = dict(config)
    t_type = cfg.pop("type")
    if t_type not in TELEOP_REGISTRY:
        raise ValueError(f"Unknown teleop type {t_type!r}. Available: {list(TELEOP_REGISTRY)}")
    return TELEOP_REGISTRY[t_type](**cfg)


__all__ = [
    "BaseTeleop",
    "MockTeleop",
    "NeroXRTeleop",
    "PiperLeaderTeleop",
    "PiperXRTeleop",
    "create_teleop",
]
