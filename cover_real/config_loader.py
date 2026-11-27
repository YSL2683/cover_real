from __future__ import annotations

from pathlib import Path
from typing import Any
import yaml

from cover_real.rl.config import ActorConfig, CriticConfig, CriticLossCfg, QAgentConfig, RLAlgoConfig, VitEncoderConfig


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    with open(Path(path)) as fp:
        return yaml.safe_load(fp)


def build_rl_configs(cfg_dict: dict[str, Any], device: str) -> tuple[QAgentConfig, RLAlgoConfig]:
    agent_raw = dict(cfg_dict.get("agent", {}))
    vit_cfg = VitEncoderConfig(**agent_raw.pop("vit", {}))
    critic_raw = dict(agent_raw.pop("critic", {}))
    loss_cfg = CriticLossCfg(**critic_raw.pop("loss", {}))
    critic_cfg = CriticConfig(loss=loss_cfg, **critic_raw)
    actor_cfg = ActorConfig(**agent_raw.pop("actor", {}))
    agent_cfg = QAgentConfig(device=device, vit=vit_cfg, critic=critic_cfg, actor=actor_cfg, **agent_raw)

    algo_cfg = RLAlgoConfig(**cfg_dict.get("algo", {}))
    return agent_cfg, algo_cfg
