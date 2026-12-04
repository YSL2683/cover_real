from __future__ import annotations

import torch
from torch import nn

from cover_real.constants import BASE_ACTION_KEY, STATE_KEY
from cover_real.rl import utils
from cover_real.rl.config import ActorConfig


def build_fc(in_dim: int, hidden_dim: int, action_dim: int, num_layers: int, dropout: float, use_layer_norm: bool = True) -> nn.Sequential:
    dims = [in_dim] + [hidden_dim] * num_layers
    layers: list[nn.Module] = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if use_layer_norm:
            layers.append(nn.LayerNorm(dims[i + 1]))
        layers.append(nn.Dropout(dropout))
        layers.append(nn.ReLU())
    layers.append(nn.Linear(dims[-1], action_dim))
    layers.append(nn.Tanh())
    return nn.Sequential(*layers)


class Actor(nn.Module):
    def __init__(self, repr_dim: int, patch_repr_dim: int, prop_dim: int, action_dim: int, cfg: ActorConfig, residual_actor: bool = True):
        super().__init__()
        self.action_dim = int(action_dim)
        self.prop_dim = prop_dim + (action_dim if residual_actor else 0)
        self.residual_actor = residual_actor
        self.cfg = cfg
        self.register_buffer("action_mask", torch.ones(max(0, self.action_dim), dtype=torch.float32), persistent=False)
        self.mask_gripper_residual = bool(cfg.mask_gripper_residual)

        layers: list[nn.Module] = [nn.Linear(repr_dim, cfg.feature_dim)]
        if cfg.use_layer_norm:
            layers.append(nn.LayerNorm(cfg.feature_dim))
        layers.extend([nn.Dropout(cfg.dropout), nn.ReLU()])
        self.compress = nn.Sequential(*layers)

        policy_in_dim = cfg.feature_dim + self.prop_dim
        self.policy = build_fc(
            policy_in_dim,
            cfg.hidden_dim,
            action_dim,
            num_layers=cfg.num_layers,
            dropout=cfg.dropout,
            use_layer_norm=cfg.use_layer_norm,
        )
        self._init_weights(cfg)
        self.set_mask_gripper_residual(self.mask_gripper_residual)

    def set_mask_gripper_residual(self, enabled: bool) -> None:
        """Zero out the final (gripper) action dimension when delegating grasping to Base Policy."""
        self.mask_gripper_residual = bool(enabled)
        self.action_mask.fill_(1.0)
        if self.residual_actor and self.mask_gripper_residual and self.action_dim > 0:
            self.action_mask[-1] = 0.0

    def _init_weights(self, cfg: ActorConfig) -> None:
        inter_init = cfg.actor_intermediate_layer_init_distribution
        if cfg.orth and inter_init == "default":
            inter_init = "orthogonal"
        if cfg.orth:
            self.compress.apply(utils.orth_weight_init)
        else:
            utils.apply_initialization_to_network(self.compress, inter_init)
        utils.apply_initialization_to_network(self.policy, inter_init, exclude_final_layer=True)

        if cfg.actor_last_layer_init_scale is not None:
            for mod in reversed(list(self.policy.modules())):
                if isinstance(mod, nn.Linear):
                    utils.initialize_layer_weights(
                        mod, cfg.actor_last_layer_init_distribution, cfg.actor_last_layer_init_scale
                    )
                    break

    def forward(self, obs: dict[str, torch.Tensor], std: float) -> utils.TruncatedNormal:
        feat = self.compress(obs["feat"].flatten(1, -1))
        inputs = [feat]
        if self.prop_dim > 0:
            inputs.append(obs[STATE_KEY])
            if self.residual_actor:
                inputs.append(obs[BASE_ACTION_KEY])
        mu = self.policy(torch.cat(inputs, dim=-1)) * self.cfg.action_scale
        if self.residual_actor and self.mask_gripper_residual and self.action_dim > 0:
            mask = self.action_mask.to(dtype=mu.dtype, device=mu.device)
            mu = mu * mask
            scale = torch.full_like(mu, float(std)) * mask
            return utils.TruncatedNormal(mu, scale)
        return utils.TruncatedNormal(mu, std)
