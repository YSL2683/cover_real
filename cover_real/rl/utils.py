from __future__ import annotations

import re

import numpy as np
import torch
from torch import distributions as pyd
from torch import nn
from torch.distributions.utils import _standard_normal


class RandomShiftsAug:
    def __init__(self, pad: int = 4):
        self.pad = pad

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        n, c, h, w = x.size()
        padding = (self.pad, self.pad, self.pad, self.pad)
        x = nn.functional.pad(x, padding, "replicate")
        eps = 1.0 / (h + 2 * self.pad)
        arange = torch.linspace(-1.0 + eps, 1.0 - eps, h + 2 * self.pad, device=x.device, dtype=x.dtype)[:h]
        arange = arange.unsqueeze(0).repeat(h, 1).unsqueeze(2)
        base_grid = torch.cat([arange, arange.transpose(1, 0)], dim=2).unsqueeze(0).repeat(n, 1, 1, 1)
        shift = torch.randint(0, 2 * self.pad + 1, size=(n, 1, 1, 2), device=x.device, dtype=x.dtype)
        shift *= 2.0 / (h + 2 * self.pad)
        return nn.functional.grid_sample(x, base_grid + shift, padding_mode="zeros", align_corners=False)


class eval_mode:  # noqa: N801
    def __init__(self, *models: nn.Module):
        self.models = models

    def __enter__(self):
        self.prev = [m.training for m in self.models]
        for m in self.models:
            m.train(False)

    def __exit__(self, *args):
        for m, st in zip(self.models, self.prev):
            m.train(st)
        return False


def soft_update_params(net: nn.Module, target_net: nn.Module, tau: float) -> None:
    for p, tp in zip(net.parameters(), target_net.parameters()):
        tp.data.copy_(tau * p.data + (1.0 - tau) * tp.data)


def orth_weight_init(m: nn.Module | torch.Tensor) -> None:
    if isinstance(m, torch.Tensor):
        if m.dim() >= 2:
            nn.init.orthogonal_(m)
        return
    if isinstance(m, nn.Linear):
        nn.init.orthogonal_(m.weight.data)
        if m.bias is not None:
            m.bias.data.fill_(0.0)
    elif isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        gain = nn.init.calculate_gain("relu")
        nn.init.orthogonal_(m.weight.data, gain)
        if m.bias is not None:
            m.bias.data.fill_(0.0)


def initialize_layer_weights(layer: nn.Linear, distribution: str, scale: float | None = None) -> None:
    if distribution == "default":
        return
    if distribution == "normal":
        std = 1.0 if scale is None else scale
        if std == 0.0:
            nn.init.zeros_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
        else:
            nn.init.normal_(layer.weight, mean=0.0, std=std)
            if layer.bias is not None:
                nn.init.normal_(layer.bias, mean=0.0, std=std)
    elif distribution == "orthogonal":
        gain = 1.0 if scale is None else scale
        if gain == 0.0:
            nn.init.zeros_(layer.weight)
        else:
            nn.init.orthogonal_(layer.weight, gain=gain)
        if layer.bias is not None:
            nn.init.zeros_(layer.bias)
    elif distribution == "xavier_uniform":
        gain = 1.0 if scale is None else scale
        if gain == 0.0:
            nn.init.zeros_(layer.weight)
        else:
            nn.init.xavier_uniform_(layer.weight, gain=gain)
        if layer.bias is not None:
            nn.init.zeros_(layer.bias)
    else:
        raise ValueError(f"Unsupported distribution: {distribution}")


def apply_initialization_to_network(
    network: nn.Module,
    distribution: str,
    scale: float | None = None,
    exclude_final_layer: bool = False,
) -> None:
    if distribution == "default":
        return
    layers = [m for m in network.modules() if isinstance(m, nn.Linear)]
    if exclude_final_layer and layers:
        layers = layers[:-1]
    for layer in layers:
        initialize_layer_weights(layer, distribution, scale)


def clip_action_norm(action: torch.Tensor, max_norm: float) -> torch.Tensor:
    arm_action = action[:, :-1]
    gripper_action = action[:, -1:]
    arm_norm = arm_action.norm(dim=1, keepdim=True).clamp(min=1e-8)
    scale = arm_norm.clamp(max=max_norm) / arm_norm
    return torch.cat([arm_action * scale, gripper_action], dim=1)


class TruncatedNormal(pyd.Normal):
    def __init__(self, loc: torch.Tensor, scale: float | torch.Tensor, low: float = -1.0, high: float = 1.0, eps: float = 1e-6, max_action_norm: float = -1.0):
        if isinstance(scale, (int, float)):
            scale = torch.ones_like(loc) * float(scale)
        super().__init__(loc, scale, validate_args=False)
        self.low = low
        self.high = high
        self.eps = eps
        self.max_action_norm = max_action_norm

    def _clamp(self, x: torch.Tensor) -> torch.Tensor:
        clamped = torch.clamp(x, self.low + self.eps, self.high - self.eps)
        return x - x.detach() + clamped.detach()

    def sample(self, clip: float | None = None, sample_shape=None) -> torch.Tensor:
        if sample_shape is None:
            sample_shape = torch.Size()
        shape = self._extended_shape(sample_shape)
        eps = _standard_normal(shape, dtype=self.loc.dtype, device=self.loc.device) * self.scale
        if clip is not None:
            eps = torch.clamp(eps, -clip, clip)
        x = self._clamp(self.loc + eps)
        if self.max_action_norm > 0:
            x = clip_action_norm(x, self.max_action_norm)
        return x


def schedule(schdl: str | float, step: int) -> float:
    try:
        return float(schdl)
    except ValueError:
        m = re.match(r"linear\((.+),(.+),(.+)\)", str(schdl))
        if m:
            init, final, duration = [float(g) for g in m.groups()]
            mix = float(np.clip(step / max(duration, 1.0), 0.0, 1.0))
            return (1.0 - mix) * init + mix * final
    raise NotImplementedError(f"Unsupported schedule: {schdl}")
