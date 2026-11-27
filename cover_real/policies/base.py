from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn


def get_device_from_parameters(module: nn.Module) -> torch.device:
    return next(iter(module.parameters())).device


def get_dtype_from_parameters(module: nn.Module) -> torch.dtype:
    return next(iter(module.parameters())).dtype


def get_output_shape(module: nn.Module, input_shape: tuple[int, ...]) -> tuple[int, ...]:
    dummy = torch.zeros(input_shape, dtype=torch.float32)
    with torch.no_grad():
        out = module(dummy)
    return tuple(out.shape)


class FeatureNormalizer(nn.Module):
    """Self-contained min_max / mean_std normalizer storing stats as registered buffers."""

    def __init__(
        self,
        key_modes: dict[str, str],
        stats: dict[str, dict[str, Any]] | None,
        shapes: dict[str, tuple[int, ...]],
    ):
        super().__init__()
        self.key_modes = dict(key_modes)
        for key, mode in self.key_modes.items():
            safe = key.replace(".", "__")
            shape = shapes[key]
            st = (stats or {}).get(key, {})
            if mode == "min_max":
                lo = torch.as_tensor(st.get("min", torch.zeros(shape)), dtype=torch.float32).reshape(shape)
                hi = torch.as_tensor(st.get("max", torch.ones(shape)), dtype=torch.float32).reshape(shape)
                self.register_buffer(f"{safe}__min", lo)
                self.register_buffer(f"{safe}__max", hi)
            elif mode == "mean_std":
                mean = torch.as_tensor(st.get("mean", torch.zeros(shape)), dtype=torch.float32).reshape(shape)
                std = torch.as_tensor(st.get("std", torch.ones(shape)), dtype=torch.float32).reshape(shape)
                self.register_buffer(f"{safe}__mean", mean)
                self.register_buffer(f"{safe}__std", std)
            else:
                raise ValueError(f"Unsupported normalization mode: {mode}")

    def normalize(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        out = dict(batch)
        for key, mode in self.key_modes.items():
            if key not in out:
                continue
            x = out[key]
            safe = key.replace(".", "__")
            if mode == "min_max":
                lo = getattr(self, f"{safe}__min").to(x.device, dtype=x.dtype)
                hi = getattr(self, f"{safe}__max").to(x.device, dtype=x.dtype)
                denom = torch.clamp(hi - lo, min=1e-8)
                out[key] = 2.0 * (x - lo) / denom - 1.0
            else:
                mean = getattr(self, f"{safe}__mean").to(x.device, dtype=x.dtype)
                std = torch.clamp(getattr(self, f"{safe}__std").to(x.device, dtype=x.dtype), min=1e-8)
                out[key] = (x - mean) / std
        return out

    def unnormalize(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        out = dict(batch)
        for key, mode in self.key_modes.items():
            if key not in out:
                continue
            x = out[key]
            safe = key.replace(".", "__")
            if mode == "min_max":
                lo = getattr(self, f"{safe}__min").to(x.device, dtype=x.dtype)
                hi = getattr(self, f"{safe}__max").to(x.device, dtype=x.dtype)
                out[key] = (x + 1.0) * 0.5 * (hi - lo) + lo
            else:
                mean = getattr(self, f"{safe}__mean").to(x.device, dtype=x.dtype)
                std = getattr(self, f"{safe}__std").to(x.device, dtype=x.dtype)
                out[key] = x * std + mean
        return out


def save_policy(policy: nn.Module, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    payload = {
        "policy_type": policy.name,
        "config": asdict(policy.config),
        "state_dict": policy.state_dict(),
    }
    torch.save(payload, tmp)
    tmp.replace(path)


def load_policy_from_payload(
    payload: dict[str, Any],
    device: str | torch.device = "cpu",
    ddim_steps: int | None = None,
) -> nn.Module:
    from cover_real.policies.act import ACTConfig, ACTPolicy
    from cover_real.policies.diffusion import DiffusionConfig, DiffusionPolicy

    policy_type = payload["policy_type"]
    cfg_dict = dict(payload["config"])

    if policy_type == "diffusion":
        if "down_dims" in cfg_dict and isinstance(cfg_dict["down_dims"], list):
            cfg_dict["down_dims"] = tuple(cfg_dict["down_dims"])
        if "crop_shape" in cfg_dict and isinstance(cfg_dict["crop_shape"], list):
            cfg_dict["crop_shape"] = tuple(cfg_dict["crop_shape"])
        if "image_keys" in cfg_dict and isinstance(cfg_dict["image_keys"], list):
            cfg_dict["image_keys"] = tuple(cfg_dict["image_keys"])
        if "image_shape" in cfg_dict and isinstance(cfg_dict["image_shape"], list):
            cfg_dict["image_shape"] = tuple(cfg_dict["image_shape"])
        if "optimizer_betas" in cfg_dict and isinstance(cfg_dict["optimizer_betas"], list):
            cfg_dict["optimizer_betas"] = tuple(cfg_dict["optimizer_betas"])
        cfg = DiffusionConfig(**cfg_dict)
        policy = DiffusionPolicy(cfg, dataset_stats=None)
        policy.load_state_dict(payload["state_dict"])
        if ddim_steps is not None:
            policy.set_ddim_steps(ddim_steps)
    elif policy_type == "act":
        if "image_keys" in cfg_dict and isinstance(cfg_dict["image_keys"], list):
            cfg_dict["image_keys"] = tuple(cfg_dict["image_keys"])
        if "image_shape" in cfg_dict and isinstance(cfg_dict["image_shape"], list):
            cfg_dict["image_shape"] = tuple(cfg_dict["image_shape"])
        cfg = ACTConfig(**cfg_dict)
        policy = ACTPolicy(cfg, dataset_stats=None)
        policy.load_state_dict(payload["state_dict"])
    else:
        raise ValueError(f"Unknown policy_type in checkpoint: {policy_type!r}")

    policy.to(device)
    policy.eval()
    policy.reset()
    return policy


def load_policy(path: str | Path, device: str | torch.device = "cpu", ddim_steps: int | None = None) -> nn.Module:
    payload = torch.load(Path(path), map_location=device, weights_only=False)
    return load_policy_from_payload(payload, device=device, ddim_steps=ddim_steps)
