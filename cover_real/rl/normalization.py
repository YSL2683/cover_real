from __future__ import annotations

from typing import NamedTuple

import torch


class ActionScaler:
    """Min-max scales raw robot actions to [-1, 1] with residual expansion margin."""

    class Limits(NamedTuple):
        min: torch.Tensor
        max: torch.Tensor

    def __init__(
        self,
        action_min: torch.Tensor,
        action_max: torch.Tensor,
        action_scale: float = 0.1,
        min_range_per_dim: float = 1e-1,
        device: torch.device | str = "cpu",
    ):
        self.device = torch.device(device)
        self.action_scale = float(action_scale)
        self.min_range_per_dim = float(min_range_per_dim)

        action_min = torch.as_tensor(action_min, dtype=torch.float32, device=self.device)
        action_max = torch.as_tensor(action_max, dtype=torch.float32, device=self.device)

        action_mid = (action_min + action_max) / 2.0
        action_half_range = torch.maximum(
            (action_max - action_min) / 2.0,
            torch.tensor(self.min_range_per_dim / 2.0, device=self.device),
        )
        expanded_half_range = action_half_range * (1.0 + self.action_scale)

        self._limits = self.Limits(
            min=action_mid - expanded_half_range,
            max=action_mid + expanded_half_range,
        )
        self._range = torch.maximum(self._limits.max - self._limits.min, torch.tensor(1e-8, device=self.device))

    @property
    def limits(self) -> Limits:
        return self._limits

    def scale(self, action: torch.Tensor) -> torch.Tensor:
        action_min = self._limits.min.to(action.device)
        action_max = self._limits.max.to(action.device)
        range_vals = self._range.to(action.device)
        clamped = torch.clamp(action, action_min, action_max)
        return 2.0 * (clamped - action_min) / range_vals - 1.0

    def unscale(self, scaled_action: torch.Tensor) -> torch.Tensor:
        action_min = self._limits.min.to(scaled_action.device)
        action_max = self._limits.max.to(scaled_action.device)
        clamped = torch.clamp(scaled_action, -1.0, 1.0)
        return action_min + (clamped + 1.0) * (action_max - action_min) / 2.0

    def to(self, device: torch.device | str) -> ActionScaler:
        out = ActionScaler.__new__(ActionScaler)
        out.device = torch.device(device)
        out.action_scale = self.action_scale
        out.min_range_per_dim = self.min_range_per_dim
        out._limits = self.Limits(min=self._limits.min.to(device), max=self._limits.max.to(device))
        out._range = self._range.to(device)
        return out

    @classmethod
    def from_dataset_stats(
        cls,
        action_stats: dict,
        action_scale: float = 0.1,
        min_range_per_dim: float = 1e-1,
        device: torch.device | str = "cpu",
    ) -> ActionScaler:
        return cls(
            action_min=torch.as_tensor(action_stats["min"], dtype=torch.float32),
            action_max=torch.as_tensor(action_stats["max"], dtype=torch.float32),
            action_scale=action_scale,
            min_range_per_dim=min_range_per_dim,
            device=device,
        )


class StateStandardizer:
    """Standardizes proprioceptive robot state to mean=0, std=1 with min_std floor."""

    def __init__(
        self,
        state_mean: torch.Tensor,
        state_std: torch.Tensor,
        min_std: float = 1e-1,
        device: torch.device | str = "cpu",
    ):
        self.device = torch.device(device)
        self.min_std = float(min_std)
        self._mean = torch.as_tensor(state_mean, dtype=torch.float32, device=self.device)
        self._std = torch.maximum(
            torch.as_tensor(state_std, dtype=torch.float32, device=self.device),
            torch.tensor(self.min_std, device=self.device),
        )

    def standardize(self, state: torch.Tensor) -> torch.Tensor:
        mean = self._mean.to(state.device)
        std = torch.maximum(self._std.to(state.device), torch.tensor(1e-8, device=state.device))
        return (state - mean) / std

    def to(self, device: torch.device | str) -> StateStandardizer:
        out = StateStandardizer.__new__(StateStandardizer)
        out.device = torch.device(device)
        out.min_std = self.min_std
        out._mean = self._mean.to(device)
        out._std = self._std.to(device)
        return out

    @classmethod
    def from_dataset_stats(
        cls,
        state_stats: dict,
        min_std: float = 1e-1,
        device: torch.device | str = "cpu",
    ) -> StateStandardizer:
        return cls(
            state_mean=torch.as_tensor(state_stats["mean"], dtype=torch.float32),
            state_std=torch.as_tensor(state_stats["std"], dtype=torch.float32),
            min_std=min_std,
            device=device,
        )
