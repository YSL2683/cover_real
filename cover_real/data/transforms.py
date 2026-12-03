from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import torch
from torch import nn
from torchvision.transforms import v2
from torchvision.transforms.v2 import functional as F  # noqa: N812


class RandomSubsetApply(nn.Module):
    """Apply a random subset of `n_subset` transforms without replacement (mirrors LeRobot ImageTransforms)."""

    def __init__(
        self,
        transforms: Sequence[Callable[[torch.Tensor], torch.Tensor]],
        p: Sequence[float] | None = None,
        n_subset: int | None = None,
        random_order: bool = False,
    ) -> None:
        super().__init__()
        if not transforms:
            raise ValueError("transforms must be non-empty.")
        probs = [1.0] * len(transforms) if p is None else list(float(x) for x in p)
        if len(probs) != len(transforms):
            raise ValueError(f"Length of p ({len(probs)}) != len(transforms) ({len(transforms)}).")
        total = sum(probs)
        if total <= 0:
            raise ValueError("Sum of transform weights must be positive.")

        eff_n = len(transforms) if n_subset is None else int(n_subset)
        if not (1 <= eff_n <= len(transforms)):
            raise ValueError(f"n_subset={eff_n} must be in [1, {len(transforms)}].")

        self.transforms = nn.ModuleList([t if isinstance(t, nn.Module) else _CallableModule(t) for t in transforms])
        self.register_buffer("probs", torch.tensor([w / total for w in probs], dtype=torch.float32))
        self.n_subset = eff_n
        self.random_order = bool(random_order)

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        indices = torch.multinomial(self.probs, self.n_subset, replacement=False)
        if not self.random_order:
            indices = indices.sort().values
        out = img
        for idx in indices.tolist():
            out = self.transforms[idx](out)
        return out.clamp(0.0, 1.0)


class _CallableModule(nn.Module):
    def __init__(self, fn: Callable[[torch.Tensor], torch.Tensor]) -> None:
        super().__init__()
        self.fn = fn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fn(x)


class SharpnessJitter(nn.Module):
    """Uniformly sample sharpness factor from [low, high] and apply torchvision adjust_sharpness."""

    def __init__(self, sharpness: float | Sequence[float] = (0.5, 1.5)) -> None:
        super().__init__()
        if isinstance(sharpness, (int, float)):
            if sharpness < 0:
                raise ValueError("sharpness must be non-negative.")
            low, high = max(0.0, 1.0 - float(sharpness)), 1.0 + float(sharpness)
        elif isinstance(sharpness, Sequence) and len(sharpness) == 2:
            low, high = float(sharpness[0]), float(sharpness[1])
        else:
            raise TypeError(f"sharpness must be scalar or length-2 sequence, got {sharpness!r}")
        if not (0.0 <= low <= high):
            raise ValueError(f"Invalid sharpness range: ({low}, {high})")
        self.low = low
        self.high = high

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        factor = float(torch.empty(1).uniform_(self.low, self.high).item())
        return F.adjust_sharpness(img, sharpness_factor=factor).clamp(0.0, 1.0)


def build_image_transforms(cfg: dict[str, Any] | None) -> Callable[[torch.Tensor], torch.Tensor] | None:
    """Build ~/cover (LeRobot) ColorJitter + SharpnessJitter training augmentation pipeline."""
    if not cfg or not bool(cfg.get("enable", False)):
        return None

    tfs = [
        v2.ColorJitter(brightness=tuple(cfg.get("brightness", (0.8, 1.2)))),
        v2.ColorJitter(contrast=tuple(cfg.get("contrast", (0.8, 1.2)))),
        v2.ColorJitter(saturation=tuple(cfg.get("saturation", (0.5, 1.5)))),
        v2.ColorJitter(hue=tuple(cfg.get("hue", (-0.05, 0.05)))),
        SharpnessJitter(cfg.get("sharpness", (0.5, 1.5))),
    ]
    n_subset = min(len(tfs), max(1, int(cfg.get("max_num_transforms", 3))))
    return RandomSubsetApply(
        tfs,
        n_subset=n_subset,
        random_order=bool(cfg.get("random_order", False)),
    )
