from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

DEFAULT_WANDB_PROJECTS: dict[str, str] = {
    "e2c": "real_rl_e2c",
    "base": "real_rl_base",
    "residual": "real_rl_residual",
}


def _sanitize_wandb_env() -> None:
    """Remove empty WANDB_* env vars (e.g. from `${VAR:-}` Docker Compose) so wandb Pydantic validation passes."""
    for key in [k for k in os.environ if k.startswith("WANDB_")]:
        if not os.environ[key].strip():
            os.environ.pop(key, None)


def has_wandb_credentials() -> bool:
    """Return True if a W&B API key env var or ~/.netrc entry is present."""
    if os.environ.get("WANDB_API_KEY", "").strip():
        return True
    netrc_path = Path.home() / ".netrc"
    try:
        if netrc_path.is_file():
            content = netrc_path.read_text(encoding="utf-8", errors="ignore")
            if "api.wandb.ai" in content or "wandb" in content:
                return True
    except OSError:
        return False
    return False


def default_run_name(prefix: str) -> str:
    """Build a timestamped default run name from a prefix."""
    return f"{prefix}_{time.strftime('%Y%m%d_%H%M%S')}"


def resolve_wandb_settings(
    cfg: dict[str, Any],
    stage: str,
    *,
    project: str | None = None,
    name: str | None = None,
    entity: str | None = None,
    mode: str | None = None,
    disabled: bool = False,
    default_name: str | None = None,
) -> dict[str, Any]:
    """Resolve effective W&B project, entity, mode, name, and metadata for a training stage."""
    if stage not in DEFAULT_WANDB_PROJECTS:
        raise ValueError(f"Unknown W&B stage {stage!r}; expected one of {tuple(DEFAULT_WANDB_PROJECTS)}")

    wb_cfg = cfg.get("wandb") or {}
    cfg_project = wb_cfg.get(f"{stage}_project")
    resolved_project = (
        (project or "").strip()
        or (str(cfg_project).strip() if cfg_project else "")
        or DEFAULT_WANDB_PROJECTS[stage]
    )

    env_entity = os.environ.get("WANDB_ENTITY", "").strip()
    cfg_entity = wb_cfg.get("entity")
    resolved_entity = (
        (entity.strip() if isinstance(entity, str) and entity.strip() else None)
        or (env_entity or None)
        or (str(cfg_entity).strip() if cfg_entity else None)
    )

    env_mode = os.environ.get("WANDB_MODE", "").strip()
    if disabled:
        resolved_mode = "disabled"
    elif mode is not None and str(mode).strip():
        resolved_mode = str(mode).strip()
    elif env_mode:
        resolved_mode = env_mode
    elif wb_cfg.get("enable") is False:
        resolved_mode = "disabled"
    else:
        resolved_mode = str(wb_cfg.get("mode") or "online").strip() or "online"

    enabled = (resolved_mode != "disabled") and bool(resolved_project)
    resolved_name = (name or "").strip() or default_name
    return {
        "enabled": enabled,
        "project": resolved_project,
        "name": resolved_name,
        "entity": resolved_entity,
        "mode": resolved_mode,
        "group": wb_cfg.get("group"),
        "notes": wb_cfg.get("notes"),
    }


def init_wandb_run(
    *,
    cfg: dict[str, Any],
    stage: str,
    run_dir: Path,
    extra_config: dict[str, Any] | None = None,
    project: str | None = None,
    name: str | None = None,
    entity: str | None = None,
    mode: str | None = None,
    disabled: bool = False,
    default_name: str | None = None,
    resume_id: str | None = None,
    tags: list[str] | None = None,
) -> tuple[Any | None, Any | None]:
    """Initialize a W&B run with safe non-interactive offline fallback when credentials are missing."""
    _sanitize_wandb_env()
    settings = resolve_wandb_settings(
        cfg,
        stage,
        project=project,
        name=name,
        entity=entity,
        mode=mode,
        disabled=disabled,
        default_name=default_name,
    )
    if not settings["enabled"]:
        print(f"[W&B] Disabled (stage={stage})", flush=True)
        return None, None

    try:
        import wandb
    except ImportError:
        print("[W&B] Package 'wandb' is not installed; skipping W&B logging.", flush=True)
        return None, None

    resolved_mode = settings["mode"]
    if resolved_mode == "online" and not has_wandb_credentials():
        print(
            "[W&B] No WANDB_API_KEY or ~/.netrc found; falling back to mode='offline' "
            "(sync later via 'wandb sync', or set WANDB_API_KEY in .env / 'wandb login').",
            flush=True,
        )
        resolved_mode = "offline"

    wb_config = dict(cfg)
    if extra_config is not None:
        wb_config["run_meta"] = dict(extra_config)

    run_dir.mkdir(parents=True, exist_ok=True)
    init_kwargs: dict[str, Any] = {
        "project": settings["project"],
        "name": settings["name"],
        "entity": settings["entity"],
        "config": wb_config,
        "dir": str(run_dir),
        "mode": resolved_mode,
        "group": settings["group"],
        "notes": settings["notes"],
        "tags": tags,
        "id": resume_id,
        "resume": ("allow" if resume_id else None),
    }

    try:
        run = wandb.init(**init_kwargs)
    except Exception as exc:
        if resolved_mode == "online":
            print(
                f"[W&B] Online init failed ({exc}); retrying with mode='offline'.",
                flush=True,
            )
            resolved_mode = "offline"
            init_kwargs["mode"] = resolved_mode
            run = wandb.init(**init_kwargs)
        else:
            raise

    run_url = getattr(run, "url", None) or "offline"
    print(
        f"[W&B] Active: project={settings['project']} name={settings['name']} "
        f"mode={resolved_mode} url={run_url}",
        flush=True,
    )
    return wandb, run


def make_wandb_histogram(wb_module: Any, values: Any) -> Any | None:
    """Convert tensors or arrays to a finite 1D numpy W&B Histogram, or return None if empty."""
    if wb_module is None or values is None:
        return None
    if isinstance(values, torch.Tensor):
        arr = values.detach().cpu().numpy()
    else:
        arr = np.asarray(values)
    arr = arr.astype(np.float64, copy=False).reshape(-1)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return None
    return wb_module.Histogram(arr)


def finish_wandb_run(wb_module: Any, run: Any) -> None:
    """Safely finish a W&B run without masking upstream training exceptions."""
    try:
        if run is not None and hasattr(run, "finish"):
            run.finish()
        elif wb_module is not None and hasattr(wb_module, "finish"):
            wb_module.finish()
    except Exception:
        pass
