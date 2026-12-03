#!/usr/bin/env python
"""Stage 6: Train Base Diffusion Policy on recorded EpisodeDataset."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
from torch.utils.data import DataLoader

from cover_real.config_loader import load_yaml_config
from cover_real.data.episode_dataset import EpisodeDataset
from cover_real.data.transforms import build_image_transforms
from cover_real.policies import DiffusionConfig, DiffusionPolicy, save_policy


def _infinite_loader(loader: DataLoader):
    while True:
        for batch in loader:
            yield batch


def main():
    parser = argparse.ArgumentParser(description="Train Diffusion Base Policy on recorded real-robot demos.")
    parser.add_argument("--config", type=str, default="configs/piper_pico_vr.yaml")
    parser.add_argument("--dataset-dir", type=str, default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--n-obs-steps", type=int, default=None)
    parser.add_argument("--horizon", type=int, default=None)
    parser.add_argument("--n-action-steps", type=int, default=None)
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output checkpoint file or directory (default: checkpoints/<dataset_name>/base/bc_policy.pt)",
    )
    parser.add_argument("--no-image-transforms", action="store_true", help="Disable config image transforms")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    bc_cfg_raw = cfg.get("bc", {})
    total_steps = int(args.steps or bc_cfg_raw.get("steps", 50_000))
    batch_size = int(args.batch_size or bc_cfg_raw.get("batch_size", 64))
    save_freq = int(bc_cfg_raw.get("save_freq", 10_000))
    n_obs = int(args.n_obs_steps or bc_cfg_raw.get("n_obs_steps", 2))
    horizon = int(args.horizon or bc_cfg_raw.get("horizon", 16))
    n_act = int(args.n_action_steps or bc_cfg_raw.get("n_action_steps", 8))
    img_tf = None if args.no_image_transforms else build_image_transforms(bc_cfg_raw.get("image_transforms"))
    num_workers = int(bc_cfg_raw.get("num_workers", 4 if args.device != "cpu" else 0))

    dataset_dir = Path(args.dataset_dir or (REPO_ROOT / "data" / cfg["task_name"]))
    ds_name = dataset_dir.resolve().name
    if args.output:
        raw_out = Path(args.output)
        out_path = raw_out if raw_out.suffix == ".pt" else (raw_out / "bc_policy.pt")
    else:
        out_path = REPO_ROOT / "checkpoints" / ds_name / "base" / "bc_policy.pt"

    ds = EpisodeDataset(
        dataset_dir,
        n_obs_steps=n_obs,
        action_horizon=horizon,
        squeeze_single_obs=False,
        image_transforms=img_tf,
    )
    p_cfg = DiffusionConfig(
        state_dim=ds.state_dim,
        action_dim=ds.action_dim,
        n_obs_steps=n_obs,
        horizon=horizon,
        n_action_steps=n_act,
    )
    policy = DiffusionPolicy(p_cfg, ds.stats).to(args.device)
    opt = torch.optim.AdamW(
        policy.parameters(),
        lr=p_cfg.optimizer_lr,
        betas=p_cfg.optimizer_betas,
        eps=p_cfg.optimizer_eps,
        weight_decay=p_cfg.optimizer_weight_decay,
    )

    loader = DataLoader(
        ds,
        batch_size=min(batch_size, len(ds)),
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(args.device != "cpu"),
        persistent_workers=(num_workers > 0),
    )
    data_iter = _infinite_loader(loader)

    print(
        f"[BC] Training diffusion on {dataset_dir} ({ds.num_episodes} eps, {len(ds)} frames, "
        f"bs={batch_size}, steps={total_steps}, image_transforms={img_tf is not None}, workers={num_workers}) -> {out_path}"
    )
    policy.train()
    for step in range(1, total_steps + 1):
        batch = {k: v.to(args.device, non_blocking=True) for k, v in next(data_iter).items()}
        loss, info = policy.compute_loss(batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 10.0)
        opt.step()

        if step % 100 == 0 or step == 1 or step == total_steps:
            print(f"[BC] step={step}/{total_steps} loss={info['loss']:.5f}", flush=True)
        if step % save_freq == 0:
            save_policy(policy, out_path.with_name(f"bc_policy_step_{step}.pt"))
            save_policy(policy, out_path)

    save_policy(policy, out_path)
    print(f"[BC] Saved final Diffusion Policy checkpoint to {out_path}", flush=True)


if __name__ == "__main__":
    main()
