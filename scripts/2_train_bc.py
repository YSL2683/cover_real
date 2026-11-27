#!/usr/bin/env python
"""Stage 2: Train Base Behavior Cloning Policy (Diffusion or ACT) on recorded EpisodeDataset."""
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
from cover_real.policies import ACTConfig, ACTPolicy, DiffusionConfig, DiffusionPolicy, save_policy


def _infinite_loader(loader: DataLoader):
    while True:
        for batch in loader:
            yield batch


def main():
    parser = argparse.ArgumentParser(description="Train Diffusion or ACT Base Policy on recorded real-robot demos.")
    parser.add_argument("--config", type=str, default="configs/piper_default.yaml")
    parser.add_argument("--dataset-dir", type=str, default=None)
    parser.add_argument("--policy", type=str, default=None, choices=["diffusion", "act"])
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--output", type=str, default=None, help="Output checkpoint file (default: checkpoints/<task>/bc_policy.pt)")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    bc_cfg_raw = cfg.get("bc", {})
    policy_name = args.policy or bc_cfg_raw.get("policy", "diffusion")
    total_steps = int(args.steps or bc_cfg_raw.get("steps", 50_000))
    batch_size = int(args.batch_size or bc_cfg_raw.get("batch_size", 64))
    save_freq = int(bc_cfg_raw.get("save_freq", 10_000))

    dataset_dir = Path(args.dataset_dir or (REPO_ROOT / "data" / cfg["task_name"]))
    out_path = Path(args.output or (REPO_ROOT / "checkpoints" / cfg["task_name"] / "bc_policy.pt"))

    if policy_name == "diffusion":
        n_obs = int(bc_cfg_raw.get("n_obs_steps", 2))
        horizon = int(bc_cfg_raw.get("horizon", 16))
        n_act = int(bc_cfg_raw.get("n_action_steps", 8))
        ds = EpisodeDataset(dataset_dir, n_obs_steps=n_obs, action_horizon=horizon, squeeze_single_obs=False)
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
    else:
        chunk_size = int(bc_cfg_raw.get("chunk_size", 50))
        n_act = int(bc_cfg_raw.get("n_action_steps", chunk_size))
        ds = EpisodeDataset(dataset_dir, n_obs_steps=1, action_horizon=chunk_size, squeeze_single_obs=True)
        p_cfg = ACTConfig(
            state_dim=ds.state_dim,
            action_dim=ds.action_dim,
            chunk_size=chunk_size,
            n_action_steps=n_act,
        )
        policy = ACTPolicy(p_cfg, ds.stats).to(args.device)
        opt = torch.optim.AdamW(policy.parameters(), lr=p_cfg.optimizer_lr, weight_decay=p_cfg.optimizer_weight_decay)

    loader = DataLoader(ds, batch_size=min(batch_size, len(ds)), shuffle=True, num_workers=2, pin_memory=(args.device != "cpu"))
    data_iter = _infinite_loader(loader)

    print(f"[BC] Training {policy_name} on {dataset_dir} ({ds.num_episodes} eps, {len(ds)} frames) -> {out_path}")
    policy.train()
    for step in range(1, total_steps + 1):
        batch = {k: v.to(args.device, non_blocking=True) for k, v in next(data_iter).items()}
        loss, info = policy.compute_loss(batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 10.0)
        opt.step()

        if step % 100 == 0 or step == 1:
            print(f"[BC step {step}/{total_steps}] loss={info['loss']:.5f}")
        if step % save_freq == 0:
            save_policy(policy, out_path.with_name(f"bc_policy_step_{step}.pt"))
            save_policy(policy, out_path)

    save_policy(policy, out_path)
    print(f"[BC] Saved final policy checkpoint to {out_path}")


if __name__ == "__main__":
    main()
