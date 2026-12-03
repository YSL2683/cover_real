#!/usr/bin/env python
"""Stage 6: Train Base Diffusion Policy on recorded EpisodeDataset."""
from __future__ import annotations

import argparse
import sys
import time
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
from cover_real.runtime.wandb_utils import default_run_name, finish_wandb_run, init_wandb_run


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
    parser.add_argument("--log-freq", type=int, default=None)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--wandb-project", type=str, default=None)
    parser.add_argument("--wandb-name", type=str, default=None)
    parser.add_argument("--wandb-entity", type=str, default=None)
    parser.add_argument("--wandb-mode", type=str, default=None, choices=["online", "offline", "disabled"])
    parser.add_argument("--no-wandb", action="store_true", help="Disable Weights & Biases logging")
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    bc_cfg_raw = cfg.get("bc", {})
    total_steps = int(args.steps or bc_cfg_raw.get("steps", 50_000))
    batch_size = int(args.batch_size or bc_cfg_raw.get("batch_size", 64))
    save_freq = int(bc_cfg_raw.get("save_freq", 10_000))
    log_freq = max(1, int(args.log_freq or bc_cfg_raw.get("log_freq", 100)))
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

    actual_bs = min(batch_size, len(ds))
    loader = DataLoader(
        ds,
        batch_size=actual_bs,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(args.device != "cpu"),
        persistent_workers=(num_workers > 0),
    )
    data_iter = _infinite_loader(loader)

    num_frames = max(len(ds), 1)
    num_params = sum(p.numel() for p in policy.parameters())
    wb, wb_run = init_wandb_run(
        cfg=cfg,
        stage="base",
        run_dir=out_path.parent,
        extra_config={
            "dataset_dir": str(dataset_dir),
            "output_path": str(out_path),
            "steps": total_steps,
            "batch_size": batch_size,
            "actual_batch_size": actual_bs,
            "n_obs_steps": n_obs,
            "horizon": horizon,
            "n_action_steps": n_act,
            "num_workers": num_workers,
            "image_transforms": img_tf is not None,
            "num_episodes": ds.num_episodes,
            "num_frames": len(ds),
            "num_params": num_params,
            "device": args.device,
        },
        project=args.wandb_project,
        name=args.wandb_name,
        entity=args.wandb_entity,
        mode=args.wandb_mode,
        disabled=args.no_wandb,
        default_name=default_run_name(f"{ds_name}_bc_bs{batch_size}_steps{total_steps}"),
        tags=["bc", "diffusion", ds_name],
    )

    print(
        f"[BC] Training diffusion on {dataset_dir} ({ds.num_episodes} eps, {len(ds)} frames, "
        f"bs={batch_size}, steps={total_steps}, image_transforms={img_tf is not None}, workers={num_workers}) -> {out_path}",
        flush=True,
    )
    loss_sum = 0.0
    grad_norm_sum = 0.0
    data_ms_sum = 0.0
    update_ms_sum = 0.0
    iter_ms_sum = 0.0
    win_n = 0

    try:
        policy.train()
        for step in range(1, total_steps + 1):
            iter_t0 = time.perf_counter()
            data_t0 = time.perf_counter()
            raw_batch = next(data_iter)
            batch = {
                k: (v.to(args.device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
                for k, v in raw_batch.items()
            }
            data_load_ms = (time.perf_counter() - data_t0) * 1000.0

            update_t0 = time.perf_counter()
            loss, info = policy.compute_loss(batch)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(policy.parameters(), 10.0).item())
            opt.step()
            update_ms = (time.perf_counter() - update_t0) * 1000.0
            iter_ms = (time.perf_counter() - iter_t0) * 1000.0

            loss_val = float(info["loss"])
            loss_sum += loss_val
            grad_norm_sum += grad_norm
            data_ms_sum += data_load_ms
            update_ms_sum += update_ms
            iter_ms_sum += iter_ms
            win_n += 1

            if step % log_freq == 0 or step == 1 or step == total_steps:
                avg_loss = loss_sum / win_n
                avg_gn = grad_norm_sum / win_n
                avg_data_ms = data_ms_sum / win_n
                avg_update_ms = update_ms_sum / win_n
                avg_iter_ms = iter_ms_sum / win_n
                samples = step * actual_bs
                epochs_done = samples / num_frames
                print(
                    f"[BC] step={step}/{total_steps} loss={loss_val:.5f} | "
                    f"avg_loss={avg_loss:.5f} | grad_norm={grad_norm:.3f} | "
                    f"data={data_load_ms:.1f}ms update={update_ms:.1f}ms iter={iter_ms:.1f}ms",
                    flush=True,
                )
                if wb is not None:
                    wb.log(
                        {
                            "train/loss": loss_val,
                            "train/loss_avg": avg_loss,
                            "train/grad_norm": grad_norm,
                            "train/grad_norm_avg": avg_gn,
                            "train/lr": float(opt.param_groups[0]["lr"]),
                            "train/samples": samples,
                            "train/epochs": epochs_done,
                            "time/data_load_ms": data_load_ms,
                            "time/update_ms": update_ms,
                            "time/iter_ms": iter_ms,
                            "time/data_load_ms_avg": avg_data_ms,
                            "time/update_ms_avg": avg_update_ms,
                            "time/iter_ms_avg": avg_iter_ms,
                        },
                        step=step,
                    )
                loss_sum = 0.0
                grad_norm_sum = 0.0
                data_ms_sum = 0.0
                update_ms_sum = 0.0
                iter_ms_sum = 0.0
                win_n = 0

            if save_freq > 0 and step % save_freq == 0:
                save_policy(policy, out_path.with_name(f"bc_policy_step_{step}.pt"))
                save_policy(policy, out_path)
                if wb is not None:
                    wb.log({"train/checkpoint_step": step}, step=step)

        save_policy(policy, out_path)
        if wb_run is not None:
            wb_run.summary["bc/output_path"] = str(out_path)
            wb_run.summary["bc/total_steps"] = total_steps
            wb_run.summary["bc/num_episodes"] = ds.num_episodes
            wb_run.summary["bc/num_frames"] = len(ds)
        print(f"[BC] Saved final Diffusion Policy checkpoint to {out_path}", flush=True)
    finally:
        finish_wandb_run(wb, wb_run)


if __name__ == "__main__":
    main()
