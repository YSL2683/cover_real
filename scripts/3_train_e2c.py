#!/usr/bin/env python
"""Stage 5: Pretrain LaNE MLPE2C Latent Space (`decoupled` or `unified`) on EpisodeDataset."""
from __future__ import annotations

import argparse
import os
import re
import signal
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
import torchvision.transforms.functional as TF
from torch.utils.data import DataLoader, TensorDataset

from cover_real.config_loader import load_yaml_config
from cover_real.constants import DINO_CROP_SIZE
from cover_real.data.episode_dataset import EpisodeDataset
from cover_real.lane import MLPE2C, load_dinov2
from cover_real.rl.normalization import ActionScaler
from cover_real.runtime.wandb_utils import default_run_name, finish_wandb_run, init_wandb_run


def _random_crop_batch(imgs_u8: torch.Tensor, size: int = DINO_CROP_SIZE) -> torch.Tensor:
    b, c, h, w = imgs_u8.shape
    max_off = h - size + 1
    tops = torch.randint(0, max_off, (b,), device=imgs_u8.device)
    lefts = torch.randint(0, max_off, (b,), device=imgs_u8.device)
    out = torch.empty((b, c, size, size), dtype=torch.float32, device=imgs_u8.device)
    for i in range(b):
        patch = imgs_u8[i, :, tops[i] : tops[i] + size, lefts[i] : lefts[i] + size].float() / 255.0
        out[i] = TF.normalize(patch, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    return out


_TIMESTAMP_DIR_RE = re.compile(r"^\d{14}$")


def _local_timestamp_str() -> str:
    """Return YYYYMMDDHHMMSS in local timezone (defaulting UTC containers to KST when TZ is unset)."""
    now = datetime.now().astimezone()
    offset = now.utcoffset()
    if not os.environ.get("TZ") and offset is not None and offset == timedelta(0):
        now = datetime.now(timezone(timedelta(hours=9)))
    return now.strftime("%Y%m%d%H%M%S")


def _atomic_torch_save(state_dict: dict[str, torch.Tensor], dst: Path) -> None:
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
    torch.save(state_dict, tmp)
    os.replace(tmp, dst)


def main():
    parser = argparse.ArgumentParser(description="Pretrain Decoupled or Unified MLPE2C on recorded real-robot demos.")
    parser.add_argument("--config", type=str, default="configs/piper_pico_vr.yaml")
    parser.add_argument("--dataset-dir", type=str, default=None)
    parser.add_argument("--save-dir", type=str, default=None, help="Output directory (default: checkpoints/<dataset_name>/e2c)")
    parser.add_argument("--mode", type=str, default=None, choices=["decoupled", "unified"])
    parser.add_argument("--z-dim", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument(
        "--save-freq",
        type=int,
        default=None,
        help="Save periodic checkpoints every N epochs (0 disables; defaults to e2c.save_freq or 100)",
    )
    parser.add_argument(
        "--no-timestamp-dir",
        action="store_true",
        help="Save directly inside --save-dir instead of creating a YYYYMMDDHHMMSS subdirectory",
    )
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--wandb-project", type=str, default=None)
    parser.add_argument("--wandb-name", type=str, default=None)
    parser.add_argument("--wandb-entity", type=str, default=None)
    parser.add_argument("--wandb-mode", type=str, default=None, choices=["online", "offline", "disabled"])
    parser.add_argument("--no-wandb", action="store_true", help="Disable Weights & Biases logging")
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    e2c_cfg = cfg.get("e2c", {})
    mode = args.mode or e2c_cfg.get("mode", "decoupled")
    z_dim = int(args.z_dim or e2c_cfg.get("z_dim", 8))
    epochs = int(args.epochs or e2c_cfg.get("epochs", 500))
    batch_size = int(e2c_cfg.get("batch_size", 128))
    save_freq = int(e2c_cfg.get("save_freq", 100) if args.save_freq is None else args.save_freq)
    mse_tol = e2c_cfg.get("mse_tol", 0.01)
    action_scale = float(cfg.get("agent", {}).get("actor", {}).get("action_scale", 0.1))

    dataset_dir = Path(args.dataset_dir or (REPO_ROOT / "data" / cfg["task_name"]))
    ds_name = dataset_dir.resolve().name
    base_save_dir = Path(args.save_dir or (REPO_ROOT / "checkpoints" / ds_name / "e2c"))
    if args.no_timestamp_dir or _TIMESTAMP_DIR_RE.fullmatch(base_save_dir.name):
        save_dir = base_save_dir
    else:
        save_dir = base_save_dir / _local_timestamp_str()
    save_dir.mkdir(parents=True, exist_ok=True)

    ds = EpisodeDataset(dataset_dir)
    scaler = ActionScaler.from_dataset_stats(ds.stats["action"], action_scale=action_scale)

    obs_m_list, obs_w_list, nxt_m_list, nxt_w_list, act_list = [], [], [], [], []
    for ep in ds.iter_episodes():
        if ep["state"].shape[0] < 2:
            continue
        obs_m_list.append(torch.from_numpy(ep["main_img"][:-1]))
        obs_w_list.append(torch.from_numpy(ep["wrist_img"][:-1]))
        nxt_m_list.append(torch.from_numpy(ep["main_img"][1:]))
        nxt_w_list.append(torch.from_numpy(ep["wrist_img"][1:]))
        act_list.append(scaler.scale(torch.from_numpy(ep["action"][:-1])))

    tr_ds = TensorDataset(
        torch.cat(obs_m_list),
        torch.cat(obs_w_list),
        torch.cat(nxt_m_list),
        torch.cat(nxt_w_list),
        torch.cat(act_list),
    )
    loader = DataLoader(tr_ds, batch_size=min(batch_size, len(tr_ds)), shuffle=True)

    dino = load_dinov2(args.device)
    if mode == "unified":
        model_u = MLPE2C((768,), ds.action_dim, z_dimension=z_dim).to(args.device)
        opt_u = torch.optim.Adam(model_u.parameters(), lr=1e-4)
    else:
        model_m = MLPE2C((384,), ds.action_dim, z_dimension=z_dim).to(args.device)
        model_w = MLPE2C((384,), ds.action_dim, z_dimension=z_dim).to(args.device)
        opt_m = torch.optim.Adam(model_m.parameters(), lr=1e-4)
        opt_w = torch.optim.Adam(model_w.parameters(), lr=1e-4)

    wb, wb_run = init_wandb_run(
        cfg=cfg,
        stage="e2c",
        run_dir=save_dir,
        extra_config={
            "dataset_dir": str(dataset_dir),
            "base_save_dir": str(base_save_dir),
            "save_dir": str(save_dir),
            "mode": mode,
            "z_dim": z_dim,
            "epochs": epochs,
            "save_freq": save_freq,
            "batch_size": batch_size,
            "mse_tol": mse_tol,
            "num_episodes": ds.num_episodes,
            "num_transitions": len(tr_ds),
            "device": args.device,
        },
        project=args.wandb_project,
        name=args.wandb_name,
        entity=args.wandb_entity,
        mode=args.wandb_mode,
        disabled=args.no_wandb,
        default_name=default_run_name(f"{ds_name}_e2c_{mode}_z{z_dim}"),
        tags=["e2c", mode, ds_name],
    )

    def _save_e2c_weights(epoch_tag: str | None = None) -> None:
        if mode == "unified":
            pairs = [("e2c_unified", model_u.state_dict())]
        else:
            pairs = [("e2c_main", model_m.state_dict()), ("e2c_wrist", model_w.state_dict())]
        for stem, sd in pairs:
            _atomic_torch_save(sd, save_dir / f"{stem}.pt")
            if epoch_tag:
                _atomic_torch_save(sd, save_dir / f"{stem}_{epoch_tag}.pt")

    print(
        f"[E2C] Pretraining mode={mode} z_dim={z_dim} save_freq={save_freq} "
        f"on {len(tr_ds)} transitions -> {save_dir}",
        flush=True,
    )
    global_step = 0
    current_epoch = 0
    final_epoch = 0
    early_stopped = False

    def _sigterm_handler(signum, _frame):
        raise KeyboardInterrupt(f"Received signal {signum}")

    prev_sigterm = None
    if threading.current_thread() is threading.main_thread():
        prev_sigterm = signal.signal(signal.SIGTERM, _sigterm_handler)

    try:
        for ep_idx in range(1, epochs + 1):
            current_epoch = ep_idx
            ep_t0 = time.perf_counter()
            stop_early = False
            n_batches = 0
            loss_u_sum = mse_u_sum = dkl_u_sum = rkl_u_sum = 0.0
            loss_m_sum = loss_w_sum = mse_m_sum = mse_w_sum = 0.0
            dkl_m_sum = dkl_w_sum = rkl_m_sum = rkl_w_sum = 0.0
            for bm, bw, bnm, bnw, bact in loader:
                bm, bw = bm.to(args.device), bw.to(args.device)
                bnm, bnw = bnm.to(args.device), bnw.to(args.device)
                bact = bact.to(args.device)

                with torch.no_grad():
                    fm = dino(_random_crop_batch(bm))
                    fw = dino(_random_crop_batch(bw))
                    fnm = dino(_random_crop_batch(bnm))
                    fnw = dino(_random_crop_batch(bnw))

                n_batches += 1
                global_step += 1
                if mode == "unified":
                    dkl, mse, rkl, _ = model_u(
                        torch.cat([fm, fw], dim=1),
                        bact,
                        torch.cat([fnm, fnw], dim=1),
                    )
                    loss = dkl + mse * 768 + rkl
                    opt_u.zero_grad()
                    loss.backward()
                    opt_u.step()
                    loss_u_sum += float(loss.item())
                    mse_u_sum += float(mse.item())
                    dkl_u_sum += float(dkl.item())
                    rkl_u_sum += float(rkl.item())
                    if mse_tol is not None and mse.item() < mse_tol:
                        stop_early = True
                        break
                else:
                    dkl_m, mse_m, rkl_m, _ = model_m(fm, bact, fnm)
                    dkl_w, mse_w, rkl_w, _ = model_w(fw, bact, fnw)
                    loss_m = dkl_m + mse_m * 384 + rkl_m
                    loss_w = dkl_w + mse_w * 384 + rkl_w
                    opt_m.zero_grad()
                    opt_w.zero_grad()
                    (loss_m + loss_w).backward()
                    opt_m.step()
                    opt_w.step()
                    loss_m_sum += float(loss_m.item())
                    loss_w_sum += float(loss_w.item())
                    mse_m_sum += float(mse_m.item())
                    mse_w_sum += float(mse_w.item())
                    dkl_m_sum += float(dkl_m.item())
                    dkl_w_sum += float(dkl_w.item())
                    rkl_m_sum += float(rkl_m.item())
                    rkl_w_sum += float(rkl_w.item())
                    if mse_tol is not None and mse_m.item() < mse_tol and mse_w.item() < mse_tol:
                        stop_early = True
                        break

            final_epoch = ep_idx
            epoch_s = time.perf_counter() - ep_t0
            if wb is not None and n_batches > 0:
                if mode == "unified":
                    ep_log = {
                        "e2c/loss_u": loss_u_sum / n_batches,
                        "e2c/mse_u": mse_u_sum / n_batches,
                        "e2c/mse_avg": mse_u_sum / n_batches,
                        "e2c/last_batch_mse_u": float(mse.item()),
                        "e2c/dkl_u": dkl_u_sum / n_batches,
                        "e2c/rkl_u": rkl_u_sum / n_batches,
                        "e2c/lr": float(opt_u.param_groups[0]["lr"]),
                        "e2c/epoch": ep_idx,
                        "e2c/global_step": global_step,
                        "time/epoch_s": epoch_s,
                    }
                else:
                    ep_log = {
                        "e2c/loss_m": loss_m_sum / n_batches,
                        "e2c/loss_w": loss_w_sum / n_batches,
                        "e2c/loss_total": (loss_m_sum + loss_w_sum) / n_batches,
                        "e2c/mse_m": mse_m_sum / n_batches,
                        "e2c/mse_w": mse_w_sum / n_batches,
                        "e2c/mse_avg": 0.5 * (mse_m_sum + mse_w_sum) / n_batches,
                        "e2c/last_batch_mse_m": float(mse_m.item()),
                        "e2c/last_batch_mse_w": float(mse_w.item()),
                        "e2c/dkl_m": dkl_m_sum / n_batches,
                        "e2c/dkl_w": dkl_w_sum / n_batches,
                        "e2c/rkl_m": rkl_m_sum / n_batches,
                        "e2c/rkl_w": rkl_w_sum / n_batches,
                        "e2c/lr": float(opt_m.param_groups[0]["lr"]),
                        "e2c/epoch": ep_idx,
                        "e2c/global_step": global_step,
                        "time/epoch_s": epoch_s,
                    }
                wb.log(ep_log, step=ep_idx)

            if ep_idx % 10 == 0 or stop_early or ep_idx == 1 or ep_idx == epochs:
                if mode == "unified":
                    print(f"[E2C] epoch={ep_idx}/{epochs} mode=unified mse={mse.item():.5f}", flush=True)
                else:
                    avg_mse = 0.5 * (mse_m.item() + mse_w.item())
                    print(
                        f"[E2C] epoch={ep_idx}/{epochs} mode=decoupled mse={avg_mse:.5f} "
                        f"mse_m={mse_m.item():.5f} mse_w={mse_w.item():.5f}",
                        flush=True,
                    )
            if save_freq > 0 and ep_idx % save_freq == 0:
                _save_e2c_weights(f"epoch_{ep_idx:04d}")
                print(f"[E2C] Saved periodic checkpoint at epoch {ep_idx}/{epochs} -> {save_dir}", flush=True)
            if stop_early:
                early_stopped = True
                print(f"[E2C] Reached MSE tolerance ({mse_tol}) at epoch {ep_idx}.", flush=True)
                break

        _save_e2c_weights()
        if wb_run is not None:
            wb_run.summary["e2c/early_stopped"] = early_stopped
            wb_run.summary["e2c/final_epoch"] = final_epoch
            wb_run.summary["e2c/final_global_step"] = global_step
            wb_run.summary["e2c/num_transitions"] = len(tr_ds)
            wb_run.summary["e2c/save_dir"] = str(save_dir)
        print(f"[E2C] Saved pretrained weights to {save_dir}", flush=True)
    except KeyboardInterrupt as exc:
        print(f"[E2C] Training interrupted at epoch {current_epoch}/{epochs} ({exc}).", flush=True)
        if global_step > 0:
            _save_e2c_weights(f"interrupted_epoch_{current_epoch:04d}")
            if wb_run is not None:
                wb_run.summary["e2c/interrupted"] = True
                wb_run.summary["e2c/final_epoch"] = max(final_epoch, current_epoch)
                wb_run.summary["e2c/final_global_step"] = global_step
                wb_run.summary["e2c/num_transitions"] = len(tr_ds)
                wb_run.summary["e2c/save_dir"] = str(save_dir)
            print(f"[E2C] Saved interrupted checkpoint to {save_dir}", flush=True)
        else:
            print("[E2C] Interrupted before first optimization step; skipping checkpoint save.", flush=True)
    finally:
        if prev_sigterm is not None and threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGTERM, prev_sigterm)
        finish_wandb_run(wb, wb_run)


if __name__ == "__main__":
    main()
