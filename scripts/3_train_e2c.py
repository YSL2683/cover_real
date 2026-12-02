#!/usr/bin/env python
"""Stage 5: Pretrain LaNE MLPE2C Latent Space (`decoupled` or `unified`) on EpisodeDataset."""
from __future__ import annotations

import argparse
import sys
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


def main():
    parser = argparse.ArgumentParser(description="Pretrain Decoupled or Unified MLPE2C on recorded real-robot demos.")
    parser.add_argument("--config", type=str, default="configs/piper_pico_vr.yaml")
    parser.add_argument("--dataset-dir", type=str, default=None)
    parser.add_argument("--save-dir", type=str, default=None, help="Output directory (default: checkpoints/<dataset_name>/e2c)")
    parser.add_argument("--mode", type=str, default=None, choices=["decoupled", "unified"])
    parser.add_argument("--z-dim", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    e2c_cfg = cfg.get("e2c", {})
    mode = args.mode or e2c_cfg.get("mode", "decoupled")
    z_dim = int(args.z_dim or e2c_cfg.get("z_dim", 8))
    epochs = int(args.epochs or e2c_cfg.get("epochs", 500))
    batch_size = int(e2c_cfg.get("batch_size", 128))
    mse_tol = e2c_cfg.get("mse_tol", 0.01)
    action_scale = float(cfg.get("agent", {}).get("actor", {}).get("action_scale", 0.1))

    dataset_dir = Path(args.dataset_dir or (REPO_ROOT / "data" / cfg["task_name"]))
    ds_name = dataset_dir.resolve().name
    save_dir = Path(args.save_dir or (REPO_ROOT / "checkpoints" / ds_name / "e2c"))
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

    print(f"[E2C] Pretraining mode={mode} z_dim={z_dim} on {len(tr_ds)} transitions -> {save_dir}", flush=True)
    for ep_idx in range(1, epochs + 1):
        stop_early = False
        for bm, bw, bnm, bnw, bact in loader:
            bm, bw = bm.to(args.device), bw.to(args.device)
            bnm, bnw = bnm.to(args.device), bnw.to(args.device)
            bact = bact.to(args.device)

            with torch.no_grad():
                fm = dino(_random_crop_batch(bm))
                fw = dino(_random_crop_batch(bw))
                fnm = dino(_random_crop_batch(bnm))
                fnw = dino(_random_crop_batch(bnw))

            if mode == "unified":
                fu = torch.cat([fm, fw], dim=1)
                fnu = torch.cat([fnm, fnw], dim=1)
                dkl, mse, rkl, _ = model_u(fu, bact, fnu)
                loss = dkl + mse * 768 + rkl
                opt_u.zero_grad()
                loss.backward()
                opt_u.step()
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
                if mse_tol is not None and mse_m.item() < mse_tol and mse_w.item() < mse_tol:
                    stop_early = True
                    break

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
        if stop_early:
            print(f"[E2C] Reached MSE tolerance ({mse_tol}) at epoch {ep_idx}.", flush=True)
            break

    if mode == "unified":
        torch.save(model_u.state_dict(), save_dir / "e2c_unified.pt")
    else:
        torch.save(model_m.state_dict(), save_dir / "e2c_main.pt")
        torch.save(model_w.state_dict(), save_dir / "e2c_wrist.pt")
    print(f"[E2C] Saved pretrained weights to {save_dir}", flush=True)


if __name__ == "__main__":
    main()
