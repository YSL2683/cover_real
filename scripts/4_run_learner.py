#!/usr/bin/env python
"""Stage 4: Decoupled RL Learner Process (HIL-SERL Dual-Channel ZMQ + LaNE PBRS + Residual TD3).

Runs on either Single PC or dedicated high-GPU Server PC (`--host 0.0.0.0`).
- Channel 1 (`--port`, ZMQ ROUTER): Bootstrap RPC + async LZ4 chunk datastore (`online_rb` + `intvn_rb`)
- Channel 2 (`--broadcast-port`, ZMQ PUB): Non-blocking Actor weight broadcasts (`publish_weights`)
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

from cover_real.config_loader import build_rl_configs, load_yaml_config
from cover_real.runtime import AtomicWeightStore, EpisodeServer, LearnerEngine


def main():
    parser = argparse.ArgumentParser(description="Run decoupled Residual TD3 + LaNE Learner process.")
    parser.add_argument("--config", type=str, default="configs/piper_default.yaml")
    parser.add_argument("--dataset-dir", type=str, default=None)
    parser.add_argument("--bc-ckpt", type=str, default=None)
    parser.add_argument("--e2c-dir", type=str, default=None)
    parser.add_argument("--work-dir", type=str, default=None)
    parser.add_argument("--host", type=str, default=None, help="Bind IP (default: ipc.bind_host or 0.0.0.0)")
    parser.add_argument("--port", type=int, default=None, help="ZMQ ROUTER port (default: ipc.port or 6120)")
    parser.add_argument("--broadcast-port", type=int, default=None, help="ZMQ PUB weight port (default: port+1)")
    parser.add_argument("--max-grad-steps", type=int, default=200_000)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--wandb-project", type=str, default=None)
    parser.add_argument("--wandb-name", type=str, default=None)
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    task = cfg["task_name"]
    dataset_dir = Path(args.dataset_dir or (REPO_ROOT / "data" / task))
    bc_ckpt = Path(args.bc_ckpt or (REPO_ROOT / "checkpoints" / task / "bc_policy.pt"))
    e2c_dir = Path(args.e2c_dir or (REPO_ROOT / "checkpoints" / task / "e2c"))
    work_dir = Path(args.work_dir or (REPO_ROOT / "outputs" / task))
    weight_path = work_dir / "actor_latest.pt"

    agent_cfg, algo_cfg = build_rl_configs(cfg, device=args.device)
    ipc_cfg = cfg.get("ipc", {})
    bind_host = args.host or ipc_cfg.get("bind_host", "0.0.0.0")
    port = int(args.port if args.port is not None else ipc_cfg.get("port", 6120))
    bport = args.broadcast_port if args.broadcast_port is not None else ipc_cfg.get("broadcast_port")
    server = EpisodeServer(host=bind_host, port=port, broadcast_port=bport)
    server.start()

    wb = None
    if args.wandb_project:
        import wandb

        wb = wandb
        wb.init(project=args.wandb_project, name=args.wandb_name, config=cfg, dir=str(work_dir))

    learner = LearnerEngine(
        dataset_dir=dataset_dir,
        bc_ckpt_path=bc_ckpt,
        agent_cfg=agent_cfg,
        algo_cfg=algo_cfg,
        server=server,
        weight_store=AtomicWeightStore(weight_path),
        work_dir=work_dir,
        e2c_dir=e2c_dir if e2c_dir.exists() else None,
        ddim_steps=cfg.get("bc", {}).get("ddim_steps"),
    )
    print(f"[Learner] ZMQ ROUTER={server.address} | ZMQ PUB_PORT={server.broadcast_port} | weights -> {weight_path}")
    print(f"[Learner] Initialized offline_rb={len(learner.offline_rb)} transitions. Waiting for Actor streams...")

    try:
        while learner.grad_steps < args.max_grad_steps:
            metrics = learner.step_training()
            if metrics is None:
                time.sleep(0.02)
                continue
            if learner.grad_steps % 50 == 0 or learner.grad_steps == 1:
                msg = (
                    f"[Learner grad={learner.grad_steps} | online={learner.online_steps} "
                    f"intvn={learner.intvn_steps} eps={learner.online_episodes}] "
                    f"critic_loss={metrics['train/critic_loss']:.4f}"
                )
                if "train/actor_loss_total" in metrics:
                    msg += f" actor_loss={metrics['train/actor_loss_total']:.4f}"
                if "lane/PBRS_dense_avg" in metrics:
                    msg += f" pbrs={metrics['lane/PBRS_dense_avg']:.4f}"
                print(msg)
                if wb is not None:
                    wb.log(metrics, step=learner.grad_steps)
    except KeyboardInterrupt:
        print("\n[Learner] Interrupted — saving final checkpoint...")
    finally:
        learner.save_checkpoint(learner.ckpt_dir / "agent_final.pt")
        server.stop()
        if wb is not None:
            wb.finish()


if __name__ == "__main__":
    main()
