#!/usr/bin/env python
"""Stage 7–9, 12–13: Decoupled RL Learner Process (ResFiT + AgentLace Hybrid).

- Channel 1 (`--port`, ZMQ ROUTER): Bootstrap RPC, episodic online buffer ingestion, status & warmup RPCs
- Channel 2 (`--broadcast-port`, ZMQ PUB): Non-blocking Actor weight broadcasts
- Supports `--resume` crash recovery and moving-average `best_actor.pt` checkpointing
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

from cover_real.config_loader import build_rl_configs, load_yaml_config
from cover_real.rl.config import VALID_WARMUP_MODES
from cover_real.runtime import EpisodeServer, LearnerEngine


def main():
    parser = argparse.ArgumentParser(description="Run decoupled Residual TD3 + LaNE Learner process.")
    parser.add_argument("--config", type=str, default="configs/piper_pico_vr.yaml")
    parser.add_argument("--dataset-dir", type=str, default=None)
    parser.add_argument("--bc-ckpt", type=str, default=None)
    parser.add_argument("--e2c-dir", type=str, default=None)
    parser.add_argument("--work-dir", type=str, default=None)
    parser.add_argument("--host", type=str, default=None, help="Bind IP (default: ipc.bind_host or 0.0.0.0)")
    parser.add_argument("--port", type=int, default=None, help="ZMQ ROUTER port (default: ipc.port or 6120)")
    parser.add_argument("--broadcast-port", type=int, default=None, help="ZMQ PUB weight port (default: port+1)")
    parser.add_argument("--warmup-mode", type=str, default=None, choices=list(VALID_WARMUP_MODES))
    parser.add_argument("--warmup-pure-base-episodes", type=int, default=None)
    parser.add_argument("--noise-scale", type=float, default=None)
    parser.add_argument("--learning-starts", type=int, default=None)
    parser.add_argument("--target-utd", type=float, default=None)
    parser.add_argument("--e2c-mode", type=str, default=None, choices=["decoupled", "unified"])
    parser.add_argument("--moving-avg-window", type=int, default=None)
    parser.add_argument("--resume", action="store_true", help="Restore saved online_rb, metrics_history, and agent_latest.pt")
    parser.add_argument("--max-grad-steps", type=int, default=200_000)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--wandb-project", type=str, default=None)
    parser.add_argument("--wandb-name", type=str, default=None)
    args = parser.parse_args()

    if torch.device(args.device).type == "cpu":
        torch.set_num_threads(min(8, os.cpu_count() or 4))
    else:
        torch.set_num_threads(1)

    cfg = load_yaml_config(args.config)
    task = cfg["task_name"]
    dataset_dir = Path(args.dataset_dir or (REPO_ROOT / "data" / task))
    ds_name = dataset_dir.resolve().name
    if args.bc_ckpt:
        raw_bc = Path(args.bc_ckpt)
        bc_ckpt = raw_bc if raw_bc.suffix == ".pt" else (raw_bc / "bc_policy.pt")
    else:
        bc_ckpt = REPO_ROOT / "checkpoints" / ds_name / "base" / "bc_policy.pt"
        legacy_bc = REPO_ROOT / "checkpoints" / ds_name / "bc_policy.pt"
        if not bc_ckpt.exists() and legacy_bc.exists():
            bc_ckpt = legacy_bc
    e2c_dir = Path(args.e2c_dir or (REPO_ROOT / "checkpoints" / ds_name / "e2c"))
    work_dir = Path(args.work_dir or (REPO_ROOT / "outputs" / ds_name))

    agent_cfg, algo_cfg = build_rl_configs(cfg, device=args.device)
    if args.warmup_mode is not None:
        algo_cfg.warmup_mode = args.warmup_mode
    if args.warmup_pure_base_episodes is not None:
        algo_cfg.warmup_pure_base_episodes = args.warmup_pure_base_episodes
    if args.noise_scale is not None:
        algo_cfg.random_action_noise_scale = args.noise_scale
    if args.learning_starts is not None:
        algo_cfg.learning_starts = args.learning_starts
    if args.target_utd is not None:
        algo_cfg.target_utd = args.target_utd
    if args.e2c_mode is not None:
        algo_cfg.e2c_mode = args.e2c_mode
    if args.moving_avg_window is not None:
        algo_cfg.moving_avg_window = args.moving_avg_window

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
        work_dir=work_dir,
        e2c_dir=e2c_dir if e2c_dir.exists() else None,
        ddim_steps=cfg.get("bc", {}).get("ddim_steps"),
        resume=args.resume,
    )
    print(
        f"[Learner] ZMQ ROUTER={server.address} | ZMQ PUB_PORT={server.broadcast_port} | "
        f"warmup_mode={algo_cfg.warmup_mode} | resume={args.resume}",
        flush=True,
    )
    print(
        f"[Learner] offline_rb={len(learner.offline_rb)} | online_rb={len(learner.online_rb)} | "
        f"grad_steps={learner.grad_steps}",
        flush=True,
    )

    try:
        while learner.grad_steps < args.max_grad_steps:
            metrics = learner.step_training()
            if metrics is None:
                time.sleep(0.02)
                continue
            if learner.grad_steps % 50 == 0 or learner.grad_steps == 1:
                msg = (
                    f"[Learner grad={learner.grad_steps} | online={learner.online_steps} "
                    f"eps={learner.online_episodes} | ma_sr={learner.moving_avg_sr:.2f} "
                    f"best_sr={learner.best_ma_sr:.2f}] "
                    f"critic_loss={metrics['train/critic_loss']:.4f}"
                )
                if "train/actor_loss_total" in metrics:
                    msg += f" actor_loss={metrics['train/actor_loss_total']:.4f}"
                if "lane/PBRS_dense_avg" in metrics:
                    msg += f" pbrs={metrics['lane/PBRS_dense_avg']:.4f}"
                print(msg, flush=True)
                if wb is not None:
                    wb.log(metrics, step=learner.grad_steps)
    except KeyboardInterrupt:
        print("\n[Learner] Interrupted — saving checkpoints...")
    finally:
        learner.save_checkpoint(learner.ckpt_dir / "agent_latest.pt")
        learner.save_checkpoint(learner.ckpt_dir / "agent_final.pt")
        server.stop()
        if wb is not None:
            wb.finish()


if __name__ == "__main__":
    main()
