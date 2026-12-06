#!/usr/bin/env python
"""Stage 7–9, 12–13: Decoupled RL Learner Process (ResFiT + AgentLace Hybrid).

- Channel 1 (`--port`, ZMQ ROUTER): Bootstrap RPC, episodic online buffer ingestion, status & warmup RPCs
- Channel 2 (`--broadcast-port`, ZMQ PUB): Non-blocking Actor weight broadcasts
- Supports `--resume` crash recovery and moving-average `best_actor.pt` checkpointing
"""
from __future__ import annotations

import argparse
import os
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch

from cover_real.config_loader import build_rl_configs, load_yaml_config
from cover_real.lane import resolve_e2c_weights_dir
from cover_real.rl.config import VALID_ACTION_NOISE_SPACES, VALID_PROGRESSIVE_GRANULARITIES, VALID_WARMUP_MODES
from cover_real.runtime import (
    EpisodeServer,
    LearnerEngine,
    finish_wandb_run,
    init_wandb_run,
    make_wandb_histogram,
)
from cover_real.runtime.learner_engine import allocate_run_work_dir, find_latest_run_work_dir
from cover_real.runtime.wandb_utils import default_run_name


def _format_episode_wandb_log(ep_rec: dict[str, Any]) -> dict[str, Any]:
    """Convert a queued LearnerEngine episode summary into ~/cover-aligned W&B episode/eval metrics."""
    mode = str(ep_rec.get("mode", "rl"))
    success = 1.0 if bool(ep_rec.get("success", False)) else 0.0
    steps = int(ep_rec.get("steps", 0))
    payload: dict[str, Any] = {
        "episode/index": int(ep_rec.get("ep_index", 0)),
        "episode/success": success,
        "episode/steps": steps,
        "episode/return": float(ep_rec.get("episode_return", 0.0)),
        "episode/online_steps": int(ep_rec.get("online_steps", 0)),
        "episode/online_episodes": int(ep_rec.get("online_episodes", 0)),
        "episode/grad_steps": int(ep_rec.get("grad_steps", 0)),
        "episode/moving_avg_sr": float(ep_rec.get("moving_avg_sr", 0.0)),
        "episode/moving_avg_20_sr": float(ep_rec.get("moving_avg_20_sr", 0.0)),
        "episode/baseline_sr": float(ep_rec.get("baseline_sr", 0.0)),
        "episode/eval_sr": float(ep_rec.get("eval_sr", 0.0)),
        "episode/best_ma_sr": float(ep_rec.get("best_ma_sr", 0.0)),
        "episode/is_eval": 1.0 if mode in ("eval", "base_eval") else 0.0,
        "episode/is_base_eval": 1.0 if mode in ("base_eval", "warmup_pure") else 0.0,
        "episode/is_warmup": 1.0 if mode.startswith("warmup") else 0.0,
    }
    if mode in ("eval", "base_eval"):
        payload["eval/success_rate"] = float(ep_rec.get("eval_sr", 0.0))
        payload["eval/baseline_success_rate"] = float(ep_rec.get("baseline_sr", 0.0))
        payload["eval/episode_success"] = success
        payload["eval/episode_steps"] = steps
        payload["eval/episodes"] = int(
            ep_rec.get("base_eval_episodes", 0) if mode == "base_eval" else ep_rec.get("eval_episodes", 0)
        )
    if "progressive_epsilon" in ep_rec:
        payload["episode/progressive_epsilon"] = float(ep_rec["progressive_epsilon"])
    return payload


def _format_train_wandb_log(
    wb: Any,
    metrics: dict[str, Any],
    *,
    elapsed_s: float,
    grad_steps_delta: int,
    reward_type: str,
) -> dict[str, Any]:
    """Filter internal RL/LaNE metric tensors and attach W&B histograms & throughput."""
    log_dict: dict[str, Any] = {
        k: (float(v) if isinstance(v, (int, float, np.number)) else v)
        for k, v in metrics.items()
        if not k.startswith("_")
    }
    log_dict["training/SPS"] = float(grad_steps_delta / elapsed_s) if elapsed_s > 0 else 0.0
    log_dict["timing/training_total_time"] = float(elapsed_s)

    hist_map = [
        ("_actions", "histograms/residual_actions"),
        ("_target_q", "histograms/critic_qt"),
        ("_lane_Phi_next", "lane/Phi_next_hist"),
        (
            "_lane_PBRS_dense",
            "lane/potential_dense_hist" if "similarity_potential" in reward_type else "lane/PBRS_dense_hist",
        ),
        ("_lane_S_main_next", "lane/S_main_next_hist"),
        ("_lane_S_wrist_next", "lane/S_wrist_next_hist"),
        ("_lane_S_unified_next", "lane/S_unified_next_hist"),
    ]
    for src_key, dst_key in hist_map:
        if src_key in metrics:
            hist = make_wandb_histogram(wb, metrics[src_key])
            if hist is not None:
                log_dict[dst_key] = hist
    return log_dict


def main():
    parser = argparse.ArgumentParser(description="Run decoupled Residual TD3 + LaNE Learner process.")
    parser.add_argument("--config", type=str, default="configs/piper_pico_vr.yaml")
    parser.add_argument("--dataset-dir", type=str, default=None)
    parser.add_argument("--bc-ckpt", type=str, default=None)
    parser.add_argument("--e2c-dir", type=str, default=None)
    parser.add_argument("--work-dir", type=str, default=None)
    parser.add_argument(
        "--run-label",
        type=str,
        default=None,
        help="Optional label appended to new outputs/<dataset>/runs/<timestamp>_<label> folder",
    )
    parser.add_argument("--host", type=str, default=None, help="Bind IP (default: ipc.bind_host or 0.0.0.0)")
    parser.add_argument("--port", type=int, default=None, help="ZMQ ROUTER port (default: ipc.port or 6120)")
    parser.add_argument("--broadcast-port", type=int, default=None, help="ZMQ PUB weight port (default: port+1)")
    parser.add_argument("--action-scale", type=float, default=None, help="Residual actor action scale (default from config)")
    parser.add_argument("--warmup-mode", type=str, default=None, choices=list(VALID_WARMUP_MODES))
    parser.add_argument("--warmup-pure-base-episodes", type=int, default=None)
    parser.add_argument("--noise-scale", type=float, default=None)
    parser.add_argument("--action-noise-space", type=str, default=None, choices=list(VALID_ACTION_NOISE_SPACES))
    parser.add_argument(
        "--stddev",
        type=float,
        default=None,
        help="Constant RL exploration / TD3 smoothing stddev (sets stddev_max=stddev_min).",
    )
    parser.add_argument(
        "--ee-noise-include-rotation",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Include 3D rotation in ee_ik noise (default from config).",
    )
    parser.add_argument("--learning-starts", type=int, default=None)
    parser.add_argument(
        "--progressive-exploration",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable Policy Decorator progressive epsilon schedule",
    )
    parser.add_argument("--progressive-start-steps", type=int, default=None)
    parser.add_argument("--progressive-end-steps", type=int, default=None)
    parser.add_argument(
        "--progressive-granularity",
        type=str,
        default=None,
        choices=list(VALID_PROGRESSIVE_GRANULARITIES),
    )
    parser.add_argument("--target-utd", type=float, default=None)
    parser.add_argument("--e2c-mode", type=str, default=None, choices=["decoupled", "unified"])
    parser.add_argument("--moving-avg-window", type=int, default=None)
    parser.add_argument("--resume", action="store_true", help="Restore saved online_rb, metrics_history, and agent_latest.pt")
    parser.add_argument("--max-grad-steps", type=int, default=200_000)
    parser.add_argument("--log-freq", type=int, default=50)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--wandb-project", type=str, default=None)
    parser.add_argument("--wandb-name", type=str, default=None)
    parser.add_argument("--wandb-entity", type=str, default=None)
    parser.add_argument("--wandb-mode", type=str, default=None, choices=["online", "offline", "disabled"])
    parser.add_argument("--no-wandb", action="store_true", help="Disable Weights & Biases logging")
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
    if args.work_dir:
        work_dir = Path(args.work_dir)
    elif args.resume:
        work_dir = find_latest_run_work_dir(REPO_ROOT / "outputs", ds_name) or (REPO_ROOT / "outputs" / ds_name)
    else:
        work_dir = allocate_run_work_dir(
            REPO_ROOT / "outputs",
            ds_name,
            run_label=args.run_label or args.wandb_name,
        )

    agent_cfg, algo_cfg = build_rl_configs(cfg, device=args.device)
    if args.action_scale is not None:
        agent_cfg.actor.action_scale = max(1e-4, float(args.action_scale))
    if args.warmup_mode is not None:
        algo_cfg.warmup_mode = args.warmup_mode
    if args.warmup_pure_base_episodes is not None:
        algo_cfg.warmup_pure_base_episodes = args.warmup_pure_base_episodes
    if args.noise_scale is not None:
        algo_cfg.random_action_noise_scale = args.noise_scale
    if args.action_noise_space is not None:
        algo_cfg.action_noise_space = str(args.action_noise_space)
    if args.stddev is not None:
        algo_cfg.stddev_max = max(0.0, float(args.stddev))
        algo_cfg.stddev_min = algo_cfg.stddev_max
    if args.ee_noise_include_rotation is not None:
        algo_cfg.ee_noise_include_rotation = bool(args.ee_noise_include_rotation)
    if args.learning_starts is not None:
        algo_cfg.learning_starts = args.learning_starts
    if args.progressive_exploration is not None:
        algo_cfg.progressive_exploration_enable = bool(args.progressive_exploration)
    if args.progressive_start_steps is not None:
        algo_cfg.progressive_exploration_start_steps = max(0, int(args.progressive_start_steps))
    if args.progressive_end_steps is not None:
        algo_cfg.progressive_exploration_end_steps = max(0, int(args.progressive_end_steps))
    if args.progressive_granularity is not None:
        algo_cfg.progressive_exploration_granularity = str(args.progressive_granularity)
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

    resolved_e2c_dir: Path | None = None
    if algo_cfg.reward_type.lower() != "none":
        resolved_e2c_dir = resolve_e2c_weights_dir(e2c_dir, mode=algo_cfg.e2c_mode)
        if resolved_e2c_dir is None:
            if args.e2c_dir is not None:
                raise FileNotFoundError(
                    f"Pretrained E2C weights for mode={algo_cfg.e2c_mode!r} not found under --e2c-dir={e2c_dir}"
                )
            print(
                f"[Learner] WARNING: No pretrained E2C weights found under {e2c_dir} (mode={algo_cfg.e2c_mode}); "
                "using randomly initialized E2C!",
                flush=True,
            )
        else:
            print(f"[Learner] Using pretrained E2C weights from {resolved_e2c_dir} (mode={algo_cfg.e2c_mode})", flush=True)

    ws_cfg = cfg.get("safety", {}).get("workspace_bounds", {})
    tip_offset_z = float(ws_cfg.get("tip_offset_z", 0.1358))
    j_lo = cfg.get("joint_limits_min_deg")
    j_hi = cfg.get("joint_limits_max_deg")
    joint_limits_deg = (
        (np.asarray(j_lo, dtype=np.float32), np.asarray(j_hi, dtype=np.float32))
        if (j_lo is not None and j_hi is not None)
        else None
    )

    learner = LearnerEngine(
        dataset_dir=dataset_dir,
        bc_ckpt_path=bc_ckpt,
        agent_cfg=agent_cfg,
        algo_cfg=algo_cfg,
        server=server,
        work_dir=work_dir,
        e2c_dir=resolved_e2c_dir,
        ddim_steps=cfg.get("bc", {}).get("ddim_steps"),
        resume=args.resume,
        run_meta_extra={"config_path": str(args.config), "wandb_name": args.wandb_name},
        tip_offset_z=tip_offset_z,
        joint_limits_deg=joint_limits_deg,
    )

    wb_default_name = (
        work_dir.name
        if work_dir.parent.name == "runs"
        else default_run_name(f"{ds_name}_residual_{algo_cfg.warmup_mode}_utd{algo_cfg.target_utd:g}")
    )

    wb, wb_run = init_wandb_run(
        cfg=cfg,
        stage="residual",
        run_dir=work_dir,
        extra_config={
            "dataset_dir": str(dataset_dir),
            "bc_ckpt": str(bc_ckpt),
            "e2c_dir": str(e2c_dir),
            "work_dir": str(work_dir),
            "warmup_mode": algo_cfg.warmup_mode,
            "action_noise_space": algo_cfg.action_noise_space,
            "random_action_noise_scale": algo_cfg.random_action_noise_scale,
            "stddev_max": algo_cfg.stddev_max,
            "stddev_min": algo_cfg.stddev_min,
            "ee_pos_scale_m": algo_cfg.ee_pos_scale_m,
            "ee_rot_scale_deg": algo_cfg.ee_rot_scale_deg,
            "ee_noise_include_rotation": algo_cfg.ee_noise_include_rotation,
            "progressive_exploration_enable": algo_cfg.progressive_exploration_enable,
            "progressive_exploration_start_steps": algo_cfg.progressive_exploration_start_steps,
            "progressive_exploration_end_steps": algo_cfg.progressive_exploration_end_steps,
            "progressive_exploration_granularity": algo_cfg.progressive_exploration_granularity,
            "target_utd": algo_cfg.target_utd,
            "learning_starts": algo_cfg.learning_starts,
            "critic_warmup_steps": algo_cfg.critic_warmup_steps,
            "actor_lr_warmup_steps": algo_cfg.actor_lr_warmup_steps,
            "action_scale": agent_cfg.actor.action_scale,
            "mask_gripper_residual": agent_cfg.actor.mask_gripper_residual,
            "e2c_mode": algo_cfg.e2c_mode,
            "ref_horizon": algo_cfg.ref_horizon,
            "device": args.device,
            "resume": args.resume,
        },
        project=args.wandb_project,
        name=args.wandb_name,
        entity=args.wandb_entity,
        mode=args.wandb_mode,
        disabled=args.no_wandb,
        default_name=wb_default_name,
        tags=["residual_rl", algo_cfg.e2c_mode, ds_name],
    )
    if wb is not None:
        if wb_run is not None:
            wb_run.summary["environment/horizon"] = cfg.get("max_episode_steps")
            wb_run.summary["buffer/offline_size"] = len(learner.offline_rb)
            wb_run.summary["dataset_dir"] = str(dataset_dir)
            wb_run.summary["bc_ckpt"] = str(bc_ckpt)
            wb_run.summary["e2c_dir"] = str(e2c_dir)
            wb_run.summary["work_dir"] = str(work_dir)
        if hasattr(wb, "define_metric"):
            wb.define_metric("training/grad_steps")
            wb.define_metric("episode/index")
            for prefix in (
                "train/*",
                "data/*",
                "lane/*",
                "buffer/*",
                "timing/*",
                "histograms/*",
                "learner/*",
                "training/*",
            ):
                wb.define_metric(prefix, step_metric="training/grad_steps")
            for prefix in ("episode/*", "eval/*"):
                wb.define_metric(prefix, step_metric="episode/index")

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

    log_freq = max(1, int(args.log_freq))
    start_grad_steps = learner.grad_steps
    train_start_t = time.perf_counter()

    def _sigterm_handler(signum, _frame):
        raise KeyboardInterrupt(f"Received signal {signum}")

    prev_sigterm = None
    if threading.current_thread() is threading.main_thread():
        prev_sigterm = signal.signal(signal.SIGTERM, _sigterm_handler)

    try:
        while learner.grad_steps < args.max_grad_steps:
            metrics = learner.step_training()
            if wb is not None:
                for ep_rec in learner.pop_pending_episode_logs():
                    wb.log(_format_episode_wandb_log(ep_rec))
            if metrics is None:
                time.sleep(0.02)
                continue
            if learner.grad_steps % log_freq == 0 or learner.grad_steps == 1:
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
                    train_log = _format_train_wandb_log(
                        wb,
                        metrics,
                        elapsed_s=time.perf_counter() - train_start_t,
                        grad_steps_delta=max(0, learner.grad_steps - start_grad_steps),
                        reward_type=algo_cfg.reward_type,
                    )
                    wb.log(train_log)
    except KeyboardInterrupt as exc:
        print(f"\n[Learner] Interrupted ({exc}) — saving checkpoints...", flush=True)
    finally:
        if prev_sigterm is not None and threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGTERM, prev_sigterm)
        learner.save_checkpoint(learner.ckpt_dir / "agent_latest.pt")
        learner.save_checkpoint(learner.ckpt_dir / "agent_final.pt")
        server.stop()
        finish_wandb_run(wb, wb_run)


if __name__ == "__main__":
    main()
