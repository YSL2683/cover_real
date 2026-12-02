#!/usr/bin/env python
"""Stage 7–11: Stateless Real-Robot Residual RL Actor Process (ResFiT + AgentLace Hybrid).

Operator Controls (in IDLE):
  [c] = Start training rollout episode (syncs latest Learner weights at boundary)
  [e] = Start evaluation-only rollout episode (zero exploration noise, excluded from online_rb)
  [b] = Start base-policy-only rollout episode (zero residual, baseline check)
  [r] = Safe reset (open gripper first -> move to eval_init)
  [q] = Quit cleanly and return arm to rest pose

Operator Controls (during RUNNING):
  [s] = Mark SUCCESS (+1.0 sparse reward) & return safely to eval_init
  [f] = Mark FAIL / STOP (0.0 sparse reward) & return safely to eval_init
  [x] = DISCARD episode (dropped in RAM, excluded from online_rb) & return safely to eval_init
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

import numpy as np
import torch

from cover_real.cameras import MockCamera, create_camera
from cover_real.config_loader import build_rl_configs, load_yaml_config
from cover_real.constants import PIPER_ACTION_DIM
from cover_real.envs import RealRobotEnv, build_safety_from_config
from cover_real.robots import MockRobot, create_robot
from cover_real.runtime import ActorRunner, KeyListener


def main():
    parser = argparse.ArgumentParser(description="Run decoupled Real-Robot Residual RL Actor process.")
    parser.add_argument("--config", type=str, default="configs/piper_pico_vr.yaml")
    parser.add_argument("--server-host", type=str, default=None, help="Learner Server IP (default: ipc.host)")
    parser.add_argument("--server-port", type=int, default=None, help="Learner ZMQ ROUTER port (default: ipc.port or 6120)")
    parser.add_argument("--broadcast-port", type=int, default=None, help="Learner ZMQ PUB weight port (auto-discovered)")
    parser.add_argument("--fp16-base", action="store_true", help="Run Diffusion base policy in CUDA FP16 for small-VRAM GPUs")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--mock", action="store_true", help="Use mock robot & cameras for dry-run verification")
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    agent_cfg, algo_cfg = build_rl_configs(cfg, device=args.device)
    ipc_cfg = cfg.get("ipc", {})
    port = int(args.server_port if args.server_port is not None else ipc_cfg.get("port", 6120))
    bport = args.broadcast_port if args.broadcast_port is not None else ipc_cfg.get("broadcast_port")
    fp16_base = bool(args.fp16_base or cfg.get("fp16_base", False))
    ddim_steps = cfg.get("bc", {}).get("ddim_steps")

    if args.mock:
        robot = MockRobot(action_dim=PIPER_ACTION_DIM)
        cams = {"main": MockCamera(640, 480, 80), "wrist": MockCamera(640, 480, 120)}
    else:
        robot = create_robot(cfg["robot"])
        cams = {k: create_camera(v) for k, v in cfg["cameras"].items()}

    limits = None
    if "joint_limits_min_deg" in cfg and "joint_limits_max_deg" in cfg:
        limits = (np.array(cfg["joint_limits_min_deg"]), np.array(cfg["joint_limits_max_deg"]))
    ws_bounds, watchdog_cfg = build_safety_from_config(cfg)
    reset_before_rl = bool(cfg.get("safety", {}).get("reset_before_rl_episode", True))

    real_env = RealRobotEnv(
        robot=robot,
        cameras=cams,
        control_freq=float(cfg["control_freq"]),
        max_step_delta_deg=cfg.get("max_step_delta_deg", 12.0),
        joint_limits_deg=limits,
        workspace_bounds=ws_bounds,
        watchdog_cfg=watchdog_cfg,
    )
    real_env.connect()

    target_host = args.server_host or ipc_cfg.get("host", "127.0.0.1")
    if target_host == "0.0.0.0":
        target_host = "127.0.0.1"
    print(f"[Actor] Bootstrapping statelessly via ZMQ from {target_host}:{port} (fp16_base={fp16_base})...")
    actor = ActorRunner.from_remote_learner(
        real_env=real_env,
        host=target_host,
        port=port,
        broadcast_port=bport,
        agent_cfg=agent_cfg,
        algo_cfg=algo_cfg,
        device=args.device,
        ddim_steps=ddim_steps,
        fp16_base=fp16_base,
    )

    keys = KeyListener()
    keys.start()
    max_steps = int(cfg.get("max_episode_steps", 450))

    print("\n[Actor] Connected and ready.")
    print("IDLE Controls   : [c] train rollout | [e] eval rollout | [b] base-only eval | [r] safe reset | [q] quit")
    print("RUNNING Controls: [s] success (+1) | [f] fail/stop (0) | [x] discard episode\n")

    if not args.mock:
        real_env.safe_reset(open_gripper_first=True, move_to_init=True, duration=4.0)

    ep_num = 0
    last_idle_rpc = 0.0
    try:
        while True:
            now = time.monotonic()
            allow_rpc = (now - last_idle_rpc) >= 1.0
            actor.sync_weights(allow_rpc_fallback=allow_rpc)
            if allow_rpc:
                last_idle_rpc = now

            k = keys.poll()
            if k == "q":
                print("\n[Actor] Quit requested.")
                break
            if k == "r":
                print("[Actor] Safe reset...")
                real_env.safe_reset(open_gripper_first=True, move_to_init=not args.mock, duration=4.0)
                continue
            if k in ("c", "e", "b"):
                rollout_kind = "eval" if k == "e" else ("base_eval" if k == "b" else "train")
                ep_num += 1
                print(
                    f">>> Episode #{ep_num} ({rollout_kind}, warmup_done={actor.warmup_done}, "
                    f"ma_sr={actor.moving_avg_sr:.2f}) started..."
                )
                result = actor.run_episode(
                    key_poll=keys.poll,
                    max_steps=max_steps,
                    rollout_kind=rollout_kind,
                    move_to_init=reset_before_rl,
                    reset_duration=0.0 if args.mock else 4.0,
                )
                print(f"<<< Episode #{ep_num} finished: {result}. Safe reset...")
                if not args.mock:
                    real_env.safe_reset(open_gripper_first=True, move_to_init=True, duration=4.0)
                print("Ready for next episode. Press [c] (train), [e] (eval), [b] (base eval), or [r] (reset).")
            else:
                time.sleep(0.03)
    except KeyboardInterrupt:
        print("\n[Actor] Emergency interrupt — disconnecting safely...")
    finally:
        keys.stop()
        actor.close()
        actor.env.close()


if __name__ == "__main__":
    main()
