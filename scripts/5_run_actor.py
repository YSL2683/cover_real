#!/usr/bin/env python
"""Stage 5: Decoupled Real-Robot Actor Process (HIL-SERL Dual-Channel ZMQ + Live Teleop Intervention).

Operator Controls (in IDLE):
  c = Start training rollout episode (applies latest ZMQ SUB Learner weights)
  e = Start evaluation-only rollout episode (zero exploration noise, excluded from replay buffer)
  q = Quit cleanly and return arm to rest pose

Operator Controls (during RUNNING):
  i = Toggle live Human-in-the-Loop teleop takeover (`--hil-teleop` enabled)
  s = Mark SUCCESS (+1.0 sparse reward) & return to eval_init
  f = Mark FAIL / STOP (0.0 sparse reward) & return to eval_init
  x = DISCARD episode (aborts streamed chunks, excluded from replay buffer) & return to eval_init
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
from cover_real.constants import ROBOT_DIMS, STATE_KEY
from cover_real.data.episode_dataset import EpisodeDataset
from cover_real.envs import RealRobotEnv, ResidualEnvWrapper
from cover_real.policies import load_policy
from cover_real.rl.normalization import ActionScaler, StateStandardizer
from cover_real.robots import MockRobot, create_robot
from cover_real.runtime import ActorRunner, AtomicWeightStore, CameraDisplay, EpisodeClient, KeyListener
from cover_real.teleop import MockTeleop, create_teleop


def main():
    parser = argparse.ArgumentParser(description="Run decoupled Real-Robot Residual RL Actor process.")
    parser.add_argument("--config", type=str, default="configs/piper_default.yaml")
    parser.add_argument("--dataset-dir", type=str, default=None)
    parser.add_argument("--bc-ckpt", type=str, default=None)
    parser.add_argument("--work-dir", type=str, default=None)
    parser.add_argument("--server-host", type=str, default=None, help="Learner Server IP (enables stateless 2-PC ZMQ mode)")
    parser.add_argument("--server-port", type=int, default=None, help="Learner ZMQ ROUTER port (default: ipc.port or 6120)")
    parser.add_argument("--broadcast-port", type=int, default=None, help="Learner ZMQ PUB weight port (auto-discovered)")
    parser.add_argument("--hil-teleop", action="store_true", help="Enable live HIL-SERL [i] teleop intervention")
    parser.add_argument("--fp16-base", action="store_true", help="Run BC base policy in CUDA FP16 for small-VRAM GPUs")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-display", action="store_true")
    parser.add_argument("--mock", action="store_true", help="Use mock robot & cameras for dry-run verification")
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    task = cfg["task_name"]
    robot_type = cfg["robot"]["type"]
    dim = ROBOT_DIMS.get(robot_type, 7)
    agent_cfg, algo_cfg = build_rl_configs(cfg, device=args.device)
    ipc_cfg = cfg.get("ipc", {})
    port = int(args.server_port if args.server_port is not None else ipc_cfg.get("port", 6120))
    bport = args.broadcast_port if args.broadcast_port is not None else ipc_cfg.get("broadcast_port")
    chunk_size = int(ipc_cfg.get("stream_chunk_size", 20))
    sync_in_ep = bool(ipc_cfg.get("sync_weights_in_episode", True))
    fp16_base = bool(args.fp16_base or cfg.get("fp16_base", False))
    ddim_steps = cfg.get("bc", {}).get("ddim_steps")

    teleop = None
    if args.mock:
        robot = MockRobot(action_dim=dim)
        cams = {"main": MockCamera(640, 480, 80), "wrist": MockCamera(640, 480, 120)}
        if args.hil_teleop:
            teleop = MockTeleop(action_dim=dim)
    else:
        robot = create_robot(cfg["robot"])
        cams = {k: create_camera(v) for k, v in cfg["cameras"].items()}
        if args.hil_teleop:
            teleop = create_teleop(cfg["teleop"])

    limits = None
    if "joint_limits_min_deg" in cfg and "joint_limits_max_deg" in cfg:
        limits = (np.array(cfg["joint_limits_min_deg"]), np.array(cfg["joint_limits_max_deg"]))

    real_env = RealRobotEnv(
        robot=robot,
        cameras=cams,
        control_freq=float(cfg["control_freq"]),
        max_step_delta_deg=cfg.get("max_step_delta_deg", 15.0),
        joint_limits_deg=limits,
    )
    real_env.connect()
    if teleop is not None:
        teleop.connect()

    dataset_dir = Path(args.dataset_dir or (REPO_ROOT / "data" / task))
    bc_ckpt = Path(args.bc_ckpt or (REPO_ROOT / "checkpoints" / task / "bc_policy.pt"))
    work_dir = Path(args.work_dir or (REPO_ROOT / "outputs" / task))
    use_remote_rpc = bool(args.server_host) or not (dataset_dir.exists() and bc_ckpt.exists())

    if use_remote_rpc:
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
            teleop=teleop,
            stream_chunk_size=chunk_size,
            sync_weights_in_episode=sync_in_ep,
        )
        wrapped_env = actor.env
    else:
        ds_meta = EpisodeDataset(dataset_dir, num_episodes=1)
        scaler = ActionScaler.from_dataset_stats(ds_meta.stats["action"], action_scale=agent_cfg.actor.action_scale)
        stdizer = StateStandardizer.from_dataset_stats(ds_meta.stats[STATE_KEY])
        base_policy = load_policy(bc_ckpt, device=args.device, ddim_steps=ddim_steps)
        wrapped_env = ResidualEnvWrapper(
            real_env, base_policy, scaler, stdizer, device=args.device, fp16_base=fp16_base
        )
        target_host = ipc_cfg.get("host", "127.0.0.1")
        if target_host == "0.0.0.0":
            target_host = "127.0.0.1"
        client = EpisodeClient(host=target_host, port=port, broadcast_port=bport)
        actor = ActorRunner(
            wrapped_env=wrapped_env,
            agent_cfg=agent_cfg,
            algo_cfg=algo_cfg,
            client=client,
            weight_store=AtomicWeightStore(work_dir / "actor_latest.pt"),
            teleop=teleop,
            stream_chunk_size=chunk_size,
            sync_weights_in_episode=sync_in_ep,
        )

    keys = KeyListener()
    keys.start()
    display = CameraDisplay(enabled=not args.no_display)
    max_steps = int(cfg.get("max_episode_steps", 300))

    print("\n[Actor] Connected and ready.")
    print("IDLE Controls   : [c] start train rollout | [e] start eval rollout | [q] quit")
    hil_hint = " | [i] toggle HIL teleop" if teleop is not None else ""
    print(f"RUNNING Controls: [s] success (+1) | [f] fail/stop (0) | [x] discard episode{hil_hint}\n")

    if not args.mock:
        real_env.robot.move_to_eval_pose(duration=4.0)

    ep_num = 0
    last_idle_rpc = 0.0
    try:
        while True:
            now = time.monotonic()
            allow_rpc = (now - last_idle_rpc) >= 1.0
            actor.sync_weights(allow_rpc_fallback=allow_rpc)
            if allow_rpc:
                last_idle_rpc = now

            _, info = real_env.get_obs()
            idle_tag = (
                f"IDLE ({'RL' if actor.warmup_done else 'WARMUP'} "
                f"steps={actor.learner_online_steps} grads={actor.learner_grad_steps})"
            )
            display.update(info["raw_display"], 0, idle_tag)

            k = keys.poll()
            if k == "q":
                print("\n[Actor] Quit requested.")
                break
            if k in ("c", "e"):
                is_eval = k == "e"
                ep_num += 1
                print(
                    f">>> Episode #{ep_num} ({'EVAL' if is_eval else ('RL' if actor.warmup_done else 'WARMUP')}) started..."
                )
                result = actor.run_episode(
                    key_poll=keys.poll,
                    max_steps=max_steps,
                    eval_mode=is_eval,
                    move_to_init=False,
                    display_cb=display.update,
                )
                print(f"<<< Episode #{ep_num} finished: {result}. Returning to eval_init pose...")
                if not args.mock:
                    real_env.robot.move_to_eval_pose(duration=4.0)
                print("Ready for object reset. Press [c] (train) or [e] (eval).")
            else:
                time.sleep(0.03)
    except KeyboardInterrupt:
        print("\n[Actor] Emergency interrupt — disconnecting safely...")
    finally:
        display.stop()
        keys.stop()
        if teleop is not None:
            teleop.disconnect()
        actor.close()
        wrapped_env.close()


if __name__ == "__main__":
    main()
