#!/usr/bin/env python
"""Collect randomized Box-Lid + Cube MuJoCo simulation demonstrations via RealRobotEnv + EpisodeRecorder."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from cover_real.cameras import create_camera
from cover_real.config_loader import load_yaml_config
from cover_real.constants import MAIN_CAM_KEY, PIPER_ACTION_DIM, STATE_KEY, WRIST_CAM_KEY
from cover_real.data.episode_dataset import EpisodeRecorder
from cover_real.data.hf_hub import upload_dataset_to_hub
from cover_real.envs.real_env import RealRobotEnv
from cover_real.robots import create_robot
from cover_real.teleop import create_teleop


def main():
    parser = argparse.ArgumentParser(description="Collect MuJoCo Box-Lid + Cube simulation demonstrations.")
    parser.add_argument("--config", type=str, default="configs/piper_box_cube_sim.yaml")
    parser.add_argument("--dataset-dir", type=str, default=None)
    parser.add_argument("--num-episodes", type=int, default=20)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--noise-deg", type=float, default=None, help="Override expert action noise std (deg)")
    parser.add_argument("--all-episodes", action="store_true", help="Save even if task_success is False")
    parser.add_argument("--upload-hf", type=str, default=None, help="Optional HF dataset repo_id to upload after collection")
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    fps = float(cfg["control_freq"])
    max_steps = int(args.max_steps or cfg.get("max_episode_steps", 260))
    dataset_dir = Path(args.dataset_dir or (REPO_ROOT / "data" / cfg["task_name"]))

    robot = create_robot(cfg["robot"])
    cams = {k: create_camera(v) for k, v in cfg["cameras"].items()}
    teleop_cfg = dict(cfg["teleop"])
    if args.noise_deg is not None:
        teleop_cfg["action_noise_std_deg"] = float(args.noise_deg)
    teleop = create_teleop(teleop_cfg)

    limits = None
    if "joint_limits_min_deg" in cfg and "joint_limits_max_deg" in cfg:
        limits = (np.array(cfg["joint_limits_min_deg"]), np.array(cfg["joint_limits_max_deg"]))

    env = RealRobotEnv(
        robot=robot,
        cameras=cams,
        control_freq=fps,
        max_step_delta_deg=cfg.get("max_step_delta_deg", 12.0),
        joint_limits_deg=limits,
    )
    recorder = EpisodeRecorder(
        dataset_dir,
        robot_type=str(cfg["robot"]["type"]),
        fps=fps,
        state_dim=PIPER_ACTION_DIM,
        action_dim=PIPER_ACTION_DIM,
    )

    env.connect()
    teleop.connect()

    saved = 0
    attempts = 0
    max_attempts = max(args.num_episodes * 3, args.num_episodes + 5)
    try:
        while saved < args.num_episodes and attempts < max_attempts:
            attempts += 1
            obs, info = env.safe_reset(open_gripper_first=True, move_to_init=True, duration=0.0)
            teleop.reset_reference()
            recorder.discard_episode()

            for _ in range(max_steps):
                act_deg = teleop.get_action(current_state=obs[STATE_KEY].numpy())
                next_obs, next_info = env.step(act_deg, skip_sleep=True)
                recorder.add_step(
                    state=obs[STATE_KEY].numpy(),
                    main_img=info["uint8_images"][MAIN_CAM_KEY],
                    wrist_img=info["uint8_images"][WRIST_CAM_KEY],
                    action=next_info["executed_action"],
                )
                obs, info = next_obs, next_info
                if getattr(teleop, "_done", False):
                    break

            task = robot.get_health().get("task", {})
            ok = bool(task.get("task_success", False))
            if ok or args.all_episodes:
                ep_id = recorder.save_episode()
                saved += 1
                print(f"[SimCollect] Saved episode #{ep_id} ({saved}/{args.num_episodes}) task_success={ok} metrics={task}", flush=True)
            else:
                recorder.discard_episode()
                print(f"[SimCollect] Attempt {attempts} did not succeed ({task.get('stage')}), retrying...", flush=True)
    finally:
        teleop.disconnect()
        env.disconnect()

    if args.upload_hf:
        res = upload_dataset_to_hub(dataset_dir, args.upload_hf, private=args.private)
        print(f"[SimCollect] Uploaded {res['num_episodes']} episodes -> {res['url']}", flush=True)


if __name__ == "__main__":
    main()
