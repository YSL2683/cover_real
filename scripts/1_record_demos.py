#!/usr/bin/env python
"""Stage 2–3: Record teleoperated PiPER demonstrations locally via Pico VR (`PiperXRTeleop`).

Operator Controls:
  [c] / Pico Right Stick -> : Start recording episode
  [s] / Pico Right Stick -> : Stop & SAVE episode, then safe-reset arm
  [x] / Pico Right Stick <- : Stop & DISCARD episode, then safe-reset arm
  [d] (in IDLE)             : Delete last saved episode
  [q] / Pico Y              : Quit cleanly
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

from cover_real.cameras import MockCamera, create_camera
from cover_real.config_loader import load_yaml_config
from cover_real.constants import MAIN_CAM_KEY, PIPER_ACTION_DIM, STATE_KEY, WRIST_CAM_KEY
from cover_real.data.episode_dataset import EpisodeRecorder
from cover_real.envs.real_env import RealRobotEnv, build_safety_from_config
from cover_real.robots import MockRobot, create_robot
from cover_real.runtime.operator_ui import KeyListener
from cover_real.teleop import MockTeleop, create_teleop


def main():
    parser = argparse.ArgumentParser(description="Record real-robot PiPER demonstrations via Pico VR teleop.")
    parser.add_argument("--config", type=str, default="configs/piper_pico_vr.yaml")
    parser.add_argument("--dataset-dir", type=str, default=None)
    parser.add_argument("--num-episodes", type=int, default=50)
    parser.add_argument("--mock", action="store_true", help="Use mock robot/cameras/teleop for dry-run testing")
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    robot_type = cfg["robot"]["type"]
    fps = float(cfg["control_freq"])
    dt = 1.0 / fps

    if args.mock:
        robot = MockRobot(action_dim=PIPER_ACTION_DIM)
        cams = {"main": MockCamera(640, 480, 90), "wrist": MockCamera(640, 480, 140)}
        teleop = MockTeleop(action_dim=PIPER_ACTION_DIM)
    else:
        robot = create_robot(cfg["robot"])
        cams = {k: create_camera(v) for k, v in cfg["cameras"].items()}
        teleop = create_teleop(cfg["teleop"])

    limits = None
    if "joint_limits_min_deg" in cfg and "joint_limits_max_deg" in cfg:
        limits = (np.array(cfg["joint_limits_min_deg"]), np.array(cfg["joint_limits_max_deg"]))
    ws_bounds, watchdog_cfg = build_safety_from_config(cfg)
    reset_before_demo = bool(cfg.get("safety", {}).get("reset_before_demo_episode", True))

    env = RealRobotEnv(
        robot=robot,
        cameras=cams,
        control_freq=fps,
        max_step_delta_deg=cfg.get("max_step_delta_deg", 12.0),
        joint_limits_deg=limits,
        workspace_bounds=ws_bounds,
        watchdog_cfg=watchdog_cfg,
    )

    dataset_dir = Path(args.dataset_dir or (REPO_ROOT / "data" / cfg["task_name"]))
    recorder = EpisodeRecorder(
        dataset_dir,
        robot_type=robot_type,
        fps=fps,
        state_dim=PIPER_ACTION_DIM,
        action_dim=PIPER_ACTION_DIM,
    )

    env.connect()
    teleop.connect()
    keys = KeyListener()
    keys.start()

    print(f"\n[Recorder] Output: {dataset_dir} (existing={recorder.num_saved_episodes}, target={args.num_episodes})")
    print("Keyboard Controls : [c] start | [s] save & reset | [x] discard & reset | [d] delete last | [q] quit")
    if hasattr(teleop, "poll_event"):
        print("Pico VR Controls  : [Right Stick ->] start / save | [Right Stick <-] discard | [Y] quit")
    print()

    recording = False
    step = 0
    obs, info = env.safe_reset(open_gripper_first=True, move_to_init=not args.mock)

    try:
        while recorder.num_saved_episodes < args.num_episodes:
            t0 = time.perf_counter()
            k = keys.poll()
            if k is None and hasattr(teleop, "poll_event"):
                k = teleop.poll_event(recording=recording)

            if k == "q":
                print("\n[Recorder] Quit requested.")
                break
            if k == "c" and not recording:
                healthy, reason = env.check_sensor_health()
                if not healthy:
                    print(f"! Sensor watchdog blocked recording start: {reason}")
                    continue
                recorder.discard_episode()
                if reset_before_demo:
                    obs, info = env.safe_reset(open_gripper_first=True, move_to_init=True, duration=0.0 if args.mock else 4.0)
                else:
                    obs, info = env.get_obs()
                if hasattr(teleop, "reset_reference"):
                    teleop.reset_reference()
                recording = True
                step = 0
                print(f">>> Recording episode #{recorder.num_saved_episodes}...")
            elif k == "d" and not recording:
                deleted = recorder.delete_last_episode()
                if deleted is not None:
                    print(f"✗ Deleted episode #{deleted} (remaining={recorder.num_saved_episodes}).")
            elif k == "s" and recording:
                recording = False
                if recorder.current_length >= 2:
                    ep_id = recorder.save_episode()
                    print(f"✓ Saved episode #{ep_id} ({step} steps). Returning safely to eval_init...")
                else:
                    recorder.discard_episode()
                    print("! Episode too short (<2 steps), discarded.")
                obs, info = env.safe_reset(open_gripper_first=True, move_to_init=not args.mock)
            elif k == "x" and recording:
                recording = False
                recorder.discard_episode()
                print("✗ Discarded current episode. Returning safely to eval_init...")
                obs, info = env.safe_reset(open_gripper_first=True, move_to_init=not args.mock)

            if recording:
                act_deg = teleop.get_action(current_state=obs[STATE_KEY].numpy())
                next_obs, next_info = env.step(act_deg, obs_at=t0 + dt)
                healthy, reason = env.check_sensor_health()
                if not healthy:
                    env.robot.emergency_stop()
                    recorder.discard_episode()
                    recording = False
                    print(f"\n! WATCHDOG STOP during recording: {reason}. Episode discarded.")
                    break
                recorder.add_step(
                    state=obs[STATE_KEY].numpy(),
                    main_img=info["uint8_images"][MAIN_CAM_KEY],
                    wrist_img=info["uint8_images"][WRIST_CAM_KEY],
                    action=next_info["executed_action"],
                )
                obs, info = next_obs, next_info
                step += 1
            else:
                obs, info = env.get_obs()
                rem = (t0 + dt) - time.perf_counter()
                if rem > 0:
                    time.sleep(rem)
    finally:
        keys.stop()
        teleop.disconnect()
        env.disconnect()


if __name__ == "__main__":
    main()
