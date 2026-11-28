#!/usr/bin/env python
"""Stage 1: Record teleoperated real-robot demonstrations locally or stream to Server PC (`0_run_data_server.py`).

Operator Controls:
  c = Start recording episode
  s = Stop & SAVE episode, then return arm to eval_init pose
  x = Stop & DISCARD episode, then return arm to eval_init pose
  q = Quit cleanly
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
from cover_real.constants import MAIN_CAM_KEY, ROBOT_DIMS, STATE_KEY, WRIST_CAM_KEY
from cover_real.data.episode_dataset import EpisodeRecorder
from cover_real.envs.real_env import RealRobotEnv
from cover_real.robots import MockRobot, create_robot
from cover_real.runtime.ipc import EpisodeClient
from cover_real.runtime.operator_ui import CameraDisplay, KeyListener
from cover_real.teleop import MockTeleop, create_teleop


class _RemoteDemoBuffer:
    """In-memory single-episode buffer on Robot PC that streams saved episodes to Server PC."""

    def __init__(self, client: EpisodeClient):
        self.client = client
        status = self.client.request({"type": "get_status"})
        self.num_saved_episodes = int(status["num_saved_episodes"])
        self._states: list[np.ndarray] = []
        self._actions: list[np.ndarray] = []
        self._main: list[np.ndarray] = []
        self._wrist: list[np.ndarray] = []

    @property
    def current_length(self) -> int:
        return len(self._states)

    def add_step(self, *, state: np.ndarray, main_img: np.ndarray, wrist_img: np.ndarray, action: np.ndarray) -> None:
        self._states.append(np.asarray(state, dtype=np.float32).copy())
        self._actions.append(np.asarray(action, dtype=np.float32).copy())
        self._main.append(np.asarray(main_img, dtype=np.uint8).copy())
        self._wrist.append(np.asarray(wrist_img, dtype=np.uint8).copy())

    def discard_episode(self) -> None:
        self._states.clear()
        self._actions.clear()
        self._main.clear()
        self._wrist.clear()

    def save_episode(self) -> int:
        resp = self.client.request(
            {
                "type": "save_demo_episode",
                "states": np.stack(self._states, axis=0),
                "actions": np.stack(self._actions, axis=0),
                "main_imgs": np.stack(self._main, axis=0),
                "wrist_imgs": np.stack(self._wrist, axis=0),
            }
        )
        self.discard_episode()
        self.num_saved_episodes = int(resp["num_saved_episodes"])
        return int(resp["episode_id"])


def main():
    parser = argparse.ArgumentParser(description="Record real-robot demonstrations via teleoperation.")
    parser.add_argument("--config", type=str, default="configs/piper_default.yaml")
    parser.add_argument("--dataset-dir", type=str, default=None, help="Local dataset dir (ignored if --server-host set)")
    parser.add_argument("--server-host", type=str, default=None, help="Stream demos to remote 0_run_data_server.py IP")
    parser.add_argument("--server-port", type=int, default=None, help="Remote DataServer TCP port (default: ipc.port)")
    parser.add_argument("--num-episodes", type=int, default=50)
    parser.add_argument("--no-display", action="store_true")
    parser.add_argument("--mock", action="store_true", help="Use mock robot/cameras/teleop for dry-run testing")
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    robot_type = cfg["robot"]["type"]
    dim = ROBOT_DIMS.get(robot_type, 7)
    fps = float(cfg["control_freq"])
    dt = 1.0 / fps

    if args.mock:
        robot = MockRobot(action_dim=dim)
        cams = {"main": MockCamera(640, 480, 90), "wrist": MockCamera(640, 480, 140)}
        teleop = MockTeleop(action_dim=dim)
    else:
        robot = create_robot(cfg["robot"])
        cams = {k: create_camera(v) for k, v in cfg["cameras"].items()}
        teleop = create_teleop(cfg["teleop"])

    limits = None
    if "joint_limits_min_deg" in cfg and "joint_limits_max_deg" in cfg:
        limits = (np.array(cfg["joint_limits_min_deg"]), np.array(cfg["joint_limits_max_deg"]))

    env = RealRobotEnv(
        robot=robot,
        cameras=cams,
        control_freq=fps,
        max_step_delta_deg=cfg.get("max_step_delta_deg", 15.0),
        joint_limits_deg=limits,
    )

    if args.server_host:
        port = int(args.server_port if args.server_port is not None else cfg.get("ipc", {}).get("port", 6120))
        recorder = _RemoteDemoBuffer(EpisodeClient(host=args.server_host, port=port))
        out_desc = f"remote://{args.server_host}:{port}"
    else:
        dataset_dir = Path(args.dataset_dir or (REPO_ROOT / "data" / cfg["task_name"]))
        recorder = EpisodeRecorder(dataset_dir, robot_type=robot_type, fps=fps, state_dim=dim, action_dim=dim)
        out_desc = str(dataset_dir)

    env.connect()
    teleop.connect()
    keys = KeyListener()
    keys.start()
    display = CameraDisplay(enabled=not args.no_display, window_name="cover_real Demo Recorder")

    print(f"\n[Recorder] Output: {out_desc} (existing={recorder.num_saved_episodes}, target={args.num_episodes})")
    print("Keyboard Controls : [c] start episode | [s] save & re-home | [x] discard & re-home | [q] quit")
    if hasattr(teleop, "poll_event"):
        print("Pico VR Controls  : [Right Stick ->] start / save | [Right Stick <-] discard | [Y] quit")
    print()

    recording = False
    step = 0
    obs, info = env.reset(move_to_init=not args.mock)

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
                recorder.discard_episode()
                if hasattr(teleop, "reset_reference"):
                    teleop.reset_reference()
                obs, info = env.get_obs()
                recording = True
                step = 0
                print(f">>> Recording episode #{recorder.num_saved_episodes}...")
            elif k == "s" and recording:
                recording = False
                if recorder.current_length >= 2:
                    ep_id = recorder.save_episode()
                    print(f"✓ Saved episode #{ep_id} ({step} steps). Returning to init pose...")
                else:
                    recorder.discard_episode()
                    print("! Episode too short (<2 steps), discarded.")
                obs, info = env.reset(move_to_init=not args.mock)
            elif k == "x" and recording:
                recording = False
                recorder.discard_episode()
                print("✗ Discarded current episode. Returning to init pose...")
                obs, info = env.reset(move_to_init=not args.mock)

            status = f"REC ep={recorder.num_saved_episodes}" if recording else "IDLE (press c)"
            display.update(info["raw_display"], step, status)

            if recording:
                act_deg = teleop.get_action(current_state=obs[STATE_KEY].numpy())
                next_obs, next_info = env.step(act_deg, obs_at=t0 + dt)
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
        display.stop()
        keys.stop()
        teleop.disconnect()
        env.disconnect()


if __name__ == "__main__":
    main()
