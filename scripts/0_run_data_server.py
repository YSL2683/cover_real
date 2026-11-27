#!/usr/bin/env python
"""Stage 0 (2-PC Mode): Centralized Demo Data Server on Server PC.

Receives teleoperated episodes streamed over LAN from `1_record_demos.py --server-host <SERVER_IP>`
on the Robot PC and writes `.npz` + `meta.json` directly into Server PC storage.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cover_real.config_loader import load_yaml_config
from cover_real.constants import ROBOT_DIMS
from cover_real.runtime import DemoDataServer


def main():
    parser = argparse.ArgumentParser(description="Run Server-PC centralized demo dataset receiver.")
    parser.add_argument("--config", type=str, default="configs/piper_default.yaml")
    parser.add_argument("--dataset-dir", type=str, default=None, help="Override output dataset directory")
    parser.add_argument("--host", type=str, default=None, help="Bind address (default: ipc.bind_host or 0.0.0.0)")
    parser.add_argument("--port", type=int, default=None, help="TCP port (default: ipc.port or 6120)")
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    robot_type = cfg["robot"]["type"]
    dim = ROBOT_DIMS.get(robot_type, 7)
    dataset_dir = Path(args.dataset_dir or (REPO_ROOT / "data" / cfg["task_name"]))
    ipc_cfg = cfg.get("ipc", {})
    bind_host = args.host or ipc_cfg.get("bind_host", "0.0.0.0")
    port = int(args.port if args.port is not None else ipc_cfg.get("port", 6120))

    srv = DemoDataServer(
        dataset_dir=dataset_dir,
        robot_type=robot_type,
        fps=float(cfg["control_freq"]),
        state_dim=dim,
        action_dim=dim,
        host=bind_host,
        port=port,
    )
    srv.start()
    print(
        f"[DataServer] Listening on {srv.address} -> saving to {dataset_dir} "
        f"(existing episodes={srv.recorder.num_saved_episodes})"
    )

    last_count = srv.recorder.num_saved_episodes
    try:
        while True:
            cur = srv.recorder.num_saved_episodes
            if cur != last_count:
                print(f"[DataServer] Saved episode #{cur - 1} (total={cur})")
                last_count = cur
            time.sleep(0.2)
    except KeyboardInterrupt:
        print("\n[DataServer] Stopping...")
    finally:
        srv.stop()


if __name__ == "__main__":
    main()
