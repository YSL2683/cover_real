#!/usr/bin/env python
"""Unified Web GUI server for the complete 13-stage PiPER + InnoMaker + Pico VR + Residual RL pipeline."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

from cover_real.config_loader import load_yaml_config
from cover_real.web import ComputeJobManager, RobotSessionManager, WebGuiServer


def main():
    parser = argparse.ArgumentParser(description="Launch cover_real Web GUI Control Center.")
    parser.add_argument("--config", type=str, default="configs/piper_pico_vr.yaml")
    parser.add_argument("--role", type=str, default="standalone", choices=["standalone", "robot", "server"])
    parser.add_argument("--host", type=str, default=None, help="Web bind host (default: web.host or 0.0.0.0)")
    parser.add_argument("--port", type=int, default=None, help="Web HTTP port (default: web.port or 8080)")
    parser.add_argument("--server-url", type=str, default=None, help="[robot role] Remote Server Web URL (e.g. http://192.168.0.10:8080)")
    parser.add_argument("--learner-host", type=str, default=None, help="RL Learner ZMQ host (default: ipc.host or 127.0.0.1)")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--fp16-base", action="store_true", help="Run Diffusion Base Policy in CUDA FP16")
    parser.add_argument("--mock", action="store_true", help="Use mock PiPER/InnoMaker/PicoVR hardware for dry-run")
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    cfg = load_yaml_config(config_path)
    web_cfg = cfg.get("web", {})
    ipc_cfg = cfg.get("ipc", {})

    host = args.host or web_cfg.get("host", "0.0.0.0")
    port = int(args.port if args.port is not None else web_cfg.get("port", 8080))
    learner_host = args.learner_host or ipc_cfg.get("host", "127.0.0.1")
    if learner_host == "0.0.0.0":
        learner_host = "127.0.0.1"

    robot_manager = None
    compute_manager = None
    if args.role in ("standalone", "robot"):
        robot_manager = RobotSessionManager(
            repo_root=REPO_ROOT,
            cfg=cfg,
            mock=args.mock,
            learner_host=learner_host,
            server_url=args.server_url,
            device=args.device,
            fp16_base=args.fp16_base,
        )
    if args.role in ("standalone", "server"):
        compute_manager = ComputeJobManager(
            repo_root=REPO_ROOT,
            config_path=config_path,
            cfg=cfg,
            device=args.device,
        )

    gui = WebGuiServer(
        host=host,
        port=port,
        role=args.role,
        cfg=cfg,
        robot_manager=robot_manager,
        compute_manager=compute_manager,
        server_url=args.server_url,
        learner_host=learner_host,
    )
    print(f"[WebGUI] Role={args.role} | Open http://localhost:{port} (bind={host}:{port})", flush=True)
    try:
        gui.serve_forever()
    except KeyboardInterrupt:
        print("\n[WebGUI] Shutting down...")
    finally:
        gui.shutdown()
        if robot_manager is not None:
            robot_manager.shutdown()
        if compute_manager is not None:
            compute_manager.shutdown()


if __name__ == "__main__":
    main()
