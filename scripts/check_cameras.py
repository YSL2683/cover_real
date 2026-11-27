#!/usr/bin/env python
"""Discover connected InnoMaker / UVC USB cameras and optionally save preview images."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2

from cover_real.cameras import MockCamera, create_camera, discover_v4l2_cameras
from cover_real.config_loader import load_yaml_config
from cover_real.constants import IMAGE_SIZE


def main():
    parser = argparse.ArgumentParser(description="List V4L2/InnoMaker USB cameras and verify config streams.")
    parser.add_argument("--config", type=str, default=None, help="Optional YAML config to test main & wrist cameras")
    parser.add_argument("--save-preview", type=str, default=None, help="Directory to save raw + 128x128 preview PNGs")
    parser.add_argument("--mock", action="store_true", help="Use mock cameras for dry-run verification")
    args = parser.parse_args()

    if not args.mock:
        cams = discover_v4l2_cameras()
        if not cams:
            print("[check_cameras] No V4L2 cameras detected under /dev/v4l/by-path or /dev/video*.")
        else:
            print(f"[check_cameras] Detected {len(cams)} V4L2 USB camera(s):")
            for i, c in enumerate(cams):
                print(
                    f"  [{i}] name={c['name']!r} | default={c['width']}x{c['height']}@{c['fps']}fps\n"
                    f"      index_or_path: {c['path']!r} (-> {c['device']})"
                )

    if args.config or args.mock:
        cfg = load_yaml_config(args.config) if args.config else {"cameras": {}}
        cam_objs = (
            {"main": MockCamera(640, 480, 90), "wrist": MockCamera(640, 480, 150)}
            if args.mock
            else {k: create_camera(v) for k, v in cfg["cameras"].items()}
        )
        out_dir = Path(args.save_preview) if args.save_preview else None
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)

        for name, cam in cam_objs.items():
            cam.connect()
            try:
                rgb = cam.get_image()
                resized = cv2.resize(rgb, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
                print(f"[check_cameras] Stream '{name}' OK: raw={rgb.shape} -> policy={resized.shape}")
                if out_dir is not None:
                    cv2.imwrite(str(out_dir / f"{name}_raw.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                    cv2.imwrite(str(out_dir / f"{name}_128.png"), cv2.cvtColor(resized, cv2.COLOR_RGB2BGR))
            finally:
                cam.disconnect()
        if out_dir is not None:
            print(f"[check_cameras] Saved preview PNGs to {out_dir}")


if __name__ == "__main__":
    main()
