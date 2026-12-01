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


def run_live_viewer(args) -> None:
    import threading
    import time
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    import numpy as np

    cfg = load_yaml_config(args.config) if args.config else {"cameras": {}}
    if args.mock or not args.config:
        cams = {"main": MockCamera(640, 480, 90), "wrist": MockCamera(640, 480, 150)}
    else:
        cams = {k: create_camera(v) for k, v in cfg["cameras"].items()}
    for cam in cams.values():
        cam.connect()

    latest: dict[str, bytes] = {}
    stop = threading.Event()

    def grab_loop():
        while not stop.is_set():
            frames = []
            for name, cam in cams.items():
                rgb = cam.get_image()
                bgr = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), (640, 480))
                # Guide 1 (Green): 480x480 square center crop -> dataset 128x128 & RL ViT 84x84
                cv2.rectangle(bgr, (80, 0), (560, 479), (0, 255, 0), 2)
                # Guide 2 (Yellow): 420x420 inner crop -> Diffusion & LaNE DINOv2 112x112
                cv2.rectangle(bgr, (110, 30), (530, 450), (0, 255, 255), 2)
                cv2.putText(bgr, f"{name} (G:128 Y:112)", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)
                frames.append(bgr)
            combo = np.hstack(frames)
            if args.serve:
                ok, jpg = cv2.imencode(".jpg", combo, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ok:
                    latest["jpg"] = jpg.tobytes()
            if args.view:
                cv2.imshow("cover_real cameras (q to quit)", combo)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    stop.set()
                    return
            time.sleep(0.01)

    try:
        if args.serve:
            class Handler(BaseHTTPRequestHandler):
                def log_message(self, *a):
                    pass

                def do_GET(self):
                    if self.path.startswith("/stream"):
                        self.send_response(200)
                        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                        self.end_headers()
                        try:
                            while not stop.is_set():
                                jpg = latest.get("jpg")
                                if jpg:
                                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(jpg) + jpg + b"\r\n")
                                time.sleep(0.033)
                        except (BrokenPipeError, ConnectionResetError):
                            pass
                        return
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html")
                    self.end_headers()
                    self.wfile.write(b"<html><body style='background:#111;margin:0'><img src='/stream' style='width:100%'></body></html>")

            server = ThreadingHTTPServer(("0.0.0.0", args.serve), Handler)
            threading.Thread(target=server.serve_forever, daemon=True).start()
            print(f"[check_cameras] Live viewer: http://localhost:{args.serve}  (Ctrl+C to quit)", flush=True)
        t = threading.Thread(target=grab_loop, daemon=True)
        t.start()
        while t.is_alive() and not stop.is_set():
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        for cam in cams.values():
            cam.disconnect()
        if args.view:
            cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="List V4L2/InnoMaker USB cameras and verify config streams.")
    parser.add_argument("--config", type=str, default=None, help="Optional YAML config to test main & wrist cameras")
    parser.add_argument("--save-preview", type=str, default=None, help="Directory to save raw + 128x128 preview PNGs")
    parser.add_argument("--mock", action="store_true", help="Use mock cameras for dry-run verification")
    parser.add_argument("--view", action="store_true", help="Live OpenCV window viewer (needs a display / X11). Quit with 'q'")
    parser.add_argument("--serve", type=int, default=None, metavar="PORT", help="Live browser viewer: MJPEG at http://localhost:PORT (works inside Docker)")
    args = parser.parse_args()

    if args.view or args.serve:
        run_live_viewer(args)
        return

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
