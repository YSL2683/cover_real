#!/usr/bin/env python
"""Stage 4: Upload or download recorded EpisodeDataset (`episode_*.npz` + `meta.json`) on HuggingFace Hub."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cover_real.config_loader import load_yaml_config
from cover_real.data.hf_hub import download_dataset_from_hub, upload_dataset_to_hub, upload_online_buffer_to_hub


def main():
    parser = argparse.ArgumentParser(description="Upload or download cover_real dataset via HuggingFace Hub.")
    parser.add_argument("--action", type=str, required=True, choices=["upload", "download", "upload-online"])
    parser.add_argument("--config", type=str, default="configs/piper_pico_vr.yaml")
    parser.add_argument("--repo-id", type=str, default=None, help="HF dataset repo id (e.g. user/piper_task)")
    parser.add_argument("--dataset-dir", type=str, default=None)
    parser.add_argument("--work-dir", type=str, default=None, help="Learner output dir for upload-online")
    parser.add_argument("--private", action="store_true")
    parser.add_argument("--token", type=str, default=None)
    parser.add_argument("--revision", type=str, default=None)
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    hf_cfg = cfg.get("hf", {})
    repo_id = args.repo_id or hf_cfg.get("repo_id", "")
    if not repo_id:
        raise ValueError("Missing HuggingFace dataset repo_id (pass --repo-id or set hf.repo_id in config).")

    dataset_dir = Path(args.dataset_dir or (REPO_ROOT / "data" / cfg["task_name"]))
    if args.action == "upload":
        private = bool(args.private or hf_cfg.get("private", False))
        res = upload_dataset_to_hub(dataset_dir, repo_id, token=args.token, private=private)
        print(f"[HF Hub] Uploaded {res['num_episodes']} episodes ({res['total_frames']} frames) -> {res['url']}")
    elif args.action == "upload-online":
        work_dir = Path(args.work_dir or (REPO_ROOT / "outputs" / cfg["task_name"]))
        private = bool(args.private or hf_cfg.get("private", False))
        res = upload_online_buffer_to_hub(work_dir, repo_id, token=args.token, private=private)
        print(
            f"[HF Hub] Uploaded {res['num_episodes']} online episodes "
            f"({res['total_steps']} steps, {res['num_successes']} successes) -> {res['url']}"
        )
    else:
        res = download_dataset_from_hub(repo_id, dataset_dir, token=args.token, revision=args.revision)
        print(f"[HF Hub] Downloaded {res['num_episodes']} episodes ({res['total_frames']} frames) -> {res['local_dir']}")


if __name__ == "__main__":
    main()
