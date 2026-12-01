from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable


def _build_dataset_card(repo_id: str, meta: dict[str, Any]) -> str:
    return (
        f"---\n"
        f"tags:\n"
        f"  - robotics\n"
        f"  - cover_real\n"
        f"  - agilex-piper\n"
        f"---\n\n"
        f"# {repo_id}\n\n"
        f"Recorded with `cover_real` (AgileX PiPER single-arm 7D + Dual InnoMaker USB cameras + Pico VR).\n\n"
        f"- **Robot Type:** `{meta.get('robot_type', 'piper')}`\n"
        f"- **Control FPS:** `{meta.get('fps', 30.0)}`\n"
        f"- **State / Action Dim:** `{meta.get('state_dim', 7)}` / `{meta.get('action_dim', 7)}` (degrees)\n"
        f"- **Image Shape:** `{meta.get('image_shape', [3, 128, 128])}` (`main` + `wrist`)\n"
        f"- **Episodes:** `{meta.get('num_episodes', 0)}`\n"
        f"- **Total Frames:** `{meta.get('total_frames', 0)}`\n"
    )


def upload_dataset_to_hub(
    dataset_dir: str | Path,
    repo_id: str,
    *,
    token: str | None = None,
    private: bool = False,
    commit_message: str | None = None,
    api: Any | None = None,
) -> dict[str, Any]:
    """Upload a recorded EpisodeDataset directory (`episode_*.npz` + `meta.json`) to HuggingFace Hub."""
    src_dir = Path(dataset_dir)
    meta_path = src_dir / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Dataset metadata not found at {meta_path}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    readme_path = src_dir / "README.md"
    readme_path.write_text(_build_dataset_card(repo_id, meta), encoding="utf-8")

    if api is None:
        from huggingface_hub import HfApi

        api = HfApi(token=token)

    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
    msg = commit_message or f"Upload cover_real dataset ({meta.get('num_episodes', 0)} episodes)"
    api.upload_folder(
        folder_path=str(src_dir),
        repo_id=repo_id,
        repo_type="dataset",
        commit_message=msg,
    )
    return {
        "ok": True,
        "repo_id": repo_id,
        "url": f"https://huggingface.co/datasets/{repo_id}",
        "num_episodes": int(meta.get("num_episodes", 0)),
        "total_frames": int(meta.get("total_frames", 0)),
    }


def download_dataset_from_hub(
    repo_id: str,
    local_dir: str | Path,
    *,
    token: str | None = None,
    revision: str | None = None,
    snapshot_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Download a HuggingFace Hub dataset repository to `local_dir` and verify `meta.json`."""
    dest_dir = Path(local_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    if snapshot_fn is None:
        from huggingface_hub import snapshot_download

        snapshot_fn = snapshot_download

    kwargs: dict[str, Any] = {
        "repo_id": repo_id,
        "repo_type": "dataset",
        "local_dir": str(dest_dir),
        "token": token,
    }
    if revision is not None:
        kwargs["revision"] = revision
    snapshot_fn(**kwargs)

    meta_path = dest_dir / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Downloaded repo {repo_id!r} does not contain meta.json at {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return {
        "ok": True,
        "repo_id": repo_id,
        "local_dir": str(dest_dir),
        "num_episodes": int(meta.get("num_episodes", 0)),
        "total_frames": int(meta.get("total_frames", 0)),
    }


def _build_online_buffer_card(repo_id: str, summary: dict[str, Any]) -> str:
    return (
        f"---\n"
        f"tags:\n"
        f"  - robotics\n"
        f"  - cover_real\n"
        f"  - online-rl-buffer\n"
        f"  - agilex-piper\n"
        f"---\n\n"
        f"# {repo_id}\n\n"
        f"Online RL episodic buffer recorded on Server PC (`cover_real`).\n\n"
        f"- **Online Episodes:** `{summary['num_episodes']}`\n"
        f"- **Online Successes:** `{summary['num_successes']}`\n"
        f"- **Total Online Steps:** `{summary['total_steps']}`\n"
    )


def upload_online_buffer_to_hub(
    work_dir: str | Path,
    repo_id: str,
    *,
    token: str | None = None,
    private: bool = False,
    commit_message: str | None = None,
    api: Any | None = None,
) -> dict[str, Any]:
    """Upload Server PC's persisted online RL episodes (`work_dir/online_episodes/online_ep_*.npz`) to HF Hub."""
    import numpy as np

    wdir = Path(work_dir)
    ep_dir = wdir / "online_episodes"
    ep_files = sorted(ep_dir.glob("online_ep_*.npz"))
    if not ep_files:
        raise FileNotFoundError(f"No online RL episodes found under {ep_dir}")

    total_steps = 0
    num_successes = 0
    for f in ep_files:
        with np.load(f, allow_pickle=False) as data:
            total_steps += int(data["action"].shape[0])
            if "success" in data and bool(data["success"].item()):
                num_successes += 1

    summary = {
        "num_episodes": len(ep_files),
        "num_successes": num_successes,
        "total_steps": total_steps,
    }
    (ep_dir / "online_meta.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (ep_dir / "README.md").write_text(_build_online_buffer_card(repo_id, summary), encoding="utf-8")

    if api is None:
        from huggingface_hub import HfApi

        api = HfApi(token=token)

    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
    msg = commit_message or f"Upload cover_real online RL buffer ({len(ep_files)} episodes, {total_steps} steps)"
    api.upload_folder(
        folder_path=str(ep_dir),
        repo_id=repo_id,
        repo_type="dataset",
        commit_message=msg,
    )
    return {
        "ok": True,
        "repo_id": repo_id,
        "url": f"https://huggingface.co/datasets/{repo_id}",
        **summary,
    }
