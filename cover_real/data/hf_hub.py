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
