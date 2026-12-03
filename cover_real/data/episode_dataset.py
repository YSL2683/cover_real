from __future__ import annotations

import bisect
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from cover_real.constants import IMAGE_SIZE, MAIN_CAM_KEY, STATE_KEY, WRIST_CAM_KEY

IMAGENET_STATS = {
    "mean": [[[0.485]], [[0.456]], [[0.406]]],
    "std": [[[0.229]], [[0.224]], [[0.225]]],
    "min": [[[0.0]], [[0.0]], [[0.0]]],
    "max": [[[1.0]], [[1.0]], [[1.0]]],
}


def _ensure_chw_uint8(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img, dtype=np.uint8)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D image array, got shape={arr.shape}")
    if arr.shape[0] == 3 and arr.shape[1:] == IMAGE_SIZE:
        return arr
    if arr.shape[2] == 3 and arr.shape[:2] == IMAGE_SIZE:
        return np.transpose(arr, (2, 0, 1)).copy()
    raise ValueError(f"Expected image shape (3, {IMAGE_SIZE[0]}, {IMAGE_SIZE[1]}) or HWC, got {arr.shape}")


def rebuild_dataset_metadata(
    root_dir: str | Path,
    *,
    robot_type: str | None = None,
    fps: float | None = None,
    state_dim: int | None = None,
    action_dim: int | None = None,
) -> dict | None:
    """Rebuild dataset meta.json from remaining episode_*.npz files, or remove it if none remain."""
    root = Path(root_dir)
    meta_path = root / "meta.json"
    ep_files = sorted(root.glob("episode_*.npz"))
    if not ep_files:
        if meta_path.exists():
            meta_path.unlink()
        return None

    existing_meta: dict = {}
    if meta_path.exists():
        try:
            loaded = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing_meta = loaded
        except Exception:
            existing_meta = {}

    all_states = []
    all_actions = []
    ep_lengths = []
    for f in ep_files:
        with np.load(f, allow_pickle=False) as data:
            st = data["state"].astype(np.float32)
            ac = data["action"].astype(np.float32)
            all_states.append(st)
            all_actions.append(ac)
            ep_lengths.append(int(st.shape[0]))

    cat_states = np.concatenate(all_states, axis=0)
    cat_actions = np.concatenate(all_actions, axis=0)

    def _vec_stats(arr: np.ndarray) -> dict[str, list[float]]:
        return {
            "min": arr.min(axis=0).tolist(),
            "max": arr.max(axis=0).tolist(),
            "mean": arr.mean(axis=0).tolist(),
            "std": np.maximum(arr.std(axis=0), 1e-6).tolist(),
        }

    eff_robot_type = str(robot_type if robot_type is not None else existing_meta.get("robot_type", "piper"))
    eff_fps = float(fps if fps is not None else existing_meta.get("fps", 20.0))
    eff_state_dim = int(state_dim if state_dim is not None else cat_states.shape[1])
    eff_action_dim = int(action_dim if action_dim is not None else cat_actions.shape[1])

    meta = {
        "robot_type": eff_robot_type,
        "fps": eff_fps,
        "state_dim": eff_state_dim,
        "action_dim": eff_action_dim,
        "image_shape": [3, IMAGE_SIZE[0], IMAGE_SIZE[1]],
        "num_episodes": len(ep_files),
        "total_frames": int(sum(ep_lengths)),
        "episode_lengths": ep_lengths,
        "stats": {
            STATE_KEY: _vec_stats(cat_states),
            "action": _vec_stats(cat_actions),
            MAIN_CAM_KEY: IMAGENET_STATS,
            WRIST_CAM_KEY: IMAGENET_STATS,
        },
    }
    tmp_meta = root / "meta.json.tmp"
    with open(tmp_meta, "w", encoding="utf-8") as fp:
        json.dump(meta, fp, indent=2)
    tmp_meta.replace(meta_path)
    return meta


class EpisodeRecorder:
    """Records real-robot demonstration episodes to disk as .npz files + meta.json."""

    def __init__(
        self,
        root_dir: str | Path,
        robot_type: str,
        fps: float,
        state_dim: int,
        action_dim: int,
    ):
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.robot_type = robot_type
        self.fps = float(fps)
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self._buffer: list[dict[str, np.ndarray]] = []
        self._existing_files = sorted(self.root_dir.glob("episode_*.npz"))

    @property
    def num_saved_episodes(self) -> int:
        return len(sorted(self.root_dir.glob("episode_*.npz")))

    @property
    def current_length(self) -> int:
        return len(self._buffer)

    def add_step(
        self,
        *,
        state: np.ndarray,
        main_img: np.ndarray,
        wrist_img: np.ndarray,
        action: np.ndarray,
    ) -> None:
        st = np.asarray(state, dtype=np.float32).reshape(self.state_dim)
        ac = np.asarray(action, dtype=np.float32).reshape(self.action_dim)
        m_img = _ensure_chw_uint8(main_img)
        w_img = _ensure_chw_uint8(wrist_img)
        self._buffer.append(
            {
                "state": st.copy(),
                "action": ac.copy(),
                "main_img": m_img.copy(),
                "wrist_img": w_img.copy(),
            }
        )

    def discard_episode(self) -> None:
        self._buffer.clear()

    def delete_last_episode(self) -> int | None:
        """Delete the most recently saved episode_*.npz and update meta.json."""
        ep_files = sorted(self.root_dir.glob("episode_*.npz"))
        if not ep_files:
            return None
        last_file = ep_files[-1]
        try:
            deleted_idx = int(last_file.stem.split("_")[-1])
        except ValueError:
            deleted_idx = len(ep_files) - 1
        last_file.unlink()
        remaining = sorted(self.root_dir.glob("episode_*.npz"))
        if remaining:
            self._rebuild_metadata()
        else:
            meta_path = self.root_dir / "meta.json"
            if meta_path.exists():
                meta_path.unlink()
        return deleted_idx

    def save_episode(self) -> int:
        if len(self._buffer) < 2:
            raise ValueError("Episode must contain at least 2 steps to save.")
        ep_idx = self.num_saved_episodes
        ep_path = self.root_dir / f"episode_{ep_idx:04d}.npz"
        states = np.stack([x["state"] for x in self._buffer], axis=0)
        actions = np.stack([x["action"] for x in self._buffer], axis=0)
        main_imgs = np.stack([x["main_img"] for x in self._buffer], axis=0)
        wrist_imgs = np.stack([x["wrist_img"] for x in self._buffer], axis=0)

        np.savez_compressed(
            ep_path,
            state=states,
            action=actions,
            main_img=main_imgs,
            wrist_img=wrist_imgs,
        )
        self._buffer.clear()
        self._rebuild_metadata()
        return ep_idx

    def _rebuild_metadata(self) -> None:
        rebuild_dataset_metadata(
            self.root_dir,
            robot_type=self.robot_type,
            fps=self.fps,
            state_dim=self.state_dim,
            action_dim=self.action_dim,
        )


class EpisodeDataset(Dataset):
    """Unified in-memory dataset supporting BC chunked training, E2C, and RL offline buffer."""

    def __init__(
        self,
        root_dir: str | Path,
        n_obs_steps: int = 1,
        action_horizon: int = 1,
        num_episodes: int | None = None,
        squeeze_single_obs: bool = False,
        image_transforms: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ):
        super().__init__()
        self.root_dir = Path(root_dir)
        meta_path = self.root_dir / "meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Dataset metadata not found at {meta_path}")
        with open(meta_path) as fp:
            self.meta = json.load(fp)

        self.n_obs_steps = int(n_obs_steps)
        self.action_horizon = int(action_horizon)
        self.squeeze_single_obs = bool(squeeze_single_obs)
        self.image_transforms = image_transforms

        ep_files = sorted(self.root_dir.glob("episode_*.npz"))
        if num_episodes is not None:
            ep_files = ep_files[:num_episodes]
        if not ep_files:
            raise ValueError(f"No episode_*.npz files found in {self.root_dir}")

        self.episodes: list[dict[str, np.ndarray]] = []
        self._cum_lengths: list[int] = []
        running = 0
        for f in ep_files:
            with np.load(f) as data:
                ep = {
                    "state": data["state"].astype(np.float32),
                    "action": data["action"].astype(np.float32),
                    "main_img": data["main_img"].astype(np.uint8),
                    "wrist_img": data["wrist_img"].astype(np.uint8),
                }
            self.episodes.append(ep)
            running += int(ep["state"].shape[0])
            self._cum_lengths.append(running)

    @property
    def stats(self) -> dict:
        return self.meta["stats"]

    @property
    def state_dim(self) -> int:
        return int(self.meta["state_dim"])

    @property
    def action_dim(self) -> int:
        return int(self.meta["action_dim"])

    @property
    def fps(self) -> float:
        return float(self.meta["fps"])

    @property
    def robot_type(self) -> str:
        return str(self.meta["robot_type"])

    @property
    def num_episodes(self) -> int:
        return len(self.episodes)

    def __len__(self) -> int:
        return self._cum_lengths[-1]

    def iter_episodes(self) -> list[dict[str, np.ndarray]]:
        return self.episodes

    def _locate(self, global_idx: int) -> tuple[int, int]:
        if global_idx < 0 or global_idx >= len(self):
            raise IndexError(global_idx)
        ep_idx = bisect.bisect_right(self._cum_lengths, global_idx)
        ep_start = 0 if ep_idx == 0 else self._cum_lengths[ep_idx - 1]
        return ep_idx, global_idx - ep_start

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        ep_idx, t = self._locate(idx)
        ep = self.episodes[ep_idx]
        ep_len = ep["state"].shape[0]

        obs_deltas = range(1 - self.n_obs_steps, 1)
        obs_indices = [min(max(t + d, 0), ep_len - 1) for d in obs_deltas]

        act_deltas = range(1 - self.n_obs_steps, 1 - self.n_obs_steps + self.action_horizon)
        raw_act_indices = [t + d for d in act_deltas]
        act_indices = [min(max(k, 0), ep_len - 1) for k in raw_act_indices]
        act_is_pad = [(k < 0) or (k >= ep_len) for k in raw_act_indices]

        state_t = torch.from_numpy(ep["state"][obs_indices])
        main_t = torch.from_numpy(ep["main_img"][obs_indices]).float() / 255.0
        wrist_t = torch.from_numpy(ep["wrist_img"][obs_indices]).float() / 255.0
        if self.image_transforms is not None:
            main_t = self.image_transforms(main_t)
            wrist_t = self.image_transforms(wrist_t)
        action_t = torch.from_numpy(ep["action"][act_indices])
        pad_t = torch.tensor(act_is_pad, dtype=torch.bool)

        if self.squeeze_single_obs and self.n_obs_steps == 1:
            state_t = state_t.squeeze(0)
            main_t = main_t.squeeze(0)
            wrist_t = wrist_t.squeeze(0)

        return {
            STATE_KEY: state_t,
            MAIN_CAM_KEY: main_t,
            WRIST_CAM_KEY: wrist_t,
            "action": action_t,
            "action_is_pad": pad_t,
            "episode_index": torch.tensor(ep_idx, dtype=torch.long),
        }
