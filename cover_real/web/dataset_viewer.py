from __future__ import annotations

import json
import os
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from cover_real.data.episode_dataset import rebuild_dataset_metadata


def _renumber_files(files: list[Path], fmt: str) -> bool:
    """Contiguously renumber sorted episode files using two-phase temp renames."""
    if not files:
        return False
    if not any(f.name != fmt.format(i) for i, f in enumerate(files)):
        return False
    parent = files[0].parent
    tmps: list[tuple[Path, Path]] = []
    for i, src in enumerate(files):
        tmp = parent / f".tmp_renum_{i:05d}.npz"
        src.rename(tmp)
        tmps.append((tmp, parent / fmt.format(i)))
    for tmp, dst in tmps:
        tmp.rename(dst)
    return True


def _normalize_video_hwc(arr: np.ndarray) -> np.ndarray:
    """Convert stored episode video array from (T, 3, H, W) or (T, H, W, 3) uint8 into (T, H, W, 3)."""
    a = np.asarray(arr, dtype=np.uint8)
    if a.ndim != 4:
        raise ValueError(f"Expected 4D image sequence, got shape={a.shape}")
    if a.shape[1] == 3 and a.shape[3] != 3:
        return np.transpose(a, (0, 2, 3, 1)).copy()
    if a.shape[3] == 3:
        return np.ascontiguousarray(a)
    raise ValueError(f"Unsupported image sequence shape={a.shape}")


class DatasetViewerService:
    """Service for inspecting and managing recorded offline and online .npz episode datasets."""

    def __init__(
        self,
        repo_root: str | Path,
        default_fps: float = 20.0,
        max_cached_episodes: int = 2,
    ):
        self.repo_root = Path(repo_root)
        self.default_fps = float(default_fps)
        self._max_cached = max(1, int(max_cached_episodes))
        self._lock = threading.Lock()
        self._cache: OrderedDict[tuple[str, int, int], dict[str, Any]] = OrderedDict()

    def _rel_path(self, p: Path) -> str:
        try:
            return str(p.relative_to(self.repo_root))
        except ValueError:
            return str(p)

    def resolve_dataset_dir(self, raw: str | None) -> Path:
        s = (raw or "").strip()
        if not s:
            return self.repo_root / "data"
        p = Path(s).expanduser()
        if p.is_absolute():
            return p
        if "/" not in s and "\\" not in s:
            return self.repo_root / "data" / s
        return self.repo_root / p

    @staticmethod
    def _validate_episode_name(filename: str) -> str:
        name = (filename or "").strip()
        if not name or "/" in name or "\\" in name or ".." in name or not name.endswith(".npz"):
            raise ValueError(f"Invalid episode filename: {filename!r}")
        return name

    def _read_meta(self, ds_dir: Path) -> dict[str, Any]:
        meta_path = ds_dir / "meta.json"
        if not meta_path.exists():
            return {}
        try:
            data = json.loads(meta_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def list_datasets(
        self,
        preferred_dir: str | None = None,
        default_task: str = "piper_task",
    ) -> dict[str, Any]:
        seen: dict[str, dict[str, Any]] = {}

        def _register_dir(ds_dir: Path) -> None:
            if not ds_dir.is_dir():
                return
            rel = self._rel_path(ds_dir)
            if rel in seen:
                return
            meta = self._read_meta(ds_dir)
            if meta:
                num_ep = int(meta.get("num_episodes", 0))
                total_frames = int(meta.get("total_frames", 0))
                fps = float(meta.get("fps", self.default_fps))
            else:
                ep_files = list(ds_dir.glob("episode_*.npz"))
                if not ep_files:
                    ep_files = list(ds_dir.glob("online_ep_*.npz"))
                num_ep = len(ep_files)
                total_frames = 0
                fps = self.default_fps
            seen[rel] = {
                "path": rel,
                "num_episodes": num_ep,
                "total_frames": total_frames,
                "fps": fps,
            }

        data_root = self.repo_root / "data"
        if data_root.is_dir():
            for child in sorted(data_root.iterdir()):
                if child.is_dir():
                    _register_dir(child)
            for root_str, dirnames, filenames in os.walk(data_root):
                dirnames.sort()
                root_path = Path(root_str)
                if root_path == data_root:
                    if "meta.json" in filenames or any(
                        f.startswith("episode_") and f.endswith(".npz") for f in filenames
                    ):
                        _register_dir(root_path)
                    continue
                if "meta.json" in filenames or any(
                    f.startswith("episode_") and f.endswith(".npz") for f in filenames
                ):
                    _register_dir(root_path)

        outputs_root = self.repo_root / "outputs"
        if outputs_root.is_dir():
            for online_dir in sorted(outputs_root.glob("*/online_episodes")):
                if online_dir.is_dir() and any(online_dir.glob("online_ep_*.npz")):
                    _register_dir(online_dir)

        datasets = [seen[k] for k in sorted(seen.keys())]

        task_default = f"data/{default_task}"
        pref_norm = self._rel_path(self.resolve_dataset_dir(preferred_dir)) if preferred_dir else None
        if pref_norm and pref_norm in seen and seen[pref_norm]["num_episodes"] > 0:
            default_dir = pref_norm
        elif task_default in seen and seen[task_default]["num_episodes"] > 0:
            default_dir = task_default
        else:
            non_empty = [d["path"] for d in datasets if d["num_episodes"] > 0]
            default_dir = non_empty[0] if non_empty else (pref_norm or task_default)

        return {
            "ok": True,
            "datasets": datasets,
            "default_dir": default_dir,
        }

    def list_episodes(self, dataset_dir: str) -> tuple[int, dict[str, Any]]:
        ds_dir = self.resolve_dataset_dir(dataset_dir)
        if not ds_dir.is_dir():
            return 404, {"ok": False, "error": f"Dataset directory not found: {dataset_dir}"}

        ep_files = sorted(ds_dir.glob("episode_*.npz"))
        if not ep_files:
            ep_files = sorted(ds_dir.glob("online_ep_*.npz"))

        meta = self._read_meta(ds_dir)
        fps = float(meta.get("fps", self.default_fps))
        robot_type = str(meta.get("robot_type", "piper"))
        ep_lengths = [int(x) for x in meta.get("episode_lengths", [])]

        episodes: list[dict[str, Any]] = []
        for idx, f in enumerate(ep_files):
            try:
                size_mb = round(f.stat().st_size / (1024 * 1024), 2)
            except OSError:
                size_mb = 0.0
            steps = ep_lengths[idx] if idx < len(ep_lengths) else None
            duration_s = round(steps / fps, 2) if (steps is not None and fps > 0) else None
            episodes.append(
                {
                    "index": idx,
                    "filename": f.name,
                    "steps": steps,
                    "duration_s": duration_s,
                    "size_mb": size_mb,
                }
            )

        total_frames = int(sum(ep_lengths)) if ep_lengths else 0
        return 200, {
            "ok": True,
            "dataset_dir": str(ds_dir),
            "dataset_dir_rel": self._rel_path(ds_dir),
            "fps": fps,
            "robot_type": robot_type,
            "num_episodes": len(episodes),
            "total_frames": total_frames,
            "episodes": episodes,
        }

    def _load_episode_cached(
        self, dataset_dir: str, episode: str
    ) -> tuple[int, dict[str, Any] | None, str | None]:
        try:
            ep_name = self._validate_episode_name(episode)
        except ValueError as e:
            return 400, None, str(e)

        ds_dir = self.resolve_dataset_dir(dataset_dir)
        if not ds_dir.is_dir():
            return 404, None, f"Dataset directory not found: {dataset_dir}"

        ep_path = ds_dir / ep_name
        try:
            ds_resolved = ds_dir.resolve()
            ep_resolved = ep_path.resolve()
        except OSError as e:
            return 404, None, str(e)

        if ep_resolved.parent != ds_resolved or not ep_resolved.is_file():
            return 404, None, f"Episode file not found: {ep_name}"

        st = ep_resolved.stat()
        cache_key = (str(ep_resolved), int(st.st_mtime_ns), int(st.st_size))

        with self._lock:
            cached = self._cache.get(cache_key)
            if cached is not None:
                self._cache.move_to_end(cache_key)
                return 200, cached, None

            try:
                with np.load(ep_resolved, allow_pickle=False) as z:
                    if "state" in z:
                        states = np.asarray(z["state"], dtype=np.float32)
                    elif "states" in z:
                        states = np.asarray(z["states"], dtype=np.float32)
                    else:
                        return 400, None, f"Missing 'state' or 'states' array in {ep_name}"

                    actions = np.asarray(z["action"], dtype=np.float32) if "action" in z else None

                    main_imgs = None
                    if "main_img" in z:
                        main_imgs = _normalize_video_hwc(z["main_img"])
                    elif "frames_main_u8" in z:
                        main_imgs = _normalize_video_hwc(z["frames_main_u8"])

                    wrist_imgs = None
                    if "wrist_img" in z:
                        wrist_imgs = _normalize_video_hwc(z["wrist_img"])
                    elif "frames_wrist_u8" in z:
                        wrist_imgs = _normalize_video_hwc(z["frames_wrist_u8"])
            except Exception as e:
                return 400, None, f"Failed to read {ep_name}: {e}"

            if states.ndim != 2:
                return 400, None, f"Expected 2D state array, got shape={states.shape}"
            if actions is not None and actions.ndim != 2:
                return 400, None, f"Expected 2D action array, got shape={actions.shape}"

            lengths = [len(states)]
            if actions is not None and len(actions) > 0:
                lengths.append(len(actions))
            if main_imgs is not None:
                lengths.append(len(main_imgs))
            if wrist_imgs is not None:
                lengths.append(len(wrist_imgs))
            num_steps = min(lengths)

            states_slice = states[:num_steps]
            actions_slice = actions[:num_steps] if (actions is not None and len(actions) > 0) else None
            main_slice = main_imgs[:num_steps] if main_imgs is not None else None
            wrist_slice = wrist_imgs[:num_steps] if wrist_imgs is not None else None

            state_dim = int(states_slice.shape[1]) if states_slice.ndim == 2 else 0
            action_dim = int(actions_slice.shape[1]) if actions_slice is not None else 0
            joint_labels = (
                ["J1", "J2", "J3", "J4", "J5", "J6", "Grip"]
                if state_dim == 7
                else [f"D{i}" for i in range(state_dim)]
            )

            meta = self._read_meta(ds_dir)
            fps = float(meta.get("fps", self.default_fps))

            payload = {
                "ok": True,
                "dataset_dir": str(ds_dir),
                "dataset_dir_rel": self._rel_path(ds_dir),
                "episode": ep_name,
                "fps": fps,
                "num_steps": int(num_steps),
                "state_dim": state_dim,
                "action_dim": action_dim,
                "joint_labels": joint_labels,
                "has_main": main_slice is not None,
                "has_wrist": wrist_slice is not None,
                "has_actions": actions_slice is not None,
                "states": np.round(states_slice.astype(np.float64), 3).tolist(),
                "actions": (
                    np.round(actions_slice.astype(np.float64), 3).tolist()
                    if actions_slice is not None
                    else None
                ),
            }
            entry = {
                "payload": payload,
                "main_imgs": main_slice,
                "wrist_imgs": wrist_slice,
                "jpeg_cache": {},
            }
            self._cache[cache_key] = entry
            self._cache.move_to_end(cache_key)
            while len(self._cache) > self._max_cached:
                self._cache.popitem(last=False)
            return 200, entry, None

    def get_episode_data(self, dataset_dir: str, episode: str) -> tuple[int, dict[str, Any]]:
        code, entry, err = self._load_episode_cached(dataset_dir, episode)
        if code != 200 or entry is None:
            return code, {"ok": False, "error": err or "Failed to load episode"}
        return 200, entry["payload"]

    def get_frame_jpeg(
        self,
        dataset_dir: str,
        episode: str,
        cam: str,
        step: int,
        quality: int = 88,
    ) -> tuple[int, bytes | None, str | None]:
        if cam not in ("main", "wrist"):
            return 400, None, f"Invalid camera {cam!r}; expected 'main' or 'wrist'"

        code, entry, err = self._load_episode_cached(dataset_dir, episode)
        if code != 200 or entry is None:
            return code, None, err

        num_steps = int(entry["payload"]["num_steps"])
        if step < 0 or step >= num_steps:
            return 400, None, f"Step {step} out of range [0, {max(0, num_steps - 1)}]"

        imgs = entry["main_imgs"] if cam == "main" else entry["wrist_imgs"]
        if imgs is None:
            return 404, None, f"Camera '{cam}' not present in episode"

        cache_key = (cam, int(step))
        with self._lock:
            jpg = entry["jpeg_cache"].get(cache_key)
        if jpg is None:
            bgr = cv2.cvtColor(imgs[int(step)], cv2.COLOR_RGB2BGR)
            ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
            if not ok:
                return 500, None, "JPEG encoding failed"
            jpg = buf.tobytes()
            with self._lock:
                entry["jpeg_cache"][cache_key] = jpg
        return 200, jpg, None

    def delete_episodes(
        self,
        dataset_dir: str,
        episodes: list[str],
    ) -> tuple[int, dict[str, Any]]:
        """Delete selected episodes, contiguously renumber remaining files, rebuild meta.json, and clear cache."""
        if not isinstance(episodes, list) or len(episodes) == 0:
            return 400, {"ok": False, "error": "삭제할 에피소드를 1개 이상 선택하세요."}

        targets: list[str] = []
        seen_names: set[str] = set()
        for raw_name in episodes:
            if not isinstance(raw_name, str):
                return 400, {"ok": False, "error": f"Invalid episode name type: {type(raw_name).__name__}"}
            try:
                ep_name = self._validate_episode_name(raw_name)
            except ValueError as e:
                return 400, {"ok": False, "error": str(e)}
            if ep_name not in seen_names:
                seen_names.add(ep_name)
                targets.append(ep_name)

        ds_dir = self.resolve_dataset_dir(dataset_dir)
        if not ds_dir.is_dir():
            return 404, {"ok": False, "error": f"Dataset directory not found: {dataset_dir}"}

        ds_resolved = ds_dir.resolve()
        target_paths: list[Path] = []
        for ep_name in targets:
            ep_path = ds_dir / ep_name
            try:
                ep_resolved = ep_path.resolve()
            except OSError as e:
                return 404, {"ok": False, "error": str(e)}
            if ep_resolved.parent != ds_resolved or not ep_resolved.is_file():
                return 404, {"ok": False, "error": f"Episode file not found: {ep_name}"}
            target_paths.append(ep_resolved)

        existing_meta = self._read_meta(ds_dir)
        is_online_only = all(n.startswith("online_ep_") for n in targets) and not (ds_dir / "meta.json").exists()

        with self._lock:
            for ep_resolved in target_paths:
                ep_resolved.unlink()

            if is_online_only:
                remaining = sorted(ds_dir.glob("online_ep_*.npz"))
                renumbered = _renumber_files(remaining, "online_ep_{:05d}.npz")
            else:
                remaining = sorted(ds_dir.glob("episode_*.npz"))
                renumbered = _renumber_files(remaining, "episode_{:04d}.npz")
                rebuild_dataset_metadata(ds_dir, fps=None if existing_meta else self.default_fps)

            stale_keys = [k for k in self._cache if Path(k[0]).parent == ds_resolved]
            for k in stale_keys:
                self._cache.pop(k, None)

        _, list_res = self.list_episodes(dataset_dir)
        return 200, {
            "ok": True,
            "dataset_dir": list_res.get("dataset_dir", str(ds_dir)),
            "dataset_dir_rel": list_res.get("dataset_dir_rel", self._rel_path(ds_dir)),
            "deleted": targets,
            "deleted_count": len(targets),
            "renumbered": renumbered,
            "num_episodes": list_res.get("num_episodes", 0),
            "total_frames": list_res.get("total_frames", 0),
            "episodes": list_res.get("episodes", []),
        }
