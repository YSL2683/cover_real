from __future__ import annotations

import json
import re
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

from cover_real.config_loader import load_yaml_config
from cover_real.data.hf_hub import download_dataset_from_hub, upload_dataset_to_hub, upload_online_buffer_to_hub
from cover_real.lane import resolve_e2c_weights_dir
from cover_real.rl.config import VALID_PROGRESSIVE_GRANULARITIES, VALID_WARMUP_MODES
from cover_real.runtime.ipc import EpisodeClient
from cover_real.runtime.wandb_utils import resolve_wandb_settings

_BC_LOG_RE = re.compile(r"\[BC\]\s+step=(\d+)/(\d+)\s+loss=([0-9eE.+\-]+)")
_E2C_LOG_RE = re.compile(r"\[E2C\]\s+epoch=(\d+)/(\d+)\s+mode=(\w+)\s+mse=([0-9eE.+\-]+)")


class ComputeJobManager:
    """Server-PC / Standalone job manager for HF Hub download, LaNE, Diffusion BC, and RL Learner."""

    def __init__(
        self,
        *,
        repo_root: str | Path,
        config_path: str | Path,
        cfg: dict[str, Any],
        device: str = "cpu",
    ):
        self.repo_root = Path(repo_root)
        self.config_path = Path(config_path)
        self.cfg = cfg
        self.device = device
        self.task_name = str(cfg.get("task_name", "piper_task"))

        self._lock = threading.Lock()
        self._active_job: dict[str, Any] | None = None
        self._last_completed_job: dict[str, Any] | None = None
        self._hf_status: dict[str, Any] = {"state": "idle", "message": "", "error": None}
        self._learner_proc: subprocess.Popen | None = None
        self._learner_logs: deque[str] = deque(maxlen=120)
        self._learner_thread: threading.Thread | None = None
        self._active_work_dir: Path = self.work_dir

        ipc_cfg = cfg.get("ipc", {})
        self._ipc_port = int(ipc_cfg.get("port", 6120))
        self._zmq_lock = threading.Lock()
        self._zmq_client: EpisodeClient | None = None
        self._zmq_target: tuple[str, int] | None = None

    @property
    def dataset_dir(self) -> Path:
        return self.repo_root / "data" / self.task_name

    @property
    def checkpoints_dir(self) -> Path:
        return self.repo_root / "checkpoints" / self.task_name

    @property
    def work_dir(self) -> Path:
        return self.repo_root / "outputs" / self.task_name

    def _resolve_path(self, raw: str | None, default: Path) -> Path:
        if raw is None or not str(raw).strip():
            return default
        p = Path(str(raw).strip()).expanduser()
        return p if p.is_absolute() else (self.repo_root / p)

    def _resolve_config_path(self, raw: str | None) -> Path:
        if raw is None or not str(raw).strip():
            return self.config_path
        p = Path(str(raw).strip()).expanduser()
        return p if p.is_absolute() else (self.repo_root / p)

    def _resolve_bc_output(self, raw: str | None, ds_name: str) -> Path:
        default_file = self.repo_root / "checkpoints" / ds_name / "base" / "bc_policy.pt"
        if raw is None or not str(raw).strip():
            return default_file
        p = self._resolve_path(raw, default_file)
        return p if p.suffix == ".pt" else (p / "bc_policy.pt")

    def _load_effective_cfg(self, cfg_path: Path) -> dict[str, Any]:
        try:
            if cfg_path.resolve() == self.config_path.resolve():
                return self.cfg
        except OSError:
            pass
        return load_yaml_config(cfg_path)

    def _wandb_cli_args(
        self,
        cfg_dict: dict[str, Any],
        stage: str,
        *,
        wandb_project: str | None = None,
        wandb_name: str | None = None,
        wandb_enable: bool | None = None,
    ) -> list[str]:
        settings = resolve_wandb_settings(
            cfg_dict,
            stage,
            project=wandb_project,
            name=wandb_name,
            disabled=(wandb_enable is False),
        )
        if not settings["enabled"]:
            return ["--no-wandb"]
        args = ["--wandb-project", str(settings["project"])]
        if settings["name"]:
            args.extend(["--wandb-name", str(settings["name"])])
        return args

    def _rel_path(self, p: Path) -> str:
        try:
            return str(p.relative_to(self.repo_root))
        except ValueError:
            return str(p)

    def set_config(self, config_path: str) -> dict[str, Any]:
        cfg_path = self._resolve_config_path(config_path)
        if not cfg_path.is_file():
            return {"ok": False, "error": f"Config file not found at {cfg_path}"}
        try:
            new_cfg = load_yaml_config(cfg_path)
        except Exception as e:
            return {"ok": False, "error": f"Failed to load config {cfg_path}: {e}"}
        with self._lock:
            self.config_path = cfg_path
            self.cfg = new_cfg
            self.task_name = str(new_cfg.get("task_name", self.task_name))
            self._ipc_port = int(new_cfg.get("ipc", {}).get("port", self._ipc_port))
        return {
            "ok": True,
            "config_path": self._rel_path(cfg_path),
            "task_name": self.task_name,
            "config": {
                "bc": new_cfg.get("bc", {}),
                "e2c": new_cfg.get("e2c", {}),
                "algo": new_cfg.get("algo", {}),
                "ipc": new_cfg.get("ipc", {}),
                "safety": new_cfg.get("safety", {}),
                "wandb": new_cfg.get("wandb", {}),
            },
        }

    def _scan_available_artifacts(self) -> dict[str, Any]:
        configs: set[str] = set()
        cfg_root = self.repo_root / "configs"
        if cfg_root.exists():
            for p in list(cfg_root.glob("*.yaml")) + list(cfg_root.glob("*.yml")):
                if p.is_file():
                    configs.add(self._rel_path(p))
        if self.config_path.exists():
            configs.add(self._rel_path(self.config_path))

        datasets: list[dict[str, Any]] = []
        data_root = self.repo_root / "data"
        if data_root.exists():
            for meta_p in sorted(data_root.rglob("meta.json")):
                ds_dir = meta_p.parent
                item: dict[str, Any] = {"path": self._rel_path(ds_dir)}
                try:
                    meta = json.loads(meta_p.read_text(encoding="utf-8"))
                    item["num_episodes"] = int(meta.get("num_episodes", 0))
                    item["total_frames"] = int(meta.get("total_frames", 0))
                except Exception:
                    item["num_episodes"] = 0
                    item["total_frames"] = 0
                datasets.append(item)

        bc_ckpts: list[str] = []
        bc_save_dirs: set[str] = set()
        e2c_dirs: set[str] = set()
        ckpt_root = self.repo_root / "checkpoints"
        if ckpt_root.exists():
            for pt in sorted(ckpt_root.rglob("*.pt")):
                if pt.stem.endswith("_train_state"):
                    continue
                if pt.name.startswith("e2c_"):
                    e2c_dirs.add(self._rel_path(pt.parent))
                else:
                    bc_ckpts.append(self._rel_path(pt))
                    bc_save_dirs.add(self._rel_path(pt.parent))

        for d in datasets:
            ds_name = Path(d["path"]).name
            e2c_dirs.add(f"checkpoints/{ds_name}/e2c")
            bc_save_dirs.add(f"checkpoints/{ds_name}/base")

        work_dirs: list[str] = []
        out_root = self.repo_root / "outputs"
        if out_root.exists():
            for child in sorted(out_root.iterdir()):
                if child.is_dir():
                    work_dirs.append(self._rel_path(child))

        base_ckpt = self.checkpoints_dir / "base" / "bc_policy.pt"
        legacy_ckpt = self.checkpoints_dir / "bc_policy.pt"
        default_bc_ckpt = legacy_ckpt if (not base_ckpt.exists() and legacy_ckpt.exists()) else base_ckpt

        return {
            "available_configs": sorted(configs),
            "available_datasets": datasets,
            "available_bc_dirs": sorted(bc_save_dirs),
            "available_bc_ckpts": bc_ckpts,
            "available_e2c_dirs": sorted(e2c_dirs),
            "available_work_dirs": work_dirs,
            "defaults": {
                "config_path": self._rel_path(self.config_path),
                "dataset_dir": self._rel_path(self.dataset_dir),
                "e2c_dir": self._rel_path(self.checkpoints_dir / "e2c"),
                "bc_save_dir": self._rel_path(self.checkpoints_dir / "base"),
                "bc_ckpt": self._rel_path(default_bc_ckpt),
                "work_dir": self._rel_path(self.work_dir),
            },
        }

    def _get_zmq_client(self, host: str = "127.0.0.1", port: int | None = None) -> EpisodeClient:
        target_port = int(port if port is not None else self._ipc_port)
        with self._zmq_lock:
            if self._zmq_client is None or self._zmq_target != (host, target_port):
                if self._zmq_client is not None:
                    self._zmq_client.close()
                self._zmq_client = EpisodeClient(host=host, port=target_port)
                self._zmq_target = (host, target_port)
            return self._zmq_client

    def get_artifacts_info(self) -> dict[str, Any]:
        meta_path = self.dataset_dir / "meta.json"
        ds_info: dict[str, Any] = {"exists": meta_path.exists(), "path": str(self.dataset_dir)}
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                ds_info.update(
                    {
                        "num_episodes": int(meta.get("num_episodes", 0)),
                        "total_frames": int(meta.get("total_frames", 0)),
                        "fps": float(meta.get("fps", 30.0)),
                        "state_dim": int(meta.get("state_dim", 7)),
                        "action_dim": int(meta.get("action_dim", 7)),
                    }
                )
            except Exception as e:
                ds_info["error"] = str(e)

        e2c_dir = self.checkpoints_dir / "e2c"
        e2c_decoupled_dir = resolve_e2c_weights_dir(e2c_dir, mode="decoupled")
        e2c_unified_dir = resolve_e2c_weights_dir(e2c_dir, mode="unified")
        bc_ckpt = self.checkpoints_dir / "base" / "bc_policy.pt"
        legacy_bc_ckpt = self.checkpoints_dir / "bc_policy.pt"
        best_actor = self.work_dir / "checkpoints" / "best_actor.pt"
        latest_agent = self.work_dir / "checkpoints" / "agent_latest.pt"
        info: dict[str, Any] = {
            "dataset": ds_info,
            "e2c_decoupled_ready": e2c_decoupled_dir is not None,
            "e2c_unified_ready": e2c_unified_dir is not None,
            "bc_ready": bc_ckpt.exists() or legacy_bc_ckpt.exists(),
            "best_actor_ready": best_actor.exists(),
            "resume_ready": latest_agent.exists() or any((self.work_dir / "online_episodes").glob("online_ep_*.npz")),
        }
        info.update(self._scan_available_artifacts())
        return info

    def hf_download(self, repo_id: str, *, token: str | None = None, revision: str | None = None) -> dict[str, Any]:
        if not repo_id:
            return {"ok": False, "error": "repo_id is required"}
        with self._lock:
            if self._hf_status.get("state") == "running":
                return {"ok": False, "error": "HuggingFace transfer already in progress"}
            self._hf_status = {"state": "running", "action": "download", "repo_id": repo_id, "message": "Downloading...", "error": None}

        def _worker():
            try:
                res = download_dataset_from_hub(repo_id, self.dataset_dir, token=token or None, revision=revision or None)
                with self._lock:
                    self._hf_status = {
                        "state": "done",
                        "action": "download",
                        "repo_id": repo_id,
                        "message": f"Downloaded {res['num_episodes']} episodes ({res['total_frames']} frames)",
                        "error": None,
                    }
            except Exception as e:
                with self._lock:
                    self._hf_status = {
                        "state": "error",
                        "action": "download",
                        "repo_id": repo_id,
                        "message": "",
                        "error": str(e),
                    }

        threading.Thread(target=_worker, daemon=True).start()
        return {"ok": True, "started": True}

    def hf_upload(self, repo_id: str, *, private: bool = False, token: str | None = None) -> dict[str, Any]:
        if not repo_id:
            return {"ok": False, "error": "repo_id is required"}
        with self._lock:
            if self._hf_status.get("state") == "running":
                return {"ok": False, "error": "HuggingFace transfer already in progress"}
            self._hf_status = {"state": "running", "action": "upload", "repo_id": repo_id, "message": "Uploading...", "error": None}

        def _worker():
            try:
                res = upload_dataset_to_hub(self.dataset_dir, repo_id, token=token or None, private=private)
                with self._lock:
                    self._hf_status = {
                        "state": "done",
                        "action": "upload",
                        "repo_id": repo_id,
                        "url": res["url"],
                        "message": f"Uploaded {res['num_episodes']} episodes -> {res['url']}",
                        "error": None,
                    }
            except Exception as e:
                with self._lock:
                    self._hf_status = {
                        "state": "error",
                        "action": "upload",
                        "repo_id": repo_id,
                        "message": "",
                        "error": str(e),
                    }

        threading.Thread(target=_worker, daemon=True).start()
        return {"ok": True, "started": True}

    def hf_upload_online(self, repo_id: str, *, private: bool = False, token: str | None = None) -> dict[str, Any]:
        if not repo_id:
            return {"ok": False, "error": "repo_id is required"}
        with self._lock:
            if self._hf_status.get("state") == "running":
                return {"ok": False, "error": "HuggingFace transfer already in progress"}
            self._hf_status = {
                "state": "running",
                "action": "upload_online",
                "repo_id": repo_id,
                "message": "Uploading online RL buffer...",
                "error": None,
            }

        def _worker():
            try:
                res = upload_online_buffer_to_hub(self.work_dir, repo_id, token=token or None, private=private)
                with self._lock:
                    self._hf_status = {
                        "state": "done",
                        "action": "upload_online",
                        "repo_id": repo_id,
                        "url": res["url"],
                        "message": f"Uploaded {res['num_episodes']} online episodes ({res['total_steps']} steps) -> {res['url']}",
                        "error": None,
                    }
            except Exception as e:
                with self._lock:
                    self._hf_status = {
                        "state": "error",
                        "action": "upload_online",
                        "repo_id": repo_id,
                        "message": "",
                        "error": str(e),
                    }

        threading.Thread(target=_worker, daemon=True).start()
        return {"ok": True, "started": True}

    def _start_training_subprocess(self, job_type: str, cmd: list[str]) -> dict[str, Any]:
        with self._lock:
            if self._active_job is not None and self._active_job["proc"].poll() is None:
                return {"ok": False, "error": f"Job '{self._active_job['type']}' is already running."}
            proc = subprocess.Popen(
                cmd,
                cwd=str(self.repo_root),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            job = {
                "type": job_type,
                "proc": proc,
                "status": "running",
                "started_at": time.time(),
                "progress": 0.0,
                "current": 0,
                "total": 0,
                "last_metric": None,
                "logs": deque(maxlen=120),
                "history": deque(maxlen=200),
                "return_code": None,
            }
            self._active_job = job

        def _reader():
            assert proc.stdout is not None
            for raw in proc.stdout:
                line = raw.rstrip("\n")
                with self._lock:
                    job["logs"].append(line)
                    m_bc = _BC_LOG_RE.search(line)
                    if m_bc:
                        cur, tot, val = int(m_bc.group(1)), int(m_bc.group(2)), float(m_bc.group(3))
                        job["current"] = cur
                        job["total"] = tot
                        job["progress"] = cur / max(tot, 1)
                        job["last_metric"] = val
                        job["history"].append({"step": cur, "value": val})
                    m_e2c = _E2C_LOG_RE.search(line)
                    if m_e2c:
                        cur, tot, val = int(m_e2c.group(1)), int(m_e2c.group(2)), float(m_e2c.group(4))
                        job["current"] = cur
                        job["total"] = tot
                        job["progress"] = cur / max(tot, 1)
                        job["last_metric"] = val
                        job["history"].append({"step": cur, "value": val})
            rc = proc.wait()
            with self._lock:
                job["return_code"] = rc
                job["status"] = "completed" if rc == 0 else "failed"
                if rc == 0:
                    job["progress"] = 1.0
                self._last_completed_job = {
                    "type": job["type"],
                    "status": job["status"],
                    "progress": job["progress"],
                    "current": job["current"],
                    "total": job["total"],
                    "last_metric": job["last_metric"],
                    "logs": list(job["logs"]),
                    "history": list(job["history"]),
                    "return_code": rc,
                }
                if self._active_job is job:
                    self._active_job = None

        threading.Thread(target=_reader, daemon=True).start()
        return {"ok": True, "job_type": job_type, "pid": proc.pid}

    def train_lane_start(
        self,
        *,
        mode: str = "decoupled",
        z_dim: int = 8,
        epochs: int = 500,
        device: str | None = None,
        dataset_dir: str | None = None,
        save_dir: str | None = None,
        config_path: str | None = None,
        wandb_project: str | None = None,
        wandb_name: str | None = None,
        wandb_enable: bool | None = None,
    ) -> dict[str, Any]:
        if mode not in ("decoupled", "unified"):
            return {"ok": False, "error": f"Invalid LaNE mode: {mode!r}"}
        cfg_path = self._resolve_config_path(config_path)
        if not cfg_path.is_file():
            return {"ok": False, "error": f"Config file not found at {cfg_path}"}
        cfg_dict = self._load_effective_cfg(cfg_path)
        ds_dir = self._resolve_path(dataset_dir, self.dataset_dir)
        out_dir = self._resolve_path(save_dir, self.repo_root / "checkpoints" / ds_dir.name / "e2c")
        if not (ds_dir / "meta.json").exists():
            return {"ok": False, "error": f"Dataset not found at {ds_dir}"}
        cmd = [
            sys.executable,
            str(self.repo_root / "scripts" / "3_train_e2c.py"),
            "--config",
            str(cfg_path),
            "--dataset-dir",
            str(ds_dir),
            "--save-dir",
            str(out_dir),
            "--mode",
            str(mode),
            "--z-dim",
            str(int(z_dim)),
            "--epochs",
            str(int(epochs)),
            "--device",
            str(device or self.device),
            *self._wandb_cli_args(
                cfg_dict,
                "e2c",
                wandb_project=wandb_project,
                wandb_name=wandb_name,
                wandb_enable=wandb_enable,
            ),
        ]
        return self._start_training_subprocess("lane", cmd)

    def train_bc_start(
        self,
        *,
        steps: int = 50000,
        batch_size: int = 64,
        device: str | None = None,
        dataset_dir: str | None = None,
        output_path: str | None = None,
        config_path: str | None = None,
        resume: bool | str | None = None,
        wandb_project: str | None = None,
        wandb_name: str | None = None,
        wandb_enable: bool | None = None,
    ) -> dict[str, Any]:
        cfg_path = self._resolve_config_path(config_path)
        if not cfg_path.is_file():
            return {"ok": False, "error": f"Config file not found at {cfg_path}"}
        cfg_dict = self._load_effective_cfg(cfg_path)
        ds_dir = self._resolve_path(dataset_dir, self.dataset_dir)
        out_ckpt = self._resolve_bc_output(output_path, ds_dir.name)
        if not (ds_dir / "meta.json").exists():
            return {"ok": False, "error": f"Dataset not found at {ds_dir}"}
        cmd = [
            sys.executable,
            str(self.repo_root / "scripts" / "2_train_bc.py"),
            "--config",
            str(cfg_path),
            "--dataset-dir",
            str(ds_dir),
            "--output",
            str(out_ckpt),
            "--steps",
            str(int(steps)),
            "--batch-size",
            str(int(batch_size)),
            "--device",
            str(device or self.device),
            *self._wandb_cli_args(
                cfg_dict,
                "base",
                wandb_project=wandb_project,
                wandb_name=wandb_name,
                wandb_enable=wandb_enable,
            ),
        ]
        if resume is True:
            cmd.append("--resume")
        elif isinstance(resume, str) and resume.strip():
            cmd.extend(["--resume", str(self._resolve_path(resume, out_ckpt))])
        return self._start_training_subprocess("diffusion", cmd)

    def stop_job(self) -> dict[str, Any]:
        with self._lock:
            job = self._active_job
        if job is None:
            return {"ok": True, "stopped": False}
        proc = job["proc"]
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=8.0)
            except subprocess.TimeoutExpired:
                proc.kill()
        return {"ok": True, "stopped": True}

    def learner_start(
        self,
        *,
        resume: bool = False,
        warmup_mode: str = "hybrid",
        warmup_pure_base_episodes: int = 3,
        noise_scale: float = 0.04,
        learning_starts: int = 900,
        target_utd: float = 4.0,
        e2c_mode: str = "decoupled",
        moving_avg_window: int = 10,
        progressive_exploration_enable: bool | None = None,
        progressive_exploration_start_steps: int | None = None,
        progressive_exploration_end_steps: int | None = None,
        progressive_exploration_granularity: str | None = None,
        device: str | None = None,
        dataset_dir: str | None = None,
        bc_ckpt: str | None = None,
        e2c_dir: str | None = None,
        work_dir: str | None = None,
        config_path: str | None = None,
        wandb_project: str | None = None,
        wandb_name: str | None = None,
        wandb_enable: bool | None = None,
    ) -> dict[str, Any]:
        if warmup_mode not in VALID_WARMUP_MODES:
            return {"ok": False, "error": f"Invalid warmup_mode {warmup_mode!r}"}
        if (
            progressive_exploration_granularity is not None
            and progressive_exploration_granularity not in VALID_PROGRESSIVE_GRANULARITIES
        ):
            return {
                "ok": False,
                "error": f"Invalid progressive_exploration_granularity {progressive_exploration_granularity!r}",
            }
        cfg_path = self._resolve_config_path(config_path)
        if not cfg_path.is_file():
            return {"ok": False, "error": f"Config file not found at {cfg_path}"}
        cfg_dict = self._load_effective_cfg(cfg_path)
        ds_dir = self._resolve_path(dataset_dir, self.dataset_dir)
        if bc_ckpt is not None and str(bc_ckpt).strip():
            bc_path = self._resolve_bc_output(bc_ckpt, ds_dir.name)
        else:
            base_bc = self.repo_root / "checkpoints" / ds_dir.name / "base" / "bc_policy.pt"
            legacy_bc = self.repo_root / "checkpoints" / ds_dir.name / "bc_policy.pt"
            bc_path = legacy_bc if (not base_bc.exists() and legacy_bc.exists()) else base_bc
        e2c_path = self._resolve_path(e2c_dir, self.repo_root / "checkpoints" / ds_dir.name / "e2c")
        w_dir = self._resolve_path(work_dir, self.repo_root / "outputs" / ds_dir.name)
        if not (ds_dir / "meta.json").exists():
            return {"ok": False, "error": f"Dataset missing at {ds_dir}"}
        if not bc_path.exists():
            return {"ok": False, "error": f"Diffusion BC checkpoint missing at {bc_path}"}

        with self._lock:
            if self._learner_proc is not None and self._learner_proc.poll() is None:
                return {"ok": False, "error": "Learner process is already running."}
            self._learner_logs.clear()
            self._active_work_dir = w_dir
            cmd = [
                sys.executable,
                str(self.repo_root / "scripts" / "4_run_learner.py"),
                "--config",
                str(cfg_path),
                "--dataset-dir",
                str(ds_dir),
                "--bc-ckpt",
                str(bc_path),
                "--e2c-dir",
                str(e2c_path),
                "--work-dir",
                str(w_dir),
                "--warmup-mode",
                str(warmup_mode),
                "--warmup-pure-base-episodes",
                str(int(warmup_pure_base_episodes)),
                "--noise-scale",
                str(float(noise_scale)),
                "--learning-starts",
                str(int(learning_starts)),
                "--target-utd",
                str(float(target_utd)),
                "--e2c-mode",
                str(e2c_mode),
                "--moving-avg-window",
                str(int(moving_avg_window)),
                "--device",
                str(device or self.device),
                *self._wandb_cli_args(
                    cfg_dict,
                    "residual",
                    wandb_project=wandb_project,
                    wandb_name=wandb_name,
                    wandb_enable=wandb_enable,
                ),
            ]
            if resume:
                cmd.append("--resume")
            if progressive_exploration_enable is not None:
                cmd.append(
                    "--progressive-exploration" if progressive_exploration_enable else "--no-progressive-exploration"
                )
            if progressive_exploration_start_steps is not None:
                cmd.extend(["--progressive-start-steps", str(max(0, int(progressive_exploration_start_steps)))])
            if progressive_exploration_end_steps is not None:
                cmd.extend(["--progressive-end-steps", str(max(0, int(progressive_exploration_end_steps)))])
            if progressive_exploration_granularity is not None:
                cmd.extend(["--progressive-granularity", str(progressive_exploration_granularity)])
            proc = subprocess.Popen(
                cmd,
                cwd=str(self.repo_root),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            self._learner_proc = proc

        def _read_learner():
            assert proc.stdout is not None
            for line in proc.stdout:
                with self._lock:
                    self._learner_logs.append(line.rstrip("\n"))
            proc.wait()

        self._learner_thread = threading.Thread(target=_read_learner, daemon=True)
        self._learner_thread.start()
        return {"ok": True, "pid": proc.pid}

    def learner_stop(self) -> dict[str, Any]:
        with self._lock:
            proc = self._learner_proc
        if proc is None or proc.poll() is not None:
            return {"ok": True, "stopped": False}
        proc.terminate()
        try:
            proc.wait(timeout=8.0)
        except subprocess.TimeoutExpired:
            proc.kill()
        return {"ok": True, "stopped": True}

    def learner_set_warmup(
        self,
        *,
        warmup_mode: str | None = None,
        warmup_pure_base_episodes: int | None = None,
        random_action_noise_scale: float | None = None,
        progressive_exploration_enable: bool | None = None,
        progressive_exploration_start_steps: int | None = None,
        progressive_exploration_end_steps: int | None = None,
        progressive_exploration_granularity: str | None = None,
        force_finish_warmup: bool = False,
        learner_host: str = "127.0.0.1",
    ) -> dict[str, Any]:
        client = self._get_zmq_client(host=learner_host, port=self._ipc_port)
        try:
            resp = client.request(
                {
                    "type": "set_warmup",
                    "warmup_mode": warmup_mode,
                    "warmup_pure_base_episodes": warmup_pure_base_episodes,
                    "random_action_noise_scale": random_action_noise_scale,
                    "progressive_exploration_enable": progressive_exploration_enable,
                    "progressive_exploration_start_steps": progressive_exploration_start_steps,
                    "progressive_exploration_end_steps": progressive_exploration_end_steps,
                    "progressive_exploration_granularity": progressive_exploration_granularity,
                    "force_finish_warmup": bool(force_finish_warmup),
                },
                timeout_ms=60000 if force_finish_warmup else 5000,
            )
            return resp
        except Exception as e:
            return {"ok": False, "error": str(e)}

    def _read_disk_history_tail(self, limit: int = 50) -> list[dict[str, Any]]:
        hist_path = self._active_work_dir / "metrics_history.jsonl"
        if not hist_path.exists():
            return []
        lines = hist_path.read_text(encoding="utf-8").splitlines()[-limit:]
        out: list[dict[str, Any]] = []
        for line in lines:
            try:
                out.append(json.loads(line))
            except Exception:
                pass
        return out

    def get_learner_telemetry(self, learner_host: str = "127.0.0.1") -> dict[str, Any]:
        client = self._get_zmq_client(host=learner_host, port=self._ipc_port)
        with self._lock:
            proc_running = self._learner_proc is not None and self._learner_proc.poll() is None
            logs = list(self._learner_logs)
        try:
            resp = client.request({"type": "get_status"}, timeout_ms=500)
            resp["connected"] = True
            resp["process_running"] = proc_running
            resp["logs"] = logs
            return resp
        except Exception as e:
            hist = self._read_disk_history_tail(50)
            last = hist[-1] if hist else {}
            return {
                "ok": False,
                "connected": False,
                "process_running": proc_running,
                "error": str(e),
                "logs": logs,
                "episode_history": hist,
                "moving_avg_sr": last.get("moving_avg_sr", 0.0),
                "moving_avg_20_sr": last.get("moving_avg_20_sr", 0.0),
                "baseline_sr": last.get("baseline_sr", 0.0),
                "eval_sr": last.get("eval_sr", 0.0),
            }

    def get_state(self, learner_host: str = "127.0.0.1") -> dict[str, Any]:
        with self._lock:
            active = None
            if self._active_job is not None:
                j = self._active_job
                active = {
                    "type": j["type"],
                    "status": j["status"],
                    "progress": j["progress"],
                    "current": j["current"],
                    "total": j["total"],
                    "last_metric": j["last_metric"],
                    "logs": list(j["logs"]),
                    "history": list(j["history"]),
                }
            last_done = dict(self._last_completed_job) if self._last_completed_job is not None else None
            hf_status = dict(self._hf_status)

        return {
            "config_path": self._rel_path(self.config_path),
            "task_name": self.task_name,
            "config": {
                "bc": self.cfg.get("bc", {}),
                "e2c": self.cfg.get("e2c", {}),
                "algo": self.cfg.get("algo", {}),
                "wandb": self.cfg.get("wandb", {}),
            },
            "artifacts": self.get_artifacts_info(),
            "hf_status": hf_status,
            "active_job": active,
            "last_job": last_done,
            "learner": self.get_learner_telemetry(learner_host=learner_host),
        }

    def shutdown(self) -> None:
        self.stop_job()
        self.learner_stop()
        with self._zmq_lock:
            if self._zmq_client is not None:
                self._zmq_client.close()
                self._zmq_client = None
