from __future__ import annotations

import json
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from tensordict import TensorDict

from cover_real.constants import BASE_ACTION_KEY, CAMERA_KEYS, IMAGE_SIZE, MAIN_CAM_KEY, STATE_KEY, WRIST_CAM_KEY
from cover_real.data.episode_dataset import EpisodeDataset
from cover_real.lane.reward_shaper import LaNERewardShaper
from cover_real.policies import load_policy_from_payload
from cover_real.rl.buffers import compute_episode_multistep, make_replay_buffer, populate_offline_buffer
from cover_real.rl.config import (
    VALID_PROGRESSIVE_GRANULARITIES,
    VALID_WARMUP_MODES,
    QAgentConfig,
    RLAlgoConfig,
    compute_progressive_epsilon,
)
from cover_real.rl.normalization import ActionScaler, StateStandardizer
from cover_real.rl.q_agent import QAgent
from cover_real.rl.utils import schedule
from cover_real.runtime.ipc import EpisodeServer


def _build_offline_cache_fingerprint(
    *,
    dataset_dir: str | Path,
    dataset: EpisodeDataset,
    num_offline_episodes: int | None,
    bc_ckpt_path: str | Path,
    ddim_steps: int | None,
    algo_cfg: RLAlgoConfig,
    action_scale: float,
    embed_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None,
) -> dict[str, Any]:
    ds_dir_resolved = Path(dataset_dir).resolve()
    meta_path = ds_dir_resolved / "meta.json"
    bc_path = Path(bc_ckpt_path).resolve()
    try:
        meta_st = meta_path.stat()
        meta_size, meta_mtime_ns = int(meta_st.st_size), int(meta_st.st_mtime_ns)
    except OSError:
        meta_size, meta_mtime_ns = 0, 0
    try:
        bc_st = bc_path.stat()
        bc_size, bc_mtime_ns = int(bc_st.st_size), int(bc_st.st_mtime_ns)
    except OSError:
        bc_size, bc_mtime_ns = 0, 0

    ep_lengths = [int(ep["state"].shape[0]) for ep in dataset.episodes]
    return {
        "version": 1,
        "dataset_dir": str(ds_dir_resolved),
        "num_episodes": int(dataset.num_episodes),
        "num_offline_episodes": int(num_offline_episodes) if num_offline_episodes is not None else None,
        "episode_lengths": ep_lengths,
        "meta_size": meta_size,
        "meta_mtime_ns": meta_mtime_ns,
        "bc_ckpt": str(bc_path),
        "bc_size": bc_size,
        "bc_mtime_ns": bc_mtime_ns,
        "ddim_steps": int(ddim_steps) if ddim_steps is not None else None,
        "n_step": int(algo_cfg.n_step),
        "gamma": float(algo_cfg.gamma),
        "action_scale": float(action_scale),
        "has_dino": algo_cfg.reward_type.lower() != "none",
        "embed_fn_name": (
            getattr(embed_fn, "__name__", type(embed_fn).__name__) if embed_fn is not None else None
        ),
    }


class LearnerEngine:
    """Decoupled RL Learner (ResFiT + AgentLace Hybrid):
    - Receives full episodic online transitions via ZMQ ROUTER after human judgment
    - Supports selectable online buffer warmup modes (`hybrid` / `noisy_base` / `pure_base`) + live force-finish
    - Tracks moving-average success rates (`moving_avg_sr`, `moving_avg_20_sr`, `baseline_sr`, `eval_sr`) & `best_actor.pt`
    - Persists online episodes, metrics JSONL, and checkpoints to disk for `--resume` recovery
    - Broadcasts updated Actor weights over ZMQ PUB for boundary-safe Actor updates
    """

    def __init__(
        self,
        *,
        dataset_dir: str | Path,
        bc_ckpt_path: str | Path,
        agent_cfg: QAgentConfig,
        algo_cfg: RLAlgoConfig,
        server: EpisodeServer,
        work_dir: str | Path,
        e2c_dir: str | Path | None = None,
        ddim_steps: int | None = None,
        num_offline_episodes: int | None = None,
        resume: bool = False,
        embed_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
        use_offline_cache: bool = True,
    ):
        self.agent_cfg = agent_cfg
        self.algo_cfg = algo_cfg
        self.server = server
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.ckpt_dir = self.work_dir / "checkpoints"
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.online_episodes_dir = self.work_dir / "online_episodes"
        self.online_episodes_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_history_path = self.work_dir / "metrics_history.jsonl"

        self.device = torch.device(agent_cfg.device)
        dataset = EpisodeDataset(dataset_dir, num_episodes=num_offline_episodes)
        self.action_dim = dataset.action_dim
        self.state_dim = dataset.state_dim

        self.action_scaler = ActionScaler.from_dataset_stats(
            dataset.stats["action"], action_scale=agent_cfg.actor.action_scale, device=self.device
        )
        self.state_standardizer = StateStandardizer.from_dataset_stats(dataset.stats[STATE_KEY], device=self.device)

        bc_payload_cpu = torch.load(Path(bc_ckpt_path), map_location="cpu", weights_only=False)
        self._bootstrap_payload: dict[str, Any] = {
            "ok": True,
            "bc_payload": bc_payload_cpu,
            "dataset_stats": dataset.stats,
            "robot_type": dataset.robot_type,
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
            "ddim_steps": ddim_steps,
        }

        self.online_batch_size = int(algo_cfg.batch_size * (1.0 - algo_cfg.offline_fraction))
        self.offline_batch_size = algo_cfg.batch_size - self.online_batch_size

        offline_scratch = self.work_dir / "offline_rb"
        online_scratch = self.work_dir / "online_rb"
        shutil.rmtree(offline_scratch, ignore_errors=True)
        shutil.rmtree(online_scratch, ignore_errors=True)

        est_offline = max(1, len(dataset) - dataset.num_episodes)
        expected_offline_len = sum(ep["state"].shape[0] - 1 for ep in dataset.episodes if ep["state"].shape[0] >= 2)
        self.offline_rb = make_replay_buffer(
            max_size=est_offline,
            batch_size=max(1, self.offline_batch_size),
            scratch_dir=offline_scratch,
        )

        offline_cache_dir = self.work_dir / "offline_rb_cache"
        offline_cache_meta = self.work_dir / "offline_rb_cache_meta.json"
        fingerprint = _build_offline_cache_fingerprint(
            dataset_dir=dataset_dir,
            dataset=dataset,
            num_offline_episodes=num_offline_episodes,
            bc_ckpt_path=bc_ckpt_path,
            ddim_steps=ddim_steps,
            algo_cfg=algo_cfg,
            action_scale=agent_cfg.actor.action_scale,
            embed_fn=embed_fn,
        )
        has_dino = bool(fingerprint["has_dino"])
        self.offline_cache_hit = False

        if use_offline_cache and expected_offline_len > 0 and offline_cache_meta.is_file() and offline_cache_dir.is_dir():
            try:
                stored_meta = json.loads(offline_cache_meta.read_text(encoding="utf-8"))
                if stored_meta == fingerprint:
                    cached_td = TensorDict.load_memmap(str(offline_cache_dir))
                    if len(cached_td) == expected_offline_len and (
                        not has_dino
                        or ("dino" in cached_td.keys() and ("next", "dino") in cached_td.keys(include_nested=True))
                    ):
                        for start in range(0, len(cached_td), 2048):
                            self.offline_rb.extend(cached_td[start : start + 2048])
                        has_stored_dino = (
                            not has_dino or "dino" in self.offline_rb._storage._storage.keys()
                        )
                        if len(self.offline_rb) == expected_offline_len and has_stored_dino:
                            self.offline_cache_hit = True
                            print(
                                f"[Learner] Loaded cached offline buffer ({len(self.offline_rb)} steps) "
                                f"from {offline_cache_dir}",
                                flush=True,
                            )
            except Exception as exc:
                print(
                    f"[Learner] Warning: failed to load offline buffer cache ({exc}); rebuilding...",
                    flush=True,
                )
                self.offline_cache_hit = False
                shutil.rmtree(offline_scratch, ignore_errors=True)
                self.offline_rb = make_replay_buffer(
                    max_size=est_offline,
                    batch_size=max(1, self.offline_batch_size),
                    scratch_dir=offline_scratch,
                )

        if not self.offline_cache_hit:
            base_policy = load_policy_from_payload(bc_payload_cpu, device=self.device, ddim_steps=ddim_steps)
            print(
                f"[Learner] Populating offline buffer ({dataset.num_episodes} eps, {est_offline} steps) on {self.device}...",
                flush=True,
            )
            populate_offline_buffer(
                dataset=dataset,
                rb=self.offline_rb,
                action_scaler=self.action_scaler,
                state_standardizer=self.state_standardizer,
                n_steps=algo_cfg.n_step,
                gamma=algo_cfg.gamma,
                base_policy=base_policy,
                device=self.device,
            )
            del base_policy

        self.online_rb = make_replay_buffer(
            max_size=algo_cfg.buffer_size,
            batch_size=max(1, self.online_batch_size),
            scratch_dir=online_scratch,
        )

        self.agent = QAgent(
            obs_shape=(3, *IMAGE_SIZE),
            prop_shape=(self.state_dim,),
            action_dim=self.action_dim,
            rl_cameras=list(CAMERA_KEYS),
            cfg=agent_cfg,
            residual_actor=True,
        )

        self.lane_shaper = LaNERewardShaper(
            device=self.device,
            action_dim=self.action_dim,
            offline_rb=self.offline_rb,
            online_rb=self.online_rb,
            p_reward=algo_cfg.p_reward,
            action_l2_reg_weight=agent_cfg.actor.action_l2_reg_weight,
            reward_type=algo_cfg.reward_type,
            beta=algo_cfg.reward_beta,
            alpha=algo_cfg.reward_alpha,
            w_m=algo_cfg.reward_w_m,
            w_w=algo_cfg.reward_w_w,
            gamma=algo_cfg.gamma,
            e2c_mode=algo_cfg.e2c_mode,
            ref_horizon=algo_cfg.ref_horizon,
            z_dim=algo_cfg.z_dim,
            embed_fn=embed_fn,
        )
        if not self.offline_cache_hit:
            self.lane_shaper.precompute_buffer_dino(self.offline_rb)
            if use_offline_cache and len(self.offline_rb) > 0:
                tmp_cache = self.work_dir / ".offline_rb_cache.tmp"
                tmp_meta = self.work_dir / ".offline_rb_cache_meta.json.tmp"
                try:
                    shutil.rmtree(tmp_cache, ignore_errors=True)
                    self.offline_rb[: len(self.offline_rb)].memmap(str(tmp_cache), copy_existing=True)
                    shutil.rmtree(offline_cache_dir, ignore_errors=True)
                    tmp_cache.replace(offline_cache_dir)
                    tmp_meta.write_text(json.dumps(fingerprint, sort_keys=True), encoding="utf-8")
                    tmp_meta.replace(offline_cache_meta)
                    print(
                        f"[Learner] Saved offline buffer cache ({len(self.offline_rb)} steps) -> {offline_cache_dir}",
                        flush=True,
                    )
                except Exception as exc:
                    print(f"[Learner] Warning: failed to persist offline buffer cache: {exc}", flush=True)
                    shutil.rmtree(tmp_cache, ignore_errors=True)
                    tmp_meta.unlink(missing_ok=True)
        if e2c_dir is not None and Path(e2c_dir).exists():
            self.lane_shaper.load_pretrained_e2c(e2c_dir)
        self.lane_shaper.initialize_demos()

        self.online_steps = 0
        self.online_episodes = 0
        self.online_successes = 0
        self.eval_episodes = 0
        self.eval_successes = 0
        self.base_eval_episodes = 0
        self.base_eval_successes = 0
        self.grad_steps = 0
        self.actor_updates = 0
        self.critic_warmed_up = algo_cfg.critic_warmup_steps <= 0
        self._forced_warmup_done = False
        self.actor_is_running = False
        self.stddev_schedule = f"linear({algo_cfg.stddev_max},{algo_cfg.stddev_min},{algo_cfg.stddev_step})"

        self.episode_history: list[dict[str, Any]] = []
        self._pending_episode_logs: list[dict[str, Any]] = []
        self._train_outcomes: list[float] = []
        self._baseline_outcomes: list[float] = []
        self._eval_outcomes: list[float] = []
        self.best_ma_sr: float = 0.0
        self._saved_ep_counter: int = 0
        self._latest_metrics: dict[str, float] = {}

        self._train_lock = threading.RLock()
        self._status_lock = threading.Lock()
        self._weights_lock = threading.Lock()
        self._weight_seq = 0
        self._latest_weights_payload: dict[str, Any] = {}

        if resume:
            self._restore_state()

        self._publish_weights()

        self.server.set_rpc_handler("get_bootstrap", self._rpc_get_bootstrap)
        self.server.set_rpc_handler("get_weights", self._rpc_get_weights)
        self.server.set_rpc_handler("get_status", self._rpc_get_status)
        self.server.set_rpc_handler("set_warmup", self._rpc_set_warmup)

    @property
    def is_warmup_done(self) -> bool:
        return (self._forced_warmup_done or self.online_steps >= self.algo_cfg.learning_starts) and self.critic_warmed_up

    @property
    def progressive_epsilon(self) -> float:
        if not self.algo_cfg.progressive_exploration_enable:
            return 1.0
        return compute_progressive_epsilon(
            self.online_steps,
            self.algo_cfg.progressive_exploration_start_steps,
            self.algo_cfg.progressive_exploration_end_steps,
        )

    @property
    def moving_avg_sr(self) -> float:
        with self._status_lock:
            if not self._train_outcomes:
                return 0.0
            w = max(1, int(self.algo_cfg.moving_avg_window))
            recent = self._train_outcomes[-w:]
            return float(sum(recent) / len(recent))

    @property
    def moving_avg_20_sr(self) -> float:
        with self._status_lock:
            if not self._train_outcomes:
                return 0.0
            recent = self._train_outcomes[-20:]
            return float(sum(recent) / len(recent))

    @property
    def baseline_sr(self) -> float:
        with self._status_lock:
            if not self._baseline_outcomes:
                return 0.0
            return float(sum(self._baseline_outcomes) / len(self._baseline_outcomes))

    @property
    def eval_sr(self) -> float:
        with self._status_lock:
            if not self._eval_outcomes:
                return 0.0
            return float(sum(self._eval_outcomes) / len(self._eval_outcomes))

    def _restore_state(self) -> None:
        ep_files = sorted(self.online_episodes_dir.glob("online_ep_*.npz"))
        for f in ep_files:
            with np.load(f, allow_pickle=False) as data:
                success = bool(data["success"].item())
                mode = str(data["mode"].item()) if "mode" in data else "rl"
                outcome = str(data["outcome"].item()) if "outcome" in data else ("success" if success else "failed")
                msg = {
                    "success": success,
                    "outcome": outcome,
                    "mode": mode,
                    "transitions": {
                        "states": data["states"],
                        "base_actions": data["base_actions"],
                        "frames_main_u8": data["frames_main_u8"],
                        "frames_wrist_u8": data["frames_wrist_u8"],
                        "action": data["action"],
                        "done": data["done"],
                        "reward": data["reward"],
                    },
                }
            self._ingest_episode(msg, persist=False, record_history=False)
        self._saved_ep_counter = len(ep_files)

        if self.metrics_history_path.exists():
            lines = self.metrics_history_path.read_text(encoding="utf-8").splitlines()
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                self.episode_history.append(rec)
                val = 1.0 if bool(rec.get("success", False)) else 0.0
                mode = str(rec.get("mode", "rl"))
                if mode in ("eval", "base_eval"):
                    if mode == "base_eval":
                        self._baseline_outcomes.append(val)
                        self.base_eval_episodes += 1
                        if val > 0.5:
                            self.base_eval_successes += 1
                    else:
                        self._eval_outcomes.append(val)
                        self.eval_episodes += 1
                        if val > 0.5:
                            self.eval_successes += 1
                else:
                    self._train_outcomes.append(val)
                    if mode == "warmup_pure":
                        self._baseline_outcomes.append(val)
        elif self.online_episodes > 0:
            # Fallback if episodes exist without JSONL history
            for f in ep_files:
                with np.load(f, allow_pickle=False) as data:
                    val = 1.0 if bool(data["success"].item()) else 0.0
                    mode = str(data["mode"].item()) if "mode" in data else "rl"
                    self._train_outcomes.append(val)
                    if mode == "warmup_pure":
                        self._baseline_outcomes.append(val)

        latest_ckpt = self.ckpt_dir / "agent_latest.pt"
        if latest_ckpt.exists():
            ckpt = torch.load(latest_ckpt, map_location=self.device, weights_only=False)
            self.agent.load_state_dict(ckpt["agent"])
            if "encoder_opt" in ckpt:
                self.agent.encoder_opt.load_state_dict(ckpt["encoder_opt"])
            if "critic_opt" in ckpt:
                self.agent.critic_opt.load_state_dict(ckpt["critic_opt"])
            if "actor_opt" in ckpt:
                self.agent.actor_opt.load_state_dict(ckpt["actor_opt"])
            self.grad_steps = int(ckpt.get("grad_steps", self.grad_steps))
            self.actor_updates = int(ckpt.get("actor_updates", self.actor_updates))
            self.critic_warmed_up = bool(ckpt.get("critic_warmed_up", self.critic_warmed_up))
            self._forced_warmup_done = bool(ckpt.get("forced_warmup_done", self._forced_warmup_done))
            self.best_ma_sr = float(ckpt.get("best_ma_sr", self.best_ma_sr))

    def _record_episode_outcome(self, *, mode: str, outcome: str, success: bool, steps: int) -> dict[str, Any]:
        val = 1.0 if success else 0.0
        with self._status_lock:
            if mode in ("eval", "base_eval"):
                if mode == "base_eval":
                    self.base_eval_episodes += 1
                    if success:
                        self.base_eval_successes += 1
                    self._baseline_outcomes.append(val)
                else:
                    self.eval_episodes += 1
                    if success:
                        self.eval_successes += 1
                    self._eval_outcomes.append(val)
            else:
                self._train_outcomes.append(val)
                if mode == "warmup_pure":
                    self._baseline_outcomes.append(val)

            w = max(1, int(self.algo_cfg.moving_avg_window))
            ma_sr = float(sum(self._train_outcomes[-w:]) / len(self._train_outcomes[-w:])) if self._train_outcomes else 0.0
            ma20_sr = float(sum(self._train_outcomes[-20:]) / len(self._train_outcomes[-20:])) if self._train_outcomes else 0.0
            base_sr = float(sum(self._baseline_outcomes) / len(self._baseline_outcomes)) if self._baseline_outcomes else 0.0
            ev_sr = float(sum(self._eval_outcomes) / len(self._eval_outcomes)) if self._eval_outcomes else 0.0

            ep_return = float((self.algo_cfg.gamma ** max(int(steps), 0)) * val)
            rec = {
                "ep_index": len(self.episode_history) + 1,
                "timestamp": time.time(),
                "mode": mode,
                "outcome": outcome,
                "success": bool(success),
                "steps": int(steps),
                "episode_return": ep_return,
                "online_steps": int(self.online_steps),
                "grad_steps": int(self.grad_steps),
                "moving_avg_sr": ma_sr,
                "moving_avg_20_sr": ma20_sr,
                "baseline_sr": base_sr,
                "eval_sr": ev_sr,
            }
            self.episode_history.append(rec)
            log_rec = dict(rec)
            log_rec["online_episodes"] = int(self.online_episodes)
            log_rec["eval_episodes"] = int(self.eval_episodes)
            log_rec["base_eval_episodes"] = int(self.base_eval_episodes)
            log_rec["best_ma_sr"] = float(self.best_ma_sr)
            log_rec["progressive_epsilon"] = float(self.progressive_epsilon)
            self._pending_episode_logs.append(log_rec)

        with open(self.metrics_history_path, "a", encoding="utf-8") as fp:
            fp.write(json.dumps(rec) + "\n")
        return rec

    def pop_pending_episode_logs(self) -> list[dict[str, Any]]:
        """Atomically drain queued episode outcome summaries for external loggers (e.g. W&B)."""
        with self._status_lock:
            items = list(self._pending_episode_logs)
            self._pending_episode_logs.clear()
            return items

    def get_status_dict(self) -> dict[str, Any]:
        with self._status_lock:
            w = max(1, int(self.algo_cfg.moving_avg_window))
            ma_sr = float(sum(self._train_outcomes[-w:]) / len(self._train_outcomes[-w:])) if self._train_outcomes else 0.0
            ma20_sr = float(sum(self._train_outcomes[-20:]) / len(self._train_outcomes[-20:])) if self._train_outcomes else 0.0
            base_sr = float(sum(self._baseline_outcomes) / len(self._baseline_outcomes)) if self._baseline_outcomes else 0.0
            ev_sr = float(sum(self._eval_outcomes) / len(self._eval_outcomes)) if self._eval_outcomes else 0.0
            history_tail = list(self.episode_history[-50:])
            latest_metrics = dict(self._latest_metrics)

        with self._weights_lock:
            weight_seq = self._weight_seq

        max_allowed_grads = int(self.online_steps * self.algo_cfg.target_utd)
        if not self._forced_warmup_done and self.online_steps < self.algo_cfg.learning_starts:
            learner_state = "warmup_collect"
        elif not self.critic_warmed_up:
            learner_state = "critic_warmup"
        elif self.algo_cfg.pause_update_during_episode and self.actor_is_running:
            learner_state = "paused_during_ep"
        elif self.grad_steps >= max_allowed_grads:
            learner_state = "idle_utd_cap"
        else:
            learner_state = "training"

        return {
            "ok": True,
            "online_steps": self.online_steps,
            "online_episodes": self.online_episodes,
            "online_successes": self.online_successes,
            "eval_episodes": self.eval_episodes,
            "eval_successes": self.eval_successes,
            "base_eval_episodes": self.base_eval_episodes,
            "base_eval_successes": self.base_eval_successes,
            "grad_steps": self.grad_steps,
            "max_allowed_grads": max_allowed_grads,
            "learner_state": learner_state,
            "weight_publish_interval": int(self.algo_cfg.weight_publish_interval),
            "actor_updates": self.actor_updates,
            "critic_warmed_up": self.critic_warmed_up,
            "forced_warmup_done": self._forced_warmup_done,
            "warmup_done": self.is_warmup_done,
            "warmup_mode": self.algo_cfg.warmup_mode,
            "warmup_pure_base_episodes": self.algo_cfg.warmup_pure_base_episodes,
            "random_action_noise_scale": self.algo_cfg.random_action_noise_scale,
            "progressive_exploration_enable": bool(self.algo_cfg.progressive_exploration_enable),
            "progressive_exploration_start_steps": int(self.algo_cfg.progressive_exploration_start_steps),
            "progressive_exploration_end_steps": int(self.algo_cfg.progressive_exploration_end_steps),
            "progressive_exploration_granularity": self.algo_cfg.progressive_exploration_granularity,
            "progressive_epsilon": float(self.progressive_epsilon),
            "stddev_schedule": self.stddev_schedule,
            "learning_starts": self.algo_cfg.learning_starts,
            "critic_warmup_steps": self.algo_cfg.critic_warmup_steps,
            "target_utd": self.algo_cfg.target_utd,
            "moving_avg_window": self.algo_cfg.moving_avg_window,
            "moving_avg_sr": ma_sr,
            "moving_avg_20_sr": ma20_sr,
            "baseline_sr": base_sr,
            "eval_sr": ev_sr,
            "best_ma_sr": self.best_ma_sr,
            "offline_rb_len": len(self.offline_rb),
            "online_rb_len": len(self.online_rb),
            "weight_seq": weight_seq,
            "actor_is_running": self.actor_is_running,
            "latest_metrics": latest_metrics,
            "episode_history": history_tail,
        }

    def _rpc_get_bootstrap(self, _: dict[str, Any]) -> dict[str, Any]:
        with self._weights_lock:
            weights_copy = dict(self._latest_weights_payload)
        return {**self._bootstrap_payload, "weights": weights_copy}

    def _rpc_get_weights(self, req: dict[str, Any]) -> dict[str, Any]:
        since_seq = int(req.get("since_seq", 0))
        with self._weights_lock:
            cur_seq = self._weight_seq
            base_meta = {
                "ok": True,
                "seq": cur_seq,
                "online_steps": self.online_steps,
                "online_episodes": self.online_episodes,
                "grad_steps": self.grad_steps,
                "warmup_done": self.is_warmup_done,
                "warmup_mode": self.algo_cfg.warmup_mode,
                "warmup_pure_base_episodes": self.algo_cfg.warmup_pure_base_episodes,
                "random_action_noise_scale": self.algo_cfg.random_action_noise_scale,
                "progressive_exploration_enable": bool(self.algo_cfg.progressive_exploration_enable),
                "progressive_exploration_start_steps": int(self.algo_cfg.progressive_exploration_start_steps),
                "progressive_exploration_end_steps": int(self.algo_cfg.progressive_exploration_end_steps),
                "progressive_exploration_granularity": self.algo_cfg.progressive_exploration_granularity,
                "progressive_epsilon": float(self.progressive_epsilon),
                "stddev_schedule": self.stddev_schedule,
                "moving_avg_sr": self.moving_avg_sr,
                "best_ma_sr": self.best_ma_sr,
            }
            if cur_seq > since_seq:
                return {**base_meta, "updated": True, "actor_state": self._latest_weights_payload["actor_state"]}
            return {**base_meta, "updated": False}

    def _rpc_get_status(self, _: dict[str, Any]) -> dict[str, Any]:
        return self.get_status_dict()

    def force_finish_warmup(self) -> dict[str, Any]:
        with self._train_lock:
            if len(self.online_rb) == 0:
                return {
                    "ok": False,
                    "error": "Cannot finish warmup with an empty online buffer (collect at least 1 episode first).",
                }
            self._forced_warmup_done = True
            if not self.critic_warmed_up and self.algo_cfg.critic_warmup_steps > 0:
                self._run_critic_warmup()
            else:
                self.critic_warmed_up = True
                self._publish_weights()
            return {"ok": True, "warmup_done": self.is_warmup_done}

    def _rpc_set_warmup(self, req: dict[str, Any]) -> dict[str, Any]:
        if "warmup_mode" in req and req["warmup_mode"] is not None:
            mode = str(req["warmup_mode"])
            if mode not in VALID_WARMUP_MODES:
                return {"ok": False, "error": f"Invalid warmup_mode {mode!r}; expected {VALID_WARMUP_MODES}"}
            self.algo_cfg.warmup_mode = mode
        if "warmup_pure_base_episodes" in req and req["warmup_pure_base_episodes"] is not None:
            self.algo_cfg.warmup_pure_base_episodes = max(0, int(req["warmup_pure_base_episodes"]))
        if "random_action_noise_scale" in req and req["random_action_noise_scale"] is not None:
            self.algo_cfg.random_action_noise_scale = max(0.0, float(req["random_action_noise_scale"]))
        if "progressive_exploration_enable" in req and req["progressive_exploration_enable"] is not None:
            self.algo_cfg.progressive_exploration_enable = bool(req["progressive_exploration_enable"])
        if "progressive_exploration_start_steps" in req and req["progressive_exploration_start_steps"] is not None:
            self.algo_cfg.progressive_exploration_start_steps = max(0, int(req["progressive_exploration_start_steps"]))
        if "progressive_exploration_end_steps" in req and req["progressive_exploration_end_steps"] is not None:
            self.algo_cfg.progressive_exploration_end_steps = max(0, int(req["progressive_exploration_end_steps"]))
        if "progressive_exploration_granularity" in req and req["progressive_exploration_granularity"] is not None:
            gran = str(req["progressive_exploration_granularity"])
            if gran not in VALID_PROGRESSIVE_GRANULARITIES:
                return {
                    "ok": False,
                    "error": f"Invalid progressive_exploration_granularity {gran!r}; expected {VALID_PROGRESSIVE_GRANULARITIES}",
                }
            self.algo_cfg.progressive_exploration_granularity = gran

        if req.get("force_finish_warmup", False):
            res = self.force_finish_warmup()
            if not res.get("ok", False):
                return res
        else:
            self._publish_weights()
        return self.get_status_dict()

    def _publish_weights(self) -> None:
        warmup_done = self.is_warmup_done
        actor_sd = self.agent.actor_state_dict()
        with self._weights_lock:
            self._weight_seq += 1
            seq = self._weight_seq
            payload = {
                "seq": seq,
                "actor_state": actor_sd,
                "online_steps": self.online_steps,
                "online_episodes": self.online_episodes,
                "grad_steps": self.grad_steps,
                "warmup_done": warmup_done,
                "warmup_mode": self.algo_cfg.warmup_mode,
                "warmup_pure_base_episodes": self.algo_cfg.warmup_pure_base_episodes,
                "random_action_noise_scale": self.algo_cfg.random_action_noise_scale,
                "progressive_exploration_enable": bool(self.algo_cfg.progressive_exploration_enable),
                "progressive_exploration_start_steps": int(self.algo_cfg.progressive_exploration_start_steps),
                "progressive_exploration_end_steps": int(self.algo_cfg.progressive_exploration_end_steps),
                "progressive_exploration_granularity": self.algo_cfg.progressive_exploration_granularity,
                "progressive_epsilon": float(self.progressive_epsilon),
                "stddev_schedule": self.stddev_schedule,
                "moving_avg_sr": self.moving_avg_sr,
                "best_ma_sr": self.best_ma_sr,
            }
            self._latest_weights_payload = payload

        self.server.publish_weights(payload)

    def _persist_online_episode(
        self,
        tr: dict[str, np.ndarray],
        *,
        success: bool,
        outcome: str,
        mode: str,
    ) -> None:
        ep_path = self.online_episodes_dir / f"online_ep_{self._saved_ep_counter:05d}.npz"
        tmp_path = ep_path.with_name(f".{ep_path.stem}.tmp.npz")
        with open(tmp_path, "wb") as fp:
            np.savez_compressed(
                fp,
                states=tr["states"],
                base_actions=tr["base_actions"],
                frames_main_u8=tr["frames_main_u8"],
                frames_wrist_u8=tr["frames_wrist_u8"],
                action=tr["action"],
                done=tr["done"],
                reward=tr["reward"],
                success=np.array(bool(success)),
                outcome=np.array(str(outcome)),
                mode=np.array(str(mode)),
            )
        tmp_path.replace(ep_path)
        self._saved_ep_counter += 1

    def _ingest_episode(self, msg: dict, *, persist: bool = True, record_history: bool = True) -> None:
        tr = msg["transitions"]
        L = int(tr["action"].shape[0])
        if L == 0:
            return

        if persist:
            self._persist_online_episode(
                tr,
                success=bool(msg.get("success", False)),
                outcome=str(msg.get("outcome", "timeout")),
                mode=str(msg.get("mode", "rl")),
            )

        obs_state = torch.from_numpy(tr["states"][:-1])
        nxt_state = torch.from_numpy(tr["states"][1:])
        obs_base = torch.from_numpy(tr["base_actions"][:-1])
        nxt_base = torch.from_numpy(tr["base_actions"][1:])
        obs_m = torch.from_numpy(tr["frames_main_u8"][:-1])
        nxt_m = torch.from_numpy(tr["frames_main_u8"][1:])
        obs_w = torch.from_numpy(tr["frames_wrist_u8"][:-1])
        nxt_w = torch.from_numpy(tr["frames_wrist_u8"][1:])

        ep_td = TensorDict(
            {
                "obs": TensorDict(
                    {
                        STATE_KEY: obs_state,
                        BASE_ACTION_KEY: obs_base,
                        MAIN_CAM_KEY: obs_m,
                        WRIST_CAM_KEY: obs_w,
                    },
                    batch_size=[L],
                ),
                "action": torch.from_numpy(tr["action"]),
                "next": TensorDict(
                    {
                        "obs": TensorDict(
                            {
                                STATE_KEY: nxt_state,
                                BASE_ACTION_KEY: nxt_base,
                                MAIN_CAM_KEY: nxt_m,
                                WRIST_CAM_KEY: nxt_w,
                            },
                            batch_size=[L],
                        ),
                        "done": torch.from_numpy(tr["done"]).bool(),
                        "reward": torch.from_numpy(tr["reward"]).float(),
                    },
                    batch_size=[L],
                ),
            },
            batch_size=[L],
        )
        ep_ms = compute_episode_multistep(ep_td, n_steps=self.algo_cfg.n_step, gamma=self.algo_cfg.gamma)
        ep_ms = self.lane_shaper.add_dino_to_episode_tensordict(ep_ms)
        self.online_rb.extend(ep_ms)

        self.online_steps += L
        self.online_episodes += 1
        success = bool(msg.get("success", False))
        if success:
            self.online_successes += 1

        if record_history:
            mode = str(msg.get("mode", "rl"))
            outcome = str(msg.get("outcome", "success" if success else "failed"))
            self._record_episode_outcome(mode=mode, outcome=outcome, success=success, steps=L)
            with self._status_lock:
                rl_ep_count = sum(1 for e in self.episode_history if e.get("mode") == "rl")
            min_rl_eps = min(5, max(1, int(self.algo_cfg.moving_avg_window)))
            if self.is_warmup_done and rl_ep_count >= min_rl_eps and self.moving_avg_sr >= self.best_ma_sr:
                self.best_ma_sr = float(self.moving_avg_sr)
                self.save_best_checkpoint()

    def drain_incoming(self) -> int:
        msgs = self.server.pop_all()
        ingested = 0
        for m in msgs:
            mtype = m.get("type")
            if mtype == "actor_status":
                self.actor_is_running = bool(m.get("running", False))
            elif mtype == "episode_eval":
                self._record_episode_outcome(
                    mode=str(m.get("mode", "eval")),
                    outcome=str(m.get("outcome", "success" if m.get("success", False) else "failed")),
                    success=bool(m.get("success", False)),
                    steps=int(m.get("steps", 0)),
                )
            elif mtype == "episode":
                self._ingest_episode(m)
                ingested += 1
        return ingested

    def _sample_mixed_batch(self):
        on_b = self.online_rb.sample(self.online_batch_size).to(self.device)
        if self.offline_batch_size <= 0:
            return on_b
        off_b = self.offline_rb.sample(self.offline_batch_size).to(self.device)
        return torch.cat([on_b, off_b], dim=0)

    def _run_critic_warmup(self) -> None:
        for _ in range(self.algo_cfg.critic_warmup_steps):
            batch = self._sample_mixed_batch()
            self.lane_shaper.shape_reward(batch, step=0)
            self.agent.update(batch, stddev=0.0, update_actor=False)
        self.critic_warmed_up = True
        self.save_checkpoint(self.ckpt_dir / "agent_latest.pt")
        self._publish_weights()

    def step_training(self) -> dict[str, Any] | None:
        with self._train_lock:
            self.drain_incoming()

            if self.algo_cfg.pause_update_during_episode and self.actor_is_running:
                return None
            if len(self.online_rb) == 0:
                return None
            if not self._forced_warmup_done and self.online_steps < self.algo_cfg.learning_starts:
                return None

            if not self.critic_warmed_up:
                self._run_critic_warmup()

            max_allowed_grads = int(self.online_steps * self.algo_cfg.target_utd)
            if self.grad_steps >= max_allowed_grads:
                return None

            t_sample0 = time.perf_counter()
            batch = self._sample_mixed_batch()
            batch_sample_ms = (time.perf_counter() - t_sample0) * 1000.0

            update_actor = ((self.grad_steps + 1) % max(1, self.algo_cfg.actor_update_cadence)) == 0
            if update_actor:
                if self.algo_cfg.actor_lr_warmup_steps > 0:
                    prog = min(1.0, self.actor_updates / self.algo_cfg.actor_lr_warmup_steps)
                    for pg in self.agent.actor_opt.param_groups:
                        pg["lr"] = self.agent_cfg.actor_lr * prog
                self.actor_updates += 1

            t_lane0 = time.perf_counter()
            lane_stats = self.lane_shaper.shape_reward(batch, step=self.grad_steps)
            lane_shape_ms = (time.perf_counter() - t_lane0) * 1000.0

            stddev = schedule(self.stddev_schedule, self.online_steps)
            t_upd0 = time.perf_counter()
            metrics = self.agent.update(batch, stddev=stddev, update_actor=update_actor)
            grad_update_ms = (time.perf_counter() - t_upd0) * 1000.0
            metrics.update(lane_stats)

            terminal_mask = ~batch["nonterminal"].bool().view(-1)
            metrics["data/terminal_share"] = float(terminal_mask.float().mean().item())
            if terminal_mask.any():
                metrics["data/batch_terminal_R"] = float(batch["next", "reward"].view(-1)[terminal_mask].mean().item())

            self.grad_steps += 1
            actor_lr = float(self.agent.actor_opt.param_groups[0]["lr"])
            ma_sr = float(self.moving_avg_sr)
            ma20_sr = float(self.moving_avg_20_sr)
            base_sr = float(self.baseline_sr)
            eval_sr = float(self.eval_sr)

            metrics["learner/online_steps"] = float(self.online_steps)
            metrics["learner/online_episodes"] = float(self.online_episodes)
            metrics["learner/grad_steps"] = float(self.grad_steps)
            metrics["learner/moving_avg_sr"] = ma_sr
            metrics["learner/moving_avg_20_sr"] = ma20_sr
            metrics["learner/baseline_sr"] = base_sr
            metrics["learner/eval_sr"] = eval_sr
            metrics["learner/best_ma_sr"] = float(self.best_ma_sr)

            metrics["buffer/online_size"] = float(len(self.online_rb))
            metrics["buffer/offline_size"] = float(len(self.offline_rb))
            metrics["training/actor_lr"] = actor_lr
            metrics["training/stddev"] = float(stddev)
            metrics["training/progressive_epsilon"] = float(self.progressive_epsilon)
            metrics["training/grad_steps"] = float(self.grad_steps)
            metrics["training/online_steps"] = float(self.online_steps)
            metrics["timing/batch_sample_ms"] = float(batch_sample_ms)
            metrics["timing/lane_shape_ms"] = float(lane_shape_ms)
            metrics["timing/grad_update_ms"] = float(grad_update_ms)

            if not self.algo_cfg.freeze_e2c and self.grad_steps % 300 == 0:
                metrics.update(self.lane_shaper.update_e2c(num_updates=200))
                self.lane_shaper.initialize_demos()

            scalar_metrics = {
                k: float(v)
                for k, v in metrics.items()
                if not k.startswith("_") and isinstance(v, (int, float, np.number))
            }
            with self._status_lock:
                self._latest_metrics = scalar_metrics

            if self.grad_steps % max(1, self.algo_cfg.weight_publish_interval) == 0 or self.grad_steps == max_allowed_grads:
                self._publish_weights()

            latest_interval = min(200, max(1, self.algo_cfg.checkpoint_interval))
            if self.grad_steps % latest_interval == 0 or self.grad_steps == max_allowed_grads:
                self.save_checkpoint(self.ckpt_dir / "agent_latest.pt")

            if self.algo_cfg.checkpoint_interval > 0 and self.grad_steps % self.algo_cfg.checkpoint_interval == 0:
                self.save_checkpoint(self.ckpt_dir / f"agent_grad_{self.grad_steps}.pt")

            return metrics

    def save_best_checkpoint(self) -> None:
        best_actor_path = self.ckpt_dir / "best_actor.pt"
        tmp_actor = best_actor_path.with_suffix(".pt.tmp")
        torch.save(
            {
                "actor_state": self.agent.actor_state_dict(),
                "best_ma_sr": self.best_ma_sr,
                "online_steps": self.online_steps,
                "online_episodes": self.online_episodes,
                "grad_steps": self.grad_steps,
            },
            tmp_actor,
        )
        tmp_actor.replace(best_actor_path)
        self.save_checkpoint(self.ckpt_dir / "best_agent.pt")

    def save_checkpoint(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        torch.save(
            {
                "agent": self.agent.state_dict(),
                "encoder_opt": self.agent.encoder_opt.state_dict(),
                "critic_opt": self.agent.critic_opt.state_dict(),
                "actor_opt": self.agent.actor_opt.state_dict(),
                "online_steps": self.online_steps,
                "grad_steps": self.grad_steps,
                "actor_updates": self.actor_updates,
                "online_episodes": self.online_episodes,
                "critic_warmed_up": self.critic_warmed_up,
                "forced_warmup_done": self._forced_warmup_done,
                "best_ma_sr": self.best_ma_sr,
            },
            tmp,
        )
        tmp.replace(p)
