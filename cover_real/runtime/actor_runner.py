from __future__ import annotations

import threading
import time
import uuid
from typing import Any, Callable

import numpy as np
import torch

from cover_real.constants import BASE_ACTION_KEY, CAMERA_KEYS, IMAGE_SIZE, MAIN_CAM_KEY, STATE_KEY, WRIST_CAM_KEY
from cover_real.envs.real_env import RealRobotEnv
from cover_real.envs.residual_wrapper import ResidualEnvWrapper
from cover_real.policies import load_policy_from_payload
from cover_real.rl.config import (
    VALID_ACTION_NOISE_SPACES,
    VALID_PROGRESSIVE_GRANULARITIES,
    QAgentConfig,
    RLAlgoConfig,
    compute_ee_noise_magnitudes,
    compute_progressive_epsilon,
)
from cover_real.rl.normalization import ActionScaler, StateStandardizer
from cover_real.rl.q_agent import ActorInferenceAgent
from cover_real.rl.utils import schedule
from cover_real.robots.kinematics import PiperKinematics, perturb_naction_ee_ik
from cover_real.runtime.ipc import DEFAULT_AUTHKEY, EpisodeClient


class ActorRunner:
    """Real-Robot Residual Actor (ResFiT + AgentLace Hybrid):
    - Zero-jitter fixed-policy rollouts during active episodes (Diffusion Base + Residual Actor)
    - Boundary-only weight synchronization from Learner's ZMQ PUB / RPC channel (between episodes)
    - Single-packet LZ4 episodic dispatch to Server PC upon human judgment (`success`/`failed`)
    - Zero-pollution local drop on `discarded`
    - Selectable warmup modes (`hybrid` / `noisy_base` / `pure_base`) + `eval` & `base_eval`
    """

    def __init__(
        self,
        *,
        wrapped_env: ResidualEnvWrapper,
        agent_cfg: QAgentConfig,
        algo_cfg: RLAlgoConfig,
        client: EpisodeClient,
    ):
        self.env = wrapped_env
        self.agent_cfg = agent_cfg
        self.algo_cfg = algo_cfg
        self.client = client
        self.action_dim = wrapped_env.action_dim

        self.infer_agent = ActorInferenceAgent(
            obs_shape=(3, *IMAGE_SIZE),
            prop_shape=(self.action_dim,),
            action_dim=self.action_dim,
            rl_cameras=list(CAMERA_KEYS),
            cfg=agent_cfg,
            residual_actor=True,
        )
        self._init_runtime_state()
        self.sync_weights(allow_rpc_fallback=True)

    def _init_runtime_state(self) -> None:
        self.weight_seq: int = 0
        self.learner_run_name: str = ""
        self.warmup_done: bool = False
        self.learner_online_steps: int = 0
        self.learner_online_episodes: int = 0
        self.learner_grad_steps: int = 0
        self.warmup_mode: str = self.algo_cfg.warmup_mode
        self.warmup_pure_base_episodes: int = int(self.algo_cfg.warmup_pure_base_episodes)
        self.random_action_noise_scale: float = float(self.algo_cfg.random_action_noise_scale)
        self.action_noise_space: str = str(self.algo_cfg.action_noise_space)
        self.ee_pos_scale_m: float = float(self.algo_cfg.ee_pos_scale_m)
        self.ee_rot_scale_deg: float = float(self.algo_cfg.ee_rot_scale_deg)
        self.ee_noise_include_rotation: bool = bool(self.algo_cfg.ee_noise_include_rotation)
        self.ee_noise_clip_sigma: float = float(self.algo_cfg.ee_noise_clip_sigma)
        self.ee_ik_damping: float = float(self.algo_cfg.ee_ik_damping)
        self.ee_ik_max_joint_delta_deg: float = float(self.algo_cfg.ee_ik_max_joint_delta_deg)
        self.stddev_max: float = float(self.algo_cfg.stddev_max)
        self._kinematics: PiperKinematics | None = None
        self.progressive_exploration_enable: bool = bool(self.algo_cfg.progressive_exploration_enable)
        self.progressive_exploration_start_steps: int = int(self.algo_cfg.progressive_exploration_start_steps)
        self.progressive_exploration_end_steps: int = int(self.algo_cfg.progressive_exploration_end_steps)
        self.progressive_exploration_granularity: str = str(self.algo_cfg.progressive_exploration_granularity)
        self._active_ep_use_residual: bool = True
        self._last_step_use_residual: bool | None = None
        self._active_ep_res_steps: int = 0
        self._active_ep_total_steps: int = 0
        self._last_finished_ep_mode: str | None = None
        self._last_finished_ep_use_residual: bool | None = None
        self.moving_avg_sr: float = 0.0
        self.best_ma_sr: float = 0.0
        self.stddev_schedule = f"linear({self.algo_cfg.stddev_max},{self.algo_cfg.stddev_min},{self.algo_cfg.stddev_step})"
        self.mask_gripper_residual: bool = bool(self.agent_cfg.actor.mask_gripper_residual)
        self.infer_agent.actor.set_mask_gripper_residual(self.mask_gripper_residual)
        self._active_ep: dict[str, Any] | None = None

    @classmethod
    def from_remote_learner(
        cls,
        *,
        real_env: RealRobotEnv,
        host: str,
        port: int,
        agent_cfg: QAgentConfig,
        algo_cfg: RLAlgoConfig,
        device: str = "cpu",
        ddim_steps: int | None = None,
        fp16_base: bool = False,
        broadcast_port: int | None = None,
        authkey: bytes = DEFAULT_AUTHKEY,
        connect_timeout_s: float = 60.0,
        bootstrap_timeout_ms: int = 60_000,
    ) -> ActorRunner:
        """Bootstrap BasePolicy, Normalization stats, and ZMQ SUB weight channel from a Learner."""
        client = EpisodeClient(host=host, port=port, broadcast_port=broadcast_port, authkey=authkey)
        deadline = time.time() + connect_timeout_s
        last_err = None
        boot = None
        while time.time() < deadline:
            rem_ms = int((deadline - time.time()) * 1000)
            if rem_ms <= 0:
                break
            per_call_ms = max(1000, min(int(bootstrap_timeout_ms), rem_ms))
            try:
                boot = client.request({"type": "get_bootstrap"}, timeout_ms=per_call_ms)
                break
            except Exception as e:
                last_err = e
                time.sleep(0.3)
        if boot is None:
            client.close()
            raise TimeoutError(
                f"Could not bootstrap from Learner at {host}:{port} within {connect_timeout_s}s: {last_err}"
            )

        stats = boot["dataset_stats"]
        boot_ddim = boot.get("ddim_steps")
        if boot_ddim is not None:
            if ddim_steps is not None and int(ddim_steps) != int(boot_ddim):
                print(
                    f"[Actor] WARNING: Local ddim_steps={ddim_steps} differs from Learner ddim_steps={boot_ddim}; "
                    f"using Learner ddim_steps={boot_ddim} to match offline buffer.",
                    flush=True,
                )
            eff_ddim = int(boot_ddim)
        else:
            eff_ddim = ddim_steps
        boot_action_scale = boot.get("action_scale")
        if boot_action_scale is not None:
            agent_cfg.actor.action_scale = float(boot_action_scale)
        base_policy = load_policy_from_payload(boot["bc_payload"], device=device, ddim_steps=eff_ddim)
        scaler = ActionScaler.from_dataset_stats(stats["action"], action_scale=agent_cfg.actor.action_scale)
        stdizer = StateStandardizer.from_dataset_stats(stats[STATE_KEY])
        wrapped_env = ResidualEnvWrapper(
            env=real_env,
            base_policy=base_policy,
            action_scaler=scaler,
            state_standardizer=stdizer,
            device=device,
            fp16_base=fp16_base,
        )
        runner = cls.__new__(cls)
        runner.env = wrapped_env
        runner.agent_cfg = agent_cfg
        runner.algo_cfg = algo_cfg
        runner.client = client
        runner.action_dim = wrapped_env.action_dim
        runner.infer_agent = ActorInferenceAgent(
            obs_shape=(3, *IMAGE_SIZE),
            prop_shape=(runner.action_dim,),
            action_dim=runner.action_dim,
            rl_cameras=list(CAMERA_KEYS),
            cfg=agent_cfg,
            residual_actor=True,
        )
        runner._init_runtime_state()
        runner.learner_run_name = str(boot.get("run_name") or "")

        init_w = boot.get("weights")
        if init_w and "actor_state" in init_w:
            runner._apply_weight_payload(init_w)
        return runner

    def _update_metadata_from_payload(self, payload: dict[str, Any]) -> None:
        if payload.get("run_name"):
            self.learner_run_name = str(payload["run_name"])
        self.warmup_done = bool(payload.get("warmup_done", self.warmup_done))
        self.learner_online_steps = int(payload.get("online_steps", self.learner_online_steps))
        self.learner_online_episodes = int(payload.get("online_episodes", self.learner_online_episodes))
        self.learner_grad_steps = int(payload.get("grad_steps", self.learner_grad_steps))
        self.warmup_mode = str(payload.get("warmup_mode", self.warmup_mode))
        self.warmup_pure_base_episodes = int(payload.get("warmup_pure_base_episodes", self.warmup_pure_base_episodes))
        self.random_action_noise_scale = float(
            payload.get("random_action_noise_scale", self.random_action_noise_scale)
        )
        space = payload.get("action_noise_space", self.action_noise_space)
        if space in VALID_ACTION_NOISE_SPACES:
            self.action_noise_space = str(space)
        self.ee_pos_scale_m = float(payload.get("ee_pos_scale_m", self.ee_pos_scale_m))
        self.ee_rot_scale_deg = float(payload.get("ee_rot_scale_deg", self.ee_rot_scale_deg))
        self.ee_noise_include_rotation = bool(
            payload.get("ee_noise_include_rotation", self.ee_noise_include_rotation)
        )
        self.ee_noise_clip_sigma = float(payload.get("ee_noise_clip_sigma", self.ee_noise_clip_sigma))
        self.ee_ik_damping = float(payload.get("ee_ik_damping", self.ee_ik_damping))
        self.ee_ik_max_joint_delta_deg = float(
            payload.get("ee_ik_max_joint_delta_deg", self.ee_ik_max_joint_delta_deg)
        )
        if "stddev_max" in payload and payload["stddev_max"] is not None:
            self.stddev_max = float(payload["stddev_max"])
        self.progressive_exploration_enable = bool(
            payload.get("progressive_exploration_enable", self.progressive_exploration_enable)
        )
        self.progressive_exploration_start_steps = int(
            payload.get("progressive_exploration_start_steps", self.progressive_exploration_start_steps)
        )
        self.progressive_exploration_end_steps = int(
            payload.get("progressive_exploration_end_steps", self.progressive_exploration_end_steps)
        )
        gran = payload.get("progressive_exploration_granularity", self.progressive_exploration_granularity)
        if gran in VALID_PROGRESSIVE_GRANULARITIES:
            self.progressive_exploration_granularity = str(gran)
        std_sched = payload.get("stddev_schedule")
        if std_sched:
            self.stddev_schedule = str(std_sched)
        if "mask_gripper_residual" in payload and payload["mask_gripper_residual"] is not None:
            self.mask_gripper_residual = bool(payload["mask_gripper_residual"])
            self.infer_agent.actor.set_mask_gripper_residual(self.mask_gripper_residual)
        self.moving_avg_sr = float(payload.get("moving_avg_sr", self.moving_avg_sr))
        self.best_ma_sr = float(payload.get("best_ma_sr", self.best_ma_sr))

    def _apply_weight_payload(self, payload: dict[str, Any]) -> None:
        if "actor_state" in payload:
            self.infer_agent.load_actor_state_dict(payload["actor_state"])
        self.weight_seq = int(payload.get("seq", self.weight_seq + 1))
        self._update_metadata_from_payload(payload)

    def sync_weights(self, *, allow_rpc_fallback: bool = True) -> bool:
        """Synchronize latest Learner weights & warmup state at episode boundaries."""
        changed = False
        pub_w = self.client.pop_latest_weights()
        if pub_w is not None and int(pub_w.get("seq", 0)) > self.weight_seq:
            self._apply_weight_payload(pub_w)
            changed = True

        if not allow_rpc_fallback:
            return changed

        try:
            resp = self.client.request({"type": "get_weights", "since_seq": self.weight_seq}, timeout_ms=1000)
        except Exception:
            return changed

        self._update_metadata_from_payload(resp)
        if resp.get("updated", False):
            self._apply_weight_payload(resp)
            changed = True
        return changed

    def _resolve_episode_mode(self, rollout_kind: str) -> str:
        if rollout_kind not in ("train", "eval", "base_eval"):
            raise ValueError(f"Unknown rollout_kind {rollout_kind!r}; expected 'train', 'eval', or 'base_eval'")
        if rollout_kind == "base_eval":
            return "base_eval"
        if rollout_kind == "eval":
            return "eval"
        if not self.warmup_done:
            if self.warmup_mode == "pure_base" or (
                self.warmup_mode == "hybrid" and self.learner_online_episodes < self.warmup_pure_base_episodes
            ):
                return "warmup_pure"
            return "warmup_noisy"
        return "rl"

    @property
    def current_progressive_epsilon(self) -> float:
        if not self.progressive_exploration_enable:
            return 1.0
        live_steps = self.learner_online_steps + (len(self._active_ep["actions"]) if self._active_ep is not None else 0)
        return compute_progressive_epsilon(
            live_steps,
            self.progressive_exploration_start_steps,
            self.progressive_exploration_end_steps,
        )

    def _get_kinematics(self) -> PiperKinematics:
        env_kin = getattr(getattr(self.env, "env", None), "_kinematics", None)
        if env_kin is not None:
            return env_kin
        if self._kinematics is None:
            self._kinematics = PiperKinematics()
        return self._kinematics

    def _get_joint_limits_deg(self) -> tuple[np.ndarray, np.ndarray] | None:
        return getattr(getattr(self.env, "env", None), "joint_limits_deg", None)

    def _record_step_residual_active(self, active: bool) -> None:
        self._last_step_use_residual = bool(active)
        if self._active_ep is not None:
            self._active_ep_total_steps += 1
            if active:
                self._active_ep_res_steps += 1

    def get_runtime_noise_status(self) -> dict[str, Any]:
        """Return thread-safe ground-truth snapshot of active noise space/level and Policy Decorator status."""
        ep = self._active_ep
        active_episode = ep is not None
        ep_steps = len(ep["actions"]) if ep is not None else 0
        live_steps = self.learner_online_steps + ep_steps
        pd_enable = bool(self.progressive_exploration_enable)
        pd_gran = str(self.progressive_exploration_granularity)
        pd_start = int(self.progressive_exploration_start_steps)
        pd_end = int(self.progressive_exploration_end_steps)
        pd_eps = compute_progressive_epsilon(live_steps, pd_start, pd_end) if pd_enable else 1.0

        episode_mode = str(ep["episode_mode"]) if ep is not None else self._resolve_episode_mode("train")
        rollout_kind = str(ep["rollout_kind"]) if ep is not None else "train"
        noise_space = str(self.action_noise_space)

        if not active_episode:
            policy_decorator_state = "idle_preview"
            if episode_mode == "warmup_noisy":
                residual_active = False
                noise_scale = float(self.random_action_noise_scale)
                noise_active = noise_scale > 0.0
                noise_distribution = "uniform" if noise_active else "none"
            elif episode_mode == "warmup_pure":
                residual_active = False
                noise_scale = 0.0
                noise_active = False
                noise_distribution = "none"
            else:
                eff_std = float(schedule(self.stddev_schedule, self.learner_online_steps))
                residual_active = (not pd_enable) or (pd_eps > 0.0)
                noise_scale = eff_std
                noise_active = (eff_std > 0.0) and residual_active
                noise_distribution = "truncated_normal" if noise_active else "none"
        elif episode_mode == "base_eval":
            policy_decorator_state = "bypass_base_eval"
            residual_active = False
            noise_scale = 0.0
            noise_active = False
            noise_distribution = "none"
        elif episode_mode == "warmup_pure":
            policy_decorator_state = "warmup_pure"
            residual_active = False
            noise_scale = 0.0
            noise_active = False
            noise_distribution = "none"
        elif episode_mode == "warmup_noisy":
            policy_decorator_state = "warmup_noisy"
            residual_active = False
            noise_scale = float(self.random_action_noise_scale)
            noise_active = noise_scale > 0.0
            noise_distribution = "uniform" if noise_active else "none"
        elif episode_mode == "eval":
            policy_decorator_state = "eval_always_on"
            residual_active = True
            noise_scale = 0.0
            noise_active = False
            noise_distribution = "none"
        else:
            eff_std = float(schedule(self.stddev_schedule, self.learner_online_steps))
            if not pd_enable:
                policy_decorator_state = "disabled_always_on"
                residual_active = True
                noise_scale = eff_std
                noise_active = eff_std > 0.0
                noise_distribution = "truncated_normal" if noise_active else "none"
            elif pd_gran == "episode":
                if self._active_ep_use_residual:
                    policy_decorator_state = "ep_active"
                    residual_active = True
                    noise_scale = eff_std
                    noise_active = eff_std > 0.0
                    noise_distribution = "truncated_normal" if noise_active else "none"
                else:
                    policy_decorator_state = "ep_pure_base"
                    residual_active = False
                    noise_scale = 0.0
                    noise_active = False
                    noise_distribution = "none"
            else:
                policy_decorator_state = "step_stochastic"
                last_step = self._last_step_use_residual
                residual_active = bool(last_step) if last_step is not None else (pd_eps > 0.0)
                noise_scale = eff_std
                noise_active = (eff_std > 0.0) and (pd_eps > 0.0)
                noise_distribution = "truncated_normal" if noise_active else "none"

        if noise_space == "ee_ik" and noise_active and noise_scale > 0.0:
            pos_m, rot_deg = compute_ee_noise_magnitudes(
                noise_scale,
                pos_scale_m=self.ee_pos_scale_m,
                rot_scale_deg=self.ee_rot_scale_deg,
                include_rotation=self.ee_noise_include_rotation,
            )
            ee_pos_mm = round(pos_m * 1000.0, 3)
            ee_rot_deg = round(rot_deg, 3)
        else:
            ee_pos_mm = 0.0
            ee_rot_deg = 0.0

        return {
            "active_episode": active_episode,
            "episode_mode": episode_mode,
            "rollout_kind": rollout_kind,
            "action_scale": float(self.agent_cfg.actor.action_scale),
            "mask_gripper_residual": bool(self.mask_gripper_residual),
            "residual_active": bool(residual_active),
            "policy_decorator_enable": pd_enable,
            "policy_decorator_granularity": pd_gran,
            "policy_decorator_epsilon": float(pd_eps),
            "policy_decorator_start_steps": pd_start,
            "policy_decorator_end_steps": pd_end,
            "policy_decorator_state": policy_decorator_state,
            "active_ep_use_residual": bool(self._active_ep_use_residual) if active_episode else None,
            "last_step_use_residual": self._last_step_use_residual,
            "step_res_active_count": int(self._active_ep_res_steps),
            "step_total_count": int(self._active_ep_total_steps),
            "last_finished_ep_mode": self._last_finished_ep_mode,
            "last_finished_ep_use_residual": self._last_finished_ep_use_residual,
            "noise_active": bool(noise_active),
            "noise_space": noise_space,
            "noise_distribution": noise_distribution,
            "noise_scale": float(noise_scale),
            "ee_pos_mm": ee_pos_mm,
            "ee_rot_deg": ee_rot_deg,
            "ee_noise_include_rotation": bool(self.ee_noise_include_rotation),
            "ee_noise_clip_sigma": float(self.ee_noise_clip_sigma),
            "ee_pos_scale_m": float(self.ee_pos_scale_m),
            "ee_rot_scale_deg": float(self.ee_rot_scale_deg),
        }

    def _select_residual_action(self, obs: dict[str, torch.Tensor], *, episode_mode: str) -> torch.Tensor:
        if episode_mode in ("base_eval", "warmup_pure"):
            self._record_step_residual_active(False)
            return torch.zeros(self.action_dim, dtype=torch.float32)
        if episode_mode == "eval":
            self._record_step_residual_active(True)
            return self.infer_agent.act(obs, eval_mode=True, stddev=0.0, cpu=True)
        if episode_mode == "warmup_noisy":
            self._record_step_residual_active(False)
            if self.action_noise_space == "ee_ik" and self.action_dim >= 6:
                w_pos_m, w_rot_deg = compute_ee_noise_magnitudes(
                    self.random_action_noise_scale,
                    pos_scale_m=self.ee_pos_scale_m,
                    rot_scale_deg=self.ee_rot_scale_deg,
                    include_rotation=self.ee_noise_include_rotation,
                )
                _, act = perturb_naction_ee_ik(
                    base_naction=obs[BASE_ACTION_KEY],
                    residual_naction=torch.zeros(self.action_dim, dtype=torch.float32),
                    action_scaler=self.env.action_scaler,
                    kinematics=self._get_kinematics(),
                    pos_noise_m=w_pos_m,
                    rot_noise_deg=w_rot_deg,
                    distribution="uniform",
                    mask_gripper=self.mask_gripper_residual,
                    joint_limits_deg=self._get_joint_limits_deg(),
                    damping=self.ee_ik_damping,
                    max_joint_delta_deg=self.ee_ik_max_joint_delta_deg,
                    max_iters=8,
                )
                return act
            act = (torch.rand(self.action_dim) * 2.0 - 1.0) * self.random_action_noise_scale
            if self.mask_gripper_residual and self.action_dim > 0:
                act[-1] = 0.0
            return act

        if self.progressive_exploration_enable:
            if self.progressive_exploration_granularity == "episode":
                if not self._active_ep_use_residual:
                    self._record_step_residual_active(False)
                    return torch.zeros(self.action_dim, dtype=torch.float32)
            else:
                eps = self.current_progressive_epsilon
                if eps <= 0.0 or (eps < 1.0 and float(torch.rand(1).item()) >= eps):
                    self._record_step_residual_active(False)
                    return torch.zeros(self.action_dim, dtype=torch.float32)

        self._record_step_residual_active(True)

        stddev = schedule(self.stddev_schedule, self.learner_online_steps)
        if self.action_noise_space == "ee_ik" and self.action_dim >= 6:
            mu_res = self.infer_agent.act(obs, eval_mode=True, stddev=0.0, cpu=True)
            if self.algo_cfg.progressive_clipping_steps > 0:
                factor = min(1.0, self.learner_online_steps / self.algo_cfg.progressive_clipping_steps)
                mu_res = mu_res * factor
            if stddev <= 0.0:
                return mu_res
            rl_pos_m, rl_rot_deg = compute_ee_noise_magnitudes(
                float(stddev),
                pos_scale_m=self.ee_pos_scale_m,
                rot_scale_deg=self.ee_rot_scale_deg,
                include_rotation=self.ee_noise_include_rotation,
            )
            _, act = perturb_naction_ee_ik(
                base_naction=obs[BASE_ACTION_KEY],
                residual_naction=mu_res,
                action_scaler=self.env.action_scaler,
                kinematics=self._get_kinematics(),
                pos_noise_m=rl_pos_m,
                rot_noise_deg=rl_rot_deg,
                distribution="truncated_normal",
                clip_sigma=self.ee_noise_clip_sigma,
                mask_gripper=self.mask_gripper_residual,
                joint_limits_deg=self._get_joint_limits_deg(),
                damping=self.ee_ik_damping,
                max_joint_delta_deg=self.ee_ik_max_joint_delta_deg,
                max_iters=8,
            )
            return act

        act = self.infer_agent.act(obs, eval_mode=False, stddev=stddev, cpu=True)
        if self.algo_cfg.progressive_clipping_steps > 0:
            factor = min(1.0, self.learner_online_steps / self.algo_cfg.progressive_clipping_steps)
            act = act * factor
        return act

    def begin_episode(
        self,
        *,
        rollout_kind: str = "train",
        move_to_init: bool = False,
        reset_duration: float = 4.0,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Sync weights at episode boundary, reset env if requested, and start buffering rollout."""
        if self._active_ep is not None:
            raise RuntimeError("An episode is already active; call finalize_episode() first.")

        self.sync_weights(allow_rpc_fallback=True)
        episode_mode = self._resolve_episode_mode(rollout_kind)
        if (
            episode_mode == "rl"
            and self.progressive_exploration_enable
            and self.progressive_exploration_granularity == "episode"
        ):
            eps = self.current_progressive_epsilon
            self._active_ep_use_residual = bool(float(torch.rand(1).item()) < eps)
        else:
            self._active_ep_use_residual = True
        self._active_ep_res_steps = 0
        self._active_ep_total_steps = 0
        if episode_mode == "eval":
            self._last_step_use_residual = True
        elif episode_mode == "rl":
            if self.progressive_exploration_enable and self.progressive_exploration_granularity == "step":
                self._last_step_use_residual = None
            elif self.progressive_exploration_enable and self.progressive_exploration_granularity == "episode":
                self._last_step_use_residual = bool(self._active_ep_use_residual)
            else:
                self._last_step_use_residual = True
        else:
            self._last_step_use_residual = False
        obs, info = self.env.safe_reset(
            open_gripper_first=True,
            move_to_init=move_to_init,
            duration=reset_duration,
            cancel_event=cancel_event,
        )
        curr_u8 = info["uint8_images"]

        self.client.send({"type": "actor_status", "running": True}, buffer_on_fail=False)
        self._active_ep = {
            "ep_id": uuid.uuid4().hex,
            "rollout_kind": rollout_kind,
            "episode_mode": episode_mode,
            "eval_mode": rollout_kind in ("eval", "base_eval"),
            "obs": obs,
            "info": info,
            "states": [obs[STATE_KEY].numpy().copy()],
            "base_acts": [obs[BASE_ACTION_KEY].numpy().copy()],
            "main_frames": [curr_u8[MAIN_CAM_KEY].copy()],
            "wrist_frames": [curr_u8[WRIST_CAM_KEY].copy()],
            "actions": [],
        }
        return {"episode_mode": episode_mode, "rollout_kind": rollout_kind, "obs": obs, "info": info}

    def step_once(
        self,
        *,
        obs_at: float | None = None,
        skip_sleep: bool = False,
    ) -> tuple[dict[str, torch.Tensor], dict, int]:
        """Execute one zero-jitter fixed-policy control step and buffer transition in Actor RAM."""
        if self._active_ep is None:
            raise RuntimeError("No active episode; call begin_episode() first.")
        ep = self._active_ep
        res_act = self._select_residual_action(ep["obs"], episode_mode=ep["episode_mode"])
        next_obs, next_info = self.env.step(res_act, skip_sleep=skip_sleep, obs_at=obs_at)
        next_u8 = next_info["uint8_images"]

        ep["actions"].append(next_info["scaled_action"].numpy().copy())
        ep["states"].append(next_obs[STATE_KEY].numpy().copy())
        ep["base_acts"].append(next_obs[BASE_ACTION_KEY].numpy().copy())
        ep["main_frames"].append(next_u8[MAIN_CAM_KEY].copy())
        ep["wrist_frames"].append(next_u8[WRIST_CAM_KEY].copy())
        ep["obs"] = next_obs
        ep["info"] = next_info
        return next_obs, next_info, len(ep["actions"])

    def finalize_episode(self, outcome: str) -> dict[str, Any]:
        """Commit (`success`/`failed`/`timeout`) or drop (`discarded`) buffered episode via async ZMQ."""
        if self._active_ep is None:
            raise RuntimeError("No active episode to finalize.")
        ep = self._active_ep
        self._active_ep = None
        ep_mode = str(ep["episode_mode"])
        if ep_mode == "eval":
            used_res = True
        elif ep_mode == "rl":
            if not self.progressive_exploration_enable or self.progressive_exploration_granularity == "episode":
                used_res = bool(self._active_ep_use_residual)
            else:
                used_res = self._active_ep_res_steps > 0
        else:
            used_res = False
        self._last_finished_ep_mode = ep_mode
        self._last_finished_ep_use_residual = used_res

        try:
            num_steps = len(ep["actions"])
            if outcome == "discarded" or num_steps == 0:
                return {
                    "outcome": "discarded",
                    "steps": 0,
                    "eval_mode": ep["eval_mode"],
                    "episode_mode": ep["episode_mode"],
                }

            success = outcome == "success"
            if ep["eval_mode"]:
                self.client.send(
                    {
                        "type": "episode_eval",
                        "success": success,
                        "outcome": outcome,
                        "mode": ep["episode_mode"],
                        "steps": num_steps,
                    }
                )
                return {
                    "outcome": outcome,
                    "steps": num_steps,
                    "eval_mode": True,
                    "episode_mode": ep["episode_mode"],
                }

            dones = np.zeros(num_steps, dtype=bool)
            dones[-1] = True
            rewards = np.zeros(num_steps, dtype=np.float32)
            if success:
                rewards[-1] = 1.0
            base_arr = np.stack(ep["base_acts"], axis=0)
            base_arr[-1] = 0.0

            self.client.send(
                {
                    "type": "episode",
                    "episode_id": ep["ep_id"],
                    "success": success,
                    "outcome": outcome,
                    "mode": ep["episode_mode"],
                    "transitions": {
                        "states": np.stack(ep["states"], axis=0),
                        "base_actions": base_arr,
                        "frames_main_u8": np.stack(ep["main_frames"], axis=0),
                        "frames_wrist_u8": np.stack(ep["wrist_frames"], axis=0),
                        "action": np.stack(ep["actions"], axis=0),
                        "done": dones,
                        "reward": rewards,
                    },
                }
            )
            return {
                "outcome": outcome,
                "steps": num_steps,
                "eval_mode": False,
                "episode_mode": ep["episode_mode"],
            }
        finally:
            self.client.send({"type": "actor_status", "running": False}, buffer_on_fail=False)

    def run_episode(
        self,
        *,
        key_poll: Callable[[], str | None],
        max_steps: int = 450,
        eval_mode: bool = False,
        rollout_kind: str | None = None,
        move_to_init: bool = True,
        reset_duration: float = 4.0,
        display_cb: Callable[[dict, int, str], None] | None = None,
    ) -> dict[str, Any]:
        kind = rollout_kind if rollout_kind is not None else ("eval" if eval_mode else "train")
        started = self.begin_episode(
            rollout_kind=kind,
            move_to_init=move_to_init,
            reset_duration=reset_duration,
        )
        ep_mode = started["episode_mode"]
        dt = self.env.env.dt
        outcome = "timeout"
        completed = False

        try:
            for step in range(max_steps):
                t0 = time.perf_counter()
                if display_cb is not None and self._active_ep is not None and "raw_display" in self._active_ep["info"]:
                    display_cb(self._active_ep["info"]["raw_display"], step, ep_mode.upper())

                self.step_once(obs_at=t0 + dt)
                healthy, reason = self.env.env.check_sensor_health()
                if not healthy:
                    self.env.env.robot.emergency_stop()
                    print(f"[Actor] WATCHDOG STOP: {reason}", flush=True)
                    outcome = "discarded"
                    break

                key = key_poll()
                if key == "s":
                    outcome = "success"
                    break
                if key == "f":
                    outcome = "failed"
                    break
                if key == "x":
                    outcome = "discarded"
                    break
            res = self.finalize_episode(outcome)
            completed = True
            return res
        finally:
            if not completed and self._active_ep is not None:
                self.finalize_episode("discarded")

    def close(self) -> None:
        self.client.close()
