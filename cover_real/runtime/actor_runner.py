from __future__ import annotations

import time
from typing import Callable

import numpy as np
import torch

from cover_real.constants import BASE_ACTION_KEY, CAMERA_KEYS, IMAGE_SIZE, MAIN_CAM_KEY, STATE_KEY, WRIST_CAM_KEY
from cover_real.envs.residual_wrapper import ResidualEnvWrapper
from cover_real.rl.config import QAgentConfig, RLAlgoConfig
from cover_real.rl.q_agent import ActorInferenceAgent
from cover_real.rl.utils import schedule
from cover_real.runtime.ipc import AtomicWeightStore, EpisodeClient


class ActorRunner:
    """Real-time hardware rollout & data-collection process communicating asynchronously with Learner."""

    def __init__(
        self,
        *,
        wrapped_env: ResidualEnvWrapper,
        agent_cfg: QAgentConfig,
        algo_cfg: RLAlgoConfig,
        client: EpisodeClient,
        weight_store: AtomicWeightStore,
    ):
        self.env = wrapped_env
        self.agent_cfg = agent_cfg
        self.algo_cfg = algo_cfg
        self.client = client
        self.weight_store = weight_store
        self.action_dim = wrapped_env.action_dim

        self.infer_agent = ActorInferenceAgent(
            obs_shape=(3, *IMAGE_SIZE),
            prop_shape=(self.action_dim,),
            action_dim=self.action_dim,
            rl_cameras=list(CAMERA_KEYS),
            cfg=agent_cfg,
            residual_actor=True,
        )
        self.last_weight_mtime: int = 0
        self.warmup_done: bool = False
        self.learner_online_steps: int = 0
        self.learner_grad_steps: int = 0
        self.stddev_schedule = f"linear({algo_cfg.stddev_max},{algo_cfg.stddev_min},{algo_cfg.stddev_step})"
        self.sync_weights()

    def sync_weights(self) -> bool:
        payload, new_mtime = self.weight_store.maybe_load_newer(self.last_weight_mtime)
        if payload is None:
            return False
        self.infer_agent.load_actor_state_dict(payload["actor_state"])
        self.warmup_done = bool(payload.get("warmup_done", False))
        self.learner_online_steps = int(payload.get("online_steps", 0))
        self.learner_grad_steps = int(payload.get("grad_steps", 0))
        self.last_weight_mtime = new_mtime
        return True

    def _select_residual_action(self, obs: dict[str, torch.Tensor], *, eval_mode: bool) -> torch.Tensor:
        if eval_mode:
            return self.infer_agent.act(obs, eval_mode=True, stddev=0.0, cpu=True)

        if not self.warmup_done:
            noise = (torch.rand(self.action_dim) * 2.0 - 1.0) * self.algo_cfg.random_action_noise_scale
            if self.algo_cfg.use_base_policy_for_warmup:
                return noise
            return noise - obs[BASE_ACTION_KEY]

        stddev = schedule(self.stddev_schedule, self.learner_online_steps)
        act = self.infer_agent.act(obs, eval_mode=False, stddev=stddev, cpu=True)
        if self.algo_cfg.progressive_clipping_steps > 0:
            factor = min(1.0, self.learner_online_steps / self.algo_cfg.progressive_clipping_steps)
            act = act * factor
        return act

    def run_episode(
        self,
        *,
        key_poll: Callable[[], str | None],
        max_steps: int = 400,
        eval_mode: bool = False,
        move_to_init: bool = True,
        reset_duration: float = 4.0,
        display_cb: Callable[[dict, int, str], None] | None = None,
    ) -> dict:
        """Execute a single episode at real-time control rate and dispatch on completion."""
        self.sync_weights()
        obs, info = self.env.reset(move_to_init=move_to_init, duration=reset_duration)
        curr_u8 = info["uint8_images"]

        self.client.send({"type": "actor_status", "running": True}, buffer_on_fail=False)

        transitions: list[dict[str, np.ndarray]] = []
        outcome = "timeout"
        dt = self.env.env.dt
        mode_tag = "EVAL" if eval_mode else ("RL" if self.warmup_done else "WARMUP")

        try:
            for step in range(max_steps):
                t0 = time.perf_counter()
                if display_cb is not None and "raw_display" in info:
                    display_cb(info["raw_display"], step, mode_tag)

                res_act = self._select_residual_action(obs, eval_mode=eval_mode)
                next_obs, next_info = self.env.step(res_act, obs_at=t0 + dt)
                next_u8 = next_info["uint8_images"]

                transitions.append(
                    {
                        "obs_state": obs[STATE_KEY].numpy().copy(),
                        "obs_base_action": obs[BASE_ACTION_KEY].numpy().copy(),
                        "obs_main_u8": curr_u8[MAIN_CAM_KEY].copy(),
                        "obs_wrist_u8": curr_u8[WRIST_CAM_KEY].copy(),
                        "action": next_info["scaled_action"].numpy().copy(),
                        "next_obs_state": next_obs[STATE_KEY].numpy().copy(),
                        "next_obs_base_action": next_obs[BASE_ACTION_KEY].numpy().copy(),
                        "next_obs_main_u8": next_u8[MAIN_CAM_KEY].copy(),
                        "next_obs_wrist_u8": next_u8[WRIST_CAM_KEY].copy(),
                    }
                )
                obs, info, curr_u8 = next_obs, next_info, next_u8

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
        finally:
            self.client.send({"type": "actor_status", "running": False}, buffer_on_fail=False)

        num_steps = len(transitions)
        if outcome == "discarded" or num_steps == 0:
            transitions.clear()
            return {"outcome": "discarded", "steps": 0, "eval_mode": eval_mode}

        success = outcome == "success"
        if eval_mode:
            self.client.send({"type": "episode_eval", "success": success, "steps": num_steps})
            return {"outcome": outcome, "steps": num_steps, "eval_mode": True}

        # Zero terminal next_obs_base_action (matches offline buffer & ResFiT convention)
        transitions[-1]["next_obs_base_action"] = np.zeros(self.action_dim, dtype=np.float32)
        dones = np.zeros(num_steps, dtype=bool)
        dones[-1] = True
        rewards = np.zeros(num_steps, dtype=np.float32)
        if success:
            rewards[-1] = 1.0

        packed = {
            k: np.stack([t[k] for t in transitions], axis=0)
            for k in transitions[0]
        }
        packed["done"] = dones
        packed["reward"] = rewards

        self.client.send(
            {
                "type": "episode",
                "success": success,
                "outcome": outcome,
                "transitions": packed,
            }
        )
        return {"outcome": outcome, "steps": num_steps, "eval_mode": False}
