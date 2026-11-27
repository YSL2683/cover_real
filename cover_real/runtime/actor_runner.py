from __future__ import annotations

import time
from typing import Callable

import numpy as np
import torch

from cover_real.constants import BASE_ACTION_KEY, CAMERA_KEYS, IMAGE_SIZE, MAIN_CAM_KEY, STATE_KEY, WRIST_CAM_KEY
from cover_real.envs.real_env import RealRobotEnv
from cover_real.envs.residual_wrapper import ResidualEnvWrapper
from cover_real.policies import load_policy_from_payload
from cover_real.rl.config import QAgentConfig, RLAlgoConfig
from cover_real.rl.normalization import ActionScaler, StateStandardizer
from cover_real.rl.q_agent import ActorInferenceAgent
from cover_real.rl.utils import schedule
from cover_real.runtime.ipc import DEFAULT_AUTHKEY, AtomicWeightStore, EpisodeClient


class ActorRunner:
    """Real-time hardware rollout & data-collection process supporting 1-PC file sync and 2-PC TCP RPC sync."""

    def __init__(
        self,
        *,
        wrapped_env: ResidualEnvWrapper,
        agent_cfg: QAgentConfig,
        algo_cfg: RLAlgoConfig,
        client: EpisodeClient,
        weight_store: AtomicWeightStore | None = None,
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
        self.weight_seq: int = 0
        self.warmup_done: bool = False
        self.learner_online_steps: int = 0
        self.learner_grad_steps: int = 0
        self.stddev_schedule = f"linear({algo_cfg.stddev_max},{algo_cfg.stddev_min},{algo_cfg.stddev_step})"
        self.sync_weights()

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
        authkey: bytes = DEFAULT_AUTHKEY,
        connect_timeout_s: float = 30.0,
    ) -> ActorRunner:
        """Bootstrap BasePolicy, Normalization stats, and initial Actor weights directly from a remote Learner PC."""
        client = EpisodeClient(host=host, port=port, authkey=authkey)
        deadline = time.time() + connect_timeout_s
        last_err = None
        boot = None
        while time.time() < deadline:
            try:
                boot = client.request({"type": "get_bootstrap"})
                break
            except Exception as e:
                last_err = e
                time.sleep(0.5)
        if boot is None:
            raise TimeoutError(f"Could not bootstrap from Learner at {host}:{port} within {connect_timeout_s}s: {last_err}")

        stats = boot["dataset_stats"]
        eff_ddim = ddim_steps if ddim_steps is not None else boot.get("ddim_steps")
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
        runner = cls(
            wrapped_env=wrapped_env,
            agent_cfg=agent_cfg,
            algo_cfg=algo_cfg,
            client=client,
            weight_store=None,
        )
        init_w = boot.get("weights")
        if init_w and "actor_state" in init_w:
            runner.infer_agent.load_actor_state_dict(init_w["actor_state"])
            runner.weight_seq = int(init_w.get("seq", 1))
            runner.warmup_done = bool(init_w.get("warmup_done", False))
            runner.learner_online_steps = int(init_w.get("online_steps", 0))
            runner.learner_grad_steps = int(init_w.get("grad_steps", 0))
        return runner

    def sync_weights(self) -> bool:
        if self.weight_store is not None:
            payload, new_mtime = self.weight_store.maybe_load_newer(self.last_weight_mtime)
            if payload is None:
                return False
            self.infer_agent.load_actor_state_dict(payload["actor_state"])
            self.weight_seq = int(payload.get("seq", self.weight_seq + 1))
            self.warmup_done = bool(payload.get("warmup_done", False))
            self.learner_online_steps = int(payload.get("online_steps", 0))
            self.learner_grad_steps = int(payload.get("grad_steps", 0))
            self.last_weight_mtime = new_mtime
            return True

        try:
            resp = self.client.request({"type": "get_weights", "since_seq": self.weight_seq})
        except Exception:
            return False

        self.warmup_done = bool(resp.get("warmup_done", self.warmup_done))
        self.learner_online_steps = int(resp.get("online_steps", self.learner_online_steps))
        self.learner_grad_steps = int(resp.get("grad_steps", self.learner_grad_steps))
        if resp.get("updated", False):
            self.infer_agent.load_actor_state_dict(resp["actor_state"])
            self.weight_seq = int(resp["seq"])
            return True
        return False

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
        self.sync_weights()
        obs, info = self.env.reset(move_to_init=move_to_init, duration=reset_duration)
        curr_u8 = info["uint8_images"]

        self.client.send({"type": "actor_status", "running": True}, buffer_on_fail=False)

        states_list = [obs[STATE_KEY].numpy().copy()]
        base_acts_list = [obs[BASE_ACTION_KEY].numpy().copy()]
        main_frames = [curr_u8[MAIN_CAM_KEY].copy()]
        wrist_frames = [curr_u8[WRIST_CAM_KEY].copy()]
        actions_list: list[np.ndarray] = []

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

                actions_list.append(next_info["scaled_action"].numpy().copy())
                states_list.append(next_obs[STATE_KEY].numpy().copy())
                base_acts_list.append(next_obs[BASE_ACTION_KEY].numpy().copy())
                main_frames.append(next_u8[MAIN_CAM_KEY].copy())
                wrist_frames.append(next_u8[WRIST_CAM_KEY].copy())

                obs, info = next_obs, next_info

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

        num_steps = len(actions_list)
        if outcome == "discarded" or num_steps == 0:
            actions_list.clear()
            return {"outcome": "discarded", "steps": 0, "eval_mode": eval_mode}

        success = outcome == "success"
        if eval_mode:
            self.client.send({"type": "episode_eval", "success": success, "steps": num_steps})
            return {"outcome": outcome, "steps": num_steps, "eval_mode": True}

        # Zero terminal next base_action
        base_acts_list[-1] = np.zeros(self.action_dim, dtype=np.float32)
        dones = np.zeros(num_steps, dtype=bool)
        dones[-1] = True
        rewards = np.zeros(num_steps, dtype=np.float32)
        if success:
            rewards[-1] = 1.0

        packed = {
            "states": np.stack(states_list, axis=0),
            "base_actions": np.stack(base_acts_list, axis=0),
            "frames_main_u8": np.stack(main_frames, axis=0),
            "frames_wrist_u8": np.stack(wrist_frames, axis=0),
            "action": np.stack(actions_list, axis=0),
            "done": dones,
            "reward": rewards,
        }
        self.client.send({"type": "episode", "success": success, "outcome": outcome, "transitions": packed})
        return {"outcome": outcome, "steps": num_steps, "eval_mode": False}
