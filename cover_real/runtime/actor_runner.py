from __future__ import annotations

import time
import uuid
from typing import Any, Callable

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
    """HIL-SERL / Agentlace-inspired Real-Robot Actor:
    - Zero-jitter ZMQ SUB weight updates (`< 2us` memory swap, optional mid-episode hot-swap)
    - Sub-episode non-blocking LZ4 chunk streaming (`episode_chunk` + `episode_commit`/`episode_abort`)
    - Live Human-in-the-Loop (`[i]` toggle) teleoperation takeover routed to Learner's `intvn_rb`
    """

    def __init__(
        self,
        *,
        wrapped_env: ResidualEnvWrapper,
        agent_cfg: QAgentConfig,
        algo_cfg: RLAlgoConfig,
        client: EpisodeClient,
        weight_store: AtomicWeightStore | None = None,
        teleop: Any | None = None,
        stream_chunk_size: int = 20,
        sync_weights_in_episode: bool = True,
    ):
        self.env = wrapped_env
        self.agent_cfg = agent_cfg
        self.algo_cfg = algo_cfg
        self.client = client
        self.weight_store = weight_store
        self.teleop = teleop
        self.stream_chunk_size = int(stream_chunk_size)
        self.sync_weights_in_episode = bool(sync_weights_in_episode)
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
        self.sync_weights(allow_rpc_fallback=self.weight_store is None)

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
        teleop: Any | None = None,
        stream_chunk_size: int = 20,
        sync_weights_in_episode: bool = True,
        authkey: bytes = DEFAULT_AUTHKEY,
        connect_timeout_s: float = 30.0,
    ) -> ActorRunner:
        """Bootstrap BasePolicy, Normalization stats, and ZMQ SUB weight channel from a remote Learner PC."""
        client = EpisodeClient(host=host, port=port, broadcast_port=broadcast_port, authkey=authkey)
        deadline = time.time() + connect_timeout_s
        last_err = None
        boot = None
        while time.time() < deadline:
            try:
                boot = client.request({"type": "get_bootstrap"}, timeout_ms=5000)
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
        runner = cls.__new__(cls)
        runner.env = wrapped_env
        runner.agent_cfg = agent_cfg
        runner.algo_cfg = algo_cfg
        runner.client = client
        runner.weight_store = None
        runner.teleop = teleop
        runner.stream_chunk_size = int(stream_chunk_size)
        runner.sync_weights_in_episode = bool(sync_weights_in_episode)
        runner.action_dim = wrapped_env.action_dim
        runner.infer_agent = ActorInferenceAgent(
            obs_shape=(3, *IMAGE_SIZE),
            prop_shape=(runner.action_dim,),
            action_dim=runner.action_dim,
            rl_cameras=list(CAMERA_KEYS),
            cfg=agent_cfg,
            residual_actor=True,
        )
        runner.last_weight_mtime = 0
        runner.weight_seq = 0
        runner.warmup_done = False
        runner.learner_online_steps = 0
        runner.learner_grad_steps = 0
        runner.stddev_schedule = f"linear({algo_cfg.stddev_max},{algo_cfg.stddev_min},{algo_cfg.stddev_step})"

        init_w = boot.get("weights")
        if init_w and "actor_state" in init_w:
            runner._apply_weight_payload(init_w)
        return runner

    def _apply_weight_payload(self, payload: dict[str, Any]) -> None:
        self.infer_agent.load_actor_state_dict(payload["actor_state"])
        self.weight_seq = int(payload.get("seq", self.weight_seq + 1))
        self.warmup_done = bool(payload.get("warmup_done", self.warmup_done))
        self.learner_online_steps = int(payload.get("online_steps", self.learner_online_steps))
        self.learner_grad_steps = int(payload.get("grad_steps", self.learner_grad_steps))

    def sync_weights(self, *, allow_rpc_fallback: bool = True) -> bool:
        # 1) Optional 1-PC local atomic file exchange (`os.replace`)
        if self.weight_store is not None:
            self.client.pop_latest_weights()
            payload, new_mtime = self.weight_store.maybe_load_newer(self.last_weight_mtime)
            if payload is None:
                return False
            self._apply_weight_payload(payload)
            self.last_weight_mtime = new_mtime
            return True

        # 2) Primary HIL-SERL / Agentlace path: O(1) non-blocking ZMQ SUB broadcast buffer (< 2us)
        changed = False
        pub_w = self.client.pop_latest_weights()
        if pub_w is not None and int(pub_w.get("seq", 0)) > self.weight_seq:
            self._apply_weight_payload(pub_w)
            changed = True

        if not allow_rpc_fallback:
            return changed

        # 3) Between-episode check over persistent ZMQ REQ socket (covers firewalled PUB port / in-flight race)
        try:
            resp = self.client.request({"type": "get_weights", "since_seq": self.weight_seq}, timeout_ms=1000)
        except Exception:
            return changed

        self.warmup_done = bool(resp.get("warmup_done", self.warmup_done))
        self.learner_online_steps = int(resp.get("online_steps", self.learner_online_steps))
        self.learner_grad_steps = int(resp.get("grad_steps", self.learner_grad_steps))
        if resp.get("updated", False):
            self._apply_weight_payload(resp)
            changed = True
        return changed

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

    @staticmethod
    def _pack_slice(
        states: list[np.ndarray],
        base_acts: list[np.ndarray],
        main_frames: list[np.ndarray],
        wrist_frames: list[np.ndarray],
        actions: list[np.ndarray],
        intervened: list[bool],
        start: int,
        end: int,
    ) -> dict[str, np.ndarray]:
        if end <= start:
            return {"action": np.empty((0,), dtype=np.float32)}
        return {
            "states": np.stack(states[start:end], axis=0),
            "base_actions": np.stack(base_acts[start:end], axis=0),
            "frames_main_u8": np.stack(main_frames[start:end], axis=0),
            "frames_wrist_u8": np.stack(wrist_frames[start:end], axis=0),
            "action": np.stack(actions[start:end], axis=0),
            "intervened": np.asarray(intervened[start:end], dtype=bool),
        }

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
        self.sync_weights(allow_rpc_fallback=True)
        obs, info = self.env.reset(move_to_init=move_to_init, duration=reset_duration)
        curr_u8 = info["uint8_images"]

        ep_id = uuid.uuid4().hex
        self.client.send({"type": "actor_status", "running": True}, buffer_on_fail=False)

        states_list = [obs[STATE_KEY].numpy().copy()]
        base_acts_list = [obs[BASE_ACTION_KEY].numpy().copy()]
        main_frames = [curr_u8[MAIN_CAM_KEY].copy()]
        wrist_frames = [curr_u8[WRIST_CAM_KEY].copy()]
        actions_list: list[np.ndarray] = []
        intervened_list: list[bool] = []
        sent_cursor = 0
        intervening = False

        outcome = "timeout"
        dt = self.env.env.dt

        try:
            for step in range(max_steps):
                t0 = time.perf_counter()
                if self.sync_weights_in_episode:
                    self.sync_weights(allow_rpc_fallback=False)

                mode_tag = (
                    "EVAL"
                    if eval_mode
                    else ("HIL_INTVN" if intervening else ("RL" if self.warmup_done else "WARMUP"))
                )
                if display_cb is not None and "raw_display" in info:
                    display_cb(info["raw_display"], step, mode_tag)

                if intervening and self.teleop is not None and not eval_mode:
                    act_deg = self.teleop.get_action(current_state=info["raw_state"])
                    next_obs, next_info = self.env.step_intervention(act_deg, obs_at=t0 + dt)
                    step_intvn = True
                else:
                    res_act = self._select_residual_action(obs, eval_mode=eval_mode)
                    next_obs, next_info = self.env.step(res_act, obs_at=t0 + dt)
                    step_intvn = False

                next_u8 = next_info["uint8_images"]
                actions_list.append(next_info["scaled_action"].numpy().copy())
                intervened_list.append(step_intvn)
                states_list.append(next_obs[STATE_KEY].numpy().copy())
                base_acts_list.append(next_obs[BASE_ACTION_KEY].numpy().copy())
                main_frames.append(next_u8[MAIN_CAM_KEY].copy())
                wrist_frames.append(next_u8[WRIST_CAM_KEY].copy())

                obs, info = next_obs, next_info

                cur_len = len(actions_list)
                if not eval_mode and self.stream_chunk_size > 0 and (cur_len - sent_cursor) >= self.stream_chunk_size:
                    chunk = self._pack_slice(
                        states_list, base_acts_list, main_frames, wrist_frames, actions_list, intervened_list, sent_cursor, cur_len
                    )
                    self.client.send({"type": "episode_chunk", "episode_id": ep_id, "chunk": chunk})
                    sent_cursor = cur_len

                key = key_poll()
                if key == "i" and self.teleop is not None and not eval_mode:
                    intervening = not intervening
                    if intervening and hasattr(self.teleop, "reset_reference"):
                        self.teleop.reset_reference()
                elif key == "s":
                    outcome = "success"
                    break
                elif key == "f":
                    outcome = "failed"
                    break
                elif key == "x":
                    outcome = "discarded"
                    break
        finally:
            self.client.send({"type": "actor_status", "running": False}, buffer_on_fail=False)

        num_steps = len(actions_list)
        if outcome == "discarded" or num_steps == 0:
            if sent_cursor > 0:
                self.client.send({"type": "episode_abort", "episode_id": ep_id})
            return {"outcome": "discarded", "steps": 0, "intervened_steps": 0, "eval_mode": eval_mode}

        success = outcome == "success"
        intvn_count = int(sum(intervened_list))
        if eval_mode:
            self.client.send({"type": "episode_eval", "success": success, "steps": num_steps})
            return {"outcome": outcome, "steps": num_steps, "intervened_steps": 0, "eval_mode": True}

        tail = self._pack_slice(
            states_list, base_acts_list, main_frames, wrist_frames, actions_list, intervened_list, sent_cursor, num_steps
        )
        self.client.send(
            {
                "type": "episode_commit",
                "episode_id": ep_id,
                "success": success,
                "outcome": outcome,
                "tail": tail,
                "terminal_state": states_list[-1],
                "terminal_main_u8": main_frames[-1],
                "terminal_wrist_u8": wrist_frames[-1],
            }
        )
        return {"outcome": outcome, "steps": num_steps, "intervened_steps": intvn_count, "eval_mode": False}

    def close(self) -> None:
        self.client.close()
