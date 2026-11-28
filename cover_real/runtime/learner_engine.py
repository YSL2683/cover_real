from __future__ import annotations

import threading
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
from cover_real.rl.config import QAgentConfig, RLAlgoConfig
from cover_real.rl.normalization import ActionScaler, StateStandardizer
from cover_real.rl.q_agent import QAgent
from cover_real.rl.utils import schedule
from cover_real.runtime.ipc import AtomicWeightStore, EpisodeServer


class LearnerEngine:
    """HIL-SERL / Agentlace-style Decoupled RL Learner:
    - Streams & reassembles incremental `episode_chunk` + `episode_commit`/`episode_abort`
    - Routes HIL human-intervened transitions into dedicated `intvn_rb` (`intvn_data_store`)
    - Broadcasts updated Actor weights non-blockingly over ZMQ PUB (`server.publish_weights`)
    """

    def __init__(
        self,
        *,
        dataset_dir: str | Path,
        bc_ckpt_path: str | Path,
        agent_cfg: QAgentConfig,
        algo_cfg: RLAlgoConfig,
        server: EpisodeServer,
        weight_store: AtomicWeightStore | None = None,
        work_dir: str | Path,
        e2c_dir: str | Path | None = None,
        ddim_steps: int | None = None,
        num_offline_episodes: int | None = None,
        embed_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    ):
        self.agent_cfg = agent_cfg
        self.algo_cfg = algo_cfg
        self.server = server
        self.weight_store = weight_store
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.ckpt_dir = self.work_dir / "checkpoints"
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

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
        base_policy = load_policy_from_payload(bc_payload_cpu, device=self.device, ddim_steps=ddim_steps)

        self.online_batch_size = int(algo_cfg.batch_size * (1.0 - algo_cfg.offline_fraction))
        self.offline_batch_size = algo_cfg.batch_size - self.online_batch_size

        est_offline = max(1, len(dataset) - dataset.num_episodes)
        self.offline_rb = make_replay_buffer(
            max_size=est_offline,
            batch_size=max(1, self.offline_batch_size),
            scratch_dir=self.work_dir / "offline_rb",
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
            scratch_dir=self.work_dir / "online_rb",
        )
        # HIL-SERL dedicated human intervention datastore (`intvn_data_store`)
        self.intvn_rb = make_replay_buffer(
            max_size=algo_cfg.buffer_size,
            batch_size=max(1, self.offline_batch_size),
            scratch_dir=self.work_dir / "intvn_rb",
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
        self.lane_shaper.precompute_buffer_dino(self.offline_rb)
        if e2c_dir is not None and Path(e2c_dir).exists():
            self.lane_shaper.load_pretrained_e2c(e2c_dir)
        self.lane_shaper.initialize_demos()

        self.online_steps = 0
        self.intvn_steps = 0
        self.online_episodes = 0
        self.online_successes = 0
        self.eval_episodes = 0
        self.eval_successes = 0
        self.grad_steps = 0
        self.actor_updates = 0
        self.critic_warmed_up = algo_cfg.critic_warmup_steps <= 0
        self.actor_is_running = False
        self.stddev_schedule = f"linear({algo_cfg.stddev_max},{algo_cfg.stddev_min},{algo_cfg.stddev_step})"

        self._staged_episodes: dict[str, list[dict[str, np.ndarray]]] = {}
        self._weights_lock = threading.Lock()
        self._weight_seq = 0
        self._latest_weights_payload: dict[str, Any] = {}
        self._publish_weights()

        self.server.set_rpc_handler("get_bootstrap", self._rpc_get_bootstrap)
        self.server.set_rpc_handler("get_weights", self._rpc_get_weights)

    def _rpc_get_bootstrap(self, _: dict[str, Any]) -> dict[str, Any]:
        with self._weights_lock:
            weights_copy = dict(self._latest_weights_payload)
        return {**self._bootstrap_payload, "weights": weights_copy}

    def _rpc_get_weights(self, req: dict[str, Any]) -> dict[str, Any]:
        since_seq = int(req.get("since_seq", 0))
        with self._weights_lock:
            cur_seq = self._weight_seq
            warmup_done = (self.online_steps >= self.algo_cfg.learning_starts) and self.critic_warmed_up
            if cur_seq > since_seq:
                return {
                    "ok": True,
                    "updated": True,
                    "seq": cur_seq,
                    "actor_state": self._latest_weights_payload["actor_state"],
                    "online_steps": self.online_steps,
                    "grad_steps": self.grad_steps,
                    "warmup_done": warmup_done,
                }
            return {
                "ok": True,
                "updated": False,
                "seq": cur_seq,
                "online_steps": self.online_steps,
                "grad_steps": self.grad_steps,
                "warmup_done": warmup_done,
            }

    def _publish_weights(self) -> None:
        warmup_done = (self.online_steps >= self.algo_cfg.learning_starts) and self.critic_warmed_up
        actor_sd = self.agent.actor_state_dict()
        with self._weights_lock:
            self._weight_seq += 1
            seq = self._weight_seq
            payload = {
                "seq": seq,
                "actor_state": actor_sd,
                "online_steps": self.online_steps,
                "grad_steps": self.grad_steps,
                "warmup_done": warmup_done,
            }
            self._latest_weights_payload = payload

        # 1) Push asynchronously via ZMQ PUB (`agentlace.publish_network`)
        self.server.publish_weights(payload)

        # 2) Optional local 1-PC atomic file store (`os.replace`)
        if self.weight_store is not None:
            self.weight_store.publish(
                actor_sd,
                online_steps=self.online_steps,
                grad_steps=self.grad_steps,
                warmup_done=warmup_done,
                seq=seq,
            )

    def _handle_episode_chunk(self, msg: dict[str, Any]) -> None:
        ep_id = str(msg["episode_id"])
        self._staged_episodes.setdefault(ep_id, []).append(msg["chunk"])

    def _handle_episode_abort(self, msg: dict[str, Any]) -> None:
        ep_id = str(msg["episode_id"])
        self._staged_episodes.pop(ep_id, None)

    def _handle_episode_commit(self, msg: dict[str, Any]) -> bool:
        ep_id = str(msg["episode_id"])
        chunks = self._staged_episodes.pop(ep_id, [])
        tail = msg.get("tail")
        if tail is not None and int(tail["action"].shape[0]) > 0:
            chunks.append(tail)
        if not chunks:
            return False

        states = np.concatenate([c["states"] for c in chunks] + [msg["terminal_state"][None, :]], axis=0)
        term_base = np.zeros((1, self.action_dim), dtype=np.float32)
        base_actions = np.concatenate([c["base_actions"] for c in chunks] + [term_base], axis=0)
        frames_m = np.concatenate([c["frames_main_u8"] for c in chunks] + [msg["terminal_main_u8"][None, ...]], axis=0)
        frames_w = np.concatenate([c["frames_wrist_u8"] for c in chunks] + [msg["terminal_wrist_u8"][None, ...]], axis=0)
        actions = np.concatenate([c["action"] for c in chunks], axis=0)
        intervened = np.concatenate([c["intervened"] for c in chunks], axis=0).astype(bool)

        L = int(actions.shape[0])
        if L == 0:
            return False
        dones = np.zeros(L, dtype=bool)
        dones[-1] = True
        rewards = np.zeros(L, dtype=np.float32)
        success = bool(msg.get("success", False))
        if success:
            rewards[-1] = 1.0

        self._ingest_episode(
            {
                "success": success,
                "outcome": msg.get("outcome", "timeout"),
                "transitions": {
                    "states": states,
                    "base_actions": base_actions,
                    "frames_main_u8": frames_m,
                    "frames_wrist_u8": frames_w,
                    "action": actions,
                    "done": dones,
                    "reward": rewards,
                    "intervened": intervened,
                },
            }
        )
        return True

    def _ingest_episode(self, msg: dict) -> None:
        tr = msg["transitions"]
        L = int(tr["action"].shape[0])
        if L == 0:
            return

        if "frames_main_u8" in tr:
            obs_state = torch.from_numpy(tr["states"][:-1])
            nxt_state = torch.from_numpy(tr["states"][1:])
            obs_base = torch.from_numpy(tr["base_actions"][:-1])
            nxt_base = torch.from_numpy(tr["base_actions"][1:])
            obs_m = torch.from_numpy(tr["frames_main_u8"][:-1])
            nxt_m = torch.from_numpy(tr["frames_main_u8"][1:])
            obs_w = torch.from_numpy(tr["frames_wrist_u8"][:-1])
            nxt_w = torch.from_numpy(tr["frames_wrist_u8"][1:])
        else:
            obs_state = torch.from_numpy(tr["obs_state"])
            nxt_state = torch.from_numpy(tr["next_obs_state"])
            obs_base = torch.from_numpy(tr["obs_base_action"])
            nxt_base = torch.from_numpy(tr["next_obs_base_action"])
            obs_m = torch.from_numpy(tr["obs_main_u8"])
            nxt_m = torch.from_numpy(tr["next_obs_main_u8"])
            obs_w = torch.from_numpy(tr["obs_wrist_u8"])
            nxt_w = torch.from_numpy(tr["next_obs_wrist_u8"])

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

        # HIL-SERL dual buffer routing: also insert human-intervened transitions into `intvn_rb`
        if "intervened" in tr:
            intvn_mask = torch.as_tensor(tr["intervened"], dtype=torch.bool)
            n_intvn = int(intvn_mask.sum().item())
            if n_intvn > 0:
                self.intvn_rb.extend(ep_ms[intvn_mask])
                self.intvn_steps += n_intvn

        self.online_steps += L
        self.online_episodes += 1
        if bool(msg.get("success", False)):
            self.online_successes += 1

    def drain_incoming(self) -> int:
        msgs = self.server.pop_all()
        ingested = 0
        for m in msgs:
            mtype = m.get("type")
            if mtype == "actor_status":
                self.actor_is_running = bool(m.get("running", False))
            elif mtype == "episode_eval":
                self.eval_episodes += 1
                if bool(m.get("success", False)):
                    self.eval_successes += 1
            elif mtype == "episode_chunk":
                self._handle_episode_chunk(m)
            elif mtype == "episode_abort":
                self._handle_episode_abort(m)
            elif mtype == "episode_commit":
                if self._handle_episode_commit(m):
                    ingested += 1
            elif mtype == "episode":
                self._ingest_episode(m)
                ingested += 1
        return ingested

    def _sample_mixed_batch(self):
        on_b = self.online_rb.sample(self.online_batch_size).to(self.device)
        if self.offline_batch_size <= 0:
            return on_b
        if len(self.intvn_rb) > 0 and self.offline_batch_size >= 2:
            intvn_bs = self.offline_batch_size // 2
            demo_bs = self.offline_batch_size - intvn_bs
            demo_b = self.offline_rb.sample(demo_bs).to(self.device)
            intvn_b = self.intvn_rb.sample(intvn_bs).to(self.device)
            return torch.cat([on_b, demo_b, intvn_b], dim=0)
        off_b = self.offline_rb.sample(self.offline_batch_size).to(self.device)
        return torch.cat([on_b, off_b], dim=0)

    def _run_critic_warmup(self) -> None:
        for _ in range(self.algo_cfg.critic_warmup_steps):
            batch = self._sample_mixed_batch()
            self.lane_shaper.shape_reward(batch, step=0)
            self.agent.update(batch, stddev=0.0, update_actor=False)
        self.critic_warmed_up = True
        self._publish_weights()

    def step_training(self) -> dict[str, float] | None:
        self.drain_incoming()

        if self.algo_cfg.pause_update_during_episode and self.actor_is_running:
            return None
        if self.online_steps < self.algo_cfg.learning_starts or len(self.online_rb) == 0:
            return None

        if not self.critic_warmed_up:
            self._run_critic_warmup()

        max_allowed_grads = int(self.online_steps * self.algo_cfg.target_utd)
        if self.grad_steps >= max_allowed_grads:
            return None

        batch = self._sample_mixed_batch()
        update_actor = ((self.grad_steps + 1) % max(1, self.algo_cfg.actor_update_cadence)) == 0
        if update_actor:
            if self.algo_cfg.actor_lr_warmup_steps > 0:
                prog = min(1.0, self.actor_updates / self.algo_cfg.actor_lr_warmup_steps)
                for pg in self.agent.actor_opt.param_groups:
                    pg["lr"] = self.agent_cfg.actor_lr * prog
            self.actor_updates += 1

        lane_stats = self.lane_shaper.shape_reward(batch, step=self.grad_steps)
        stddev = schedule(self.stddev_schedule, self.online_steps)
        metrics = self.agent.update(batch, stddev=stddev, update_actor=update_actor)
        metrics.update(lane_stats)

        self.grad_steps += 1
        metrics["learner/online_steps"] = float(self.online_steps)
        metrics["learner/intvn_steps"] = float(self.intvn_steps)
        metrics["learner/online_episodes"] = float(self.online_episodes)
        metrics["learner/grad_steps"] = float(self.grad_steps)

        if not self.algo_cfg.freeze_e2c and self.grad_steps % 300 == 0:
            metrics.update(self.lane_shaper.update_e2c(num_updates=200))
            self.lane_shaper.initialize_demos()

        if self.grad_steps % max(1, self.algo_cfg.weight_publish_interval) == 0 or self.grad_steps == max_allowed_grads:
            self._publish_weights()

        if self.algo_cfg.checkpoint_interval > 0 and self.grad_steps % self.algo_cfg.checkpoint_interval == 0:
            self.save_checkpoint(self.ckpt_dir / f"agent_grad_{self.grad_steps}.pt")

        return metrics

    def save_checkpoint(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "agent": self.agent.state_dict(),
                "online_steps": self.online_steps,
                "intvn_steps": self.intvn_steps,
                "grad_steps": self.grad_steps,
                "online_episodes": self.online_episodes,
            },
            p,
        )
