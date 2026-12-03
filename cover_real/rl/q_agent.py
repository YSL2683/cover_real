from __future__ import annotations

import copy
from typing import Any
import torchvision.transforms.functional as TF
import torch
from torch import nn

from cover_real.constants import BASE_ACTION_KEY, RL_VIT_IMAGE_SIZE, STATE_KEY
from cover_real.rl import utils
from cover_real.rl.actor import Actor
from cover_real.rl.config import QAgentConfig
from cover_real.rl.critic import Critic
from cover_real.rl.min_vit import VitEncoder


def _build_encoders(obs_shape: tuple[int, int, int], rl_cameras: list[str], cfg: QAgentConfig) -> nn.ModuleList:
    return nn.ModuleList([VitEncoder(obs_shape, cfg.vit).to(cfg.device) for _ in rl_cameras])


def _encode_cameras(
    encoders: nn.ModuleList,
    rl_cameras: list[str],
    obs: dict[str, torch.Tensor],
    aug: utils.RandomShiftsAug | None = None,
) -> torch.Tensor:
    feats = []
    for idx, cam_name in enumerate(rl_cameras):
        data = obs[cam_name]
        data = data.float().div(255.0) if data.dtype == torch.uint8 else data.float()
        data = TF.resize(data, list(RL_VIT_IMAGE_SIZE), antialias=True)
        if aug is not None:
            data = aug(data)
        feats.append(encoders[idx](data, flatten=False))
    return torch.cat(feats, dim=1)


class ActorInferenceAgent(nn.Module):
    """Lightweight inference-only residual policy (encoders + actor only) for the Actor process."""

    def __init__(
        self,
        obs_shape: tuple[int, int, int],
        prop_shape: tuple[int],
        action_dim: int,
        rl_cameras: list[str],
        cfg: QAgentConfig,
        residual_actor: bool = True,
    ):
        super().__init__()
        self.rl_cameras = list(rl_cameras)
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        self.encoders = _build_encoders(obs_shape, self.rl_cameras, cfg)
        repr_dim = int(self.encoders[0].repr_dim) * len(self.rl_cameras)
        patch_dim = int(self.encoders[0].patch_repr_dim)
        prop_dim = prop_shape[0] if cfg.use_prop else 0
        self.actor = Actor(repr_dim, patch_dim, prop_dim, action_dim, cfg.actor, residual_actor=residual_actor)
        self.to(self.device)
        self.eval()

    def load_actor_state_dict(self, state: dict[str, dict]) -> None:
        self.encoders.load_state_dict(state["encoders"])
        self.actor.load_state_dict(state["actor"])
        self.eval()

    @torch.no_grad()
    def act(self, obs: dict[str, torch.Tensor], *, eval_mode: bool = False, stddev: float = 0.0, cpu: bool = True) -> torch.Tensor:
        self.eval()
        should_unsqueeze = obs[self.rl_cameras[0]].dim() == 3
        batched = {
            k: (v.unsqueeze(0) if should_unsqueeze else v).to(self.device)
            for k, v in obs.items()
            if isinstance(v, torch.Tensor)
        }
        batched["feat"] = _encode_cameras(self.encoders, self.rl_cameras, batched, aug=None)
        dist = self.actor(batched, stddev)
        action = dist.mean if eval_mode else dist.sample(clip=None)
        if should_unsqueeze:
            action = action.squeeze(0)
        return action.detach().cpu() if cpu else action.detach()


class QAgent(nn.Module):
    """Full Residual TD3 / REDQ Learner agent with ViT encoders, ensemble critics, and residual actor."""

    def __init__(
        self,
        obs_shape: tuple[int, int, int],
        prop_shape: tuple[int],
        action_dim: int,
        rl_cameras: list[str],
        cfg: QAgentConfig,
        residual_actor: bool = True,
    ):
        super().__init__()
        self.rl_cameras = list(rl_cameras)
        self.cfg = cfg
        self.residual_actor = residual_actor
        self.device = torch.device(cfg.device)

        self.encoders = _build_encoders(obs_shape, self.rl_cameras, cfg)
        repr_dim = int(self.encoders[0].repr_dim) * len(self.rl_cameras)
        patch_dim = int(self.encoders[0].patch_repr_dim)
        prop_dim = prop_shape[0] if cfg.use_prop else 0

        self.critic = Critic(repr_dim, patch_dim, prop_dim, action_dim, cfg.critic)
        self.actor = Actor(repr_dim, patch_dim, prop_dim, action_dim, cfg.actor, residual_actor=residual_actor)
        self.critic_target = copy.deepcopy(self.critic)
        self.actor_target = copy.deepcopy(self.actor)

        if cfg.freeze_encoder:
            for p in self.encoders.parameters():
                p.requires_grad = False

        self.encoder_opt = torch.optim.AdamW(self.encoders.parameters(), lr=cfg.critic_lr)
        self.critic_opt = torch.optim.AdamW(self.critic.parameters(), lr=cfg.critic_lr)
        self.actor_opt = torch.optim.AdamW(self.actor.parameters(), lr=cfg.actor_lr)
        self.aug = utils.RandomShiftsAug(pad=4)

        self.critic_target.train(False)
        self.train(True)
        self.to(self.device)

    def train(self, training: bool = True):
        self.training = training
        self.encoders.train(training)
        self.actor.train(training)
        self.critic.train(training)
        return self

    def actor_state_dict(self) -> dict[str, dict]:
        return {
            "encoders": {k: v.detach().cpu() for k, v in self.encoders.state_dict().items()},
            "actor": {k: v.detach().cpu() for k, v in self.actor.state_dict().items()},
        }

    def act(self, obs: dict[str, torch.Tensor], *, eval_mode: bool = False, stddev: float = 0.0, cpu: bool = True) -> torch.Tensor:
        assert not self.training
        should_unsqueeze = obs[self.rl_cameras[0]].dim() == 3
        batched = {
            k: (v.unsqueeze(0) if should_unsqueeze else v).to(self.device)
            for k, v in obs.items()
            if isinstance(v, torch.Tensor)
        }
        batched["feat"] = _encode_cameras(self.encoders, self.rl_cameras, batched, aug=None)
        dist = self.actor(batched, stddev)
        action = dist.mean if eval_mode else dist.sample(clip=None)
        if should_unsqueeze:
            action = action.squeeze(0)
        return action.detach().cpu() if cpu else action.detach()

    def _act_internal(self, obs: dict[str, torch.Tensor], eval_mode: bool, stddev: float, clip: float | None, use_target: bool) -> torch.Tensor:
        net = self.actor_target if use_target else self.actor
        dist = net(obs, stddev)
        return dist.mean if eval_mode else dist.sample(clip=clip)

    def update(self, batch, stddev: float, update_actor: bool) -> dict[str, Any]:
        obs = {k: v for k, v in batch["obs"].items()}
        next_obs = {k: v for k, v in batch["next", "obs"].items()}
        action = batch["action"]
        reward = batch["next", "reward"].view(-1)
        discount = batch["gamma"].view(-1) * batch["nonterminal"].float().view(-1)

        obs["feat"] = _encode_cameras(self.encoders, self.rl_cameras, obs, aug=self.aug)
        with torch.no_grad():
            next_obs["feat"] = _encode_cameras(self.encoders, self.rl_cameras, next_obs, aug=self.aug)
            next_res = self._act_internal(
                next_obs,
                eval_mode=not self.cfg.target_action_noise,
                stddev=stddev,
                clip=self.cfg.stddev_clip,
                use_target=True,
            )
            next_act = (
                torch.clamp(next_obs[BASE_ACTION_KEY] + next_res, -1.0, 1.0)
                if self.residual_actor
                else next_res
            )
            target_q_min = self.critic_target.q_value(next_obs["feat"], next_obs[STATE_KEY], next_act).squeeze(-1)
            target_q = (reward + discount * target_q_min).detach()
            if self.cfg.clip_q_target_to_reward_range:
                target_q = torch.clamp(target_q, min=-100.0, max=100.0)
            if self.cfg.q_target_clip_max is not None:
                target_q = torch.clamp(target_q, max=self.cfg.q_target_clip_max)

        q_all = self.critic(obs["feat"], obs[STATE_KEY], action).squeeze(-1)
        td_errors = torch.abs(q_all - target_q.unsqueeze(0)).mean(dim=0)
        critic_loss = (td_errors**2).mean()

        self.encoder_opt.zero_grad(set_to_none=True)
        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        enc_gn = torch.nn.utils.clip_grad_norm_(self.encoders.parameters(), self.cfg.critic_grad_clip_norm)
        crit_gn = torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.cfg.critic_grad_clip_norm)
        self.encoder_opt.step()
        self.critic_opt.step()
        utils.soft_update_params(self.critic, self.critic_target, self.cfg.critic_target_tau)

        metrics: dict[str, Any] = {
            "data/batch_R": float(reward.mean().item()),
            "train/critic_qt": float(target_q.mean().item()),
            "train/critic_loss": float(critic_loss.item()),
            "train/encoder_grad_norm": float(enc_gn.item()),
            "train/critic_grad_norm": float(crit_gn.item()),
            "_target_q": target_q.detach().cpu(),
        }
        if not update_actor:
            return metrics

        obs["feat"] = obs["feat"].detach()
        pred_res = self._act_internal(obs, eval_mode=False, stddev=0.0, clip=self.cfg.stddev_clip, use_target=False)
        comb = torch.clamp(obs[BASE_ACTION_KEY] + pred_res, -1.0, 1.0) if self.residual_actor else pred_res
        actor_loss = -self.critic.q_value_for_policy(obs["feat"], obs[STATE_KEY], comb).mean()

        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        act_gn = torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.cfg.actor_grad_clip_norm)
        self.actor_opt.step()
        utils.soft_update_params(self.actor, self.actor_target, self.cfg.critic_target_tau)

        res_det = pred_res.detach()
        metrics.update(
            {
                "train/actor_loss_base": float(actor_loss.item()),
                "train/actor_loss_total": float(actor_loss.item()),
                "train/actor_grad_norm": float(act_gn.item()),
                "train/residual_l1_magnitude": float(res_det.abs().mean().item()),
                "train/residual_l2_magnitude": float(res_det.square().mean().item()),
                "_actions": res_det.cpu(),
            }
        )
        return metrics
