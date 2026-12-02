from __future__ import annotations

import threading
import torch
from torch import nn

from cover_real.constants import BASE_ACTION_KEY, MAIN_CAM_KEY, STATE_KEY, WRIST_CAM_KEY
from cover_real.envs.real_env import RealRobotEnv
from cover_real.rl.normalization import ActionScaler, StateStandardizer


class ResidualEnvWrapper:
    """Combines frozen Diffusion Base Policy with RealRobotEnv for Residual RL."""

    def __init__(
        self,
        env: RealRobotEnv,
        base_policy: nn.Module,
        action_scaler: ActionScaler,
        state_standardizer: StateStandardizer,
        device: str | torch.device = "cpu",
        fp16_base: bool = False,
    ):
        self.env = env
        self.base_policy = base_policy
        self.device = torch.device(device)
        self.fp16_base = bool(fp16_base) and self.device.type == "cuda"
        self.base_policy.to(self.device)
        self.base_policy.eval()
        self.action_scaler = action_scaler.to(self.device)
        self.state_standardizer = state_standardizer.to(self.device)
        self.action_dim = env.action_dim
        self._last_base_naction: torch.Tensor | None = None

    def _infer_base_naction(self, raw_obs: dict[str, torch.Tensor]) -> torch.Tensor:
        batched = {
            STATE_KEY: raw_obs[STATE_KEY].unsqueeze(0).to(self.device),
            MAIN_CAM_KEY: raw_obs[MAIN_CAM_KEY].unsqueeze(0).to(self.device),
            WRIST_CAM_KEY: raw_obs[WRIST_CAM_KEY].unsqueeze(0).to(self.device),
        }
        with torch.no_grad():
            if self.fp16_base:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    base_act_deg = self.base_policy.select_action(batched).squeeze(0).float()
            else:
                base_act_deg = self.base_policy.select_action(batched).squeeze(0)
        return self.action_scaler.scale(base_act_deg).cpu()

    def _augment_obs(self, raw_obs: dict[str, torch.Tensor], base_naction: torch.Tensor) -> dict[str, torch.Tensor]:
        aug = dict(raw_obs)
        aug[STATE_KEY] = self.state_standardizer.standardize(raw_obs[STATE_KEY].to(self.device)).cpu()
        aug[BASE_ACTION_KEY] = base_naction.cpu()
        return aug

    def _finalize_step(self, raw_next_obs: dict[str, torch.Tensor], info: dict) -> tuple[dict[str, torch.Tensor], dict]:
        executed_deg_t = torch.from_numpy(info["executed_action"]).to(self.device)
        info["scaled_action"] = self.action_scaler.scale(executed_deg_t).cpu()
        info["raw_state"] = raw_next_obs[STATE_KEY].numpy()

        next_base_naction = self._infer_base_naction(raw_next_obs)
        self._last_base_naction = next_base_naction
        return self._augment_obs(raw_next_obs, next_base_naction), info

    def reset(self, move_to_init: bool = True, duration: float = 4.0) -> tuple[dict[str, torch.Tensor], dict]:
        raw_obs, info = self.env.reset(move_to_init=move_to_init, duration=duration)
        self.base_policy.reset()
        base_naction = self._infer_base_naction(raw_obs)
        self._last_base_naction = base_naction
        info["raw_state"] = raw_obs[STATE_KEY].numpy()
        return self._augment_obs(raw_obs, base_naction), info

    def safe_reset(
        self,
        open_gripper_first: bool = True,
        move_to_init: bool = True,
        duration: float = 4.0,
        cancel_event: threading.Event | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict]:
        raw_obs, info = self.env.safe_reset(
            open_gripper_first=open_gripper_first,
            move_to_init=move_to_init,
            duration=duration,
            cancel_event=cancel_event,
        )
        self.base_policy.reset()
        base_naction = self._infer_base_naction(raw_obs)
        self._last_base_naction = base_naction
        info["raw_state"] = raw_obs[STATE_KEY].numpy()
        return self._augment_obs(raw_obs, base_naction), info

    def step(
        self,
        residual_naction: torch.Tensor,
        *,
        skip_sleep: bool = False,
        obs_at: float | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict]:
        if self._last_base_naction is None:
            raise RuntimeError("ResidualEnvWrapper.reset() must be called before step().")

        res_cpu = residual_naction.detach().cpu().reshape(self.action_dim)
        combined_naction = torch.clamp(self._last_base_naction + res_cpu, -1.0, 1.0)
        target_deg = self.action_scaler.unscale(combined_naction.to(self.device)).cpu().numpy()

        raw_next_obs, info = self.env.step(target_deg, skip_sleep=skip_sleep, obs_at=obs_at)
        return self._finalize_step(raw_next_obs, info)

    def close(self) -> None:
        self.env.close()
