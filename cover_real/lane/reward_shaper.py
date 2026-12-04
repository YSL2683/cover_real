from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torchvision.transforms.functional as TF

from cover_real.constants import BASE_ACTION_KEY, DINO_CROP_SIZE, MAIN_CAM_KEY, WRIST_CAM_KEY
from cover_real.lane.e2c import MLPE2C


def load_dinov2(device: torch.device | str) -> torch.nn.Module:
    local_dir = os.path.join(torch.hub.get_dir(), "facebookresearch_dinov2_main")
    if os.path.exists(local_dir):
        try:
            model = torch.hub.load(local_dir, "dinov2_vits14_reg", source="local").to(device)
            model.eval()
            return model
        except Exception:
            pass
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14_reg").to(device)
    model.eval()
    return model


_E2C_TIMESTAMP_DIR_RE = re.compile(r"^\d{14}$")


def _e2c_required_files(mode: str) -> tuple[str, ...]:
    return ("e2c_unified.pt",) if mode == "unified" else ("e2c_main.pt", "e2c_wrist.pt")


def resolve_e2c_weights_dir(e2c_dir: str | Path, mode: str = "decoupled") -> Path | None:
    """Resolve an E2C checkpoint directory (direct folder or newest YYYYMMDDHHMMSS run subdir)."""
    d = Path(e2c_dir)
    if not d.exists() or not d.is_dir():
        return None
    req = _e2c_required_files(mode)
    if all((d / fname).is_file() for fname in req):
        return d
    candidates = [
        child
        for child in d.iterdir()
        if child.is_dir()
        and _E2C_TIMESTAMP_DIR_RE.fullmatch(child.name)
        and all((child / fname).is_file() for fname in req)
    ]
    if not candidates:
        return None
    candidates.sort(key=lambda p: p.name, reverse=True)
    return candidates[0]


class LaNERewardShaper:
    """Visual manifold PBRS reward shaper for main + wrist real-robot cameras."""

    def __init__(
        self,
        device: torch.device | str,
        action_dim: int,
        offline_rb,
        online_rb=None,
        *,
        p_reward: float = 0.1,
        action_l2_reg_weight: float = 5e-5,
        reward_type: str = "reward_pbrs_no_mask_nstep_weighted_time",
        beta: float = 1.0,
        alpha: float = 0.98,
        w_m: float = 0.3,
        w_w: float = 0.7,
        gamma: float = 0.99,
        e2c_mode: str = "decoupled",
        ref_horizon: float = 60.0,
        z_dim: int = 8,
        main_cam_key: str = MAIN_CAM_KEY,
        wrist_cam_key: str = WRIST_CAM_KEY,
        embed_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    ):
        self.device = torch.device(device)
        self.action_dim = int(action_dim)
        self.offline_rb = offline_rb
        self.online_rb = online_rb
        self.p_reward = float(p_reward)
        self.action_l2_reg_weight = float(action_l2_reg_weight)
        self.reward_type = reward_type
        self.beta = float(beta)
        self.alpha = float(alpha)
        self.w_m = float(w_m)
        self.w_w = float(w_w)
        self.gamma = float(gamma)
        self.ref_horizon = float(ref_horizon)
        self.e2c_mode = "unified" if "unified" in reward_type else e2c_mode
        self.z_dim = int(z_dim)
        self.main_cam_key = main_cam_key
        self.wrist_cam_key = wrist_cam_key
        self._embed_fn = embed_fn

        if self._embed_fn is None and self.reward_type.lower() != "none":
            self.dino = load_dinov2(self.device)
        else:
            self.dino = None

        if self.e2c_mode == "unified":
            self.e2c_unified = MLPE2C((768,), self.action_dim, z_dimension=self.z_dim).to(self.device)
            self.e2c_unified_opt = torch.optim.Adam(self.e2c_unified.parameters(), lr=1e-4)
            self.ref_one_step_dist_unified = 1.0
        else:
            self.e2c_main = MLPE2C((384,), self.action_dim, z_dimension=self.z_dim).to(self.device)
            self.e2c_wrist = MLPE2C((384,), self.action_dim, z_dimension=self.z_dim).to(self.device)
            self.e2c_main_opt = torch.optim.Adam(self.e2c_main.parameters(), lr=1e-4)
            self.e2c_wrist_opt = torch.optim.Adam(self.e2c_wrist.parameters(), lr=1e-4)
            self.ref_one_step_dist_main = 1.0
            self.ref_one_step_dist_wrist = 1.0

        self.initialized = False
        dones = offline_rb["next", "done"].squeeze().cpu().numpy()
        if dones.ndim == 0:
            dones = np.array([bool(dones)])
        self.demo_ends = np.where(dones)[0]
        self.demo_starts = np.zeros_like(self.demo_ends)
        if len(self.demo_ends) > 1:
            self.demo_starts[1:] = self.demo_ends[:-1] + 1

    def load_pretrained_e2c(self, e2c_dir: str | Path) -> Path:
        resolved = resolve_e2c_weights_dir(e2c_dir, mode=self.e2c_mode)
        d = resolved if resolved is not None else Path(e2c_dir)
        if self.e2c_mode == "unified":
            self.e2c_unified.load_state_dict(torch.load(d / "e2c_unified.pt", map_location=self.device, weights_only=True))
        else:
            self.e2c_main.load_state_dict(torch.load(d / "e2c_main.pt", map_location=self.device, weights_only=True))
            self.e2c_wrist.load_state_dict(torch.load(d / "e2c_wrist.pt", map_location=self.device, weights_only=True))
        return d

    @torch.no_grad()
    def embed_images(self, main_u8: torch.Tensor, wrist_u8: torch.Tensor) -> torch.Tensor:
        """Return (B, 768) concatenated DINOv2 embeddings from (B, 3, 128, 128) uint8 tensors."""
        if self._embed_fn is not None:
            return self._embed_fn(main_u8.to(self.device), wrist_u8.to(self.device))
        m = main_u8.to(self.device).float() / 255.0
        w = wrist_u8.to(self.device).float() / 255.0
        m = TF.normalize(TF.center_crop(m, output_size=DINO_CROP_SIZE), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        w = TF.normalize(TF.center_crop(w, output_size=DINO_CROP_SIZE), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        return torch.cat([self.dino(m), self.dino(w)], dim=1)

    def precompute_buffer_dino(self, rb, batch_size: int = 64) -> None:
        if self.reward_type.lower() == "none":
            return
        dino_obs_list = []
        dino_next_list = []
        n = len(rb)
        log_every = max(batch_size, ((n // 4) // batch_size + 1) * batch_size) if n > 0 else batch_size
        print(f"[LaNE] Precomputing DINOv2 offline embeddings (0/{n}) on {self.device}...", flush=True)
        for i in range(0, n, batch_size):
            end_i = min(i + batch_size, n)
            b = rb[i:end_i]
            d_obs = self.embed_images(b["obs", self.main_cam_key], b["obs", self.wrist_cam_key]).cpu()
            d_nxt = self.embed_images(b["next", "obs", self.main_cam_key], b["next", "obs", self.wrist_cam_key]).cpu()
            dino_obs_list.append(d_obs)
            dino_next_list.append(d_nxt)
            if end_i == n or (end_i % log_every) < batch_size:
                print(f"[LaNE] Precomputing DINOv2 offline embeddings ({end_i}/{n})...", flush=True)

        storage_td = rb._storage._storage
        storage_size = storage_td.shape[0]
        full_obs = torch.zeros((storage_size, 768), dtype=torch.float32, device=storage_td.device)
        full_nxt = torch.zeros((storage_size, 768), dtype=torch.float32, device=storage_td.device)
        if dino_obs_list:
            full_obs[:n] = torch.cat(dino_obs_list, dim=0).to(storage_td.device)
            full_nxt[:n] = torch.cat(dino_next_list, dim=0).to(storage_td.device)

        was_locked = storage_td.is_locked
        if was_locked:
            storage_td.unlock_()
        storage_td.set("dino", full_obs)
        storage_td.set(("next", "dino"), full_nxt)
        if was_locked:
            storage_td.lock_()

    def add_dino_to_episode_tensordict(self, td, batch_size: int = 64):
        """Batched DINOv2 embedding on a 1D trajectory TensorDict [T] before online_rb insertion."""
        if self.reward_type.lower() == "none":
            return td
        T = td.shape[0]
        obs_embs = []
        nxt_embs = []
        for i in range(0, T, batch_size):
            sl = slice(i, min(i + batch_size, T))
            obs_embs.append(self.embed_images(td["obs", self.main_cam_key][sl], td["obs", self.wrist_cam_key][sl]).cpu())
            nxt_embs.append(
                self.embed_images(td["next", "obs", self.main_cam_key][sl], td["next", "obs", self.wrist_cam_key][sl]).cpu()
            )
        td["dino"] = torch.cat(obs_embs, dim=0)
        td["next", "dino"] = torch.cat(nxt_embs, dim=0)
        return td

    def _sample_e2c(self, batch_size: int = 128):
        if self.online_rb is not None and len(self.online_rb) > batch_size // 2:
            off_b = batch_size // 2
            on_b = batch_size - off_b
            idx_off = np.random.randint(0, len(self.offline_rb), size=off_b)
            batch = torch.cat([self.offline_rb[idx_off], self.online_rb.sample(on_b)], dim=0).to(self.device)
        else:
            idx = np.random.randint(0, len(self.offline_rb), size=batch_size)
            batch = self.offline_rb[idx].to(self.device)
        return batch["dino"], batch["action"], batch["next", "dino"]

    def update_e2c(self, num_updates: int = 500, batch_size: int = 128, mse_tol: float | None = 0.2) -> dict[str, float]:
        updates = 0
        for i in range(num_updates):
            updates = i + 1
            dino_obs, act, dino_nxt = self._sample_e2c(batch_size=batch_size)
            if self.e2c_mode == "unified":
                dkl, mse, rkl, _ = self.e2c_unified(dino_obs, act, dino_nxt)
                loss_u = dkl + mse * 768 + rkl
                self.e2c_unified_opt.zero_grad()
                loss_u.backward()
                self.e2c_unified_opt.step()
                if mse_tol is not None and mse.item() < mse_tol:
                    break
            else:
                dkl_m, mse_m, rkl_m, _ = self.e2c_main(dino_obs[:, :384], act, dino_nxt[:, :384])
                dkl_w, mse_w, rkl_w, _ = self.e2c_wrist(dino_obs[:, 384:], act, dino_nxt[:, 384:])
                loss_m = dkl_m + mse_m * 384 + rkl_m
                loss_w = dkl_w + mse_w * 384 + rkl_w
                self.e2c_main_opt.zero_grad()
                self.e2c_wrist_opt.zero_grad()
                (loss_m + loss_w).backward()
                self.e2c_main_opt.step()
                self.e2c_wrist_opt.step()
                if mse_tol is not None and ((mse_m + mse_w) * 0.5).item() < mse_tol:
                    break

        if updates == 0:
            return {"lane/e2c_updates": 0.0}
        if self.e2c_mode == "unified":
            return {
                "lane/e2c_loss_u": float(loss_u.item()),
                "lane/e2c_mse_u": float(mse.item()),
                "lane/e2c_updates": float(updates),
            }
        return {
            "lane/e2c_loss_m": float(loss_m.item()),
            "lane/e2c_loss_w": float(loss_w.item()),
            "lane/e2c_mse_m": float(mse_m.item()),
            "lane/e2c_mse_w": float(mse_w.item()),
            "lane/e2c_updates": float(updates),
        }

    @torch.no_grad()
    def initialize_demos(self) -> None:
        if self.reward_type.lower() == "none":
            self.initialized = True
            return

        dist_m_list, dist_w_list, dist_u_list = [], [], []
        z_m_list, z_w_list, z_u_list = [], [], []
        rem_t_list = []

        for start, end in zip(self.demo_starts, self.demo_ends):
            batch = self.offline_rb[int(start) : int(end) + 1].to(self.device)
            dino_nxt = batch["next", "dino"]
            T = dino_nxt.shape[0]
            rem_t = (T - torch.arange(T, device=self.device, dtype=torch.float32)) / max(T, 1)
            rem_t_list.append(rem_t)

            if self.e2c_mode == "unified":
                z_u = self.e2c_unified.enc(dino_nxt)[0].detach()
                z_u_list.append(z_u)
                if T > 1:
                    dist_u_list.append(((z_u[1:] - z_u[:-1]) ** 2).sum(dim=1).mean().item())
            else:
                z_m = self.e2c_main.enc(dino_nxt[:, :384])[0].detach()
                z_w = self.e2c_wrist.enc(dino_nxt[:, 384:])[0].detach()
                z_m_list.append(z_m)
                z_w_list.append(z_w)
                if T > 1:
                    dist_m_list.append(((z_m[1:] - z_m[:-1]) ** 2).sum(dim=1).mean().item())
                    dist_w_list.append(((z_w[1:] - z_w[:-1]) ** 2).sum(dim=1).mean().item())

        self.flat_rem_t = torch.cat(rem_t_list, dim=0)
        if self.e2c_mode == "unified":
            self.flat_z_u = torch.cat(z_u_list, dim=0)
            self.ref_one_step_dist_unified = sum(dist_u_list) / max(len(dist_u_list), 1) if dist_u_list else 1.0
        else:
            self.flat_z_m = torch.cat(z_m_list, dim=0)
            self.flat_z_w = torch.cat(z_w_list, dim=0)
            self.ref_one_step_dist_main = sum(dist_m_list) / max(len(dist_m_list), 1) if dist_m_list else 1.0
            self.ref_one_step_dist_wrist = sum(dist_w_list) / max(len(dist_w_list), 1) if dist_w_list else 1.0

        self.initialized = True

    @torch.no_grad()
    def _potential_decoupled(self, dino_tensor: torch.Tensor, weighted_time: bool = True):
        z_m = self.e2c_main.enc(dino_tensor[:, :384])[0]
        z_w = self.e2c_wrist.enc(dino_tensor[:, 384:])[0]

        dist_m = torch.sum((z_m.unsqueeze(1) - self.flat_z_m.unsqueeze(0)) ** 2, dim=2)
        min_d_m, idx_m = dist_m.min(dim=1)
        rem_m = self.ref_horizon * self.flat_rem_t[idx_m]

        dist_w = torch.sum((z_w.unsqueeze(1) - self.flat_z_w.unsqueeze(0)) ** 2, dim=2)
        min_d_w, idx_w = dist_w.min(dim=1)
        rem_w = self.ref_horizon * self.flat_rem_t[idx_w]

        gamma_m = self.beta / ((self.ref_one_step_dist_main**2) + 1e-8)
        gamma_w = self.beta / ((self.ref_one_step_dist_wrist**2) + 1e-8)

        S_m = torch.exp(-gamma_m * (min_d_m**2))
        S_w = torch.exp(-gamma_w * (min_d_w**2))

        if weighted_time:
            rem_wt = (S_m * rem_m + S_w * rem_w) / (S_m + S_w + 1e-8)
            Phi = (self.w_m * S_m + self.w_w * S_w) * (self.alpha**rem_wt)
        else:
            rem_wt = None
            Phi = self.w_m * S_m * (self.alpha**rem_m) + self.w_w * S_w * (self.alpha**rem_w)
        return Phi, S_m, S_w, min_d_m, min_d_w, rem_m, rem_w, rem_wt

    @torch.no_grad()
    def _potential_unified(self, dino_tensor: torch.Tensor):
        z_u = self.e2c_unified.enc(dino_tensor)[0]
        dist_u = torch.sum((z_u.unsqueeze(1) - self.flat_z_u.unsqueeze(0)) ** 2, dim=2)
        min_d_u, idx_u = dist_u.min(dim=1)
        rem_u = self.ref_horizon * self.flat_rem_t[idx_u]
        gamma_u = self.beta / ((self.ref_one_step_dist_unified**2) + 1e-8)
        S_u = torch.exp(-gamma_u * (min_d_u**2))
        Phi = S_u * (self.alpha**rem_u)
        return Phi, S_u, min_d_u, rem_u

    def shape_reward(self, batch, step: int = 0) -> dict[str, Any]:
        # Pure sparse RL with optional residual L2 penalty
        if self.p_reward == 0.0 or self.reward_type.lower() == "none":
            if self.action_l2_reg_weight > 0:
                a_res = batch["action"] - batch["obs", BASE_ACTION_KEY]
                r_reg = (self.action_l2_reg_weight * (a_res**2).sum(dim=-1)).view(batch["next", "reward"].shape)
                batch["next", "reward"] -= r_reg
                return {"lane/action_l2_penalty": float(r_reg.mean().item())}
            return {}

        if not self.initialized:
            self.initialize_demos()

        gamma_env = batch["gamma"].view(-1) if "gamma" in batch.keys() else torch.full((batch.shape[0],), self.gamma, device=self.device)
        dino_curr = batch["dino"].to(self.device)
        dino_next = batch["next", "dino"].to(self.device)
        is_sim_pot = "similarity_potential" in self.reward_type

        if self.e2c_mode == "unified":
            Phi_next, S_u_next, min_d_u_next, rem_u_next = self._potential_unified(dino_next)
            Phi_curr, S_u_curr, _, _ = self._potential_unified(dino_curr)
            r_dense = (
                Phi_next * self.p_reward
                if is_sim_pot
                else (gamma_env * Phi_next - Phi_curr) * self.p_reward
            )
            batch["next", "reward"] += r_dense.view(batch["next", "reward"].shape)

            reg_mean = 0.0
            if self.action_l2_reg_weight > 0:
                a_res = batch["action"] - batch["obs", BASE_ACTION_KEY]
                r_reg = (self.action_l2_reg_weight * S_u_curr * (a_res**2).sum(dim=-1)).view(batch["next", "reward"].shape)
                batch["next", "reward"] -= r_reg
                reg_mean = float(r_reg.mean().item())

            out: dict[str, Any] = {
                "lane/Phi_next_avg": float(Phi_next.mean().item()),
                "lane/Phi_curr_avg": float(Phi_curr.mean().item()),
                "lane/PBRS_dense_avg": float(r_dense.mean().item()),
                "lane/PBRS_dense_min": float(r_dense.min().item()),
                "lane/PBRS_dense_max": float(r_dense.max().item()),
                "lane/S_unified_next_avg": float(S_u_next.mean().item()),
                "lane/min_dist_unified_next_avg": float(min_d_u_next.mean().item()),
                "lane/rem_t_unified_next_avg": float(rem_u_next.mean().item()),
                "lane/action_l2_penalty": reg_mean,
                "lane/ref_one_step_dist_unified": float(self.ref_one_step_dist_unified),
                "_lane_Phi_next": Phi_next.detach().cpu().numpy().reshape(-1),
                "_lane_PBRS_dense": r_dense.detach().cpu().numpy().reshape(-1),
                "_lane_S_unified_next": S_u_next.detach().cpu().numpy().reshape(-1),
            }
            if is_sim_pot:
                out["lane/potential_dense_avg"] = float(r_dense.mean().item())
                out["lane/potential_dense_min"] = float(r_dense.min().item())
                out["lane/potential_dense_max"] = float(r_dense.max().item())
            return out

        weighted_t = "weighted_time" in self.reward_type or "time_weighted" in self.reward_type
        Phi_next, S_m_next, S_w_next, min_d_m_next, min_d_w_next, rem_m_next, rem_w_next, rem_wt_next = (
            self._potential_decoupled(dino_next, weighted_time=weighted_t)
        )
        Phi_curr, S_m_curr, S_w_curr, _, _, _, _, _ = self._potential_decoupled(dino_curr, weighted_time=weighted_t)

        r_dense = (
            Phi_next * self.p_reward
            if is_sim_pot
            else (gamma_env * Phi_next - Phi_curr) * self.p_reward
        )
        batch["next", "reward"] += r_dense.view(batch["next", "reward"].shape)

        reg_mean = 0.0
        if self.action_l2_reg_weight > 0:
            a_res = batch["action"] - batch["obs", BASE_ACTION_KEY]
            S_joint = S_m_curr * S_w_curr
            r_reg = (self.action_l2_reg_weight * S_joint * (a_res**2).sum(dim=-1)).view(batch["next", "reward"].shape)
            batch["next", "reward"] -= r_reg
            reg_mean = float(r_reg.mean().item())

        out = {
            "lane/Phi_next_avg": float(Phi_next.mean().item()),
            "lane/Phi_curr_avg": float(Phi_curr.mean().item()),
            "lane/PBRS_dense_avg": float(r_dense.mean().item()),
            "lane/PBRS_dense_min": float(r_dense.min().item()),
            "lane/PBRS_dense_max": float(r_dense.max().item()),
            "lane/S_main_next_avg": float(S_m_next.mean().item()),
            "lane/S_wrist_next_avg": float(S_w_next.mean().item()),
            "lane/min_dist_main_next_avg": float(min_d_m_next.mean().item()),
            "lane/min_dist_wrist_next_avg": float(min_d_w_next.mean().item()),
            "lane/rem_t_main_next_avg": float(rem_m_next.mean().item()),
            "lane/rem_t_wrist_next_avg": float(rem_w_next.mean().item()),
            "lane/action_l2_penalty": reg_mean,
            "lane/ref_one_step_dist_main": float(self.ref_one_step_dist_main),
            "lane/ref_one_step_dist_wrist": float(self.ref_one_step_dist_wrist),
            "_lane_Phi_next": Phi_next.detach().cpu().numpy().reshape(-1),
            "_lane_PBRS_dense": r_dense.detach().cpu().numpy().reshape(-1),
            "_lane_S_main_next": S_m_next.detach().cpu().numpy().reshape(-1),
            "_lane_S_wrist_next": S_w_next.detach().cpu().numpy().reshape(-1),
        }
        if rem_wt_next is not None:
            out["lane/rem_t_weighted_next"] = float(rem_wt_next.mean().item())
        if is_sim_pot:
            out["lane/potential_dense_avg"] = float(r_dense.mean().item())
            out["lane/potential_dense_min"] = float(r_dense.min().item())
            out["lane/potential_dense_max"] = float(r_dense.max().item())
        return out
