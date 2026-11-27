from __future__ import annotations

import torch
from torch import nn


def create_mlp(in_features: int, out_features: int, n_hidden_layers: int = 3, hidden_size: int = 512) -> nn.Sequential:
    layers: list[nn.Module] = [nn.Linear(in_features, hidden_size), nn.GELU()]
    for _ in range(1, n_hidden_layers):
        layers.extend([nn.Linear(hidden_size, hidden_size), nn.GELU()])
    layers.append(nn.Linear(hidden_size, out_features))
    return nn.Sequential(*layers)


class LocalLinearModel(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, n_hidden_layers: int = 2, hidden_size: int = 512):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.ff = create_mlp(
            state_dim,
            state_dim * (2 + action_dim + 1),
            n_hidden_layers=n_hidden_layers,
            hidden_size=hidden_size,
        )

    def get_params(self, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ff_res = self.ff(s)
        a_flat, b_flat, offset = ff_res.split(
            [self.state_dim * 2, self.state_dim * self.action_dim, self.state_dim], dim=1
        )
        a_mat = torch.eye(self.state_dim, device=s.device).unsqueeze(0).repeat(s.shape[0], 1, 1)
        a_mat = a_mat + a_flat[:, : self.state_dim].unsqueeze(-1) @ a_flat[:, self.state_dim :].unsqueeze(1)
        b_mat = b_flat.reshape(b_flat.shape[0], self.state_dim, self.action_dim)
        return a_mat, b_mat, offset

    def forward(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        a_mat, b_mat, offset = self.get_params(s)
        return (torch.bmm(a_mat, s.unsqueeze(-1)) + torch.bmm(b_mat, a.unsqueeze(-1))).squeeze(-1) + offset


class MLPEncoder(nn.Module):
    def __init__(self, in_size: int, z_dimension: int, n_hidden_layers: int = 3, hidden_size: int = 1024):
        super().__init__()
        self.in_size = in_size
        self.z_dimension = z_dimension
        self.ff = create_mlp(in_size, z_dimension * 2, n_hidden_layers=n_hidden_layers, hidden_size=hidden_size)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.ff(obs)
        mean, log_std = out.split([self.z_dimension, self.z_dimension], dim=1)
        return mean, log_std.clip(-10, 2)


class MLPE2C(nn.Module):
    """Embed-to-Control (E2C) local-linear latent space model over DINOv2 embeddings."""

    def __init__(
        self,
        obs_shape: tuple[int, ...],
        action_dim: int,
        z_dimension: int = 8,
        noise: float = 0.01,
        crop_shape=None,
    ):
        super().__init__()
        self.obs_shape = obs_shape
        self.action_dim = action_dim
        self.z_dimension = z_dimension
        self.noise = noise
        self.crop_shape = crop_shape

        self.enc = MLPEncoder(obs_shape[0], z_dimension, hidden_size=1024)
        self.dec = create_mlp(z_dimension, obs_shape[0], hidden_size=1024)
        self.fm = LocalLinearModel(z_dimension, action_dim)

    def forward(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
        next_obs: torch.Tensor,
        obs_non_crop=None,
        next_obs_non_crop=None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        z_mean, z_log_std = self.enc(obs)
        next_z_mean, next_z_log_std = self.enc(next_obs)

        ref_mean = torch.zeros(z_mean.shape[1], device=z_mean.device).unsqueeze(0)
        ref_cov = torch.eye(z_mean.shape[1], device=z_mean.device).unsqueeze(0)
        ref_dist = torch.distributions.MultivariateNormal(ref_mean, covariance_matrix=ref_cov)

        z_cov = torch.diag_embed(torch.exp(z_log_std * 2))
        z_dist = torch.distributions.MultivariateNormal(z_mean, covariance_matrix=z_cov)
        next_z_cov = torch.diag_embed(torch.exp(next_z_log_std * 2))
        next_z_dist = torch.distributions.MultivariateNormal(next_z_mean, covariance_matrix=next_z_cov)

        z_sample = z_dist.rsample()
        obs_dec = self.dec(z_sample)

        a_mat, b_mat, offset = self.fm.get_params(z_sample)
        pred_next_z_mean = (a_mat @ z_mean.unsqueeze(-1) + b_mat @ action.unsqueeze(-1)).squeeze(-1) + offset
        pred_next_z_cov = a_mat @ z_cov @ a_mat.transpose(1, 2) + ref_cov * self.noise
        pred_next_z_dist = torch.distributions.MultivariateNormal(
            pred_next_z_mean, covariance_matrix=pred_next_z_cov, validate_args={}
        )

        pred_next_z_sample = (a_mat @ z_sample.unsqueeze(-1) + b_mat @ action.unsqueeze(-1)).squeeze(-1) + offset
        pred_next_z_dec = self.dec(pred_next_z_sample)

        dkl = torch.distributions.kl_divergence(pred_next_z_dist, next_z_dist)
        mse = 0.5 * torch.mean((obs - obs_dec) ** 2, dim=1) + 0.5 * torch.mean((next_obs - pred_next_z_dec) ** 2, dim=1)
        ref_kl = torch.distributions.kl_divergence(z_dist, ref_dist)
        return torch.mean(dkl), torch.mean(mse), torch.mean(ref_kl), pred_next_z_dec
