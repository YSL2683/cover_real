from __future__ import annotations

import torch
from torch import nn
from torch.func import functional_call, stack_module_state, vmap

from cover_real.rl import utils
from cover_real.rl.config import CriticConfig


class HeadMLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, num_layers: int = 2, use_layer_norm: bool = True):
        super().__init__()
        layers: list[nn.Module] = []
        cur = in_dim
        for _ in range(num_layers):
            layers.append(nn.Linear(cur, hidden_dim))
            if use_layer_norm:
                layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.ReLU())
            cur = hidden_dim
        layers.append(nn.Linear(cur, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class SpatialEmbQEnsemble(nn.Module):
    def __init__(
        self,
        *,
        num_patch: int,
        patch_dim: int,
        prop_dim: int,
        action_dim: int,
        fuse_patch: int,
        emb_dim: int,
        hidden_dim: int,
        orth: int,
        output_dim: int = 1,
        num_heads: int = 10,
        num_layers: int = 2,
        use_layer_norm: bool = True,
    ):
        super().__init__()
        proj_in_dim = (num_patch if fuse_patch else patch_dim) + action_dim + prop_dim
        num_proj = patch_dim if fuse_patch else num_patch
        self.fuse_patch = fuse_patch
        self.patch_dim = patch_dim
        self.prop_dim = prop_dim

        in_layers: list[nn.Module] = [nn.Linear(proj_in_dim, emb_dim)]
        if use_layer_norm:
            in_layers.append(nn.LayerNorm(emb_dim))
        in_layers.append(nn.ReLU(inplace=True))
        self.input_proj = nn.Sequential(*in_layers)
        self.weight = nn.Parameter(torch.zeros(1, num_proj, emb_dim))
        nn.init.normal_(self.weight)

        self.num_heads = num_heads
        head_in = emb_dim + action_dim + prop_dim
        heads = [HeadMLP(head_in, hidden_dim, output_dim, num_layers, use_layer_norm) for _ in range(num_heads)]
        self.params, self.buffers = stack_module_state(heads)
        self._head_template = HeadMLP(head_in, hidden_dim, output_dim, num_layers, use_layer_norm)

        for name, param in self.params.items():
            self.register_parameter(f"_vmap_param_{name.replace('.', '_')}", nn.Parameter(param))
        for name, buf in self.buffers.items():
            self.register_buffer(f"_vmap_buffer_{name.replace('.', '_')}", buf)

        if orth:
            with torch.no_grad():
                for name in self.params:
                    p = getattr(self, f"_vmap_param_{name.replace('.', '_')}")
                    if "weight" in name and p.dim() >= 3:
                        for h in range(num_heads):
                            utils.orth_weight_init(p[h])

    def forward(self, feat: torch.Tensor, prop: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        if self.fuse_patch:
            feat = feat.transpose(1, 2)
        rep_act = action.unsqueeze(1).repeat(1, feat.size(1), 1)
        parts = [feat, rep_act]
        if self.prop_dim > 0:
            parts.append(prop.unsqueeze(1).repeat(1, feat.size(1), 1))
        y = self.input_proj(torch.cat(parts, dim=-1))
        z = (self.weight * y).sum(1)
        z = torch.cat((z, prop, action), dim=-1) if self.prop_dim > 0 else torch.cat((z, action), dim=-1)

        cur_params = {k: getattr(self, f"_vmap_param_{k.replace('.', '_')}") for k in self.params}
        cur_bufs = {k: getattr(self, f"_vmap_buffer_{k.replace('.', '_')}") for k in self.buffers}

        def f_one(p, b, z_in):
            return functional_call(self._head_template, (p, b), (z_in,))

        return vmap(f_one, in_dims=(0, 0, None))(cur_params, cur_bufs, z)


class Critic(nn.Module):
    def __init__(self, repr_dim: int, patch_repr_dim: int, prop_dim: int, action_dim: int, cfg: CriticConfig):
        super().__init__()
        self.cfg = cfg
        self.q_ensemble = SpatialEmbQEnsemble(
            num_patch=repr_dim // patch_repr_dim,
            patch_dim=patch_repr_dim,
            prop_dim=prop_dim,
            action_dim=action_dim,
            fuse_patch=cfg.fuse_patch,
            emb_dim=cfg.spatial_emb,
            hidden_dim=cfg.hidden_dim,
            orth=cfg.orth,
            output_dim=1,
            num_heads=cfg.num_q,
            num_layers=cfg.num_layers,
            use_layer_norm=cfg.use_layer_norm,
        )

    def forward(self, feat: torch.Tensor, prop: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        return self.q_ensemble(feat, prop, act)  # [num_q, B, 1]

    def q_value(self, feat: torch.Tensor, prop: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        q_out = self.forward(feat, prop, act)
        k = min(self.cfg.min_q_heads, q_out.shape[0])
        idx = torch.randperm(q_out.shape[0], device=q_out.device)[:k]
        return torch.min(q_out.index_select(0, idx), dim=0).values

    def q_value_for_policy(self, feat: torch.Tensor, prop: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        q_out = self.forward(feat, prop, act)
        if self.cfg.policy_gradient_type == "ensemble_mean":
            return q_out.mean(dim=0)
        if self.cfg.policy_gradient_type == "min_random_pair":
            k = min(self.cfg.min_q_heads, q_out.shape[0])
            idx = torch.randperm(q_out.shape[0], device=q_out.device)[:k]
            return torch.min(q_out.index_select(0, idx), dim=0).values
        if self.cfg.policy_gradient_type == "q1":
            return q_out[0]
        raise ValueError(f"Unknown policy_gradient_type: {self.cfg.policy_gradient_type}")
