from __future__ import annotations

import einops
import torch
from torch import nn
from torch.nn.init import trunc_normal_

from cover_real.rl.config import VitEncoderConfig


class PatchEmbed2(nn.Module):
    def __init__(self, embed_dim: int, use_norm: int):
        super().__init__()
        self.embed = nn.Sequential(
            nn.Conv2d(3, embed_dim, kernel_size=8, stride=4),
            nn.GroupNorm(embed_dim, embed_dim) if use_norm else nn.Identity(),
            nn.ReLU(),
            nn.Conv2d(embed_dim, embed_dim, kernel_size=3, stride=2),
        )
        self.num_patch = 81  # 84x84 input -> 81 patches
        self.patch_dim = embed_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return einops.rearrange(self.embed(x), "b c h w -> b (h w) c")


class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim: int, num_head: int):
        super().__init__()
        assert embed_dim % num_head == 0
        self.num_head = num_head
        self.qkv_proj = nn.Linear(embed_dim, 3 * embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, x: torch.Tensor, attn_mask=None) -> torch.Tensor:
        q, k, v = einops.rearrange(self.qkv_proj(x), "b t (k h d) -> b k h t d", k=3, h=self.num_head).unbind(1)
        # Uses FlashAttention/MemEfficient on CUDA automatically and Math fallback on CPU
        attn_v = torch.nn.functional.scaled_dot_product_attention(q, k, v, dropout_p=0.0, attn_mask=attn_mask)
        return self.out_proj(einops.rearrange(attn_v, "b h t d -> b t (h d)"))


class TransformerLayer(nn.Module):
    def __init__(self, embed_dim: int, num_head: int, dropout: float):
        super().__init__()
        self.layer_norm1 = nn.LayerNorm(embed_dim)
        self.mha = MultiHeadAttention(embed_dim, num_head)
        self.layer_norm2 = nn.LayerNorm(embed_dim)
        self.linear1 = nn.Linear(embed_dim, 4 * embed_dim)
        self.linear2 = nn.Linear(4 * embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.dropout(self.mha(self.layer_norm1(x)))
        x = x + self.dropout(self.linear2(nn.functional.gelu(self.linear1(self.layer_norm2(x)))))
        return x


class MinVit(nn.Module):
    def __init__(self, embed_style: str, embed_dim: int, embed_norm: int, num_head: int, depth: int):
        super().__init__()
        if embed_style != "embed2":
            raise NotImplementedError(f"Unsupported embed_style: {embed_style}")
        self.patch_embed = PatchEmbed2(embed_dim, use_norm=embed_norm)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.patch_embed.num_patch, embed_dim))
        self.net = nn.Sequential(*[TransformerLayer(embed_dim, num_head, 0.0) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim)
        self.num_patches = self.patch_embed.num_patch

        trunc_normal_(self.pos_embed, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.net(self.patch_embed(x) + self.pos_embed))


class VitEncoder(nn.Module):
    def __init__(self, obs_shape: tuple[int, int, int], cfg: VitEncoderConfig):
        super().__init__()
        self.obs_shape = obs_shape
        self.cfg = cfg
        self.vit = MinVit(
            embed_style=cfg.embed_style,
            embed_dim=cfg.embed_dim,
            embed_norm=cfg.embed_norm,
            num_head=cfg.num_heads,
            depth=cfg.depth,
        )
        self.num_patch = self.vit.num_patches
        self.patch_repr_dim = cfg.embed_dim
        self.repr_dim = cfg.embed_dim * self.vit.num_patches

    def forward(self, obs: torch.Tensor, flatten: bool = True) -> torch.Tensor:
        if obs.max() > 5:
            obs = obs / 255.0
        feats = self.vit(obs - 0.5)
        return feats.flatten(1, 2) if flatten else feats
