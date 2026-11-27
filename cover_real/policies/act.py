from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from itertools import chain
from typing import Callable

import einops
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from torch import Tensor, nn
from torchvision.models._utils import IntermediateLayerGetter
from torchvision.ops.misc import FrozenBatchNorm2d

from cover_real.constants import CAMERA_KEYS, IMAGE_SIZE, STATE_KEY
from cover_real.policies.base import FeatureNormalizer


@dataclass
class ACTConfig:
    state_dim: int = 7
    action_dim: int = 7
    image_keys: tuple[str, ...] = CAMERA_KEYS
    image_shape: tuple[int, int, int] = (3, IMAGE_SIZE[0], IMAGE_SIZE[1])

    n_obs_steps: int = 1
    chunk_size: int = 50
    n_action_steps: int = 50

    vision_backbone: str = "resnet18"
    pretrained_backbone_weights: str | None = "ResNet18_Weights.IMAGENET1K_V1"
    replace_final_stride_with_dilation: bool = False

    pre_norm: bool = False
    dim_model: int = 512
    n_heads: int = 8
    dim_feedforward: int = 3200
    feedforward_activation: str = "relu"
    n_encoder_layers: int = 4
    n_decoder_layers: int = 1

    use_vae: bool = True
    latent_dim: int = 32
    n_vae_encoder_layers: int = 4

    temporal_ensemble_coeff: float | None = None
    dropout: float = 0.1
    kl_weight: float = 10.0

    optimizer_lr: float = 1e-4
    optimizer_weight_decay: float = 1e-4
    optimizer_lr_backbone: float = 1e-5

    def __post_init__(self):
        if self.temporal_ensemble_coeff is not None and self.n_action_steps > 1:
            raise ValueError("n_action_steps must be 1 when temporal_ensemble_coeff is set.")
        if self.n_action_steps > self.chunk_size:
            raise ValueError("n_action_steps cannot exceed chunk_size.")


def _get_activation_fn(name: str) -> Callable:
    if name == "relu":
        return F.relu
    if name == "gelu":
        return F.gelu
    if name == "glu":
        return F.glu
    raise ValueError(f"Unsupported activation: {name}")


def _sinusoidal_pos_embedding_1d(num_positions: int, dim: int) -> Tensor:
    table = np.array(
        [[pos / np.power(10000, 2 * (j // 2) / dim) for j in range(dim)] for pos in range(num_positions)],
        dtype=np.float32,
    )
    table[:, 0::2] = np.sin(table[:, 0::2])
    table[:, 1::2] = np.cos(table[:, 1::2])
    return torch.from_numpy(table)


class ACTSinusoidalPositionEmbedding2d(nn.Module):
    def __init__(self, dimension: int):
        super().__init__()
        self.dimension = dimension
        self._two_pi = 2 * math.pi
        self._eps = 1e-6
        self._temperature = 10000

    def forward(self, x: Tensor) -> Tensor:
        not_mask = torch.ones_like(x[0, :1])
        y_range = not_mask.cumsum(1, dtype=torch.float32)
        x_range = not_mask.cumsum(2, dtype=torch.float32)
        y_range = y_range / (y_range[:, -1:, :] + self._eps) * self._two_pi
        x_range = x_range / (x_range[:, :, -1:] + self._eps) * self._two_pi

        inv_freq = self._temperature ** (
            2 * (torch.arange(self.dimension, dtype=torch.float32, device=x.device) // 2) / self.dimension
        )
        x_range = x_range.unsqueeze(-1) / inv_freq
        y_range = y_range.unsqueeze(-1) / inv_freq
        pos_x = torch.stack((x_range[..., 0::2].sin(), x_range[..., 1::2].cos()), dim=-1).flatten(3)
        pos_y = torch.stack((y_range[..., 0::2].sin(), y_range[..., 1::2].cos()), dim=-1).flatten(3)
        return torch.cat((pos_y, pos_x), dim=3).permute(0, 3, 1, 2)


class ACTEncoderLayer(nn.Module):
    def __init__(self, config: ACTConfig):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(config.dim_model, config.n_heads, dropout=config.dropout)
        self.linear1 = nn.Linear(config.dim_model, config.dim_feedforward)
        self.dropout = nn.Dropout(config.dropout)
        self.linear2 = nn.Linear(config.dim_feedforward, config.dim_model)
        self.norm1 = nn.LayerNorm(config.dim_model)
        self.norm2 = nn.LayerNorm(config.dim_model)
        self.dropout1 = nn.Dropout(config.dropout)
        self.dropout2 = nn.Dropout(config.dropout)
        self.activation = _get_activation_fn(config.feedforward_activation)
        self.pre_norm = config.pre_norm

    def forward(self, x: Tensor, pos_embed: Tensor | None = None, key_padding_mask: Tensor | None = None) -> Tensor:
        skip = x
        if self.pre_norm:
            x = self.norm1(x)
        q = k = x if pos_embed is None else x + pos_embed
        x = self.self_attn(q, k, value=x, key_padding_mask=key_padding_mask)[0]
        x = skip + self.dropout1(x)
        if self.pre_norm:
            skip = x
            x = self.norm2(x)
        else:
            x = self.norm1(x)
            skip = x
        x = self.linear2(self.dropout(self.activation(self.linear1(x))))
        x = skip + self.dropout2(x)
        if not self.pre_norm:
            x = self.norm2(x)
        return x


class ACTEncoder(nn.Module):
    def __init__(self, config: ACTConfig, is_vae_encoder: bool = False):
        super().__init__()
        n_layers = config.n_vae_encoder_layers if is_vae_encoder else config.n_encoder_layers
        self.layers = nn.ModuleList([ACTEncoderLayer(config) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(config.dim_model) if config.pre_norm else nn.Identity()

    def forward(self, x: Tensor, pos_embed: Tensor | None = None, key_padding_mask: Tensor | None = None) -> Tensor:
        for layer in self.layers:
            x = layer(x, pos_embed=pos_embed, key_padding_mask=key_padding_mask)
        return self.norm(x)


class ACTDecoderLayer(nn.Module):
    def __init__(self, config: ACTConfig):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(config.dim_model, config.n_heads, dropout=config.dropout)
        self.multihead_attn = nn.MultiheadAttention(config.dim_model, config.n_heads, dropout=config.dropout)
        self.linear1 = nn.Linear(config.dim_model, config.dim_feedforward)
        self.dropout = nn.Dropout(config.dropout)
        self.linear2 = nn.Linear(config.dim_feedforward, config.dim_model)
        self.norm1 = nn.LayerNorm(config.dim_model)
        self.norm2 = nn.LayerNorm(config.dim_model)
        self.norm3 = nn.LayerNorm(config.dim_model)
        self.dropout1 = nn.Dropout(config.dropout)
        self.dropout2 = nn.Dropout(config.dropout)
        self.dropout3 = nn.Dropout(config.dropout)
        self.activation = _get_activation_fn(config.feedforward_activation)
        self.pre_norm = config.pre_norm

    @staticmethod
    def _add(t: Tensor, p: Tensor | None) -> Tensor:
        return t if p is None else t + p

    def forward(
        self,
        x: Tensor,
        encoder_out: Tensor,
        decoder_pos_embed: Tensor | None = None,
        encoder_pos_embed: Tensor | None = None,
    ) -> Tensor:
        skip = x
        if self.pre_norm:
            x = self.norm1(x)
        q = k = self._add(x, decoder_pos_embed)
        x = skip + self.dropout1(self.self_attn(q, k, value=x)[0])
        if self.pre_norm:
            skip = x
            x = self.norm2(x)
        else:
            x = self.norm1(x)
            skip = x
        x = skip + self.dropout2(
            self.multihead_attn(
                query=self._add(x, decoder_pos_embed),
                key=self._add(encoder_out, encoder_pos_embed),
                value=encoder_out,
            )[0]
        )
        if self.pre_norm:
            skip = x
            x = self.norm3(x)
        else:
            x = self.norm2(x)
            skip = x
        x = skip + self.dropout3(self.linear2(self.dropout(self.activation(self.linear1(x)))))
        if not self.pre_norm:
            x = self.norm3(x)
        return x


class ACTDecoder(nn.Module):
    def __init__(self, config: ACTConfig):
        super().__init__()
        self.layers = nn.ModuleList([ACTDecoderLayer(config) for _ in range(config.n_decoder_layers)])
        self.norm = nn.LayerNorm(config.dim_model)

    def forward(
        self,
        x: Tensor,
        encoder_out: Tensor,
        decoder_pos_embed: Tensor | None = None,
        encoder_pos_embed: Tensor | None = None,
    ) -> Tensor:
        for layer in self.layers:
            x = layer(x, encoder_out, decoder_pos_embed=decoder_pos_embed, encoder_pos_embed=encoder_pos_embed)
        return self.norm(x)


class ACTTemporalEnsembler:
    def __init__(self, coeff: float, chunk_size: int):
        self.chunk_size = chunk_size
        self.weights = torch.exp(-coeff * torch.arange(chunk_size))
        self.weights_cumsum = torch.cumsum(self.weights, dim=0)
        self.reset()

    def reset(self) -> None:
        self.ensembled_actions: Tensor | None = None
        self.count: Tensor | None = None

    def update(self, actions: Tensor) -> Tensor:
        w = self.weights.to(actions.device)
        wc = self.weights_cumsum.to(actions.device)
        if self.ensembled_actions is None:
            self.ensembled_actions = actions.clone()
            self.count = torch.ones((self.chunk_size, 1), dtype=torch.long, device=actions.device)
        else:
            self.ensembled_actions *= wc[self.count - 1]
            self.ensembled_actions += actions[:, :-1] * w[self.count]
            self.ensembled_actions /= wc[self.count]
            self.count = torch.clamp(self.count + 1, max=self.chunk_size)
            self.ensembled_actions = torch.cat([self.ensembled_actions, actions[:, -1:]], dim=1)
            self.count = torch.cat([self.count, torch.ones_like(self.count[-1:])])
        act = self.ensembled_actions[:, 0]
        self.ensembled_actions = self.ensembled_actions[:, 1:]
        self.count = self.count[1:]
        return act


class ACTModel(nn.Module):
    def __init__(self, config: ACTConfig):
        super().__init__()
        self.config = config
        if config.use_vae:
            self.vae_encoder = ACTEncoder(config, is_vae_encoder=True)
            self.vae_encoder_cls_embed = nn.Embedding(1, config.dim_model)
            self.vae_encoder_robot_state_input_proj = nn.Linear(config.state_dim, config.dim_model)
            self.vae_encoder_action_input_proj = nn.Linear(config.action_dim, config.dim_model)
            self.vae_encoder_latent_output_proj = nn.Linear(config.dim_model, config.latent_dim * 2)
            self.register_buffer(
                "vae_encoder_pos_enc",
                _sinusoidal_pos_embedding_1d(2 + config.chunk_size, config.dim_model).unsqueeze(0),
            )

        backbone_model = getattr(torchvision.models, config.vision_backbone)(
            replace_stride_with_dilation=[False, False, config.replace_final_stride_with_dilation],
            weights=config.pretrained_backbone_weights,
            norm_layer=FrozenBatchNorm2d,
        )
        self.backbone = IntermediateLayerGetter(backbone_model, return_layers={"layer4": "feature_map"})
        self.encoder = ACTEncoder(config)
        self.decoder = ACTDecoder(config)

        self.encoder_robot_state_input_proj = nn.Linear(config.state_dim, config.dim_model)
        self.encoder_latent_input_proj = nn.Linear(config.latent_dim, config.dim_model)
        self.encoder_img_feat_input_proj = nn.Conv2d(backbone_model.fc.in_features, config.dim_model, kernel_size=1)
        self.encoder_1d_feature_pos_embed = nn.Embedding(2, config.dim_model)
        self.encoder_cam_feat_pos_embed = ACTSinusoidalPositionEmbedding2d(config.dim_model // 2)
        self.decoder_pos_embed = nn.Embedding(config.chunk_size, config.dim_model)
        self.action_head = nn.Linear(config.dim_model, config.action_dim)

        for p in chain(self.encoder.parameters(), self.decoder.parameters()):
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, tuple[Tensor | None, Tensor | None]]:
        bsz = batch[STATE_KEY].shape[0]
        device = batch[STATE_KEY].device

        if self.config.use_vae and "action" in batch and self.training:
            cls_embed = einops.repeat(self.vae_encoder_cls_embed.weight, "1 d -> b 1 d", b=bsz)
            state_embed = self.vae_encoder_robot_state_input_proj(batch[STATE_KEY]).unsqueeze(1)
            action_embed = self.vae_encoder_action_input_proj(batch["action"])
            vae_in = torch.cat([cls_embed, state_embed, action_embed], dim=1)
            pad_prefix = torch.zeros((bsz, 2), dtype=torch.bool, device=device)
            kp_mask = torch.cat([pad_prefix, batch["action_is_pad"]], dim=1)
            cls_out = self.vae_encoder(
                vae_in.permute(1, 0, 2),
                pos_embed=self.vae_encoder_pos_enc.permute(1, 0, 2),
                key_padding_mask=kp_mask,
            )[0]
            pdf = self.vae_encoder_latent_output_proj(cls_out)
            mu = pdf[:, : self.config.latent_dim]
            log_sigma_x2 = pdf[:, self.config.latent_dim :]
            latent_sample = mu + log_sigma_x2.div(2).exp() * torch.randn_like(mu)
        else:
            mu = log_sigma_x2 = None
            latent_sample = torch.zeros((bsz, self.config.latent_dim), dtype=torch.float32, device=device)

        tokens = [
            self.encoder_latent_input_proj(latent_sample),
            self.encoder_robot_state_input_proj(batch[STATE_KEY]),
        ]
        pos_embeds = list(self.encoder_1d_feature_pos_embed.weight.unsqueeze(1))

        cam_feats_all = []
        cam_pos_all = []
        for img in batch["observation.images"]:
            fmap = self.backbone(img)["feature_map"]
            pos = self.encoder_cam_feat_pos_embed(fmap).to(dtype=fmap.dtype)
            proj = self.encoder_img_feat_input_proj(fmap)
            cam_feats_all.append(einops.rearrange(proj, "b c h w -> (h w) b c"))
            cam_pos_all.append(einops.rearrange(pos, "b c h w -> (h w) b c"))

        tokens.extend(torch.cat(cam_feats_all, dim=0))
        pos_embeds.extend(torch.cat(cam_pos_all, dim=0))

        enc_tokens = torch.stack(tokens, dim=0)
        enc_pos = torch.stack(pos_embeds, dim=0)
        enc_out = self.encoder(enc_tokens, pos_embed=enc_pos)
        dec_in = torch.zeros(
            (self.config.chunk_size, bsz, self.config.dim_model),
            dtype=enc_pos.dtype,
            device=device,
        )
        dec_out = self.decoder(
            dec_in,
            enc_out,
            encoder_pos_embed=enc_pos,
            decoder_pos_embed=self.decoder_pos_embed.weight.unsqueeze(1),
        )
        actions = self.action_head(dec_out.transpose(0, 1))
        return actions, (mu, log_sigma_x2)


class ACTPolicy(nn.Module):
    name = "act"

    def __init__(self, config: ACTConfig, dataset_stats: dict | None = None):
        super().__init__()
        self.config = config
        input_modes = {STATE_KEY: "mean_std", **{k: "mean_std" for k in config.image_keys}}
        input_shapes = {STATE_KEY: (config.state_dim,), **{k: (3, 1, 1) for k in config.image_keys}}
        self.input_normalizer = FeatureNormalizer(input_modes, dataset_stats, input_shapes)
        self.target_normalizer = FeatureNormalizer({"action": "mean_std"}, dataset_stats, {"action": (config.action_dim,)})
        self.model = ACTModel(config)
        self._action_queues: list[deque] = []
        self._temporal_ensemblers: list[ACTTemporalEnsembler] = []
        self.reset()

    def reset(self, env_ids: list[int] | None = None) -> None:
        if self.config.temporal_ensemble_coeff is not None:
            if env_ids is None:
                for e in self._temporal_ensemblers:
                    e.reset()
            else:
                for idx in env_ids:
                    if idx < len(self._temporal_ensemblers):
                        self._temporal_ensemblers[idx].reset()
        else:
            if env_ids is None:
                for q in self._action_queues:
                    q.clear()
            else:
                for idx in env_ids:
                    if idx < len(self._action_queues):
                        self._action_queues[idx].clear()

    def compute_loss(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict[str, float]]:
        normed = self.input_normalizer.normalize(batch)
        normed = self.target_normalizer.normalize(normed)
        normed["observation.images"] = [normed[k] for k in self.config.image_keys]
        actions_hat, (mu, log_sigma_x2) = self.model(normed)
        l1_loss = (F.l1_loss(normed["action"], actions_hat, reduction="none") * (~normed["action_is_pad"]).unsqueeze(-1)).mean()
        loss_dict = {"l1_loss": float(l1_loss.item())}
        if self.config.use_vae and mu is not None and log_sigma_x2 is not None:
            kld = (-0.5 * (1 + log_sigma_x2 - mu.pow(2) - log_sigma_x2.exp())).sum(-1).mean()
            loss_dict["kld_loss"] = float(kld.item())
            loss = l1_loss + kld * self.config.kl_weight
        else:
            loss = l1_loss
        loss_dict["loss"] = float(loss.item())
        return loss, loss_dict

    @torch.no_grad()
    def select_action(self, batch: dict[str, Tensor]) -> Tensor:
        self.eval()
        normed = self.input_normalizer.normalize(batch)
        normed["observation.images"] = [normed[k] for k in self.config.image_keys]
        bsz = normed[STATE_KEY].shape[0]

        if self.config.temporal_ensemble_coeff is not None:
            while len(self._temporal_ensemblers) < bsz:
                self._temporal_ensemblers.append(
                    ACTTemporalEnsembler(self.config.temporal_ensemble_coeff, self.config.chunk_size)
                )
            seq = self.model(normed)[0]
            seq = self.target_normalizer.unnormalize({"action": seq})["action"]
            return torch.cat([self._temporal_ensemblers[i].update(seq[i : i + 1]) for i in range(bsz)], dim=0)

        while len(self._action_queues) < bsz:
            self._action_queues.append(deque(maxlen=self.config.n_action_steps))
        need = [i for i in range(bsz) if len(self._action_queues[i]) == 0]
        if need:
            seq = self.model(normed)[0][:, : self.config.n_action_steps]
            seq = self.target_normalizer.unnormalize({"action": seq})["action"]
            for idx in need:
                self._action_queues[idx].extend(seq[idx].unbind(0))
        return torch.stack([self._action_queues[i].popleft() for i in range(bsz)], dim=0)

    def peek_next_action(self, env_idx: int = 0) -> Tensor | None:
        if self.config.temporal_ensemble_coeff is not None:
            if env_idx < len(self._temporal_ensemblers):
                ens = self._temporal_ensemblers[env_idx].ensembled_actions
                if ens is not None and ens.shape[1] > 0:
                    return ens[:, 0]
            return None
        if env_idx < len(self._action_queues) and len(self._action_queues[env_idx]) > 0:
            return self._action_queues[env_idx][0].unsqueeze(0)
        return None
