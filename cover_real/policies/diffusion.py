from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Callable

import einops
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from diffusers.schedulers.scheduling_ddim import DDIMScheduler
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from torch import Tensor, nn

from cover_real.constants import CAMERA_KEYS, IMAGE_SIZE, STATE_KEY
from cover_real.policies.base import (
    FeatureNormalizer,
    get_device_from_parameters,
    get_dtype_from_parameters,
    get_output_shape,
)


@dataclass
class DiffusionConfig:
    state_dim: int = 7
    action_dim: int = 7
    image_keys: tuple[str, ...] = CAMERA_KEYS
    image_shape: tuple[int, int, int] = (3, IMAGE_SIZE[0], IMAGE_SIZE[1])

    n_obs_steps: int = 2
    horizon: int = 16
    n_action_steps: int = 8

    vision_backbone: str = "resnet18"
    crop_shape: tuple[int, int] | None = (112, 112)
    crop_is_random: bool = True
    pretrained_backbone_weights: str | None = None
    use_group_norm: bool = True
    spatial_softmax_num_keypoints: int = 32
    use_separate_rgb_encoder_per_camera: bool = True

    down_dims: tuple[int, ...] = (256, 512, 1024)
    kernel_size: int = 5
    n_groups: int = 8
    diffusion_step_embed_dim: int = 128
    use_film_scale_modulation: bool = True

    noise_scheduler_type: str = "DDPM"
    num_train_timesteps: int = 100
    beta_schedule: str = "squaredcos_cap_v2"
    beta_start: float = 0.0001
    beta_end: float = 0.02
    prediction_type: str = "epsilon"
    clip_sample: bool = True
    clip_sample_range: float = 1.0
    num_inference_steps: int | None = None
    do_mask_loss_for_padding: bool = True

    optimizer_lr: float = 1e-4
    optimizer_betas: tuple[float, float] = (0.95, 0.999)
    optimizer_eps: float = 1e-8
    optimizer_weight_decay: float = 1e-6

    def __post_init__(self):
        factor = 2 ** len(self.down_dims)
        if self.horizon % factor != 0:
            raise ValueError(f"horizon={self.horizon} must be a multiple of 2**len(down_dims)={factor}")


def _make_noise_scheduler(name: str, **kwargs) -> DDPMScheduler | DDIMScheduler:
    if name == "DDPM":
        return DDPMScheduler(**kwargs)
    if name == "DDIM":
        return DDIMScheduler(**kwargs)
    raise ValueError(f"Unsupported noise scheduler type: {name}")


def _replace_submodules(
    root_module: nn.Module,
    predicate: Callable[[nn.Module], bool],
    func: Callable[[nn.Module], nn.Module],
) -> nn.Module:
    if predicate(root_module):
        return func(root_module)
    replace_list = [k.split(".") for k, m in root_module.named_modules(remove_duplicate=True) if predicate(m)]
    for *parents, k in replace_list:
        parent = root_module.get_submodule(".".join(parents)) if parents else root_module
        src = parent[int(k)] if isinstance(parent, nn.Sequential) else getattr(parent, k)
        tgt = func(src)
        if isinstance(parent, nn.Sequential):
            parent[int(k)] = tgt
        else:
            setattr(parent, k, tgt)
    return root_module


class SpatialSoftmax(nn.Module):
    def __init__(self, input_shape: tuple[int, int, int], num_kp: int | None = None):
        super().__init__()
        self._in_c, self._in_h, self._in_w = input_shape
        if num_kp is not None:
            self.nets = nn.Conv2d(self._in_c, num_kp, kernel_size=1)
            self._out_c = num_kp
        else:
            self.nets = None
            self._out_c = self._in_c
        pos_x, pos_y = np.meshgrid(np.linspace(-1.0, 1.0, self._in_w), np.linspace(-1.0, 1.0, self._in_h))
        pos_x_t = torch.from_numpy(pos_x.reshape(self._in_h * self._in_w, 1)).float()
        pos_y_t = torch.from_numpy(pos_y.reshape(self._in_h * self._in_w, 1)).float()
        self.register_buffer("pos_grid", torch.cat([pos_x_t, pos_y_t], dim=1))

    def forward(self, features: Tensor) -> Tensor:
        if self.nets is not None:
            features = self.nets(features)
        features = features.reshape(-1, self._in_h * self._in_w)
        attention = F.softmax(features, dim=-1)
        expected_xy = attention @ self.pos_grid
        return expected_xy.view(-1, self._out_c, 2)


class DiffusionRgbEncoder(nn.Module):
    def __init__(self, config: DiffusionConfig):
        super().__init__()
        if config.crop_shape is not None:
            self.do_crop = True
            self.center_crop = torchvision.transforms.CenterCrop(config.crop_shape)
            self.maybe_random_crop = (
                torchvision.transforms.RandomCrop(config.crop_shape) if config.crop_is_random else self.center_crop
            )
        else:
            self.do_crop = False

        backbone_model = getattr(torchvision.models, config.vision_backbone)(weights=config.pretrained_backbone_weights)
        self.backbone = nn.Sequential(*(list(backbone_model.children())[:-2]))
        if config.use_group_norm:
            self.backbone = _replace_submodules(
                root_module=self.backbone,
                predicate=lambda x: isinstance(x, nn.BatchNorm2d),
                func=lambda x: nn.GroupNorm(num_groups=max(1, x.num_features // 16), num_channels=x.num_features),
            )
        c, h, w = config.image_shape
        crop_hw = config.crop_shape if config.crop_shape is not None else (h, w)
        fmap_shape = get_output_shape(self.backbone, (1, c, *crop_hw))[1:]
        self.pool = SpatialSoftmax(fmap_shape, num_kp=config.spatial_softmax_num_keypoints)
        self.feature_dim = config.spatial_softmax_num_keypoints * 2
        self.out = nn.Linear(self.feature_dim, self.feature_dim)
        self.relu = nn.ReLU()

    def forward(self, x: Tensor) -> Tensor:
        if self.do_crop:
            x = self.maybe_random_crop(x) if self.training else self.center_crop(x)
        x = torch.flatten(self.pool(self.backbone(x)), start_dim=1)
        return self.relu(self.out(x))


class DiffusionSinusoidalPosEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: Tensor) -> Tensor:
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=x.device) * -emb)
        emb = x.unsqueeze(-1) * emb.unsqueeze(0)
        return torch.cat((emb.sin(), emb.cos()), dim=-1)


class DiffusionConv1dBlock(nn.Module):
    def __init__(self, inp_channels: int, out_channels: int, kernel_size: int, n_groups: int = 8):
        super().__init__()
        groups = min(n_groups, out_channels)
        while out_channels % groups != 0 and groups > 1:
            groups -= 1
        self.block = nn.Sequential(
            nn.Conv1d(inp_channels, out_channels, kernel_size, padding=kernel_size // 2),
            nn.GroupNorm(groups, out_channels),
            nn.Mish(),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class DiffusionConditionalResidualBlock1d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        cond_dim: int,
        kernel_size: int = 3,
        n_groups: int = 8,
        use_film_scale_modulation: bool = False,
    ):
        super().__init__()
        self.use_film_scale_modulation = use_film_scale_modulation
        self.out_channels = out_channels
        self.conv1 = DiffusionConv1dBlock(in_channels, out_channels, kernel_size, n_groups=n_groups)
        cond_channels = out_channels * 2 if use_film_scale_modulation else out_channels
        self.cond_encoder = nn.Sequential(nn.Mish(), nn.Linear(cond_dim, cond_channels))
        self.conv2 = DiffusionConv1dBlock(out_channels, out_channels, kernel_size, n_groups=n_groups)
        self.residual_conv = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        out = self.conv1(x)
        cond_embed = self.cond_encoder(cond).unsqueeze(-1)
        if self.use_film_scale_modulation:
            scale = cond_embed[:, : self.out_channels]
            bias = cond_embed[:, self.out_channels :]
            out = scale * out + bias
        else:
            out = out + cond_embed
        out = self.conv2(out)
        return out + self.residual_conv(x)


class DiffusionConditionalUnet1d(nn.Module):
    def __init__(self, config: DiffusionConfig, global_cond_dim: int):
        super().__init__()
        self.diffusion_step_encoder = nn.Sequential(
            DiffusionSinusoidalPosEmb(config.diffusion_step_embed_dim),
            nn.Linear(config.diffusion_step_embed_dim, config.diffusion_step_embed_dim * 4),
            nn.Mish(),
            nn.Linear(config.diffusion_step_embed_dim * 4, config.diffusion_step_embed_dim),
        )
        cond_dim = config.diffusion_step_embed_dim + global_cond_dim
        in_out = [(config.action_dim, config.down_dims[0])] + list(
            zip(config.down_dims[:-1], config.down_dims[1:], strict=True)
        )
        common_kwargs = {
            "cond_dim": cond_dim,
            "kernel_size": config.kernel_size,
            "n_groups": config.n_groups,
            "use_film_scale_modulation": config.use_film_scale_modulation,
        }
        self.down_modules = nn.ModuleList([])
        for ind, (dim_in, dim_out) in enumerate(in_out):
            is_last = ind >= (len(in_out) - 1)
            self.down_modules.append(
                nn.ModuleList(
                    [
                        DiffusionConditionalResidualBlock1d(dim_in, dim_out, **common_kwargs),
                        DiffusionConditionalResidualBlock1d(dim_out, dim_out, **common_kwargs),
                        nn.Conv1d(dim_out, dim_out, 3, 2, 1) if not is_last else nn.Identity(),
                    ]
                )
            )
        self.mid_modules = nn.ModuleList(
            [
                DiffusionConditionalResidualBlock1d(config.down_dims[-1], config.down_dims[-1], **common_kwargs),
                DiffusionConditionalResidualBlock1d(config.down_dims[-1], config.down_dims[-1], **common_kwargs),
            ]
        )
        self.up_modules = nn.ModuleList([])
        for ind, (dim_out, dim_in) in enumerate(reversed(in_out[1:])):
            is_last = ind >= (len(in_out) - 1)
            self.up_modules.append(
                nn.ModuleList(
                    [
                        DiffusionConditionalResidualBlock1d(dim_in * 2, dim_out, **common_kwargs),
                        DiffusionConditionalResidualBlock1d(dim_out, dim_out, **common_kwargs),
                        nn.ConvTranspose1d(dim_out, dim_out, 4, 2, 1) if not is_last else nn.Identity(),
                    ]
                )
            )
        self.final_conv = nn.Sequential(
            DiffusionConv1dBlock(
                config.down_dims[0], config.down_dims[0], kernel_size=config.kernel_size, n_groups=config.n_groups
            ),
            nn.Conv1d(config.down_dims[0], config.action_dim, 1),
        )

    def forward(self, x: Tensor, timestep: Tensor, global_cond: Tensor | None = None) -> Tensor:
        x = einops.rearrange(x, "b t d -> b d t")
        t_emb = self.diffusion_step_encoder(timestep)
        global_feature = torch.cat([t_emb, global_cond], dim=-1) if global_cond is not None else t_emb

        skips: list[Tensor] = []
        for r1, r2, down in self.down_modules:
            x = r2(r1(x, global_feature), global_feature)
            skips.append(x)
            x = down(x)
        for mid in self.mid_modules:
            x = mid(x, global_feature)
        for r1, r2, up in self.up_modules:
            x = torch.cat((x, skips.pop()), dim=1)
            x = up(r2(r1(x, global_feature), global_feature))
        x = self.final_conv(x)
        return einops.rearrange(x, "b d t -> b t d")


class DiffusionModel(nn.Module):
    def __init__(self, config: DiffusionConfig):
        super().__init__()
        self.config = config
        num_images = len(config.image_keys)
        if config.use_separate_rgb_encoder_per_camera:
            encoders = [DiffusionRgbEncoder(config) for _ in range(num_images)]
            self.rgb_encoder = nn.ModuleList(encoders)
            img_feat_dim = encoders[0].feature_dim * num_images
        else:
            self.rgb_encoder = DiffusionRgbEncoder(config)
            img_feat_dim = self.rgb_encoder.feature_dim * num_images

        global_cond_dim = (config.state_dim + img_feat_dim) * config.n_obs_steps
        self.unet = DiffusionConditionalUnet1d(config, global_cond_dim=global_cond_dim)
        self.noise_scheduler = _make_noise_scheduler(
            config.noise_scheduler_type,
            num_train_timesteps=config.num_train_timesteps,
            beta_start=config.beta_start,
            beta_end=config.beta_end,
            beta_schedule=config.beta_schedule,
            clip_sample=config.clip_sample,
            clip_sample_range=config.clip_sample_range,
            prediction_type=config.prediction_type,
        )
        self.num_inference_steps = (
            config.num_train_timesteps if config.num_inference_steps is None else config.num_inference_steps
        )

    def _prepare_global_conditioning(self, batch: dict[str, Tensor]) -> Tensor:
        bsz, n_obs = batch[STATE_KEY].shape[:2]
        feats = [batch[STATE_KEY]]
        if self.config.use_separate_rgb_encoder_per_camera:
            per_cam = einops.rearrange(batch["observation.images"], "b s n ... -> n (b s) ...")
            encoded = torch.cat([enc(imgs) for enc, imgs in zip(self.rgb_encoder, per_cam, strict=True)])
            img_feats = einops.rearrange(encoded, "(n b s) d -> b s (n d)", b=bsz, s=n_obs)
        else:
            encoded = self.rgb_encoder(einops.rearrange(batch["observation.images"], "b s n ... -> (b s n) ..."))
            img_feats = einops.rearrange(encoded, "(b s n) d -> b s (n d)", b=bsz, s=n_obs)
        feats.append(img_feats)
        return torch.cat(feats, dim=-1).flatten(start_dim=1)

    def conditional_sample(self, batch_size: int, global_cond: Tensor) -> Tensor:
        device = get_device_from_parameters(self)
        dtype = get_dtype_from_parameters(self)
        sample = torch.randn((batch_size, self.config.horizon, self.config.action_dim), dtype=dtype, device=device)
        self.noise_scheduler.set_timesteps(self.num_inference_steps)
        for t in self.noise_scheduler.timesteps:
            out = self.unet(
                sample,
                torch.full((batch_size,), t, dtype=torch.long, device=device),
                global_cond=global_cond,
            )
            sample = self.noise_scheduler.step(out, t, sample).prev_sample
        return sample

    def generate_actions(self, batch: dict[str, Tensor]) -> Tensor:
        bsz, n_obs = batch[STATE_KEY].shape[:2]
        global_cond = self._prepare_global_conditioning(batch)
        actions = self.conditional_sample(bsz, global_cond=global_cond)
        start = n_obs - 1
        return actions[:, start : start + self.config.n_action_steps]

    def compute_loss(self, batch: dict[str, Tensor]) -> Tensor:
        global_cond = self._prepare_global_conditioning(batch)
        trajectory = batch["action"]
        eps = torch.randn_like(trajectory)
        timesteps = torch.randint(
            0, self.noise_scheduler.config.num_train_timesteps, (trajectory.shape[0],), device=trajectory.device
        ).long()
        noisy = self.noise_scheduler.add_noise(trajectory, eps, timesteps)
        pred = self.unet(noisy, timesteps, global_cond=global_cond)
        target = eps if self.config.prediction_type == "epsilon" else trajectory
        loss = F.mse_loss(pred, target, reduction="none")
        if self.config.do_mask_loss_for_padding and "action_is_pad" in batch:
            loss = loss * (~batch["action_is_pad"]).unsqueeze(-1)
        return loss.mean()


class DiffusionPolicy(nn.Module):
    name = "diffusion"

    def __init__(self, config: DiffusionConfig, dataset_stats: dict | None = None):
        super().__init__()
        self.config = config
        input_modes = {STATE_KEY: "min_max", **{k: "mean_std" for k in config.image_keys}}
        input_shapes = {STATE_KEY: (config.state_dim,), **{k: (3, 1, 1) for k in config.image_keys}}
        self.input_normalizer = FeatureNormalizer(input_modes, dataset_stats, input_shapes)
        self.target_normalizer = FeatureNormalizer({"action": "min_max"}, dataset_stats, {"action": (config.action_dim,)})
        self.diffusion = DiffusionModel(config)
        self._env_queues: list[dict[str, deque]] = []
        self.reset()

    def set_ddim_steps(self, ddim_steps: int) -> None:
        self.config.noise_scheduler_type = "DDIM"
        self.config.num_inference_steps = int(ddim_steps)
        self.diffusion.noise_scheduler = _make_noise_scheduler(
            "DDIM",
            num_train_timesteps=self.config.num_train_timesteps,
            beta_start=self.config.beta_start,
            beta_end=self.config.beta_end,
            beta_schedule=self.config.beta_schedule,
            clip_sample=self.config.clip_sample,
            clip_sample_range=self.config.clip_sample_range,
            prediction_type=self.config.prediction_type,
        )
        self.diffusion.num_inference_steps = int(ddim_steps)

    def reset(self, env_ids: list[int] | None = None) -> None:
        if env_ids is None:
            for q_dict in self._env_queues:
                for q in q_dict.values():
                    q.clear()
        else:
            for idx in env_ids:
                if idx < len(self._env_queues):
                    for q in self._env_queues[idx].values():
                        q.clear()

    def compute_loss(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict[str, float]]:
        normed = self.input_normalizer.normalize(batch)
        normed = self.target_normalizer.normalize(normed)
        normed["observation.images"] = torch.stack([normed[k] for k in self.config.image_keys], dim=-4)
        loss = self.diffusion.compute_loss(normed)
        return loss, {"loss": float(loss.item())}

    @torch.no_grad()
    def select_action(self, batch: dict[str, Tensor]) -> Tensor:
        normed = self.input_normalizer.normalize(batch)
        normed["observation.images"] = torch.stack([normed[k] for k in self.config.image_keys], dim=-4)
        bsz = normed[STATE_KEY].shape[0]

        while len(self._env_queues) < bsz:
            self._env_queues.append(
                {
                    STATE_KEY: deque(maxlen=self.config.n_obs_steps),
                    "observation.images": deque(maxlen=self.config.n_obs_steps),
                    "action": deque(maxlen=self.config.n_action_steps),
                }
            )

        for i in range(bsz):
            for k in (STATE_KEY, "observation.images"):
                item = normed[k][i]
                if len(self._env_queues[i][k]) == 0:
                    for _ in range(self.config.n_obs_steps):
                        self._env_queues[i][k].append(item)
                else:
                    self._env_queues[i][k].append(item)

        need = [i for i in range(bsz) if len(self._env_queues[i]["action"]) == 0]
        if need:
            sub = {
                k: torch.stack([torch.stack(list(self._env_queues[i][k]), dim=0) for i in need], dim=0)
                for k in (STATE_KEY, "observation.images")
            }
            actions = self.diffusion.generate_actions(sub)
            actions = self.target_normalizer.unnormalize({"action": actions})["action"]
            for j, env_idx in enumerate(need):
                self._env_queues[env_idx]["action"].extend(actions[j].unbind(0))

        return torch.stack([self._env_queues[i]["action"].popleft() for i in range(bsz)], dim=0)

    def peek_next_action(self, env_idx: int = 0) -> Tensor | None:
        if env_idx < len(self._env_queues) and len(self._env_queues[env_idx]["action"]) > 0:
            return self._env_queues[env_idx]["action"][0].unsqueeze(0)
        return None
