from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class VitEncoderConfig:
    depth: int = 1
    embed_dim: int = 128
    embed_norm: int = 0
    embed_style: str = "embed2"
    num_heads: int = 4
    patch_size: int = 8


@dataclass
class CriticLossCfg:
    type: str = "mse"
    n_bins: int = 51
    v_min: float = 0.0
    v_max: float = 1.0
    sigma: float = -1.0


@dataclass
class CriticConfig:
    drop: float = 0.0
    feature_dim: int = 128
    fuse_patch: int = 1
    hidden_dim: int = 1024
    orth: int = 1
    spatial_emb: int = 1024
    num_q: int = 10
    loss: CriticLossCfg = field(default_factory=CriticLossCfg)
    policy_gradient_type: str = "ensemble_mean"
    num_layers: int = 2
    use_layer_norm: bool = True
    min_q_heads: int = 2


@dataclass
class ActorConfig:
    feature_dim: int = 128
    hidden_dim: int = 1024
    dropout: float = 0.0
    orth: int = 1
    spatial_emb: int = 0
    actor_last_layer_init_scale: float | None = 0.0
    actor_last_layer_init_distribution: str = "normal"
    actor_intermediate_layer_init_distribution: str = "default"
    action_l2_reg_weight: float = 5e-5
    action_scale: float = 0.1
    mask_gripper_residual: bool = True
    num_layers: int = 2
    use_layer_norm: bool = True


@dataclass
class QAgentConfig:
    device: str = "cuda"
    actor_lr: float = 1e-6
    critic_lr: float = 1e-4
    critic_target_tau: float = 0.005
    stddev_clip: float = 0.3
    use_prop: int = 1
    enc_type: str = "vit"
    vit: VitEncoderConfig = field(default_factory=VitEncoderConfig)
    critic: CriticConfig = field(default_factory=CriticConfig)
    actor: ActorConfig = field(default_factory=ActorConfig)
    critic_grad_clip_norm: float = 1.0
    actor_grad_clip_norm: float = 1.0
    freeze_encoder: bool = False
    clip_q_target_to_reward_range: bool = False
    q_target_clip_max: float | None = None
    target_action_noise: bool = True


VALID_WARMUP_MODES = ("hybrid", "noisy_base", "pure_base")
VALID_PROGRESSIVE_GRANULARITIES = ("step", "episode")
VALID_ACTION_NOISE_SPACES = ("joint", "ee_ik")


def compute_progressive_epsilon(online_steps: int, start_steps: int, end_steps: int) -> float:
    """Linear Policy Decorator mixing probability epsilon from 0 at start_steps to 1 at end_steps."""
    if online_steps <= start_steps:
        return 0.0
    if end_steps <= start_steps or online_steps >= end_steps:
        return 1.0
    return float((online_steps - start_steps) / (end_steps - start_steps))


@dataclass
class RLAlgoConfig:
    batch_size: int = 256
    buffer_size: int = 100_000
    learning_starts: int = 3_000
    critic_warmup_steps: int = 10_000
    actor_lr_warmup_steps: int = 25_000
    gamma: float = 0.99
    n_step: int = 3
    target_utd: float = 4.0
    actor_update_cadence: int = 4
    offline_fraction: float = 0.5

    warmup_mode: str = "noisy_base"  # "hybrid" (W1) | "noisy_base" (W2) | "pure_base" (W3)
    warmup_pure_base_episodes: int = 3
    random_action_noise_scale: float = 0.04
    action_noise_space: str = "joint"  # "joint" | "ee_ik"
    # Unified ~/cover OSC_POSE EE scales (1.0 == 0.05 m translation, 0.5 rad == 28.6479 deg rotation)
    # Warmup noise uses random_action_noise_scale * scale; RL explore & TD3 smoothing use stddev * scale.
    ee_pos_scale_m: float = 0.05
    ee_rot_scale_deg: float = 28.6479
    ee_noise_include_rotation: bool = True
    ee_noise_clip_sigma: float = 3.0
    ee_ik_damping: float = 0.05
    ee_ik_max_joint_delta_deg: float = 12.0
    stddev_max: float = 0.01
    stddev_min: float = 0.01
    stddev_step: int = 100_000
    progressive_clipping_steps: int = 0
    progressive_exploration_enable: bool = False
    progressive_exploration_start_steps: int = 3_000
    progressive_exploration_end_steps: int = 20_000
    progressive_exploration_granularity: str = "episode"  # "step" | "episode"
    moving_avg_window: int = 50

    reward_type: str = "reward_pbrs_no_mask_nstep_weighted_time"
    p_reward: float = 0.1
    reward_beta: float = 1.0
    reward_alpha: float = 0.98
    reward_w_m: float = 0.3
    reward_w_w: float = 0.7
    e2c_mode: str = "decoupled"
    z_dim: int = 8
    freeze_e2c: bool = True
    ref_horizon: float = 60.0

    weight_publish_interval: int = 50
    checkpoint_interval: int = 1_000
    pause_update_during_episode: bool = False

    def __post_init__(self) -> None:
        if self.warmup_mode not in VALID_WARMUP_MODES:
            raise ValueError(f"warmup_mode must be one of {VALID_WARMUP_MODES}, got {self.warmup_mode!r}")
        if self.progressive_exploration_granularity not in VALID_PROGRESSIVE_GRANULARITIES:
            raise ValueError(
                f"progressive_exploration_granularity must be one of {VALID_PROGRESSIVE_GRANULARITIES}, "
                f"got {self.progressive_exploration_granularity!r}"
            )
        if self.action_noise_space not in VALID_ACTION_NOISE_SPACES:
            raise ValueError(
                f"action_noise_space must be one of {VALID_ACTION_NOISE_SPACES}, got {self.action_noise_space!r}"
            )
        if self.ee_pos_scale_m < 0.0 or self.ee_rot_scale_deg < 0.0:
            raise ValueError("ee_pos_scale_m and ee_rot_scale_deg must be non-negative")
        self.ee_noise_include_rotation = bool(self.ee_noise_include_rotation)


def compute_ee_noise_magnitudes(
    scale: float,
    *,
    pos_scale_m: float = 0.05,
    rot_scale_deg: float = 28.6479,
    include_rotation: bool = True,
) -> tuple[float, float]:
    """Convert dimensionless noise scale (warmup noise_scale or RL stddev) to (pos_m, rot_deg)."""
    s = max(0.0, float(scale))
    pos_m = s * max(0.0, float(pos_scale_m))
    rot_deg = s * max(0.0, float(rot_scale_deg)) if include_rotation else 0.0
    return pos_m, rot_deg
