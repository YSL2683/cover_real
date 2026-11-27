# `cover_real` Architecture & Design Specification

**Date:** 2026-11-27  
**Target Repository:** `https://github.com/YSL2683/cover_real.git` (`/home/moai/ysl_ws/cover_real`)  
**Scope:** Standalone real-robot Residual Off-Policy RL (`TD3` + `LaNE` visual PBRS) framework with decoupled single-PC Actor–Learner processes for AgileX PiPER and AgileX Nero single-arm setups with main fixed + wrist-mounted cameras.

---

## 1. Goals & Non-Goals

### Goals
1. **Self-Contained End-to-End Pipeline:** Support teleoperation demo collection (`1_record_demos.py`), Behavior Cloning training (`2_train_bc.py` for Diffusion & ACT), LaNE E2C latent pretraining (`3_train_e2c.py`), and decoupled Residual TD3 RL finetuning (`4_run_learner.py` + `5_run_actor.py`) in a single clean repository with zero simulator (`robosuite`, `dexmg`, `mimicgen`) or fragile `lerobot` version-specific internal dependencies.
2. **AgileX Single-Arm Hardware Support (SDK-Native):**
   - **AgileX PiPER (`piper_sdk`):** 6-DoF arm + parallel gripper (`action_dim = 7`, degrees) over SocketCAN (`can_slave`), with 180 Hz C0/C1 cubic `TrajectoryStitcher` interpolation and `PiperLeader` (`can_master`) teleoperation.
   - **AgileX Nero (`pyAgxArm` `v112`):** 7-DoF arm + AgxGripper (`action_dim = 8`, degrees) over SocketCAN (`can_left`/`can_right`), with 180 Hz quintic waypoint interpolation, guarded recovery waypoints, and single-arm XR IK teleoperation (`NeroXRTeleop` via `xrobotoolkit_sdk` + `placo` kinematics URDF).
3. **Dual-Camera Visual Pipeline:** Standardized `observation.images.main` (fixed workspace camera) and `observation.images.wrist` (eye-in-hand camera) captured asynchronously via `OrbbecCamera`, `RealSenseCamera` (D405 depth-enabled AE/AWB), or `OpenCVCamera` (V4L2 MJPG + optional crop) and formatted to `(3, 128, 128)` RGB `uint8` / `float32`.
4. **Decoupled Single-PC Actor–Learner (Approach A):**
   - Separate OS processes (`5_run_actor.py` and `4_run_learner.py`) communicating via Python stdlib `multiprocessing.connection` localhost sockets + atomic `os.replace` weight snapshots (`actor_latest.pt`).
   - Zero IPC or DINOv2 latency during active control ticks (`10–30 Hz`); episodes are buffered in Actor RAM during rollout and dispatched on episode completion (`s` = success `+1`, `f` / timeout = fail `0`, `x` = discard without polluting replay buffer, `e` = eval-only episode).

### Non-Goals
- Multi-arm bimanual control in v1 (single-arm 7D PiPER and 8D Nero are the explicit scope).
- External message brokers (`ZeroMQ`, `Redis`, `ROS 2`, `Ray`).
- Simulator wrappers (`MuJoCo` / `robosuite`).

---

## 2. System Architecture & Data Flow

```text
[1_record_demos.py]  --(Teleop: PiperLeader / NeroXR)-->  data/<task>/episode_*.npz + meta.json
                                                                   │
                       ┌───────────────────────────────────────────┼───────────────────────────────────────────┐
                       ▼                                           ▼                                           ▼
              [2_train_bc.py]                             [3_train_e2c.py]                            [4_run_learner.py]
        (Diffusion DDIM / ACT Policy)            (Decoupled/Unified MLPE2C + DINOv2)           (Offline RB + Online RB + QAgent)
                       │                                           │                                    ▲              │
                       └───────────────────────┐                   │                           Episode  │              │ Atomic os.replace
                                               ▼                   ▼                        Socket IPC  │              ▼ (actor_latest.pt)
                                        checkpoints/bc/     checkpoints/e2c/                            │      checkpoints/rl/
                                               │                                                        │              │
                                               └──────────────────────────► [5_run_actor.py] ───────────┴──────────────┘
                                                                      (RealRobotEnv + ResidualWrapper
                                                                       + Operator UI: c/s/f/x/e/q)
```

### Standard Data Schema
Every stage consumes and produces the exact same keys and units:
- `observation.state`: `float32` shape `(D,)` — joint angles + gripper in degrees (`D=7` for PiPER, `D=8` for Nero).
- `observation.images.main`: `uint8` shape `(3, 128, 128)` RGB in storage/IPC; `float32` `[0, 1]` when fed to Base Policy.
- `observation.images.wrist`: `uint8` shape `(3, 128, 128)` RGB in storage/IPC; `float32` `[0, 1]` when fed to Base Policy.
- `observation.base_action`: `float32` shape `(D,)` normalized to `[-1, 1]` via `ActionScaler`.
- `action`: `float32` shape `(D,)` — raw degrees in `EpisodeDataset`, scaled `[-1, 1]` executed combined action in RL ReplayBuffer.

---

## 3. Component Specifications

### 3.1 Unified Dataset (`cover_real/data/episode_dataset.py`)
- **`EpisodeRecorder`:** Buffers `(state, main_img, wrist_img, action)` per step and writes `episode_XXXX.npz` on save; recomputes and writes `meta.json` containing `fps`, `robot_type`, `state_dim`, `action_dim`, `num_episodes`, `episode_lengths`, and per-dimension `stats` (`min`, `max`, `mean`, `std` for `observation.state` and `action`).
- **`EpisodeDataset`:** PyTorch `Dataset` supporting temporal windowing (`n_obs_steps`, `horizon` / `chunk_size`) with boundary clamping and `action_is_pad` boolean mask for Diffusion/ACT training, plus `iter_episodes()` for E2C and Offline ReplayBuffer population.

### 3.2 Normalization & Safety (`cover_real/rl/normalization.py`, `cover_real/envs/real_env.py`)
- **`ActionScaler`:** Min-max scales raw degree actions into `[-1, 1]` using dataset `min`/`max` expanded by `(1 + action_scale)` with `min_range_per_dim=0.1` safeguard.
- **`StateStandardizer`:** Z-score standardizes `observation.state` with `min_std=0.1` safeguard.
- **Hardware Safety Guard in `RealRobotEnv.step()`:**
  1. Per-step joint delta clamp: limits `|target_deg - current_joint_deg| <= max_step_delta_deg` (configurable, e.g., `15.0` deg/step) on arm joints to prevent violent jumps.
  2. Joint limit clamp: clips target degrees to `joint_limits_deg` (`min`, `max`).
  3. Returns the **actually commanded** `executed_action` in `info["executed_action"]`.
- **`ResidualEnvWrapper`:** Computes `raw_target = action_scaler.unscale(last_base_naction + residual_naction)`, steps `RealRobotEnv`, re-scales `info["executed_action"]` via `action_scaler.scale(...)` into `info["scaled_action"]` so off-policy critics train on true executed actions, and calls `base_policy.reset()` on every `reset()`.

### 3.3 Base BC Policies (`cover_real/policies/`)
- Self-contained PyTorch implementations of **`DiffusionPolicy`** (1D FiLM Conditional UNet + ResNet18 SpatialSoftmax RGB encoders + DDPM training / DDIM fast inference, e.g. `ddim_steps=8..20`) and **`ACTPolicy`** (Action Chunking Transformer with optional VAE + action queue / temporal ensembler).
- Checkpoints store `{"policy_type", "config", "dataset_stats", "state_dict"}` in a single `policy.pt` file so Actor and Learner load them without needing the raw dataset directory at runtime.

### 3.4 LaNE Visual Dense Reward (`cover_real/lane/`)
- **`MLPE2C`:** Local-linear latent forward model over `384`-dim per-camera (`decoupled`: `e2c_main.pt` + `e2c_wrist.pt`) or `768`-dim (`unified`: `e2c_unified.pt`) DINOv2 (`dinov2_vits14_reg`) embeddings, trained with `ActionScaler`-normalized actions so E2C pretraining and RL online updates share identical action coordinates.
- **`LaNERewardShaper`:** Uses standardized keys `observation.images.main` and `observation.images.wrist` (`128x128` → `112x112` center crop → ImageNet norm → DINOv2). Supports `reward_pbrs_no_mask_nstep_weighted_time` (default), `reward_pbrs_no_mask_nstep`, `reward_pbrs_unified_no_mask_nstep`, `reward_similarity_potential`, and `none` (sparse + L2 action penalty only). Pluggable `embed_fn` allows deterministic fast CPU testing without downloading DINOv2 weights during `pytest`.

### 3.5 Off-Policy Residual TD3 (`cover_real/rl/`)
- **`QAgent`:** Per-camera `VitEncoder` (`84x84` resize + `RandomShiftsAug(pad=4)`, SDPA with `MATH` fallback so both GPU FlashAttention and CPU execution work) + `SpatialEmbQEnsemble` (`num_q=10` `vmap` heads, `min_q_heads=2` REDQ target) + Residual `Actor` (`action_scale=0.1`, zero-initialized final layer).
- **Lightweight Actor Sync:** `agent.actor_state_dict()` exports only `{"encoders": ..., "actor": ...}` (~10% the size of full QAgent state with 10 critics + targets + AdamW states), loaded into `ActorInferenceAgent` on the Actor process.

### 3.6 Actor–Learner IPC & Runtime (`cover_real/runtime/`)
- **`EpisodeServer` / `EpisodeClient` (`ipc.py`):** Uses `multiprocessing.connection.Listener` / `Client` (`127.0.0.1`, configurable port + authkey). Messages:
  - `{"type": "episode", "mode": "train", "transitions": ...}` → Learner batch-computes DINOv2 embeddings, appends transitions sequentially to `online_rb` (`MultiStepTransform(n_steps=3)`), increments `online_steps`.
  - `{"type": "episode_eval", "success": bool, "steps": int}` → Learner logs evaluation metrics without touching `online_rb`.
  - `{"type": "actor_status", "running": bool}` → Optional flag allowing Learner to pause GPU updates while Actor is mid-rollout (`pause_update_during_episode` config).
- **`AtomicWeightStore` (`ipc.py`):** Learner writes `actor_latest.pt.tmp` + `os.replace(..., "actor_latest.pt")` with step metadata; Actor checks file `mtime` in `IDLE` state before starting each episode and hot-reloads weights if newer.
- **UTD Throttling in `LearnerEngine`:** Learner only runs gradient updates while `len(online_rb) >= learning_starts` AND `grad_steps < int(online_steps * target_utd)`. Runs `critic_warmup_steps` once before enabling actor updates.

---

## 4. Error Handling & Safety Invariants
1. **Episode Discard (`x`) Isolation:** Discarded episodes are cleared in Actor RAM and never sent over IPC; `online_rb` and `MultiStepTransform._buffer` remain untouched.
2. **Emergency Stop (`Ctrl+C`) & Disconnect:** `RealRobotEnv.close()` stops the 180 Hz interpolation thread cleanly and invokes robot-specific guarded return (`PiperRobot` slow return / `NeroRobot` reverse `recovery_waypoints`; holds torque if return stalls on Nero rather than dropping the arm).
3. **Socket Reconnection:** If Learner restarts or starts after Actor, `EpisodeClient` retries connection on send without crashing the robot control loop; unsent episodes are queued locally on Actor until Learner accepts them.
4. **Thread Caps:** Learner and Actor scripts cap `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` at entry to prevent CPU contention with the 180 Hz CAN interpolation thread.

---

## 5. Testing & Verification Strategy
All automated tests run headless on CPU (`CUDA_VISIBLE_DEVICES=""`) without physical CAN hardware or internet access:
1. `tests/test_data_and_norm.py`: `EpisodeRecorder` / `EpisodeDataset` roundtrip, temporal padding, `ActionScaler` & `StateStandardizer` invariants.
2. `tests/test_policies.py`: `DiffusionPolicy` (DDPM loss + DDIM inference + chunk queue reset) & `ACTPolicy` (loss + chunk queue + temporal ensemble + checkpoint save/load) for both 7D (PiPER) and 8D (Nero).
3. `tests/test_env_and_robots.py`: `TrajectoryStitcher` C0/C1 continuity & edge reset, `RealRobotEnv` 128×128 formatting + safety delta/limit clamping, `ResidualEnvWrapper` `scaled_action` fidelity.
4. `tests/test_lane.py`: `MLPE2C` decoupled & unified training step + `LaNERewardShaper` PBRS reward & L2 penalty calculation.
5. `tests/test_rl_agent.py`: `QAgent` 7D & 8D critic/actor update, `ActorInferenceAgent` weight sync, `MultiStepTransform` episode boundary isolation.
6. `tests/test_actor_learner_e2e.py`: End-to-end Actor–Learner socket IPC test verifying `s` (success), `f` (fail), `x` (discard isolation), `e` (eval isolation), UTD throttling, and atomic `actor_latest.pt` hot-swap.
