# `cover_real` Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the standalone `cover_real` repository for real-robot Residual Off-Policy RL (`TD3` + `LaNE` visual PBRS) with decoupled single-PC Actor–Learner execution on AgileX PiPER (7D) and AgileX Nero (8D) arms with main + wrist cameras.

**Architecture:** Five sequential CLI stages (`1_record_demos`, `2_train_bc`, `3_train_e2c`, `4_run_learner`, `5_run_actor`) sharing a unified `.npz` + `meta.json` episode dataset and normalization layer (`ActionScaler`, `StateStandardizer`). During RL finetuning, `5_run_actor.py` runs real-time hardware control (`10–30 Hz` policy ticks + `180 Hz` CAN spline interpolation) and sends completed episodes over Python stdlib `multiprocessing.connection` sockets to `4_run_learner.py`, which performs batched DINOv2 embedding, `MultiStepTransform(n_steps=3)` replay storage, LaNE PBRS shaping, UTD-throttled `QAgent` updates, and atomic `os.replace` weight publishing (`actor_latest.pt`).

**Tech Stack:** Python 3.10+, PyTorch 2.x, TorchVision, Diffusers (`DDPMScheduler`/`DDIMScheduler`), TorchRL + TensorDict, Einops, OpenCV, `piper_sdk` (PiPER), `pyAgxArm` (Nero), `pyorbbecsdk` / `pyrealsense2` (optional hardware SDKs imported lazily).

**Spec:** `docs/specs/2026-11-27-cover-real-design.md`

## Global Constraints
- Standardized camera keys: `observation.images.main` and `observation.images.wrist` with storage resolution `(3, 128, 128)` RGB `uint8`.
- Action/state dimensions: parameterized dynamically (`7` for PiPER, `8` for Nero; no hardcoded `7`).
- Hardware SDKs (`piper_sdk`, `pyAgxArm`, `pyorbbecsdk`, `pyrealsense2`, `xrobotoolkit_sdk`, `placo`) MUST be lazily imported inside `.connect()` so offline training, Learner process, and headless CPU `pytest` work without hardware drivers installed.
- Cap BLAS/OpenMP threads (`OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`) at entry points.
- All automated tests MUST run on CPU (`CUDA_VISIBLE_DEVICES=""`) without disturbing active GPU jobs.

---

### Task 1: Package Scaffold, Normalization, and Unified `EpisodeDataset`

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `cover_real/__init__.py`, `cover_real/constants.py`
- Create: `cover_real/rl/normalization.py`
- Create: `cover_real/data/__init__.py`, `cover_real/data/episode_dataset.py`
- Test: `tests/test_data_and_norm.py`

**Interfaces:**
- Produces:
  - `MAIN_CAM_KEY = "observation.images.main"`, `WRIST_CAM_KEY = "observation.images.wrist"`, `STATE_KEY = "observation.state"`, `BASE_ACTION_KEY = "observation.base_action"`, `IMAGE_SIZE = (128, 128)`
  - `ActionScaler(action_min, action_max, action_scale=0.1, min_range_per_dim=0.1, device="cpu")` with `.scale(t)`, `.unscale(t)`, `.from_dataset_stats(stats, ...)`
  - `StateStandardizer(state_mean, state_std, min_std=0.1, device="cpu")` with `.standardize(t)`, `.from_dataset_stats(stats, ...)`
  - `EpisodeRecorder(root_dir, robot_type, fps, state_dim, action_dim)` with `.add_step(state, main_img, wrist_img, action)`, `.save_episode()`, `.discard_episode()`
  - `EpisodeDataset(root_dir, n_obs_steps=1, action_horizon=1, num_episodes=None)` returning windowed tensors + `action_is_pad` and `.iter_episodes()`

- [ ] **Step 1: Write failing tests in `tests/test_data_and_norm.py`**
- [ ] **Step 2: Run `pytest tests/test_data_and_norm.py` to verify failure**
- [ ] **Step 3: Implement package scaffold, `normalization.py`, and `episode_dataset.py`**
- [ ] **Step 4: Run `pytest tests/test_data_and_norm.py` to verify green**
- [ ] **Step 5: Commit Task 1**

---

### Task 2: Self-Contained Base BC Policies (`DiffusionPolicy` & `ACTPolicy`)

**Files:**
- Create: `cover_real/policies/__init__.py`, `cover_real/policies/base.py`
- Create: `cover_real/policies/diffusion.py`
- Create: `cover_real/policies/act.py`
- Test: `tests/test_policies.py`

**Interfaces:**
- Consumes: `MAIN_CAM_KEY`, `WRIST_CAM_KEY`, `STATE_KEY`, `dataset.stats`
- Produces:
  - `DiffusionConfig`, `DiffusionPolicy(config, dataset_stats)` with `.compute_loss(batch)`, `.select_action(obs_batch)`, `.peek_next_action()`, `.reset()`, `.set_ddim_steps(steps)`
  - `ACTConfig`, `ACTPolicy(config, dataset_stats)` with `.compute_loss(batch)`, `.select_action(obs_batch)`, `.peek_next_action()`, `.reset()`
  - `save_policy(policy, path)` and `load_policy(path, device="cpu", ddim_steps=None)`

- [ ] **Step 1: Write failing tests in `tests/test_policies.py` (7D & 8D loss, inference queue, reset, checkpoint save/load)**
- [ ] **Step 2: Run `pytest tests/test_policies.py` to verify failure**
- [ ] **Step 3: Implement `base.py`, `diffusion.py`, and `act.py`**
- [ ] **Step 4: Run `pytest tests/test_policies.py` to verify green**
- [ ] **Step 5: Commit Task 2**

---

### Task 3: Hardware Layer (`PiperRobot`, `NeroRobot`, Teleop, Cameras, `RealRobotEnv`, `ResidualEnvWrapper`)

**Files:**
- Create: `cover_real/robots/__init__.py`, `cover_real/robots/base_robot.py`, `cover_real/robots/piper_robot.py`, `cover_real/robots/nero_robot.py`, `cover_real/robots/mock_robot.py`
- Create: `cover_real/assets/nero_kinematics.urdf`
- Create: `cover_real/teleop/__init__.py`, `cover_real/teleop/piper_leader.py`, `cover_real/teleop/nero_xr.py`
- Create: `cover_real/cameras/__init__.py`, `cover_real/cameras/base_camera.py`, `cover_real/cameras/orbbec_camera.py`, `cover_real/cameras/realsense_camera.py`, `cover_real/cameras/opencv_camera.py`, `cover_real/cameras/mock_camera.py`
- Create: `cover_real/envs/__init__.py`, `cover_real/envs/real_env.py`, `cover_real/envs/residual_wrapper.py`
- Test: `tests/test_env_and_robots.py`

**Interfaces:**
- Consumes: `ActionScaler`, `StateStandardizer`, `DiffusionPolicy`/`ACTPolicy`
- Produces:
  - `TrajectoryStitcher`, `PiperRobot` (7D deg), `NeroRobot` (8D deg), `MockRobot`
  - `RealRobotEnv` with `reset()`, `step(action_deg)` applying `max_step_delta_deg` & `joint_limits_deg` and returning `(obs_dict, info)` with `info["executed_action"]` & `(3, 128, 128)` images
  - `ResidualEnvWrapper(env, base_policy, action_scaler, state_standardizer, device)` returning augmented obs (`observation.state` standardized, `observation.base_action` scaled) and `info["scaled_action"]` computed from `info["executed_action"]`

- [ ] **Step 1: Write failing tests in `tests/test_env_and_robots.py`**
- [ ] **Step 2: Run `pytest tests/test_env_and_robots.py` to verify failure**
- [ ] **Step 3: Implement robots, teleop, cameras, `real_env.py`, and `residual_wrapper.py`**
- [ ] **Step 4: Run `pytest tests/test_env_and_robots.py` to verify green**
- [ ] **Step 5: Commit Task 3**

---

### Task 4: LaNE Visual Dense Reward (`MLPE2C` & `LaNERewardShaper`)

**Files:**
- Create: `cover_real/lane/__init__.py`, `cover_real/lane/e2c.py`, `cover_real/lane/reward_shaper.py`
- Test: `tests/test_lane.py`

**Interfaces:**
- Consumes: `MAIN_CAM_KEY`, `WRIST_CAM_KEY`, `BASE_ACTION_KEY`, `TensorDictReplayBuffer`
- Produces:
  - `MLPE2C(obs_shape, action_dim, z_dimension)`
  - `load_dinov2(device)`
  - `LaNERewardShaper(..., embed_fn=None)` supporting `decoupled` (`e2c_main.pt` + `e2c_wrist.pt`) and `unified` (`e2c_unified.pt`), `.embed_images(main_uint8, wrist_uint8)`, `.precompute_buffer_dino(rb)`, `.initialize_demos()`, `.shape_reward(batch)`

- [ ] **Step 1: Write failing tests in `tests/test_lane.py`**
- [ ] **Step 2: Run `pytest tests/test_lane.py` to verify failure**
- [ ] **Step 3: Implement `e2c.py` and `reward_shaper.py`**
- [ ] **Step 4: Run `pytest tests/test_lane.py` to verify green**
- [ ] **Step 5: Commit Task 4**

---

### Task 5: Off-Policy Residual TD3 RL Core (`QAgent`, `ActorInferenceAgent`, `MultiStepTransform`, Buffers)

**Files:**
- Create: `cover_real/rl/__init__.py`, `cover_real/rl/config.py`, `cover_real/rl/utils.py`, `cover_real/rl/min_vit.py`, `cover_real/rl/actor.py`, `cover_real/rl/critic.py`, `cover_real/rl/q_agent.py`, `cover_real/rl/rb_transforms.py`, `cover_real/rl/buffers.py`
- Test: `tests/test_rl_agent.py`

**Interfaces:**
- Consumes: `EpisodeDataset`, `ActionScaler`, `StateStandardizer`, `BasePolicy`
- Produces:
  - `QAgentConfig`, `RLAlgoConfig`, `QAgent`, `ActorInferenceAgent` (lightweight encoder+actor module for Actor process), `.actor_state_dict()`, `.load_actor_state_dict(sd)`
  - `MultiStepTransform(n_steps=3, gamma=0.99)` with `.reset_buffer()`
  - `make_replay_buffer(...)`, `populate_offline_buffer(...)` (with explicit `base_policy.reset()` at every episode boundary!)

- [ ] **Step 1: Write failing tests in `tests/test_rl_agent.py`**
- [ ] **Step 2: Run `pytest tests/test_rl_agent.py` to verify failure**
- [ ] **Step 3: Implement RL modules (`config.py`, `utils.py`, `min_vit.py`, `actor.py`, `critic.py`, `q_agent.py`, `rb_transforms.py`, `buffers.py`)**
- [ ] **Step 4: Run `pytest tests/test_rl_agent.py` to verify green**
- [ ] **Step 5: Commit Task 5**

---

### Task 6: Decoupled Actor–Learner Runtime, CLI Scripts (`1`–`5`), E2E Test, and Docs

**Files:**
- Create: `cover_real/runtime/__init__.py`, `cover_real/runtime/ipc.py`, `cover_real/runtime/learner_engine.py`, `cover_real/runtime/actor_runner.py`, `cover_real/runtime/operator_ui.py`
- Create: `configs/piper_default.yaml`, `configs/nero_default.yaml`
- Create: `scripts/can_setup.sh`, `scripts/1_record_demos.py`, `scripts/2_train_bc.py`, `scripts/3_train_e2c.py`, `scripts/4_run_learner.py`, `scripts/5_run_actor.py`, `scripts/run_rl_single_pc.sh`
- Create: `README.md`
- Test: `tests/test_actor_learner_e2e.py`

**Interfaces:**
- Consumes: All Tasks 1–5 modules
- Produces:
  - `EpisodeServer`, `EpisodeClient`, `AtomicWeightStore`
  - `LearnerEngine` (manages offline/online buffers, batched DINOv2 on incoming episodes, critic warmup, UTD-throttled updates, periodic atomic weight publish)
  - `ActorRunner` (state machine handling `c`/`s`/`f`/`x`/`e`/`q`, warmup exploration vs residual policy, safety-clipped transitions, episode-level IPC send, reset-window weight hot-swap)
  - Runnable scripts `1`–`5` + shell launchers + comprehensive Korean/English `README.md`

- [ ] **Step 1: Write failing end-to-end test in `tests/test_actor_learner_e2e.py`**
- [ ] **Step 2: Run `pytest tests/test_actor_learner_e2e.py` to verify failure**
- [ ] **Step 3: Implement `runtime/*`, `configs/*`, `scripts/*`, and `README.md`**
- [ ] **Step 4: Run full test suite `CUDA_VISIBLE_DEVICES="" pytest -v` and CLI `--help` smoke checks**
- [ ] **Step 5: Commit Task 6 and configure `origin` remote (`https://github.com/YSL2683/cover_real.git`)**
