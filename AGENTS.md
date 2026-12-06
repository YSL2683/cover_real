# AGENTS.md — AI Coding Agent Guide for `cover_real`

This file provides repository architecture, runtime invariants, safety boundaries, and verification rules for AI agents working in `cover_real`.

---

## 1. Project Overview & 2-PC Topology

`cover_real` is a self-contained real-robot Residual Off-Policy RL framework for a single **AgileX PiPER (7D `deg`: `j1..j6` + gripper)** with **dual InnoMaker UVC cameras (`main`, `wrist`)** and **Pico VR (`PiperXRTeleop`)**, combining **Diffusion Base Policy (`DiffusionPolicy`)**, **LaNE Visual PBRS (`MLPE2C` on DINOv2 ViT-S/14)**, and **Residual TD3 (`QAgent`)**.

- **Robot PC (`Dockerfile` `actor` target / `web-robot` / `actor`)**:
  - Interfaces with hardware: SocketCAN PiPER (`180 Hz` cubic interpolation, default `can_name: can0` in real-robot configs), USB UVC cameras (`/dev/v4l/by-path/*-video-index0`), and Pico VR (`XRoboToolkit-PC-Service` host bridge via `network_mode: host`).
  - Records demonstrations (`data/<task>/episode_XXXX.npz` + `meta.json`), uploads offline datasets to HuggingFace Hub, runs the **stateless RL Actor** (`ActorRunner`), runs standalone Base/RL evaluations with optional H.264 video recording (`outputs/<task>/eval_videos/{base,rl}/`), and serves the unified **7-tab Web GUI** (`:8080`, proxying `/api/compute/*` when `--server-url` is set).
- **Server PC (`Dockerfile` `learner` target / `web-server` / `bc-train` / `e2c-train` / `learner`)**:
  - Downloads offline datasets from HuggingFace Hub (`data/<task>/`), pretrains LaNE E2C (`checkpoints/<task>/e2c/`) and Base Diffusion Policy (`checkpoints/<task>/base/bc_policy.pt` + periodic `bc_policy_step_*.pt`), and runs the asynchronous **RL Learner** (`LearnerEngine` + `EpisodeServer`).
  - **2-PC ZMQ Data Flow**: Online RL rollouts transfer **Robot PC → Server PC** over ZeroMQ (`:6120` `ROUTER/REQ` for bootstrap, LZ4+HMAC episodic transfer, warmup/status RPCs; `:6121` `PUB/SUB` for non-blocking Actor weight broadcasts). Optional backup of `outputs/<task>/runs/<run>/online_episodes` → HuggingFace Hub is handled via `scripts/upload_hf.py --action upload-online --work-dir <run_dir>`.

All **12** runnable entry points live in [`scripts/`](scripts/) and are documented in [`README.md`](README.md).

---

## 2. Repository Map

| Path | Responsibility |
| :--- | :--- |
| `configs/piper_pico_vr.yaml` | Canonical real-robot hardware, camera, teleop, BC, LaNE, IPC, safety, and RL config |
| `configs/piper_pick_and_place.yaml` | Tuned real-robot pick-and-place config (`max_episode_steps: 600`, `progressive_exploration_enable: true`, BC `steps: 100000`, `batch_size: 256`, `ddim_steps: 20`) |
| `configs/piper_box_cube_sim.yaml` | Full-stack MuJoCo simulation config (`sim_piper` + `sim_expert`) |
| `cover_real/config_loader.py` | YAML loader & RL config builder (`build_rl_configs`) |
| `cover_real/constants.py` | Observation keys, image sizes (`128×128`, `112×112`, `84×84`), `PIPER_ACTION_DIM = 7` |
| `cover_real/data/` | `EpisodeRecorder`, `EpisodeDataset` (`episode_*.npz` + `meta.json`), transforms, HF Hub sync |
| `cover_real/robots/` | `BaseRobot`, `PiperRobot` (`TrajectoryStitcher`, CAN control, safe reset), `PiperKinematics`, `MockRobot` |
| `cover_real/cameras/` | `BaseCamera`, `OpenCVCamera` (V4L2 InnoMaker/UVC, `/dev/v4l/by-path` discovery), `MockCamera` |
| `cover_real/teleop/` | `PiperXRTeleop` (Pico VR + Placo IK + 1€ filter + stick events), `MockTeleop` |
| `cover_real/envs/` | `RealRobotEnv` (safety clamping, center-crop + resize, workspace bounds & watchdog), `ResidualEnvWrapper` |
| `cover_real/policies/` | `DiffusionPolicy` & `DiffusionConfig` (Base Policy trained offline, frozen in RL) |
| `cover_real/lane/` | `load_dinov2`, `MLPE2C` (`decoupled` 384D×2 or `unified` 768D), `LaneRewardShaper` (PBRS) |
| `cover_real/rl/` | `QAgent` (Ensemble Critic + Residual Actor + MinViT), `ActorInferenceAgent`, `RLAlgoConfig` / `QAgentConfig`, EE-IK noise (`utils.py`), `buffers.py`, `normalization.py` |
| `cover_real/runtime/` | `EpisodeServer`/`EpisodeClient` (`ipc.py`), `LearnerEngine`, `ActorRunner`, `KeyListener` (`operator_ui.py`), `wandb_utils.py` |
| `cover_real/web/` | `RobotSessionManager`, `ComputeJobManager`, `DatasetViewerService`, `WebGuiServer` (`http_server.py`), `static/` (7-tab UI: HW, Collect/HF, Data Viewer, Pretrain, Base Eval, RL, RL Eval) |
| `cover_real/sim/` | Headless MuJoCo world (`box_cube_world.py`), `SimPiperRobot`, `SimCamera`, `SimBoxCubeExpert` |
| `scripts/` | 12 CLI scripts (`1_record_demos.py`..`6_eval_rl_policy.py`, `can_setup.sh`, `check_cameras.py`, `collect_sim_demos.py`, `run_rl_single_pc.sh`, `run_web_gui.py`, `upload_hf.py`) |
| `tests/` | Automated CPU/MuJoCo/2-PC/Web GUI/W&B test suite (`CUDA_VISIBLE_DEVICES="" pytest tests/ -v`) |

---

## 3. Core Data, Control, RL & Persistence Invariants

1. **Observation & Image Contract (`cover_real/constants.py`)**:
   - Keys: `STATE_KEY = "observation.state"`, `BASE_ACTION_KEY = "observation.base_action"`, `MAIN_CAM_KEY = "observation.images.main"`, `WRIST_CAM_KEY = "observation.images.wrist"`.
   - Dataset storage: `(3, 128, 128)` uint8 CHW (`IMAGE_SIZE = (128, 128)`), aspect-preserving square center-crop before resize in `cover_real/envs/real_env.py` (`format_camera_image`).
   - `DiffusionPolicy` & `LaneRewardShaper` apply `112×112` crops (`DINO_CROP_SIZE = 112`); `QAgent` / `MinViT` uses `84×84` (`RL_VIT_IMAGE_SIZE = (84, 84)`).
   - Real-robot control rate (`configs/piper_pico_vr.yaml` & `configs/piper_pick_and_place.yaml`): `control_freq: 20.0`, `teleop.dt: 0.05`, `max_step_delta_deg: 12.0` (`max_episode_steps`: `300` in `piper_pico_vr.yaml`, `600` in `piper_pick_and_place.yaml`).
2. **Dataset & Pretrain Checkpoint Layout**:
   - Demos: `data/<task>/episode_XXXX.npz` (`state`, `action`, `main_img`, `wrist_img`) + `meta.json` (`episode_lengths`, vector min/max/mean/std stats, `IMAGENET_STATS`).
   - Pretraining: `checkpoints/<task>/e2c/` and `checkpoints/<task>/base/bc_policy.pt` (plus periodic `bc_policy_step_*.pt`; legacy `checkpoints/<task>/bc_policy.pt` fallback still supported).
3. **Residual RL & Default EE-IK Exploration (`cover_real/rl/config.py`, `cover_real/runtime/actor_runner.py`)**:
   - Real-robot residual policy: `action_scale: 0.03`, `mask_gripper_residual: true`, `actor_last_layer_init_scale: 0.0`, `action_l2_reg_weight: 5.0e-5`, `actor_lr: 1.0e-6`, `critic_lr: 1.0e-4`, `target_utd: 4.0`, `actor_update_cadence: 4`, `offline_fraction: 0.5`, `n_step: 3`, `gamma: 0.99`, `moving_avg_window: 50`.
   - 4-Phase training schedule: `warmup_mode: noisy_base`, `learning_starts: 3000` (Phase 1 Online Warmup) → `critic_warmup_steps: 10000` (Phase 2 Critic Warmup, actor frozen) → `actor_lr_warmup_steps: 25000` (Phase 3 Ramp) → Phase 4 Full (`progressive_exploration_enable` is `true` in `piper_pick_and_place.yaml` from `3000` to `20000` steps at `episode` granularity, `false` in `RLAlgoConfig` / `piper_pico_vr.yaml`).
   - Default exploration space: `action_noise_space: ee_ik` (`ee_pos_scale_m: 0.05`, `ee_rot_scale_deg: 28.6479`, `ee_noise_include_rotation: true`, `ee_ik_damping: 0.05`, `ee_ik_max_joint_delta_deg: 12.0`). Warmup (`warmup_noisy`) perturbs with uniform noise scaled by `random_action_noise_scale: 0.2` (±10 mm / ±5.73°); RL perturbs with truncated normal noise (`ee_noise_clip_sigma: 3.0`) scaled by `stddev_max/min: 0.05` (σ = 2.5 mm / 1.43°). Eval (`eval`, `base_eval`, `warmup_pure`) applies zero noise.
4. **Learner Persistence, Shared Offline Cache & Eval Videos (`cover_real/runtime/learner_engine.py`, `cover_real/web/robot_manager.py`)**:
   - Web GUI isolated runs live under `outputs/<task>/runs/<timestamp>[_<label>]/` (CLI default `--work-dir` when omitted is `outputs/<task>/`): `run_meta.json` (stores `bc_ckpt`, `dataset_dir`, `ddim_steps`, etc.), `online_episodes/online_ep_*.npz`, `checkpoints/{agent_latest.pt,best_actor.pt,best_agent.pt,agent_grad_*.pt,agent_final.pt}`, and `metrics_history.jsonl`. `--resume` restores online buffer, checkpoints, and moving-average SR history.
   - Shared offline replay buffer cache under `outputs/.offline_rb_cache/` uses `version: 3` fingerprinting keyed on dataset `meta.json` SHA-256 + `bc_ckpt_name`/`bc_size`/`bc_sha256` (fast head/tail 4 MiB hash) + `ddim_steps` + `action_scale`, preventing stale cached `base_action` when switching BC checkpoints.
   - Standalone Base/RL eval videos write H.264 MP4s under `outputs/<task>/eval_videos/{base,rl}/<ckpt_dir>/` (with automatic fallback to `data/.eval_videos/` if `outputs/` is not writable).

---

## 4. Safety & Distributed Runtime Rules (Preserve These)

- **Robot Reset, Workspace & Watchdog Safety (`PiperRobot`, `RealRobotEnv`)**:
  - `safe_reset()` / `safe_reset_pose(open_gripper_first=True)` MUST open gripper to `idle_gripper_deg` before moving arm joints back to `eval_init` / `joints_init`.
  - `disconnect()` moves back to `joints_init` (when `return_to_init_on_disconnect=True`) before `DisableArm(7)`. Preserve `workspace_bounds` (`z_min: -0.005`) and CAN/camera fault watchdogs (`build_safety_from_config`).
- **Single-Thread Hardware Control, Display-Only Pose Guide & E-STOP (`RobotSessionManager`)**:
  - Hardware polling, recording, and rollouts execute strictly on `_control_loop`; external actions route via `_cmd_q` except `estop()` which triggers `_estop_event` immediately.
  - `_draw_pose_guide` (`cx=100, cy=75, length=20, width=10, alpha=0.5`) draws ONLY on JPEG stream previews (`_latest_jpegs`), never touching `observation.images.main` sent to policies or episode recorders.
  - Preserve `ComputeJobManager._resolve_path`, `_extract_rl_ckpt_meta` (auto-matching `bc_ckpt`/`dataset_dir`/`ddim_steps` in `RL Policy Eval`), and `/api/compute/*` Web proxy forwarding.
- **Episode-Boundary Weight Swaps (`ActorRunner`)**:
  - Actor weights update ONLY at episode boundaries (`IDLE_READY`), never mid-episode, and ZMQ `bootstrap` must continue syncing `action_scale`, `ddim_steps`, noise params, and `warmup_done`.
- **Cross-Version ZMQ IPC (`cover_real/runtime/ipc.py`)**:
  - Preserve `_CompatUnpickler` (`numpy._core` ↔ `numpy.core`) for cross-version NumPy Robot PC ↔ Server PC compatibility, and `_UNREADY_RPC_TYPES` so clients receive `"not ready yet"` until Learner initialization finishes.
- **Threading & Env Sanitization (`scripts/4_run_learner.py`, `scripts/5_run_actor.py`, `cover_real/runtime/wandb_utils.py`)**:
  - Learner sets `min(8, os.cpu_count() or 4)` torch threads on `--device cpu` and `1` on CUDA; Actor pins OpenMP/MKL/OpenBLAS threads to `1`. Preserve `_sanitize_wandb_env()` stripping empty `WANDB_*` env vars passed by Docker Compose.

---

## 5. Verification & Editing Conventions

- **Full test suite (CPU, headless)**:
  ```bash
  CUDA_VISIBLE_DEVICES="" pytest tests/ -v
  ```
  *(Pass `tests/` explicitly so pytest avoids root-owned Docker `wandb/` log dirs inside `checkpoints/` or `outputs/`.)*
- **Targeted checks**:
  - Web GUI: `CUDA_VISIBLE_DEVICES="" pytest tests/test_web_gui.py -v` and `node --check cover_real/web/static/app.js`
  - IPC / Hub / W&B: `CUDA_VISIBLE_DEVICES="" pytest tests/test_distributed_2pc.py tests/test_wandb_logging.py -v`
  - RL / E2E / Sim: `CUDA_VISIBLE_DEVICES="" pytest tests/test_rl_agent.py tests/test_actor_learner_e2e.py tests/test_sim_full_stack.py -v`
- **Hardware Safety for Agents**:
  - **NEVER** connect to or actuate the physical PiPER arm or V4L2 cameras autonomously without explicit user approval. Use `--mock` or `configs/piper_box_cube_sim.yaml` for automated testing.
  - **DO NOT** alter calibrated hardware values in `configs/piper_pico_vr.yaml` or `configs/piper_pick_and_place.yaml` (`can_name`, `/dev/v4l/by-path/*`, `exposure: 83`, `power_line_frequency: 60`, `gripper_mode: scaled`, `joint_limits_*`) unless explicitly asked.
  - Check remote Server PC GPU occupancy before launching compute jobs; sync code via git (for `rsync` of datasets/checkpoints, create target directories with `mkdir -p` first and exclude `wandb`).
