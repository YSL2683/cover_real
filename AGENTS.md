# AGENTS.md — AI Coding Agent Guide for `cover_real`

This file provides repository architecture, runtime invariants, safety boundaries, and verification rules for AI agents working in `cover_real`.

---

## 1. Project Overview & 2-PC Topology

`cover_real` is a self-contained real-robot Residual Off-Policy RL framework for a single **AgileX PiPER (7D `deg`: `j1..j6` + gripper)** with **dual InnoMaker UVC cameras (`main`, `wrist`)** and **Pico VR (`PiperXRTeleop`)**, combining **Diffusion Base Policy**, **LaNE Visual PBRS (`MLPE2C` on DINOv2 ViT-S/14)**, and **Residual TD3 (`QAgent`)**.

- **Robot PC (`Dockerfile` `actor` target / `web-robot`)**:
  - Interfaces with hardware: SocketCAN PiPER (`180 Hz` cubic interpolation), USB UVC cameras (`/dev/v4l/by-path/*-video-index0`), and Pico VR (`XRoboToolkit-PC-Service` host bridge via `network_mode: host`).
  - Records demonstrations locally (`data/<task_name>/episode_XXXX.npz` + `meta.json`), uploads offline datasets to HuggingFace Hub, runs the **stateless RL Actor** (`ActorRunner`), and serves the unified Web GUI (`:8080`, proxying `/api/compute/*` when `--server-url` is set).
- **Server PC (`Dockerfile` `learner` target / `web-server`)**:
  - Downloads offline datasets from HuggingFace Hub (`data/<task_name>/`), pretrains LaNE E2C (`checkpoints/<task_name>/e2c/`) and Base Diffusion Policy (`checkpoints/<task_name>/bc_policy.pt`), and runs the asynchronous **RL Learner** (`LearnerEngine` + `EpisodeServer`).
  - **2-PC ZMQ Data Flow**: Online RL rollouts go **directly from Robot PC → Server PC** over ZeroMQ (`:6120` `ROUTER/REQ` for bootstrap, LZ4+HMAC episodic transfer, warmup/status RPCs; `:6121` `PUB/SUB` for non-blocking Actor weight broadcasts). Optional backup of `outputs/<task_name>/online_episodes` → HuggingFace Hub is handled on Server PC (`scripts/upload_hf.py --action upload-online`).

All runnable entry points live in [`scripts/`](scripts/) and are documented with CLI options in [`README.md`](README.md) (Section 7).

---

## 2. Repository Map

| Path | Responsibility |
| :--- | :--- |
| `configs/piper_pico_vr.yaml` | Canonical real-robot hardware, camera, teleop, BC, LaNE, IPC, and RL config |
| `configs/piper_box_cube_sim.yaml` | Full-stack MuJoCo simulation config (`sim_piper` + `sim_expert`) |
| `cover_real/constants.py` | Observation keys, image sizes (`128×128`, `112×112`, `84×84`), `PIPER_ACTION_DIM = 7` |
| `cover_real/data/` | `EpisodeRecorder`, `EpisodeDataset` (`episode_*.npz` + `meta.json`), HF Hub upload/download |
| `cover_real/robots/` | `BaseRobot`, `PiperRobot` (`TrajectoryStitcher`, CAN control, safe reset), `MockRobot` |
| `cover_real/cameras/` | `BaseCamera`, `OpenCVCamera` (V4L2 InnoMaker/UVC, `/dev/v4l/by-path` discovery), `MockCamera` |
| `cover_real/teleop/` | `PiperXRTeleop` (Pico VR + Placo IK + 1€ filter + stick events), `MockTeleop` |
| `cover_real/envs/` | `RealRobotEnv` (safety clamping, center-crop + resize), `ResidualEnvWrapper` |
| `cover_real/policies/` | `DiffusionPolicy` & `DiffusionConfig` (Base Policy trained offline, frozen in RL) |
| `cover_real/lane/` | `load_dinov2`, `MLPE2C` (`decoupled` 384D×2 or `unified` 768D), `LaneRewardShaper` (PBRS) |
| `cover_real/rl/` | `QAgent` (Ensemble Critic + Residual Actor + MinViT), `ActorInferenceAgent`, `buffers.py`, `normalization.py` |
| `cover_real/runtime/` | `EpisodeServer`/`EpisodeClient` (`ipc.py`), `LearnerEngine` (checkpoint + online buffer persistence), `ActorRunner`, `KeyListener` |
| `cover_real/web/` | `RobotSessionManager`, `ComputeJobManager`, `WebGuiServer` (`http_server.py`), `static/` (`index.html`, `app.js`, `styles.css`) |
| `cover_real/sim/` | Headless MuJoCo world (`box_cube_world.py`), `SimPiperRobot`, `SimCamera`, `SimBoxCubeExpert` |
| `scripts/` | CLI entry points (11 scripts: setup, camera check, recording, sim demos, HF Hub, E2C, BC, Learner, Actor, single-PC launcher, Web GUI) |
| `tests/` | Automated CPU/MuJoCo/2-PC/Web GUI test suite (`pytest -v`) |

---

## 3. Core Data, Control & Persistence Invariants

1. **Observation & Image Contract (`cover_real/constants.py`)**:
   - Keys: `STATE_KEY = "observation.state"`, `BASE_ACTION_KEY = "observation.base_action"`, `MAIN_CAM_KEY = "observation.images.main"`, `WRIST_CAM_KEY = "observation.images.wrist"`.
   - Dataset storage: `(3, 128, 128)` uint8 CHW (`IMAGE_SIZE = (128, 128)`), aspect-preserving square center-crop before resize in `cover_real/envs/real_env.py` (`format_camera_image`).
   - `DiffusionPolicy` & `LaneRewardShaper` apply `112×112` crops (`DINO_CROP_SIZE = 112`); `QAgent` / `MinViT` uses `84×84` (`RL_VIT_IMAGE_SIZE = (84, 84)`).
   - Real-robot rate (`configs/piper_pico_vr.yaml`): `control_freq: 20.0`, `teleop.dt: 0.05`, `max_episode_steps: 300`, `max_step_delta_deg: 12.0`.
2. **Dataset Format (`cover_real/data/episode_dataset.py`)**:
   - Each demo episode is saved as `data/<task>/episode_XXXX.npz` (`state`, `action`, `main_img`, `wrist_img`) alongside `meta.json` (`episode_lengths`, vector min/max/mean/std stats, `IMAGENET_STATS`).
3. **Learner Persistence (`cover_real/runtime/learner_engine.py`)**:
   - Work directory layout under `outputs/<task>/`: `online_episodes/online_ep_*.npz`, `checkpoints/agent_latest.pt`, `checkpoints/best_actor.pt`, `metrics_history.jsonl`. `--resume` restores online buffer, checkpoints, and moving-average success rate history.

---

## 4. Safety & Distributed Runtime Rules (Preserve These)

- **Robot Reset & Disconnect Safety (`PiperRobot`, `RealRobotEnv`)**:
  - `safe_reset()` / `safe_reset_pose(open_gripper_first=True)` MUST open the gripper to `idle_gripper_deg` before moving arm joints back to `eval_init` / `joints_init`.
  - `disconnect()` moves back to `joints_init` (when `return_to_init_on_disconnect=True`) before disabling arm torque (`DisableArm(7)`).
- **Single-Thread Hardware Control & E-STOP (`RobotSessionManager`)**:
  - Hardware polling, recording, and RL rollouts execute strictly on `_control_loop` thread; external actions go through `_cmd_q` except `estop()` which triggers `_estop_event` immediately.
  - Web GUI paths support custom `--dataset-dir`, `--save-dir`, `--output`, `--bc-ckpt`, `--e2c-dir`, and `--work-dir` — do not break `ComputeJobManager._resolve_path` or artifact scanning.
- **Episode-Boundary Weight Swaps (`ActorRunner`)**:
  - Actor weights update ONLY at episode boundaries (`IDLE_READY`), never mid-episode, to prevent action jitter/jumps.
- **Cross-Version ZMQ IPC (`cover_real/runtime/ipc.py`)**:
  - Preserve `_CompatUnpickler` (`numpy._core` ↔ `numpy.core` mapping for NumPy 2.x Robot PC ↔ NumPy 1.x Server PC compatibility).
  - Preserve `_UNREADY_RPC_TYPES` check in `EpisodeServer._router_loop` so clients receive `"not ready yet"` instead of empty `{"ok": True}` while DINOv2 / Learner initializes.
- **Learner Threading (`scripts/4_run_learner.py`)**:
  - On `--device cpu`, `torch.set_num_threads(min(8, os.cpu_count() or 4))`; on CUDA, `1` (while `Actor` scripts pin OpenMP/MKL/OpenBLAS threads to `1`).

---

## 5. Verification & Editing Conventions

- **Full test suite (CPU, headless)**:
  ```bash
  CUDA_VISIBLE_DEVICES="" pytest -v
  ```
  (Use the project Python/conda env if default `pytest` lacks dependencies.)
- **Targeted checks**:
  - Web GUI changes: `CUDA_VISIBLE_DEVICES="" pytest tests/test_web_gui.py -v` and `node --check cover_real/web/static/app.js`
  - IPC / Hub changes: `CUDA_VISIBLE_DEVICES="" pytest tests/test_distributed_2pc.py -v`
  - E2E Actor-Learner changes: `CUDA_VISIBLE_DEVICES="" pytest tests/test_actor_learner_e2e.py tests/test_sim_full_stack.py -v`
- **Hardware Safety for Agents**:
  - **NEVER** run commands that connect to or actuate the physical PiPER arm or V4L2 cameras autonomously without explicit user approval. Always use `--mock` or `configs/piper_box_cube_sim.yaml` for automated testing.
  - **DO NOT** alter calibrated hardware values in `configs/piper_pico_vr.yaml` (e.g., `/dev/v4l/by-path/*`, `exposure: 83`, `power_line_frequency: 60`, `gripper_mode: scaled`, `joint_limits_*`) unless explicitly asked.
  - Check remote Server PC GPU occupancy before launching compute jobs; sync code changes via git when deploying to the Server PC.
