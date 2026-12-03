# `cover_real` Architecture & Design Specification

**Scope:** Standalone real-robot Residual Off-Policy RL (`TD3` + `LaNE` visual PBRS) framework standardized on **AgileX PiPER (7D `deg`) + Dual InnoMaker USB UVC Cameras (`main`, `wrist`) + Pico VR (`PiperXRTeleop`) + Diffusion Policy**, deployed by default in a **2-PC Docker architecture (Server PC + Robot PC)** and operated end-to-end via the unified **Web GUI**.

---

## 1. Platform Scope & Pruned Architecture
- **Robot:** `PiperRobot` (`piper_sdk`, 6-DoF arm + direct gripper, 7D degrees, 180 Hz cubic `TrajectoryStitcher`, gripper-first `safe_reset_pose`) + `MockRobot`.
- **Cameras:** `OpenCVCamera` (`type: innomaker`, V4L2 MJPG, `/dev/v4l/by-path/*` port binding, manual exposure/WB lock, `128×128` RGB) + `MockCamera`.
- **Teleoperation:** `PiperXRTeleop` (`xrobotoolkit_sdk` + `placo` 6-DoF IK + 1-Euro filter + VR button events) + `MockTeleop`.
- **Base Policy:** `DiffusionPolicy` (`observation.state` 7D deg + `observation.images.main`/`wrist` `3×128×128` -> `action` 7D deg). Residual RL keeps the exact same robot input/output contract (`ResidualEnvWrapper` adds bounded residual action in `[-1, 1]` before `ActionScaler.unscale` and `RealRobotEnv._clamp_action`).
- **Dataset & HF Hub:** `EpisodeRecorder` (`episode_*.npz` + `meta.json` + `delete_last_episode`) & `hf_hub.py` (`upload_dataset_to_hub` / `download_dataset_from_hub`).

---

## 2. Async Actor–Learner Protocol (ResFiT + AgentLace Hybrid)
1. **Zero-Jitter Rollouts (`RL_RUNNING`):** Actor runs at `control_freq` with fixed weights (no ZMQ send/recv during control ticks).
2. **Human Judgment (`AWAITING_JUDGMENT` -> `RESETTING` -> `IDLE_READY`):**
   - `success` (`+1.0`) / `failed` (`0.0`): Entire episode is compressed (LZ4 + SHA256 HMAC) and queued asynchronously via `EpisodeClient.send({"type": "episode", ...})` while the robot safely opens the gripper and homes to `eval_init`.
   - `discarded`: Dropped immediately in Actor RAM without touching `online_rb` or `metrics_history.jsonl`.
   - `eval` / `base_eval`: Sent via `episode_eval` for separate metric tracking without entering `online_rb`.
3. **Boundary-Only Weight Synchronization:** Learner trains asynchronously on 50:50 `online_rb` + `offline_rb` batches throttled by `grad_steps <= int(online_steps * target_utd)`, broadcasts Actor weights over ZMQ `PUB`, and Actor swaps weights strictly between episodes.
4. **Selectable Online Buffer Warmup (`warmup_mode`):**
   - `hybrid` (`W1`, default): First `warmup_pure_base_episodes` run with `residual = 0` to measure clean `baseline_sr`, then `Base + Uniform(-eps, +eps)` until `online_steps >= learning_starts`, followed by `critic_warmup_steps`.
   - `noisy_base` (`W2`): `Base + Uniform(-eps, +eps)` throughout `online_steps < learning_starts`, followed by `critic_warmup_steps`.
   - `pure_base` (`W3`): Zero residual throughout `online_steps < learning_starts`, followed by `critic_warmup_steps`.
   - Live override via `set_warmup` RPC (`force_finish_warmup`).
5. **Persistence & Moving Average Success Rate:**
   - Every committed online episode is persisted to `outputs/<task>/online_episodes/online_ep_*.npz`, every judgment to `metrics_history.jsonl`, and optimizer/agent state to `checkpoints/agent_latest.pt` (`--resume`).
   - `moving_avg_sr` (window `moving_avg_window`), `moving_avg_20_sr`, `baseline_sr`, `eval_sr`, and `best_ma_sr` (auto-saving `best_actor.pt`) are maintained live and exposed to the Web GUI.

---

## 3. Unified Web GUI (`cover_real/web/`)
- `RobotSessionManager`: Single hardware thread managing `DISCONNECTED -> IDLE_READY <-> TELEOP_FREE / DEMO_RECORDING / RL_RUNNING -> AWAITING_JUDGMENT -> RESETTING -> IDLE_READY` (+ `ESTOP`), MJPEG dual-camera streams, hardware watchdogs, HF Hub upload, and Actor rollouts.
- `ComputeJobManager`: Subprocess & ZMQ manager for HF Hub download, LaNE (`decoupled` / `unified`) training, Diffusion Policy training, and RL Learner lifecycle/telemetry.
- `WebGuiServer`: Stdlib `ThreadingHTTPServer` supporting `--role standalone | robot | server`, proxying `/api/compute/*` from Robot PC to Server PC seamlessly.

---

## 4. 2-PC Docker Deployment Specification (Default)

### 4.1 Container Targets (`Dockerfile`, CUDA `12.8`)
- **Server PC (`target: learner` -> `cover-real:learner`, service `web-server`, profile `server-web`):**
  - Installs PyTorch `cu128` (supports RTX 5090 `sm_120` as well as RTX 30/40 series), `cover_real[logging,dev]`, `huggingface-hub`, `pyzmq`, `lz4`, `torchrl`.
  - Runs `scripts/run_web_gui.py --role server --config ${CONFIG} --port ${WEB_PORT}`.
- **Robot PC (`target: actor` -> `cover-real:actor`, service `web-robot`, profile `robot-web`):**
  - Installs PyTorch `cu128`, system tools (`build-essential`, `cmake`, `can-utils`, `iproute2`, `v4l-utils`, `usbutils`), `pybind11`, `python-can`, and `cover_real[piper]` (`piper_sdk`, `placo`).
  - Runs `scripts/run_web_gui.py --role robot --config ${CONFIG} --port ${WEB_PORT} --server-url http://${SERVER_HOST}:${SERVER_WEB_PORT} --learner-host ${SERVER_HOST}`.
  - Requires `network_mode: host` and `privileged: true` for SocketCAN (`can_follower`), V4L2 cameras (`/dev/v4l/by-path/*`), and localhost communication with the host's `XRoboToolkit-PC-Service` (`RoboticsServiceProcess`) for Pico VR teleoperation.

### 4.2 Network & Port Matrix (`network_mode: host`)
| Port | Protocol | Direction | Purpose |
| :--- | :--- | :--- | :--- |
| `8080` (`WEB_PORT` / `SERVER_WEB_PORT`) | HTTP + MJPEG | Browser → Robot PC → Server PC | Unified Web GUI on Robot PC; proxies `/api/compute/*` and `/api/compute/state` to Server PC |
| `6120` (`IPC_PORT`) | ZeroMQ `ROUTER/REQ` | Robot PC ↔ Server PC | Stateless Actor bootstrap (`get_bootstrap`), episodic LZ4+HMAC online buffer upload, status & warmup RPC |
| `6121` (`IPC_PORT + 1`) | ZeroMQ `PUB/SUB` | Server PC → Robot PC | Non-blocking Actor weight broadcasts (applied at episode boundaries) |

### 4.3 Host Volume Mounts & `.env`
- **Server PC (`web-server`):** `./data`, `./checkpoints`, `./outputs`, `./configs:ro`, `~/.cache/torch`, `~/.cache/huggingface`.
- **Robot PC (`web-robot`):** `/dev`, `/sys/class/video4linux:ro`, `./configs:ro`, `./data`, `~/.cache/torch`, `~/.cache/huggingface`.
- **Environment File (`.env` from `.env.example`):** Supplies `CONFIG`, `SERVER_HOST`, `WEB_PORT`, `SERVER_WEB_PORT`, `IPC_PORT`, `HF_TOKEN`, and `WANDB_API_KEY`.
