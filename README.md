# `cover_real`: AgileX PiPER + Dual InnoMaker + Pico VR 2-PC Residual RL

단일 **AgileX PiPER(7축 `j1..j6` + 그리퍼, deg)**, **듀얼 InnoMaker USB 카메라(`main`, `wrist`)**, **Pico VR(`PiperXRTeleop`)** 환경에서 **Diffusion Base Policy**, **LaNE Visual PBRS (`MLPE2C`)**, **Residual TD3 (`QAgent`)** 를 2-PC 분산 구조로 실행하는 실로봇 Residual Off-Policy RL 프레임워크입니다.

* **Base Policy**: 오프라인 데모로 학습한 `DiffusionPolicy` (RL 중 가중치 고정)
* **Visual Reward Shaping (PBRS)**: DINOv2 ViT-S/14 + `MLPE2C` (`decoupled` / `unified`)
* **Residual RL**: `QAgent` (`action_scale=0.03`, 기본 `ee_ik` 탐색 노이즈, 4-Phase 학습 스케줄, 이동 평균 성공률 `MA-50`)
* **통합 7-Tab Web GUI**: Robot PC 브라우저 한 창(`:8080`)에서 하드웨어 연결 → 데모 수집/검수 → Server PC 학습 → Base/RL 단독 평가까지 제어

---

## 목차
1. [한눈에 보는 구조 & 워크플로우](#1-한눈에-보는-구조--워크플로우)
2. [일상 빠른 실행 (Daily Quick Start)](#2-일상-빠른-실행-daily-quick-start)
3. [Web GUI 7개 탭 상세 운영 가이드 (노이즈 · Phase 정리)](#3-web-gui-7개-탭-상세-운영-가이드)
4. [최초 1회 설치 & 하드웨어 세팅](#4-최초-1회-설치--하드웨어-세팅)
5. [CLI 12개 스크립트 & Docker Compose 레퍼런스](#5-cli-12개-스크립트--docker-compose-레퍼런스)
6. [실전 트러블슈팅 체크리스트](#6-실전-트러블슈팅-체크리스트)

---

## 1. 한눈에 보는 구조 & 워크플로우

### 1.1 2-PC 통신 토폴로지

```
┌───────────────────────────────────────────────┐        LAN / Tailscale        ┌───────────────────────────────────────────────┐
│                   Robot PC                    │                               │                   Server PC                   │
│   Docker (`web-robot` / `actor`, host net)    │                               │  Docker (`web-server` / `learner`, host net)  │
│                                               │                               │                                               │
│  [1] SocketCAN (can0 @ 1Mbps, 180Hz 보간)     │   Web Proxy (/api/compute/*)  │  [5] LaNE E2C 학습 (`checkpoints/<t>/e2c/`)   │
│  [2] Dual UVC (`/dev/v4l/by-path/*-index0`)   │ ───────── TCP :8080 ────────► │  [6] Diffusion BC 학습 (`.../base/bc_*.pt`)   │
│  [3] Pico VR (호스트 RoboticsServiceProcess)  │                               │  [7] RL Learner (`LearnerEngine` + ZMQ)      │
│  [4] Web GUI (:8080) & Stateless RL Actor     │ ◄─── ZMQ REQ/ROUTER :6120 ──► │      - 에피소드/리플레이 버퍼/체크포인트     │
│      - Base / RL Policy Eval + 영상 저장      │ ◄─── ZMQ PUB/SUB    :6121 ──  │      - 에피소드 경계 비차단 가중치 브로드캐스트│
└──────────────────────┬────────────────────────┘                               └──────────────────────┬────────────────────────┘
                       │                             HuggingFace Hub                                   │
                       └──────────────────── upload / download (`episode_*.npz`) ──────────────────────┘
```

### 1.2 전체 7개 Web GUI 탭 매핑

| 순서 | 단계 | 실행 PC | Web GUI 탭 | 주요 결과물 / 특징 |
| :---: | :--- | :---: | :--- | :--- |
| **1** | CAN · 카메라 · VR 연결 & 포즈 가이드 | Robot | **1. 하드웨어 · 센서** | 실시간 `Main`/`Wrist` 스트림, 화면 전용 가이드 박스(`X=100, Y=75, L=20, W=10`) |
| **2** | VR 텔레옵 수집 & HF Hub 동기화 | Robot ↔ Server | **2–4. Pico VR · 수집 · HF Hub** | `data/<task>/episode_XXXX.npz` + `meta.json` 저장 및 Hub 업/다운로드 |
| **3** | 수집/온라인 에피소드 재생 · 정제 | Robot / Server | **Data Viewer** | `128×128` 프레임 + State(실선) vs Action(점선) 차트 검증, 불량 에피소드 삭제 |
| **4** | LaNE E2C & Base Diffusion 학습 | Server | **5–6. LaNE · Diffusion 학습** | 공통 Config 선택, `e2c/` + `base/bc_policy*.pt` 주기적 스텝 저장 |
| **5** | Base Policy 단독 성능 검증 | Robot | **Base Policy Eval** | RL 투입 전 기준 성공률·추론 지연 검증, 체크포인트별 H.264 MP4 영상 저장 |
| **6** | Online Warmup → Critic → Residual RL | Server + Robot | **7–13. Residual RL · 성공률** | 4-Phase 배너, `runs/<ts>/` 실험 격리, 사람 판정(`s`/`f`/`x`), `MA-50`, `best_actor.pt` |
| **7** | 학습된 RL Policy 단독 평가 | Robot | **RL Policy Eval** | `run_meta.json` 기반 `bc_ckpt`/`dataset_dir`/`ddim_steps` 자동 매칭 + MP4 아카이브 |

### 1.3 디렉터리 & 아티팩트 구조

```text
cover_real/
├── configs/
│   ├── piper_pico_vr.yaml           # 기본 실로봇 설정 (max_steps=300, bc.steps=50k, ddim=10)
│   ├── piper_pick_and_place.yaml    # Pick & Place 튜닝 (max_steps=600, bc.batch=256, ddim=20, prog_expl=true)
│   └── piper_box_cube_sim.yaml      # MuJoCo 헤드리스 시뮬레이션 설정
├── data/<task_name>/                # episode_0000.npz, ..., meta.json
├── checkpoints/<task_name>/
│   ├── e2c/                         # LaNE Visual Encoder 가중치 (main/wrist or unified)
│   └── base/                        # bc_policy_step_XXXXX.pt, bc_policy.pt (+ *_train_state.pt)
└── outputs/
    ├── .offline_rb_cache/           # v3 공유 오프라인 버퍼 캐시 (meta.json + bc_ckpt 해시 + ddim + action_scale)
    └── <task_name>/
        ├── runs/<timestamp>[_<label>]/  # 새 RL 실험마다 격리 생성
        │   ├── run_meta.json            # 사용된 bc_ckpt, dataset_dir, ddim_steps, config 기록
        │   ├── online_episodes/         # online_ep_000000.npz ...
        │   ├── checkpoints/             # best_actor.pt, agent_latest.pt, best_agent.pt, agent_grad_*.pt, agent_final.pt
        │   └── metrics_history.jsonl    # 성공률/MA-50 이력 (--resume 시 복원)
        └── eval_videos/{base,rl}/<ckpt>/ # Base/RL Policy Eval H.264 MP4 평가 영상
```

---

## 2. 일상 빠른 실행 (Daily Quick Start)

> 최초 1회 드라이버/Docker/CAN/VR 설치가 아직이라면 [4. 최초 1회 설치 & 하드웨어 세팅](#4-최초-1회-설치--하드웨어-세팅)을 먼저 진행하세요.

### 2.1 Server PC 기동

```bash
cd ~/cover_real
docker compose --profile server-web up -d --build
docker compose --profile server-web logs -f web-server
```
* **다중 GPU 서버에서 특정 GPU 지정 시**: 먼저 `nvidia-smi`로 빈 GPU를 확인한 뒤 실행하세요.
  ```bash
  CUDA_VISIBLE_DEVICES=1 docker compose --profile server-web up -d
  ```
* **포트 변경 필요 시** (`.env`에서 수정): `WEB_PORT`, `SERVER_WEB_PORT`, `IPC_PORT` (`IPC_PORT + 1`이 `PUB/SUB` 방송 포트로 사용됨).

### 2.2 Robot PC 기동

```bash
# 1) CAN 활성화 (configs/piper_pico_vr.yaml의 robot.can_name: can0 기준)
cd ~/cover_real
bash scripts/can_setup.sh can0

# 2) 호스트 Pico PC Service 실행 (별도 터미널, 이미 떠 있으면 생략)
cd /opt/apps/roboticsservice
export LD_LIBRARY_PATH=/opt/apps/roboticsservice:/opt/apps/roboticsservice/lib:/opt/apps/roboticsservice/SDK/x64
export QT_PLUGIN_PATH=/opt/apps/roboticsservice/plugins
export QT_QML_PATH=/opt/apps/roboticsservice/qml
./RoboticsServiceProcess

# 3) PICO 헤드셋 XRoboToolkit 앱에서 WORKING 확인 후 Web-Robot 기동
cd ~/cover_real
docker compose --profile robot-web up
```

### 2.3 브라우저 접속 & 중지

* 접속 주소: **`http://localhost:8080`** (동일 LAN 다른 PC에서는 **`http://<ROBOT_PC_IP>:8080`**)
* 중지 시: 각 PC에서 `docker compose --profile server-web down` / `docker compose --profile robot-web down`

---

### 2.4 자주 쓰는 운영 시나리오

#### A. 다른 GPU Server PC로 전환 & 데이터/체크포인트 동기화 (`rsync`)
기존 Server PC에서 새 Server PC(`<NEW_SERVER>`)로 옮길 때는 **원격 대상 디렉터리를 먼저 `mkdir -p`로 생성**한 뒤 `rsync`해야 `mkdir failed: No such file or directory` 오류를 피할 수 있습니다. 또한 Docker가 만든 root 소유 `wandb` 폴더는 제외하세요.

```bash
# 1) [Robot PC or 기존 Server PC] 새 Server PC에 대상 폴더 선행 생성 후 동기화
ssh <NEW_SERVER> "mkdir -p ~/cover_real/data/piper_pick_and_place \
  ~/cover_real/checkpoints/piper_pick_and_place/e2c \
  ~/cover_real/checkpoints/piper_pick_and_place/base \
  ~/cover_real/outputs"

rsync -avhP --exclude='wandb' data/piper_pick_and_place/ <NEW_SERVER>:~/cover_real/data/piper_pick_and_place/
rsync -avhP --exclude='wandb' checkpoints/piper_pick_and_place/e2c/ <NEW_SERVER>:~/cover_real/checkpoints/piper_pick_and_place/e2c/
rsync -avhP checkpoints/piper_pick_and_place/base/bc_policy_step_60000.pt <NEW_SERVER>:~/cover_real/checkpoints/piper_pick_and_place/base/
```
```bash
# 2) [Robot PC] .env에서 새 Server PC IP 반영 후 web-robot 재기동
# SERVER_HOST=<NEW_SERVER_IP>
docker compose --profile robot-web up
```
> 새 Server PC 방화벽에서 `8080/tcp`, `6120/tcp`, `6121/tcp` (또는 커스텀 `WEB_PORT`, `IPC_PORT`, `IPC_PORT+1`)를 허용하고, 공유 `wandb` 외 캐시 충돌 방지를 위해 필요 시 `CUDA_VISIBLE_DEVICES`로 GPU를 지정하세요.

#### B. 하드웨어 없이 UI/파이프라인 테스트 (`--mock`)

```bash
# [Server PC]
docker compose --profile server-web up -d

# [Robot PC] 가상 PiPER / 카메라 / Pico VR로 연결
docker compose --profile robot-web run --rm --service-ports web-robot \
  python3 scripts/run_web_gui.py --role robot --config configs/piper_pico_vr.yaml \
  --port 8080 --server-url http://${SERVER_HOST}:8080 --learner-host ${SERVER_HOST} --mock
```

#### C. MuJoCo 풀스택 시뮬레이션 사전 검증 (`Box-Lid + Cube`)

```bash
# [Server PC]
CONFIG=configs/piper_box_cube_sim.yaml docker compose --profile server-web up -d --build

# [Robot PC] (GPU 없으면 MUJOCO_GL=osmesa 지정)
CONFIG=configs/piper_box_cube_sim.yaml docker compose --profile robot-web up --build
```
1. **탭 1**: `하드웨어 전체 연결` → `agilexrobotics/agx_arm_urdf` 기반 `sim_piper` 환경 초기화.
2. **탭 2**: `Sim Expert 배치 수집` 버튼(또는 `scripts/collect_sim_demos.py`)으로 자동 데모 수집 + HF Hub 동기화.
3. **탭 4 (`5–6`)**: LaNE & Base Diffusion Policy 학습 후 **탭 5–7**에서 Base Eval / RL / RL Eval 검증.

---

## 3. Web GUI 7개 탭 상세 운영 가이드

### 상단 공통 모니터 · 포즈 가이드 · E-STOP
* **실시간 듀얼 스트림**: `Main`, `Wrist` MJPEG 화면. `Crop 가이드` 체크 시 녹색(`Dataset 128×128 / ViT 84×84`) · 노란색(`Policy / LaNE 112×112`) crop 영역 표시.
* **포즈 가이드 (`가이드` 체크박스)**: 기본 **`X=100, Y=75, L=20, W=10`**, 50% 반투명 보라색 직사각형으로 물체 배치 방향을 안내합니다. `방향 랜덤` 버튼 및 에피소드별 자동 랜덤화(`auto_randomize`) 지원.
  > **안전 보장:** 포즈 가이드는 브라우저 미리보기 JPEG 프레임에만 그려지는 **Display-only 오버레이**이며, 정책/리플레이 버퍼/데이터셋에 저장되는 `observation.images.main` 원본 프레임은 전혀 건드리지 않습니다.
* **`E-STOP` 버튼**: 즉시 제어 루프를 중단합니다.

---

### 탭 1 · `1. 하드웨어 · 센서`
* `하드웨어 전체 연결` / `연결 해제`, `Safe Reset (Open -> Eval Init)` (그리퍼를 먼저 연 뒤 안전 초기 자세로 이동), `Rest Pose`.
* 연결 해제 상태에서 카메라 `스캔` → `/dev/v4l/by-path/*-video-index0` 포트 및 노출(`exposure: 83`, 한국 `60 Hz` 형광등 플리커 방지) 설정 적용.

### 탭 2 · `2–4. Pico VR · 수집 · HF Hub`
* **Pico VR 조작**: **Grip(`>0.9`)** 클러치 이동 · **Trigger** 그리퍼 · **우측 스틱 `→`** 녹화 시작/저장 · **우측 스틱 `←`** 현재 녹화 폐기.
* `수집 데이터셋 저장 경로` 선택(`data/<task>` 또는 커스텀 경로) 후 에피소드 수집. `마지막 삭제` 버튼으로 직전 오녹화 제거 가능.
* **HF Hub 동기화**: Robot PC → HF Hub 업로드, HF Hub → Server PC 다운로드, Server Online Buffer → HF Hub 백업 업로드.

### 탭 3 · `Data Viewer`
* 오프라인 데모(`data/<task>`) 또는 온라인 버퍼(`outputs/<task>/runs/<run>/online_episodes`) `.npz` 파일을 직접 열어 검증합니다.
* `128×128` Main/Wrist 영상 스크러버(`0.25x` ~ `2x`, Loop)와 Joint별 **`State(실선)` vs `Action(점선)`** 시계열 차트를 대조하고, 이상 에피소드 삭제 시 파일 번호가 연속 재넘버링되며 `meta.json`이 자동 재계산됩니다.

### 탭 4 · `5–6. LaNE · Diffusion 학습`
* 상단 **공통 Config 선택 (`configs/piper_pico_vr.yaml` / `piper_pick_and_place.yaml` / `piper_box_cube_sim.yaml`)** 적용 시 Tab 4와 Tab 6(RL Learner)에 함께 반영됩니다.
* **5. LaNE E2C**: `decoupled`(Main+Wrist 각 384D 분리) / `unified`(768D 통합), `z_dim=8`, `epochs`, W&B(`real_rl_e2c`).
* **6. Base Diffusion Policy**: 주기적 스텝 체크포인트(`checkpoints/<task>/base/bc_policy_step_XXXXX.pt`) 및 최종 `bc_policy.pt` 저장 (`real_rl_base`).
  > **실전 팁 (`piper_pick_and_place`)**: 100k 스텝까지 학습하면 과적합으로 파지 정확도가 떨어질 수 있으므로, **Base Policy Eval** 탭에서 `bc_policy_step_60000.pt` 등 중간 체크포인트 성공률을 먼저 비교해 최적 BC 체크포인트를 선택하세요.

### 탭 5 · `Base Policy Eval`
* RL을 시작하기 전(또는 BC 체크포인트 간 비교 시) Base Diffusion Policy만 단독으로 실행해 기준 성공률과 스텝/청크 추론 지연(`ms`)을 측정합니다.
* `BC 체크포인트`, `DDIM Steps`, `Max Steps`, `FP16 Base`, `평가 영상 자동 저장` 설정 후 `단독 평가 시작` → `성공` / `실패` / `폐기` 판정 시 H.264 MP4 영상이 `outputs/<task>/eval_videos/base/<ckpt_dir>/`에 저장되며 체크포인트별 누적 성공률과 재생 이력을 바로 확인할 수 있습니다.

### 탭 6 · `7–13. Residual RL · 성공률`
* **실험 격리 & `--resume`**:
  * `새 실험` 선택 시 `outputs/<task>/runs/<timestamp>[_<label>]/` 폴더가 새로 생성되어 기존 온라인 버퍼를 덮어쓰지 않습니다.
  * `기존 실험 이어하기 (--resume)` 선택 시 `online_episodes/`, `agent_latest.pt`, `metrics_history.jsonl`을 복원하며 `run_meta.json`의 `dataset_dir` / `bc_ckpt` / `e2c_dir`가 UI에 자동 반영됩니다.
* **v3 공유 오프라인 캐시**: `outputs/.offline_rb_cache/`에 데이터셋 `meta.json` 해시, `bc_ckpt` 파일명/크기/해시, `ddim_steps`, `action_scale` 조합 키(`version: 3`)로 저장되므로 BC 체크포인트를 교체해도 잘못된 `base_action` 캐시를 재사용하지 않습니다.
* **상단 RL Phase 배너 (4단계) & 단계별 노이즈 구조**:
  * 기본 설정(`configs/piper_pico_vr.yaml` / `piper_pick_and_place.yaml`): `action_scale: 0.03` (그리퍼 residual 마스킹 `mask_gripper_residual: true`), `action_noise_space: ee_ik` (`ee_pos_scale_m: 0.05 m`, `ee_rot_scale_deg: 28.6479°`, `ee_noise_include_rotation: true`).

| RL Phase / 롤아웃 모드 | 조건 / 진행 구간 | Actor 학습 | 적용되는 잔차(μ) + 탐색 노이즈 (`ee_ik` 기본 기준) |
| :--- | :--- | :---: | :--- |
| **Phase 1 · Online Buffer Warmup** | `online_steps < learning_starts` (`3,000` steps) | ❌ 대기 | **`warmup_mode=noisy_base`**: 잔차 0 + 균등(Uniform) EE-IK 노이즈 `random_action_noise_scale=0.2` (**±10 mm / ±5.73°**). (`pure_base` 또는 `hybrid` 초반 3에피소드는 노이즈 0) |
| **Phase 2 · Critic Warmup** | `critic_warmup_steps` (`10,000` grad steps) | ❌ 동결 | Actor 출력 0 근처 동결 + Truncated Normal(±3σ) EE-IK 노이즈 `stddev=0.05` (**σ = 2.5 mm / 1.43°**)로 Critic 탐색.* |
| **Phase 3 · Residual RL (점진 개방)** | `actor_lr_warmup_steps` (`25,000` actor updates) | 🔼 LR 램프업 | 학습 중인 Residual (`\|res\| ≤ 0.03`) + Truncated Normal EE-IK 노이즈 **σ = 2.5 mm / 1.43°**.* |
| **Phase 4 · Residual RL (Full)** | LR 워밍업 완료 이후 | ✅ 100% 활성 | 전체 Residual (`\|res\| ≤ 0.03`) + Truncated Normal EE-IK 노이즈 **σ = 2.5 mm / 1.43°**. |
| **`Eval Rollout`** | RL 중/후 평가 (`eval`) | ❌ 제외 옵션 | 학습된 Residual (`μ_res`)만 적용, **탐색 노이즈 0** |
| **`Base-Only Eval`** | 베이스라인 비교 (`base_eval`) | ❌ 제외 | Residual **0**, **탐색 노이즈 0** |

> \* **`progressive_exploration_enable` 참고:** `configs/piper_pick_and_place.yaml`에서는 `true` (`3,000 → 20,000` steps, `episode` 단위)로 설정되어 있어, Phase 2~3 초반에는 일부 에피소드를 Pure Base(노이즈·잔차 0)로 섞어 실행하고 이후 100% Residual+노이즈로 전환합니다 (`piper_pico_vr.yaml` 기본값은 `false`).

* **롤아웃 제어 & `Best Actor Eval`**: `Train` / `Eval` / `Base-Only Eval` / `Auto Loop` 및 사람 판정(`성공 (s)`, `실패 (f)`, `폐기 (x)`)으로 `MA-50` 이동 평균 성공률이 갱신되며, 최고 이동 평균 성공률 시점에 `checkpoints/best_actor.pt`가 저장되고 학습 도중에도 **`Best Actor Eval`** 버튼으로 즉시 검증할 수 있습니다.

### 탭 7 · `RL Policy Eval`
* 학습이 끝난 뒤 `outputs/<task>/runs/*/checkpoints/{best_actor.pt, agent_latest.pt, ...}`를 선택해 standalone RL 평가를 진행합니다.
* 선택한 RL 체크포인트의 `run_meta.json`을 읽어 **학습 시 사용된 `bc_ckpt`, `dataset_dir`, `ddim_steps`를 자동 매칭**하므로 체크포인트 조합 오류를 방지합니다 (`Auto` 유지 권장).
* 평가 영상은 `outputs/<task>/eval_videos/rl/<ckpt_dir>/`에 H.264 MP4로 저장되며 체크포인트별 성공률 이력을 비교할 수 있습니다.

---

## 4. 최초 1회 설치 & 하드웨어 세팅

<details>
<summary><strong>4.1 Server PC & Robot PC 공통: NVIDIA 드라이버, Docker Engine & NVIDIA Container Toolkit</strong></summary>

양쪽 PC 모두 **Ubuntu 22.04 / 24.04** 및 **NVIDIA GPU 드라이버**가 필요합니다. `Dockerfile`은 `nvidia/cuda:12.8.0-cudnn-runtime-ubuntu22.04` + PyTorch `cu128` 기반으로 RTX 20/30/40/50 시리즈를 지원합니다.

```bash
# 1) NVIDIA 드라이버 확인
nvidia-smi

# 2) Docker Engine & Compose Plugin 설치
sudo apt-get update
sudo apt-get install -y ca-certificates curl gnupg
sudo install -m 0755 -d /etc/apt/keyrings
curl -fsSL https://download.docker.com/linux/ubuntu/gpg | sudo gpg --dearmor -o /etc/apt/keyrings/docker.gpg
sudo chmod a+r /etc/apt/keyrings/docker.gpg
echo \
  "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] https://download.docker.com/linux/ubuntu \
  $(. /etc/os-release && echo "$VERSION_CODENAME") stable" | \
  sudo tee /etc/apt/sources.list.d/docker.list > /dev/null
sudo apt-get update
sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin

# 3) sudo 없이 docker 실행 권한 부여
sudo usermod -aG docker "$USER"
newgrp docker

# 4) NVIDIA Container Toolkit 설치
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
  sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker

# GPU 패스스루 테스트
docker run --rm --gpus all nvidia/cuda:12.8.0-base-ubuntu22.04 nvidia-smi
```

</details>

<details>
<summary><strong>4.2 Robot PC 하드웨어 세팅 (SocketCAN · InnoMaker 카메라 고정 · Pico VR)</strong></summary>

1. **AgileX PiPER SocketCAN 활성화 (`can0`)**:
   `configs/piper_pico_vr.yaml`과 `configs/piper_pick_and_place.yaml`의 기본 CAN 인터페이스는 **`can0`** 입니다(`scripts/can_setup.sh`를 인자 없이 실행하면 `can_follower`가 기본값이므로 반드시 인터페이스명을 맞추세요).
   ```bash
   bash scripts/can_setup.sh can0
   candump can0 | head -n 10
   ```
   > 재부팅 시 인터페이스가 내려가므로 부팅 후 1회 실행합니다.

2. **듀얼 InnoMaker USB UVC 카메라 포트 고정**:
   `/dev/video0` 번호 변동을 막기 위해 물리 USB 포트 경로(`/dev/v4l/by-path/*-video-index0`)를 `configs/piper_pico_vr.yaml`에 입력합니다.
   ```bash
   docker compose --profile robot-web build
   docker compose --profile robot-web run --rm web-robot python3 scripts/check_cameras.py
   # 128x128 포맷 결과 확인
   docker compose --profile robot-web run --rm web-robot \
     python3 scripts/check_cameras.py --config configs/piper_pico_vr.yaml --save-preview /tmp/cam_preview
   ```
   * 기본 설정값: `auto_exposure: false`, `exposure: 83` (1/120s, 한국 60 Hz 플리커 방지), `power_line_frequency: 60`, `auto_wb: true`, `wb_temperature: 4600`.

3. **Pico VR (`XRoboToolkit-PC-Service` + `xrobotoolkit_sdk`)**:
   * 호스트 Ubuntu에 [XR-Robotics/XRoboToolkit-PC-Service](https://github.com/XR-Robotics/XRoboToolkit-PC-Service) `.deb` 설치:
     ```bash
     sudo dpkg -i XRoboToolkit-PC-Service_*_amd64.deb
     sudo apt-get install -f
     cd /opt/apps/roboticsservice
     export LD_LIBRARY_PATH=/opt/apps/roboticsservice:/opt/apps/roboticsservice/lib:/opt/apps/roboticsservice/SDK/x64
     export QT_PLUGIN_PATH=/opt/apps/roboticsservice/plugins
     export QT_QML_PATH=/opt/apps/roboticsservice/qml
     ./RoboticsServiceProcess
     ```
   * PICO 헤드셋과 Robot PC를 동일 LAN/Wi-Fi에 연결하고 PICO 앱에서 Robot PC IP 연결 후 `WORKING` 상태 확인.
   * 컨테이너 확인: `docker compose --profile robot-web run --rm web-robot python3 -c "import xrobotoolkit_sdk; print('xrt OK')"`

</details>

<details>
<summary><strong>4.3 저장소 클론, <code>.env</code> 설정, Config 주요 옵션 및 방화벽</strong></summary>

1. **디렉터리 선행 생성** (Docker가 root 소유 폴더를 만들지 않도록 양쪽 PC에서 실행):
   ```bash
   git clone <YOUR_REPO_URL> cover_real
   cd cover_real
   mkdir -p data checkpoints outputs ~/.cache/torch ~/.cache/huggingface
   cp .env.example .env
   ```
2. **`.env` 주요 항목**:
   ```dotenv
   CONFIG=configs/piper_pico_vr.yaml
   SERVER_HOST=192.168.0.10     # Robot PC에는 반드시 Server PC 실제 LAN IP 입력
   WEB_PORT=8080
   SERVER_WEB_PORT=8080
   IPC_PORT=6120                # ZMQ ROUTER=6120, PUB/SUB=6121 (IPC_PORT+1)
   HF_TOKEN=hf_...
   WANDB_API_KEY=
   ```
3. **`configs/*.yaml` 핵심 설정**:
   * 저용량 VRAM Robot PC(RTX 2060/3060 등): `fp16_base: true`
   * 그리퍼 매핑: `gripper_mode: scaled`, `idle_gripper_deg: 101.4`
   * 작업 공간/감시 안전장치: `safety.workspace_bounds.z_min: -0.005`, `safety.watchdog` (카메라/CAN 500 ms 초과 또는 드라이버 오류 시 자동 정지)
4. **Server PC 방화벽 개방**:
   ```bash
   sudo ufw allow 8080/tcp
   sudo ufw allow 6120/tcp
   sudo ufw allow 6121/tcp
   ```

</details>

---

## 5. CLI 12개 스크립트 & Docker Compose 레퍼런스

### Docker Compose 프로파일 요약

| Profile | Service | 대상 PC | 역할 |
| :--- | :--- | :--- | :--- |
| `server-web` | `web-server` | Server | Web Compute API + 학습/Learner/HF Hub 제어 (`:8080`) |
| `robot-web` | `web-robot` | Robot | Web GUI + 하드웨어/수집/평가/RL Actor 제어 (`:8080`, proxy `-> SERVER_HOST`) |
| `bc` | `bc-train` | Server | `scripts/2_train_bc.py` 단독 실행 |
| `e2c` | `e2c-train` | Server | `scripts/3_train_e2c.py` 단독 실행 |
| `learner` | `learner` | Server | `scripts/4_run_learner.py` 단독 실행 |
| `actor` | `actor` | Robot | `scripts/5_run_actor.py` 단독 실행 (터미널 단축키 UI) |
| `single-pc` | `learner` + `actor` | 단일 PC | Learner와 Actor 동시 실행 |

### Headless 자동화 테스트 (CPU)

```bash
# root 소유의 checkpoints/outputs 내부 wandb/ 폴더 탐색을 피하려면 tests/를 명시하세요.
CUDA_VISIBLE_DEVICES="" pytest tests/ -v
node --check cover_real/web/static/app.js
```

<details>
<summary><strong>scripts/ 12개 CLI 스크립트 전체 레퍼런스</strong></summary>

1. **`scripts/can_setup.sh`** — SocketCAN `1000000 bps` 활성화 *(Robot PC 호스트)*
   ```bash
   bash scripts/can_setup.sh can0          # configs/piper_pico_vr.yaml과 일치 (인자 생략 시 can_follower)
   ```
2. **`scripts/check_cameras.py`** — V4L2 포트 조회 및 live preview
   ```bash
   python3 scripts/check_cameras.py --config configs/piper_pico_vr.yaml --serve 8090
   # 옵션: --save-preview DIR, --view, --mock
   ```
3. **`scripts/1_record_demos.py`** — Pico VR 텔레옵 오프라인 데모 수집 (`--dataset-dir`, `--num-episodes`, `--mock`)
4. **`scripts/collect_sim_demos.py`** — MuJoCo Box-Lid + Cube 전문가 데모 수집 (`--num-episodes`, `--max-steps`, `--noise-deg`, `--all-episodes`, `--upload-hf`)
5. **`scripts/upload_hf.py`** — HuggingFace Hub 동기화 (`--action {upload,download,upload-online}`, `--repo-id`, `--dataset-dir`, `--work-dir`, `--private`, `--token`, `--revision`)
6. **`scripts/3_train_e2c.py`** — LaNE Visual Encoder(`MLPE2C`) 학습 (`--mode {decoupled,unified}`, `--z-dim`, `--epochs`, `--save-dir`, `--save-freq`, `--wandb-*`, `--no-wandb`)
7. **`scripts/2_train_bc.py`** — Base Diffusion Policy 학습 (`--steps`, `--batch-size`, `--n-obs-steps`, `--horizon`, `--n-action-steps`, `--output`, `--resume [PATH]`, `--save-freq`, `--no-image-transforms`, `--wandb-*`, `--no-wandb`; DDIM 스텝은 YAML `bc.ddim_steps` 사용)
8. **`scripts/4_run_learner.py`** — Server PC RL Learner 실행
   ```bash
   python3 scripts/4_run_learner.py --config configs/piper_pico_vr.yaml \
     --bc-ckpt checkpoints/piper_task/base/bc_policy_step_60000.pt \
     --work-dir outputs/piper_task/runs/exp1 --run-label exp1 \
     --action-scale 0.03 --action-noise-space ee_ik --noise-scale 0.2 --stddev 0.05 \
     --warmup-mode noisy_base --learning-starts 3000 --moving-avg-window 50
   # 추가 옵션: --resume, --target-utd, --progressive-exploration, --progressive-granularity {step,episode}, --no-wandb
   ```
9. **`scripts/5_run_actor.py`** — Robot PC 터미널 RL Actor 실행 (`c`: Train, `e`: Eval, `b`: Base-Only Eval, `r`: Safe Reset, `s`/`f`/`x`: 판정)
10. **`scripts/run_rl_single_pc.sh`** — 단일 PC Learner + Actor 동시 실행 (`bash scripts/run_rl_single_pc.sh configs/piper_pico_vr.yaml`)
11. **`scripts/run_web_gui.py`** — 통합 Web GUI 서버 (`--role {standalone,robot,server}`, `--host`, `--port`, `--server-url`, `--learner-host`, `--fp16-base`, `--mock`)
12. **`scripts/6_eval_rl_policy.py`** — 학습된 RL Policy 단독 평가 CLI
    ```bash
    python3 scripts/6_eval_rl_policy.py --config configs/piper_pico_vr.yaml \
      --rl-ckpt outputs/piper_task/runs/<run>/checkpoints/best_actor.pt \
      --bc-ckpt checkpoints/piper_task/base/bc_policy.pt --ddim-steps 20 --record-video
    # --bc-ckpt / --dataset-dir / --ddim-steps 생략 시 run_meta.json 또는 config 기본값 자동 사용
    ```

</details>

---

## 6. 실전 트러블슈팅 체크리스트

| 증상 | 원인 및 해결 방법 |
| :--- | :--- |
| **`Failed to enable PiPER arm on can0`** | 호스트에서 `bash scripts/can_setup.sh can0` 미실행 또는 USB-CAN 어댑터 미연결. `ip -details link show can0`로 `UP` 및 `1000000` bps 확인. |
| **재부팅 후 Main / Wrist 카메라 화면 뒤바뀜 또는 플리커** | `/dev/video*` 번호 변동 또는 노출 불일치. `check_cameras.py`로 `/dev/v4l/by-path/*-video-index0` 경로 고정, `exposure: 83` · `power_line_frequency: 60` 확인. |
| **Web GUI에서 `Server PC unavailable`** | `.env`의 `SERVER_HOST`, `SERVER_WEB_PORT`, `IPC_PORT` 불일치, `web-server` 미기동, 또는 방화벽(`8080`, `6120`, `6121`) 차단. `curl http://<SERVER_IP>:8080/api/compute/state`로 확인. |
| **`rsync` 시 `mkdir ... failed: No such file or directory (2)`** | 원격 PC에 부모 디렉터리가 없음. 먼저 `ssh <SERVER> "mkdir -p ..."` 실행 후 `rsync -avhP --exclude='wandb' ...` 실행. |
| **호스트에서 `pytest` 실행 시 `PermissionError: wandb`** | Docker 컨테이너가 만든 root 소유 `wandb/` 폴더를 pytest가 탐색할 때 발생. `CUDA_VISIBLE_DEVICES="" pytest tests/ -v` 처럼 `tests/`를 명시하세요. |
| **BC 체크포인트 교체 후 RL이 예전 Base Action을 쓰는 것 같음** | `outputs/.offline_rb_cache/` `v3` 지문이 `bc_ckpt` 해시·이름·`ddim_steps`·`action_scale`을 자동 구분해 재계산합니다. `runs/<new>`가 올바른 `--bc-ckpt`를 가리키는지 로그 및 `run_meta.json`을 확인하세요. |
| **실험 중단 후 재시작 시 온라인 버퍼 유실 방지** | Web GUI 탭 6에서 **`기존 실험 이어하기 (--resume)`** 선택 후 해당 `runs/<timestamp>` 폴더 지정 (CLI: `--work-dir <run_dir> --resume`). |
| **Robot PC GPU 메모리 부족 (OOM)** | Config 또는 Web Eval에서 `fp16_base: true` 활성화. |
| **Pico VR 연결 실패 (`xrobotoolkit_sdk` 오류)** | 호스트 `RoboticsServiceProcess` 실행 여부, PICO 앱 내 `WORKING` 상태, `web-robot` 컨테이너의 `network_mode: host` 확인. |
