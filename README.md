# `cover_real`: Decoupled Real-Robot Residual Off-Policy RL with LaNE Visual PBRS

**`cover_real`** 은 시연 기반 기저 정책(Diffusion Policy / ACT) 위에 **LaNE 시각 잠재 공간 밀집 보상(PBRS)** 과 **Off-Policy Residual TD3(REDQ 앙상블)** 를 결합하여, **단일 PC** 또는 **2-PC 분산 환경(고성능 학습 서버 + 저사양 로봇 제어 PC)** 및 **Docker**에서 안전하고 빠르게 실로봇 온라인 파인튜닝을 수행하는 자체 완결형 프레임워크입니다.

하드웨어 계층은 [SEOULTECH-MoAI-Lab/manipulation_pipeline](https://github.com/SEOULTECH-MoAI-Lab/manipulation_pipeline)의 검증된 **AgileX PiPER (`piper_sdk`)** 및 **AgileX Nero (`pyAgxArm` `v112`)** 제어·보간 계층과 **InnoMaker USB UVC 카메라(V4L2)** 구성을 기반으로 구축되었습니다.

---

## 핵심 아키텍처 특징

1. **HIL-SERL / `agentlace` 기반 Dual-Channel ZeroMQ + LZ4 비동기 통신 (1-PC & 2-PC 공통)**
   - **제어 지터(jitter) 0ms 보장 (`scripts/5_run_actor.py`):** 로봇 제어 스레드에서는 소켓 송수신이나 직렬화/압축을 일절 수행하지 않습니다.
   - **Channel 1 — 비동기 청크 스트리밍 & RPC (`ZMQ ROUTER/REQ`, 기본 포트 `6120`):** 에피소드 도중 `stream_chunk_size`(기본 20스텝)마다 백그라운드 전용 스레드가 **LZ4 고속 프레임 압축 + 0-RTT SHA256 HMAC**으로 데이터를 분할 전송(`episode_chunk`)하고, 종료 시 꼬리 스텝만 `episode_commit`으로 확정합니다(`x` 폐기 시 `episode_abort`로 즉시 드롭). 시작 시 `get_bootstrap` RPC로 무상태(Stateless) 로봇 PC 부트스트랩을 수행합니다.
   - **Channel 2 — 비차단 가중치 브로드캐스트 (`ZMQ PUB/SUB`, 기본 포트 `6121`):** Learner가 가중치를 갱신하면 `publish_weights`로 즉시 브로드캐스트하고, Actor 백그라운드 구독 스레드가 최신 프레임만 디코딩해 메모리에 적재합니다. 제어 루프는 `< 2µs` 메모리 포인터 스왑만으로 **에피소드 도중에도 무지연 가중치 핫스왑(`sync_weights_in_episode`)** 을 수행합니다.
   - **HIL-SERL 실시간 인간 개입 (`--hil-teleop`, `i` 키 토글):** 롤아웃 도중 오퍼레이터가 개입해 교정한 전이는 `online_rb`뿐 아니라 전용 **`intvn_rb`(`intvn_data_store`)** 에도 자동 라우팅되어 RLPD 우선 샘플링에 반영됩니다.
2. **단일 팔 + 듀얼 InnoMaker USB UVC 카메라 표준 규격**
   - **지원 로봇:**
     - **AgileX PiPER (`piper_sdk`):** 6축 + 그리퍼 (`7D`, 단위: `deg`), 180Hz 3차 `TrajectoryStitcher` 보간, **Pico VR 단일팔 6-DoF IK (`PiperXRTeleop`, `configs/piper_pico_vr.yaml`)** 및 `PiperLeader` 마스터 팔 텔레오퍼레이션 모두 지원
     - **AgileX Nero (`pyAgxArm` `v112`):** 7축 + 그리퍼 (`8D`, 단위: `deg`), 180Hz 5차 웨이포인트 보간 + 안전 복귀 경유점(`recovery_waypoints`), 단일 팔 XR IK(`placo`) 텔레오퍼레이션
   - **기본 카메라 (`type: innomaker`, `observation.images.main`, `observation.images.wrist`):**
     - Linux `CAP_V4L2` + `MJPG` 저지연(`BUFFERSIZE=1`) 비동기 스레드 캡처 및 `128×128` RGB 자동 변환
     - `/dev/v4l/by-path/*-video-index0` USB 물리 포트 경로 지원으로 재부팅 시 동일 모델 카메라 간 인덱스 뒤바뀜 원천 방지
     - 수동 노출(`auto_exposure: false`, `exposure`) 및 수동 화이트밸런스(`auto_wb: false`, `wb_temperature`) 고정으로 DINOv2 / LaNE PBRS 임베딩 일관성 유지
     - (`OrbbecCamera`, `RealSenseCamera`도 선택 지원)
3. **실로봇 안전장치**
   - 스텝당 최대 관절 변위 클램핑(`max_step_delta_deg`) + 관절 가동범위 클램핑(`joint_limits_*_deg`)
   - 안전 클램핑 후 **실제 인가된 행동(`executed_action`)** 을 역정규화하여 리플레이 버퍼에 기록
   - 오퍼레이터 즉시 폐기(`x` 키): 비정상 에피소드는 Actor 메모리에서 즉시 폐기되어 온라인 버퍼를 오염시키지 않음

---

## InnoMaker USB 카메라 포트 확인 및 노출 고정 (`check_cameras.py`)

동일한 InnoMaker USB 카메라 2대를 연결할 경우 `/dev/video0`, `/dev/video2` 번호가 재부팅마다 바뀔 수 있으므로, 먼저 아래 스크립트로 물리 USB 포트 고정 경로(`/dev/v4l/by-path/...`)를 확인해 `configs/piper_default.yaml` (또는 `nero_default.yaml`)의 `index_or_path`에 기입합니다.

```bash
# 연결된 모든 V4L2 USB 카메라의 by-path 경로 및 제품명 조회
python scripts/check_cameras.py

# 설정 파일 기준 main / wrist 카메라 캡처 및 128x128 프리뷰 이미지 저장
python scripts/check_cameras.py --config configs/piper_default.yaml --save-preview ./cam_preview
```

---

## 실행 방법 A: 2-PC 분산 실행 (고성능 Server PC + 저사양 Robot PC)

* **Server PC** (예: `192.168.0.10`, 대용량 GPU): `data/`, `checkpoints/`, `outputs/` 중앙 관리 및 학습 전담
* **Robot PC** (소형 GPU, 로봇 CAN 및 InnoMaker USB 카메라 연결): 텔레오퍼레이션 수집 및 실시간 Actor 제어 전담

### 1. 시연 데이터 원격 수집 (Robot PC → Server PC 직송)
```bash
# [Server PC] 중앙 데이터 수신 서버 실행
python scripts/0_run_data_server.py --config configs/piper_default.yaml --port 6120

# [Robot PC - 마스터 팔 텔레옵] CAN 활성화 후 원격 녹화
bash scripts/can_setup.sh can_master can_slave
python scripts/1_record_demos.py --config configs/piper_default.yaml --server-host 192.168.0.10 --num-episodes 50

# [Robot PC - Pico VR 단일팔 텔레옵] (Grip > 0.9 클러치, Trigger 그리퍼, 우측 스틱 -> 시작/저장, <- 폐기, Y 종료)
bash scripts/can_setup.sh can_slave
python scripts/1_record_demos.py --config configs/piper_pico_vr.yaml --server-host 192.168.0.10 --num-episodes 50
```

### 2. 기저 BC 정책 및 LaNE E2C 사전학습 (Server PC)
```bash
# [Server PC]
python scripts/2_train_bc.py --config configs/piper_default.yaml
python scripts/3_train_e2c.py --config configs/piper_default.yaml
```

### 3. 실시간 분산 Residual RL 파인튜닝 (Server PC + Stateless Robot PC)
```bash
# [Server PC] Learner 실행 (0.0.0.0:6120 바인딩)
python scripts/4_run_learner.py --config configs/piper_default.yaml --wandb-project cover_real

# [Robot PC] 데이터셋/체크포인트 파일 없이 Learner로부터 자동 부트스트랩 (소형 GPU는 --fp16-base 권장)
bash scripts/can_setup.sh can_slave
python scripts/5_run_actor.py --config configs/piper_default.yaml --server-host 192.168.0.10 --fp16-base
```

---

## 실행 방법 B: Docker & Docker Compose (2-PC / 1-PC 공통)

`Dockerfile`은 `CUDA 12.8`(`cu128`) 기반으로 구성되어 최신 **RTX 5090(`sm_120`) 서버 PC**와 **RTX 20/30/40 시리즈 로봇 PC**에서 모두 동작합니다.

### Server PC (Docker)
```bash
# 1) 원격 시연 수집 대기 서버
CONFIG=configs/piper_default.yaml docker compose --profile data up --build

# 2) BC 및 LaNE E2C 학습
CONFIG=configs/piper_default.yaml docker compose run --rm bc-train
CONFIG=configs/piper_default.yaml docker compose run --rm e2c-train

# 3) RL Learner 기동
CONFIG=configs/piper_default.yaml docker compose --profile learner up --build
```

### Robot PC (Docker — SocketCAN + `/dev/v4l/by-path` USB 카메라 + X11 패스스루)
```bash
# 호스트에서 최초 1회: CAN 인터페이스 활성화 및 X11 디스플레이 허용
bash scripts/can_setup.sh can_master can_slave
xhost +local:docker

# 1) 시연 녹화 (대화형 키보드 조작을 위해 `docker compose run --rm` 사용)
SERVER_HOST=192.168.0.10 CONFIG=configs/piper_default.yaml docker compose run --rm --build recorder

# 2) Stateless RL Actor 기동 (단일 PC일 경우 SERVER_HOST=127.0.0.1)
SERVER_HOST=192.168.0.10 CONFIG=configs/piper_default.yaml docker compose run --rm --build actor
```

---

## 실행 방법 C: 단일 PC 로컬 실행 (Conda)

```bash
conda create -n cover_real python=3.10 -y
conda activate cover_real
pip install -e ".[dev,logging]"
pip install piper_sdk        # 또는 Nero 사용 시: pip install pyAgxArm placo

bash scripts/can_setup.sh can_master can_slave
python scripts/1_record_demos.py --config configs/piper_default.yaml --num-episodes 50
python scripts/2_train_bc.py --config configs/piper_default.yaml
python scripts/3_train_e2c.py --config configs/piper_default.yaml
bash scripts/run_rl_single_pc.sh configs/piper_default.yaml
```

---

## RL 오퍼레이터 단축키 (`5_run_actor.py`)

| 상태 | 키 | 동작 |
| :---: | :---: | :--- |
| **IDLE** | `c` | 최신 Learner 가중치 동기화 후 **학습 에피소드** 시작 |
| **IDLE** | `e` | 최신 Learner 가중치 동기화 후 **평가 전용 에피소드** 시작 (탐색 노이즈 0, 버퍼 미저장) |
| **IDLE** | `q` | 안전 복귀 후 종료 |
| **RUNNING** | `i` | **실시간 인간 개입(HIL) 토글** (`--hil-teleop` 사용 시 텔레옵 제어권 즉시 인계/해제 → `intvn_rb` 반영) |
| **RUNNING** | `s` | **성공 종료 (`reward = +1.0`)** → `episode_commit` 확정 후 초기자세(`eval_init`) 복귀 |
| **RUNNING** | `f` | **실패/중단 종료 (`reward = 0.0`)** → Learner로 에피소드 전송 후 초기자세 복귀 |
| **RUNNING** | `x` | **에피소드 폐기** → Learner로 전송하지 않고 메모리에서 즉시 삭제 후 초기자세 복귀 |

---

## 테스트 검증 (하드웨어 미연결 Headless CPU)

```bash
CUDA_VISIBLE_DEVICES="" pytest -v
```
