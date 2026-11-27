# `cover_real`: Decoupled Real-Robot Residual Off-Policy RL with LaNE Visual PBRS

**`cover_real`** 은 시연 기반 기저 정책(Diffusion Policy / ACT) 위에 **LaNE 시각 잠재 공간 밀집 보상(PBRS)** 과 **Off-Policy Residual TD3(REDQ 앙상블)** 를 결합하여, 단일 PC 실로봇 환경에서 안전하고 빠르게 온라인 파인튜닝을 수행하는 자체 완결형 프레임워크입니다.

하드웨어 계층은 [SEOULTECH-MoAI-Lab/manipulation_pipeline](https://github.com/SEOULTECH-MoAI-Lab/manipulation_pipeline)의 검증된 **AgileX PiPER (`piper_sdk`)** 및 **AgileX Nero (`pyAgxArm` `v112`)** 제어·보간·카메라 구성을 기반으로 구축되었습니다.

---

## 핵심 아키텍처 특징

1. **Actor–Learner 완전 프로세스 분리 (단일 PC 최적화)**
   - **Actor 프로세스 (`scripts/5_run_actor.py`):** 로봇 제어 주기(`20~30Hz`) + CAN 스플라인 보간 스레드(`180Hz`) 전담. 에피소드 수행 중에는 IPC 송수신이나 DINOv2 연산을 일절 수행하지 않아 **실시간 제어 지터(jitter) 0ms** 보장.
   - **Learner 프로세스 (`scripts/4_run_learner.py`):** 에피소드 종료 직후 Python 표준 `multiprocessing.connection` 소켓으로 에피소드를 수신해 배치 단위 DINOv2 임베딩 추출, 정확(exact) 에피소드 n-step 리턴 변환, LaNE PBRS 보상 형성, **UTD 비율 제한(`grad_steps <= online_steps * target_utd`)** 기반 Critic/Actor 업데이트 수행 후 `os.replace` 원자적 파일 교체(`actor_latest.pt`)로 가중치 배포.
2. **단일 팔 + 2카메라 표준 규격**
   - **지원 로봇:**
     - **AgileX PiPER (`piper_sdk`):** 6축 + 그리퍼 (`7D`, 단위: `deg`), 180Hz 3차 `TrajectoryStitcher` 보간, `PiperLeader` 마스터 팔 텔레오퍼레이션
     - **AgileX Nero (`pyAgxArm` `v112`):** 7축 + 그리퍼 (`8D`, 단위: `deg`), 180Hz 5차 웨이포인트 보간 + 안전 복귀 경유점(`recovery_waypoints`), 단일 팔 XR IK(`placo`) 텔레오퍼레이션
   - **지원 카메라 (`observation.images.main`, `observation.images.wrist`):**
     - `OrbbecCamera` (Femto Bolt RGB), `RealSenseCamera` (D405 손목 카메라, depth 활성화 AE/AWB 보정 포함), `OpenCVCamera` (V4L2 MJPG 및 스테레오 크롭) — 비동기 스레드 캡처 및 `128×128` RGB 자동 변환.
3. **변환 스크립트가 필요 없는 단일 데이터 파이프라인**
   - `1_record_demos.py`가 생성한 `data/<task>/episode_*.npz` + `meta.json`을 **BC 학습(`2_train_bc.py`), E2C 사전학습(`3_train_e2c.py`), RL 오프라인 버퍼(`4_run_learner.py`)가 포맷 변환 없이 그대로 공유**합니다.
4. **실로봇 안전장치**
   - 스텝당 최대 관절 변위 클램핑(`max_step_delta_deg`) + 관절 가동범위 클램핑(`joint_limits_*_deg`)
   - 안전 클램핑 후 **실제 인가된 행동(`executed_action`)** 을 역정규화하여 리플레이 버퍼에 기록
   - 오퍼레이터 즉시 폐기(`x` 키): 비정상 에피소드는 Actor 메모리에서 즉시 폐기되어 온라인 버퍼를 오염시키지 않음

---

## 설치 방법

```bash
conda create -n cover_real python=3.10 -y
conda activate cover_real
pip install -e ".[dev,logging]"

# 사용하는 로봇/카메라 SDK 선택 설치
pip install piper_sdk                       # AgileX PiPER 사용 시
pip install pyAgxArm placo                  # AgileX Nero 사용 시
pip install pyrealsense2 pyorbbecsdk        # RealSense / Orbbec 카메라 사용 시
```

---

## 전체 실행 파이프라인 (Step 1 ~ Step 5)

### Step 0: SocketCAN 인터페이스 활성화
```bash
# PiPER (Leader + Follower 텔레옵 시)
bash scripts/can_setup.sh can_master can_slave

# Nero (단일 왼팔 사용 시)
bash scripts/can_setup.sh can_left
```

### Step 1: 텔레오퍼레이션 시연 수집 (`1_record_demos.py`)
```bash
python scripts/1_record_demos.py --config configs/piper_default.yaml --num-episodes 50
# 키 조작: [c] 녹화 시작 | [s] 에피소드 저장 및 홈 복귀 | [x] 현재 에피소드 폐기 및 홈 복귀 | [q] 종료
```

### Step 2: 기저 BC 정책 학습 (`2_train_bc.py`)
```bash
# Diffusion Policy (기본) 또는 --policy act
python scripts/2_train_bc.py --config configs/piper_default.yaml
```

### Step 3: LaNE E2C 시각 잠재 공간 사전학습 (`3_train_e2c.py`)
```bash
# Decoupled (main + wrist 독립 잠재 공간, 기본) 또는 --mode unified
python scripts/3_train_e2c.py --config configs/piper_default.yaml
```

### Step 4 & 5: 실로봇 Residual RL 실행 (단일 PC 분리 프로세스)

#### 원클릭 런처 (Learner 백그라운드 + Actor 포그라운드 동시 실행)
```bash
bash scripts/run_rl_single_pc.sh configs/piper_default.yaml
```

#### 또는 두 터미널에서 개별 실행 (권장 — Learner 로그 실시간 모니터링)
```bash
# 터미널 1 (GPU Learner)
python scripts/4_run_learner.py --config configs/piper_default.yaml --wandb-project cover_real

# 터미널 2 (실시간 로봇 제어 Actor)
python scripts/5_run_actor.py --config configs/piper_default.yaml
```

#### RL 오퍼레이터 단축키 (`5_run_actor.py`)
| 상태 | 키 | 동작 |
| :---: | :---: | :--- |
| **IDLE** | `c` | 최신 Learner 가중치 동기화 후 **학습 에피소드** 시작 |
| **IDLE** | `e` | 최신 Learner 가중치 동기화 후 **평가 전용 에피소드** 시작 (탐색 노이즈 0, 버퍼 미저장) |
| **IDLE** | `q` | 안전 복귀 후 종료 |
| **RUNNING** | `s` | **성공 종료 (`reward = +1.0`)** → Learner로 에피소드 전송 후 초기자세(`eval_init`) 복귀 |
| **RUNNING** | `f` | **실패/중단 종료 (`reward = 0.0`)** → Learner로 에피소드 전송 후 초기자세 복귀 |
| **RUNNING** | `x` | **에피소드 폐기** → Learner로 전송하지 않고 메모리에서 즉시 삭제 후 초기자세 복귀 |

---

## 테스트 검증 (하드웨어 미연결 Headless CPU)

```bash
CUDA_VISIBLE_DEVICES="" pytest -v
```
