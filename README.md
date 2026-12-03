# `cover_real`: 2-PC Docker 기반 PiPER + InnoMaker + Pico VR Residual RL 프레임워크

**`cover_real`** 은 단일 **AgileX PiPER (7D `deg`) + 듀얼 InnoMaker USB UVC 카메라(`main` fixed, `wrist` eye-in-hand) + Pico VR (`PiperXRTeleop`)** 환경에서 **Diffusion Policy + LaNE(`decoupled`/`unified`) + Residual TD3(`QAgent`)** 를 수행하는 자체 완결형 실로봇 강화학습 프레임워크입니다.

기본 운용 방식은 **2-PC Docker Compose (학습용 Server PC + 제어용 Robot PC)** 이며, Robot PC의 통합 **Web GUI (`http://<ROBOT_PC_IP>:8080`)** 브라우저 화면 하나에서 1~13단계 전체 파이프라인을 제어·모니터링합니다.

---

## 1. 2-PC Docker 아키텍처 & 네트워크 구조

```text
┌──────────────────────────────────────────────────────────┐        LAN (TCP 8080, 6120, 6121)        ┌──────────────────────────────────────────────────────────┐
│                 Robot PC (Docker: web-robot)             │ ◄─────────────────────────────────────────► │                 Server PC (Docker: web-server)           │
│                                                          │                                             │                                                          │
│  • PiPER SocketCAN (`can_follower`, 180Hz 보간)             │  1) HTTP Proxy (:8080)                      │  • HF Hub 데이터셋 다운로드 (`data/<task>/`)             │
│  • InnoMaker USB 카메라 2대 (`/dev/v4l/by-path/*`)       │     `/api/compute/*` 원격 제어/로그/상태     │  • LaNE E2C 사전학습 (`decoupled` / `unified`)           │
│  • Pico VR (`XRoboToolkit-PC-Service` 호스트 브리지)     │  2) ZMQ ROUTER/REQ (:6120)                  │  • Base Diffusion Policy 학습 (`bc_policy.pt`)           │
│  • 데모 수집 (`data/<task>/`) → HF Hub 업로드            │     `get_bootstrap`, 에피소드 LZ4 전송       │  • RL Learner 비동기 학습 (`online_rb` + `offline_rb`)   │
│  • Stateless RL Actor (에피소드 경계 가중치 동기화)      │  3) ZMQ PUB/SUB (:6121)                     │  • `--resume` 영속화 & `best_actor.pt` 자동 저장         │
│  • 통합 Web GUI (`http://<ROBOT_PC_IP>:8080`)            │     주기적 Actor 가중치 브로드캐스트         │                                                          │
└──────────────────────────────────────────────────────────┘                                             └──────────────────────────────────────────────────────────┘
```

| 포트 | 용도 | 열어두어야 할 PC |
| :---: | :--- | :--- |
| **TCP `8080`** | Robot Web GUI 및 Server PC Compute 프록시 (`WEB_PORT` / `SERVER_WEB_PORT`) | Server PC (필수), Robot PC |
| **TCP `6120`** | ZMQ `ROUTER/REQ` (Actor 부트스트랩, 에피소드 LZ4 전송, Warmup/상태 RPC) | Server PC (필수) |
| **TCP `6121`** | ZMQ `PUB/SUB` (Learner → Actor 가중치 비차단 브로드캐스트) | Server PC (필수) |

---

## 2. 사전 환경 설치 (Server PC & Robot PC 공통)

양쪽 PC 모두 **Ubuntu 22.04 / 24.04** 및 **NVIDIA GPU 드라이버**가 설치되어 있어야 합니다.

### 2.1 NVIDIA 드라이버 및 Docker Engine + Docker Compose v2 설치
```bash
# 1) NVIDIA 드라이버 정상 인식 확인
nvidia-smi

# 2) Docker Engine & Compose Plugin 설치 (Ubuntu 공식 apt 저장소)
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

# 3) sudo 없이 docker 실행 권한 부여 (적용 후 재로그인 또는 newgrp docker)
sudo usermod -aG docker "$USER"
newgrp docker
```

### 2.2 NVIDIA Container Toolkit 설치 (Docker GPU 패스스루)
`Dockerfile`은 `nvidia/cuda:12.8.0-cudnn-runtime-ubuntu22.04` 및 PyTorch `cu128` 기반으로, **RTX 5090(`sm_120`)** 과 **RTX 20/30/40 시리즈**를 모두 지원합니다.
```bash
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
  sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker

# GPU 패스스루 정상 동작 테스트
docker run --rm --gpus all nvidia/cuda:12.8.0-base-ubuntu22.04 nvidia-smi
```

---

## 3. Robot PC 하드웨어 사전 세팅

### 3.1 AgileX PiPER SocketCAN (`can_follower`) 활성화
USB-to-CAN 어댑터를 Robot PC에 연결한 뒤 호스트에서 CAN 인터페이스를 `1 Mbps`로 올립니다(컨테이너는 `network_mode: host`이므로 호스트의 `can_follower`를 그대로 공유합니다).
```bash
# 저장소 루트에서 실행 (기본 인터페이스: can_follower, 1000000 bps)
bash scripts/can_setup.sh can_follower

# CAN 프레임 수신 확인 (정상 시 주기적 데이터 출력, Ctrl+C로 종료)
candump can_follower | head -n 10
```
> *참고:* 재부팅할 때마다 `can_follower`가 내려가므로 부팅 후 1회 실행해야 합니다. 인터페이스 이름이 `can0` 등으로 잡힌 경우 `can_follower`로 udev 이름을 맞추거나 `configs/piper_pico_vr.yaml`의 `robot.can_name`을 수정하세요.

### 3.2 듀얼 InnoMaker USB UVC 카메라 포트 고정
동일 모델 InnoMaker 카메라 2대를 연결하면 `/dev/video0`, `/dev/video2` 번호가 재부팅마다 바뀔 수 있으므로, 반드시 물리 USB 포트 경로(`/dev/v4l/by-path/*-video-index0`)로 고정합니다.

1. 호스트 또는 `web-robot` 컨테이너에서 카메라 목록을 스캔합니다:
```bash
# Docker 이미지 빌드 후 컨테이너에서 카메라 스캔
docker compose --profile robot-web build
docker compose --profile robot-web run --rm web-robot \
  python3 scripts/check_cameras.py
```
2. 출력된 `/dev/v4l/by-path/pci-...-video-index0` 경로를 확인해 `configs/piper_pico_vr.yaml`의 `cameras.main.index_or_path`와 `cameras.wrist.index_or_path`에 각각 입력합니다.
   - `auto_exposure: false`, `exposure: 150`, `auto_wb: false`, `wb_temperature: 4600` 설정이 기본 적용되어 DINOv2 / LaNE PBRS 임베딩의 조명 일관성을 유지합니다.
   - 필요 시 `rotation` (`0`, `90`, `180`, `270`)을 조정한 뒤 아래 명령으로 `128×128` 프리뷰 이미지를 확인합니다:
```bash
docker compose --profile robot-web run --rm web-robot \
  python3 scripts/check_cameras.py --config configs/piper_pico_vr.yaml --save-preview /tmp/cam_preview
```

### 3.3 Pico VR (`XRoboToolkit-PC-Service` + `xrobotoolkit_sdk`) 세팅
Pico VR 텔레오퍼레이션은 **Robot PC 호스트에서 실행되는 PC Service**와 **컨테이너 내부 Python 바인딩(`xrobotoolkit_sdk`)** 이 `network_mode: host`를 통해 통신합니다.

1. **Robot PC 호스트에 `XRoboToolkit-PC-Service` 설치 및 실행:**
   - [XR-Robotics/XRoboToolkit-PC-Service](https://github.com/XR-Robotics/XRoboToolkit-PC-Service) 릴리스에서 Ubuntu 버전에 맞는 `.deb` 설치 후 서비스 프로세스를 실행합니다:
   ```bash
   sudo dpkg -i XRoboToolkit-PC-Service_*_amd64.deb
   sudo apt-get install -f

   # 백그라운드/별도 터미널에서 PC Service 상시 실행
   cd /opt/apps/roboticsservice
   export LD_LIBRARY_PATH=/opt/apps/roboticsservice:/opt/apps/roboticsservice/lib:/opt/apps/roboticsservice/SDK/x64
   export QT_PLUGIN_PATH=/opt/apps/roboticsservice/plugins
   export QT_QML_PATH=/opt/apps/roboticsservice/qml
   ./RoboticsServiceProcess
   ```
2. **PICO 헤드셋 연결:**
   - PICO 헤드셋과 Robot PC를 **동일 Wi-Fi / LAN 네트워크**에 연결합니다.
   - PICO 내 `XRoboToolkit` 앱에서 Robot PC의 LAN IP를 입력하고 연결 상태가 `WORKING`인지 확인합니다.
3. **컨테이너 내부 `xrobotoolkit_sdk` 확인:**
   - `Dockerfile`의 `actor` 타겟에 `xrobotoolkit-sdk`가 포함되어 있으므로 `docker compose --profile robot-web build` 시 자동으로 설치됩니다. 아래와 같이 호스트의 `RoboticsServiceProcess`를 띄운 상태에서 컨테이너 import 동작만 한 번 확인하면 됩니다:
   ```bash
   docker compose --profile robot-web run --rm web-robot \
     python3 -c "import xrobotoolkit_sdk; print('xrt OK')"
   ```

---

## 4. 저장소 설정, `.env` 작성 및 방화벽 개방

**Server PC**와 **Robot PC** 양쪽 모두에서 아래 순서로 준비합니다.

### 4.1 저장소 클론 및 볼륨 디렉터리 생성
```bash
git clone <YOUR_REPO_URL> cover_real
cd cover_real

# Docker가 root 소유 폴더를 자동 생성하지 않도록 미리 생성
mkdir -p data checkpoints outputs ~/.cache/torch ~/.cache/huggingface
```

### 4.2 `.env` 파일 작성 (`cp .env.example .env`)
* **Server PC (예: IP `192.168.0.10`) `.env`:**
  ```dotenv
  CONFIG=configs/piper_pico_vr.yaml
  SERVER_HOST=192.168.0.10
  WEB_PORT=8080
  SERVER_WEB_PORT=8080
  IPC_PORT=6120
  HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxxxxxxxxxx
  WANDB_API_KEY=
  ```
* **Robot PC `.env`:**
  ```dotenv
  CONFIG=configs/piper_pico_vr.yaml
  # 반드시 Server PC의 실제 LAN IP 입력 (Web 프록시와 ZMQ Actor가 모두 이 주소를 사용)
  SERVER_HOST=192.168.0.10
  WEB_PORT=8080
  SERVER_WEB_PORT=8080
  IPC_PORT=6120
  HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxxxxxxxxxx
  ```

### 4.3 `configs/piper_pico_vr.yaml` 주요 설정 확인
* **소형 GPU Robot PC (RTX 2060 / 3060 등 6~8GB VRAM):** `fp16_base: true` 권장 (Diffusion Base Policy를 FP16으로 추론)
* **HuggingFace 기본 저장소:** `hf.repo_id: "<username>/<dataset_name>"` 미리 입력해 두면 Web GUI에 자동 채워짐
* **카메라 경로:** 3.2단계에서 확인한 `/dev/v4l/by-path/...` 입력
* **그리퍼 방향:** `piper_pico_vr.yaml` 기본값 `gripper_mode: direct`, `idle_gripper_deg: 101.4`, `gripper_open_pos: 101.4`, `gripper_close_pos: 0.0`

### 4.4 Server PC 방화벽 개방 및 네트워크 확인
```bash
# [Server PC] UFW 사용 시 3개 포트 허용
sudo ufw allow 8080/tcp
sudo ufw allow 6120/tcp
sudo ufw allow 6121/tcp

# [Robot PC] Server PC 연결 확인
ping -c 3 192.168.0.10
```

---

## 5. 2-PC Docker 기본 실행 방법

### 5.1 Server PC 기동 (`web-server`)
```bash
cd cover_real
docker compose --profile server-web up -d --build

# 실시간 로그 확인
docker compose --profile server-web logs -f web-server
```

### 5.2 Robot PC 기동 (`web-robot`)
```bash
# 1) CAN 활성화 및 호스트 Pico PC Service 실행 확인
bash scripts/can_setup.sh can_follower

# 2) Robot Web GUI 컨테이너 시작 (`--no-build`: 3.3에서 xrobotoolkit_sdk를 커밋한 경우)
cd cover_real
docker compose --profile robot-web up --build
```

### 5.3 Web GUI 접속
* Robot PC(또는 동일 LAN의 노트북) 브라우저에서 **`http://<ROBOT_PC_IP>:8080`** (로컬이면 `http://localhost:8080`)에 접속합니다.
* Robot PC Web GUI가 `/api/compute/*` 요청을 Server PC(`http://${SERVER_HOST}:${SERVER_WEB_PORT}`)로 자동 프록시하므로, **단일 브라우저 창에서 1~13단계 전체를 제어**할 수 있습니다.

### 5.4 하드웨어 없이 UI/파이프라인 동작 테스트 (`--mock` 드라이런)
```bash
# [Server PC]
docker compose --profile server-web up -d --build

# [Robot PC] --mock 플래그로 가상 PiPER/InnoMaker/PicoVR 연결 테스트
docker compose --profile robot-web run --rm --service-ports web-robot \
  python3 scripts/run_web_gui.py --role robot --config configs/piper_pico_vr.yaml \
  --port 8080 --server-url http://${SERVER_HOST}:8080 --learner-host ${SERVER_HOST} --mock
```

### 5.5 MuJoCo 풀스택 시뮬레이션 사전 검증 (Box-Lid + Cube Task)
실로봇·카메라·Pico VR 연결 전에 **상자 뚜껑 열기 → 큐브 집어 상자 넣기 → 뚜껑 닫기** 4단계 태스크로 전체 파이프라인(데이터 수집 → HF Hub → LaNE `decoupled`/`unified` → Base Diffusion Policy → Server Learner + Robot Actor + 사람 성공/실패 판정 + 이동 평균 성공률)을 2-PC Docker에서 검증할 수 있습니다.

```bash
# [Server PC] Sim 전용 설정으로 Web-Server 기동
CONFIG=configs/piper_box_cube_sim.yaml docker compose --profile server-web up -d --build

# [Robot PC] Sim 전용 설정으로 Web-Robot (MuJoCo Actor) 기동 (GPU 없으면 MUJOCO_GL=osmesa 지정)
CONFIG=configs/piper_box_cube_sim.yaml docker compose --profile robot-web up --build
```

1. 브라우저(`http://<ROBOT_PC_IP>:8080`) → **탭 1**: `하드웨어 전체 연결` 클릭 시 공식 `agilexrobotics/agx_arm_urdf` PiPER URDF + 11개 STL 메쉬 기반 MuJoCo 환경(`sim_piper`)이 초기화됩니다 (`wrist` 카메라는 `nero_wrist-camera-mount.iam` / `camera-mount.ipt` + `ELP-USBFHD01M-L21` CAD 기준 내측 10° 기울기, 2.1 mm 광각 `fovy=76°` 적용).
2. **탭 2**: `Sim Expert 배치 수집` 버튼으로 전문가 데모를 자동 수집하거나, CLI(`python3 scripts/collect_sim_demos.py --config configs/piper_box_cube_sim.yaml --num-episodes 10`)로 수집한 뒤 **HF Hub 업로드/다운로드**를 테스트합니다.
3. **탭 3**: Server PC에서 **5. LaNE (`decoupled` / `unified`) 학습** 및 **6. Base Diffusion Policy 학습**을 수행합니다.
4. **탭 4**: **Learner 시작 (Server PC)** → **Actor ↔ Learner 연결 (Robot PC)** → `Train / Eval / Base-Only Eval` 롤아웃을 실행하고 상단 모니터의 `Sim Task` 상태(뚜껑 개폐, 큐브 적재, 최종 성공 여부)를 보며 **`성공(s)` / `실패(f)` / `폐기(x)`** 판정 및 이동 평균 성공률 업데이트를 검증합니다.

### 5.6 컨테이너 중지
```bash
# Robot PC / Server PC 각각 해당 디렉터리에서 실행
docker compose --profile robot-web down
docker compose --profile server-web down
```

---

## 6. 통합 Web GUI 사용 가이드 (1~13단계 전체 워크플로우)

상단 바에는 항상 **프로세스 상태 배지**, **Watchdog (`PiPER CAN`, `Main Cam`, `Wrist Cam`, `Pico VR`, `Server Learner`)**, **실시간 듀얼 카메라 영상**, **7축 관절 각도**, 전역 **Safe Reset (Home)** 및 **E-STOP** 버튼이 고정 표시됩니다.

### 탭 1: `1. 하드웨어 · 센서`
1. **V4L2 카메라 스캔**으로 `/dev/v4l/by-path/*` 경로를 확인하고 필요 시 연결 해제 상태에서 노출(`exposure`)·경로를 수정합니다.
2. **하드웨어 전체 연결 (PiPER + Cam + VR)** 클릭 시 로봇이 안전 초기자세로 이동하며 상태가 `IDLE_READY`로 전환됩니다.

### 탭 2: `2–4. Pico VR · 수집 · HF Hub`
1. **자유 텔레옵 시작 (`TELEOP_FREE`)**: Pico VR 컨트롤러로 로봇 조작감을 점검합니다.
   | Pico VR 입력 | 동작 |
   | :---: | :--- |
   | **Grip (> 0.9 유지)** | 클러치 활성화 — 누른 상태에서 손 이동/회전을 6-DoF IK로 추종 |
   | **Trigger (0.1~1.0)** | 그리퍼 열림(`101.4°`) ↔ 닫힘(`0.0°`) 비례 제어 |
   | **우측 조이스틱 `→`** | 대기 중일 때 **녹화 시작(`DEMO_RECORDING`)** / 녹화 중일 때 **저장 & Safe Reset** |
   | **우측 조이스틱 `←`** | 녹화 중일 때 **현재 에피소드 폐기 & Safe Reset** |
2. 웹 버튼(**녹화 시작 / 저장 / 폐기 / 마지막 삭제**)과 Pico VR 스틱 조작을 자유롭게 병행할 수 있으며, 데이터는 Robot PC의 `./data/<task_name>/`에 저장됩니다. 카드 하단에서 **저장된 에피소드 개수·총 프레임 수·최신순 에피소드 목록(`episode_XXXX.npz`)·실시간 수집 로그**를 바로 확인할 수 있습니다.
3. **HF Hub 동기화**:
   - `HF Dataset Repo ID` 입력 후 **Robot PC → HF Hub 업로드** 클릭
   - 업로드 완료 후 **HF Hub → Server PC 다운로드** 클릭 → 하단 `Server 데이터셋`에 에피소드·프레임 수가 표시됩니다.
   - RL 학습 중/종료 후에는 **Server Online Buffer → HF Hub 업로드** 버튼으로 Server PC `outputs/<task_name>/online_episodes`도 Hub에 백업할 수 있습니다.

### 탭 3: `5–6. LaNE · Diffusion 학습` (Server PC 실행)
1. **5. LaNE Visual Encoder 학습**: `Dataset 경로 (--dataset-dir)`와 `E2C 저장 경로 (--save-dir)`를 Server PC 디렉터리 드롭다운에서 선택(또는 `직접 입력...`)하고, `E2C Mode`를 `decoupled` (Main + Wrist 각각 384D E2C, 기본 권장) 또는 `unified` (768D 결합 E2C)로 선택한 뒤 `LaNE E2C 학습 시작`을 누릅니다.
2. **6. Base Diffusion Policy 학습**: `Dataset 경로 (--dataset-dir)`와 `BC 체크포인트 저장 경로 (--output)`를 드롭다운에서 선택(또는 `직접 입력...`)한 뒤 `Diffusion Policy 학습 시작`을 눌러 기저 정책(`checkpoints/<task>/bc_policy.pt`)을 학습합니다. 진행률 막대와 실시간 Loss 로그를 확인할 수 있습니다.

### 탭 4: `7–13. Residual RL · 성공률`
1. **Learner 시작 (Server PC)**:
   - 상단 드롭다운(또는 `직접 입력...`)에서 **`Dataset 경로 (--dataset-dir)`**, **`Base BC 체크포인트 (--bc-ckpt)`**, **`LaNE E2C 디렉터리 (--e2c-dir)`**, **`Work / Online Buffer 경로 (--work-dir)`** 를 지정할 수 있습니다.
   - **Warmup 전략 (12번)** 선택:
     - `W1: Hybrid` *(기본 권장)* — 초반 `warmup_pure_base_episodes`(기본 3회) 동안 노이즈 0 순수 Base Policy로 `baseline_sr`을 측정한 뒤, `learning_starts`까지 미세 노이즈(`±0.04`) 탐색 후 `critic_warmup_steps` 실행
     - `W2: Noisy Base` — ResFiT 표준 (`Base + Uniform(-eps, +eps)` 수집 → Critic Warmup)
     - `W3: Pure Base` — 전 구간 무노이즈 순수 Base Policy만 수집 → Critic Warmup
   - 중단 후 이어서 학습할 때는 **`--resume` 체크박스**를 유지하고 `Learner 시작`을 누릅니다 (`online_episodes/*.npz`, `metrics_history.jsonl`, `agent_latest.pt` 자동 복구).
   - 실행 도중에도 **실행 중 Warmup 옵션 반영** 또는 **Warmup 즉시 종료 → RL 시작** 버튼으로 전환할 수 있습니다.
2. **Actor ↔ Learner 연결 (Robot PC)**:
   - `Server IP`가 맞는지 확인 후 **Actor ↔ Learner 연결**을 누르면 Server PC로부터 Base Diffusion Policy, 정규화 통계, 초기 Actor 가중치를 자동 부트스트랩합니다.
3. **롤아웃 실행 및 사람 성공/실패 판정 (10, 11번)**:
   - 작업 환경을 세팅한 뒤 **Base-Only Eval** (기저 정책 기준선 확인), **▶ Train 에피소드 시작 (RL/Warmup)**, 또는 **Eval 시작 (노이즈 0)** 을 누릅니다.
   - 상태가 `RL_RUNNING` → (최대 스텝 도달 또는 `정지 → 판정대기` 시) `AWAITING_JUDGMENT`로 전환됩니다.
   - 롤아웃 중이나 대기 중에 **성공 (`+1.0`, 단축키 `s`)**, **실패 (`0.0`, 단축키 `f`)**, **폐기 (`Discard`, 단축키 `x`)** 중 하나를 선택합니다.
     - `성공`/`실패` 시 전체 에피소드가 ZMQ를 통해 Server PC `online_rb`로 비동기 전송되며 로봇은 그리퍼를 먼저 연 뒤 `eval_init`으로 안전 복귀(`RESETTING` → `IDLE_READY`)합니다.
     - 새로운 Actor 가중치는 **에피소드 경계(`IDLE_READY`)에서만** 교체되므로 롤아웃 도중 움직임이 튀지 않습니다.
4. **이동 평균 성공률 모니터링 (13번)**:
   - 상단 KPI(`MA-W`, `MA-20`, `Base Policy 기준 성공률`, `Eval 성공률`, `Best MA`), 실시간 **이동 평균 성공률 Canvas 차트**, 최근 에피소드 테이블이 자동 갱신되며, 최고 이동 평균 성공률 갱신 시 Server PC에 `outputs/<task>/checkpoints/best_actor.pt`가 자동 저장됩니다.

---

## 7. 보조 실행 방법 & `scripts/` CLI 레퍼런스

`scripts/can_setup.sh`(호스트 CAN 활성화)를 제외한 모든 Python 스크립트는 양쪽 PC의 CUDA·PyTorch·SDK 버전을 동일하게 유지하기 위해 **Docker 컨테이너(`web-robot` / `web-server`) 내부 실행을 권장**합니다. (Web GUI의 학습·Learner 버튼도 컨테이너 내부에서 `scripts/`의 해당 스크립트를 실행합니다.)

```bash
# [Server PC Docker CLI] 단계별 단독 실행
docker compose --profile bc run --rm bc-train
docker compose --profile e2c run --rm e2c-train
docker compose --profile learner up --build

# [Robot PC Docker CLI] 터미널 단축키 기반 단독 Actor 실행
docker compose --profile actor run --rm --build actor

# [단일 PC Docker CLI] Learner + Actor 동시 실행
docker compose --profile single-pc up --build

# [Headless CPU 자동화 테스트] (Docker Server 컨테이너 / 로컬 Python)
docker compose --profile server-web run --rm web-server env CUDA_VISIBLE_DEVICES="" pytest -v
CUDA_VISIBLE_DEVICES="" pytest -v
```

> *참고:* Docker 없이 로컬 Conda 환경에서 직접 실행할 때는 아래 예시 명령어에서 앞부분(`docker compose --profile ... run --rm <service>`)만 생략하고 `python3 scripts/...`만 실행하면 됩니다.

### `scripts/` 스크립트 일람

| 스크립트 | 권장 실행 환경 | 역할 |
| :--- | :--- | :--- |
| `scripts/can_setup.sh` | Robot PC (호스트) | PiPER SocketCAN 인터페이스 활성화 (`1 Mbps`) |
| `scripts/check_cameras.py` | Robot PC (Docker: `web-robot`) | V4L2 카메라 포트 탐색, 프리뷰 저장, 실시간 뷰어(`--view` / `--serve`) |
| `scripts/1_record_demos.py` | Robot PC (Docker: `web-robot`) | Pico VR / 키보드 기반 데모 수집 (`data/<task>/`) |
| `scripts/collect_sim_demos.py` | Robot PC / Sim (Docker: `web-robot`) | MuJoCo Box-Lid + Cube 전문가 데모 자동 수집 |
| `scripts/upload_hf.py` | Robot / Server (Docker: `web-robot` / `web-server`) | 오프라인 데모 및 Online RL Buffer ↔ HuggingFace Hub 동기화 |
| `scripts/3_train_e2c.py` | Server PC (Docker: `web-server`) | LaNE `MLPE2C` 잠재 공간 사전학습 (`decoupled` / `unified`) |
| `scripts/2_train_bc.py` | Server PC (Docker: `web-server`) | Base Diffusion Policy 사전학습 (`bc_policy.pt`) |
| `scripts/4_run_learner.py` | Server PC (Docker: `web-server`) | 비동기 Residual TD3 + LaNE Learner 서버 실행 |
| `scripts/5_run_actor.py` | Robot PC (Docker: `web-robot`) | 터미널 단축키 기반 Stateless Residual RL Actor 실행 |
| `scripts/run_rl_single_pc.sh` | 단일 PC (로컬 / `single-pc`) | `4_run_learner.py`(백그라운드) + `5_run_actor.py`(포그라운드) 동시 기동 |
| `scripts/run_web_gui.py` | Robot / Server / 단일 (Docker / 로컬) | 통합 Web GUI 컨트롤 센터 실행 (`--role standalone \| robot \| server`) |

<details>
<summary>스크립트별 실행 명령어 (Docker 기준) 및 전체 옵션 상세 보기</summary>

#### 1) `scripts/can_setup.sh` — SocketCAN 활성화 *(Robot PC 호스트 실행)*
```bash
bash scripts/can_setup.sh can_follower
```
- 인자 `[IFACE...]`: 기본 인터페이스 `can_follower` (예: `can0` 사용 시 `bash scripts/can_setup.sh can0`)
- 커널 모듈(`gs_usb`) 로드, `1000000` bps 및 `txqueuelen 1000` 설정 후 인터페이스 상태 출력 (컨테이너는 `network_mode: host`로 호스트 인터페이스를 공유하므로 반드시 호스트에서 1회 실행)

#### 2) `scripts/check_cameras.py` — 카메라 포트 스캔 및 실시간 확인
```bash
docker compose --profile robot-web run --rm web-robot \
  python3 scripts/check_cameras.py --config configs/piper_pico_vr.yaml --serve 8090
```
- `--config PATH`: YAML 설정의 `main` / `wrist` 카메라 스트림 연결 점검
- `--save-preview DIR`: 원본 및 `128×128` 리사이즈 PNG 저장 (`{name}_raw.png`, `{name}_128.png`)
- `--mock`: MockCamera 드라이런
- `--view`: 로컬 OpenCV 창 실시간 뷰어 (`q` 종료, X11 디스플레이 필요)
- `--serve PORT`: 브라우저 MJPEG 뷰어 (`http://localhost:PORT`, `480×480` 초록 / `420×420` 노랑 크롭 가이드 표시, Docker 내부 실행 가능)

#### 3) `scripts/1_record_demos.py` — Pico VR 텔레옵 데모 수집
```bash
docker compose --profile robot-web run --rm web-robot \
  python3 scripts/1_record_demos.py --config configs/piper_pico_vr.yaml --num-episodes 50
```
- `--config PATH` (기본: `configs/piper_pico_vr.yaml`)
- `--dataset-dir DIR` (기본: `data/<task_name>`)
- `--num-episodes N` (기본: `50`)
- `--mock`: 가상 로봇·카메라·VR로 드라이런
- 조작키: 키보드 `[c]` 시작 / `[s]` 저장&리셋 / `[x]` 폐기&리셋 / `[d]` 마지막 삭제 / `[q]` 종료, Pico VR 우측 스틱 `→`(시작/저장)·`←`(폐기)·`Y`(종료)

#### 4) `scripts/collect_sim_demos.py` — MuJoCo 시뮬레이션 데모 자동 수집
```bash
docker compose --profile robot-web run --rm web-robot \
  python3 scripts/collect_sim_demos.py --config configs/piper_box_cube_sim.yaml --num-episodes 20
```
- `--config PATH` (기본: `configs/piper_box_cube_sim.yaml`)
- `--dataset-dir DIR` (기본: `data/<task_name>`)
- `--num-episodes N` (기본: `20`), `--max-steps N` (기본: config `max_episode_steps` 또는 `260`)
- `--noise-deg FLOAT`: 전문가 액션 노이즈 표준편차(deg) 오버라이드
- `--all-episodes`: `task_success=False` 에피소드도 저장
- `--upload-hf REPO_ID`, `--private`: 수집 완료 후 HF Hub 자동 업로드

#### 5) `scripts/upload_hf.py` — HuggingFace Hub 업로드 / 다운로드
```bash
# [Robot PC] 오프라인 데모 업로드
docker compose --profile robot-web run --rm web-robot \
  python3 scripts/upload_hf.py --action upload --config configs/piper_pico_vr.yaml --repo-id user/piper_task

# [Server PC] 오프라인 데모 다운로드
docker compose --profile server-web run --rm web-server \
  python3 scripts/upload_hf.py --action download --config configs/piper_pico_vr.yaml --repo-id user/piper_task

# [Server PC] Online RL Buffer 백업 업로드
docker compose --profile server-web run --rm web-server \
  python3 scripts/upload_hf.py --action upload-online --config configs/piper_pico_vr.yaml --repo-id user/piper_task_online
```
- `--action {upload,download,upload-online}` *(필수)*: 오프라인 데모 업로드 / 다운로드 / Learner Online Buffer(`online_episodes/*.npz`) 업로드
- `--config PATH` (기본: `configs/piper_pico_vr.yaml`)
- `--repo-id ID`: HF Dataset Repo ID (미지정 시 config `hf.repo_id` 사용)
- `--dataset-dir DIR` (기본: `data/<task_name>`), `--work-dir DIR` (`upload-online` 대상, 기본: `outputs/<task_name>`)
- `--private`, `--token TOKEN`, `--revision REV`

#### 6) `scripts/3_train_e2c.py` — LaNE Visual Encoder (`MLPE2C`) 학습
```bash
docker compose --profile server-web run --rm web-server \
  python3 scripts/3_train_e2c.py --config configs/piper_pico_vr.yaml --mode decoupled --z-dim 8 --epochs 500
```
- `--config PATH` (기본: `configs/piper_pico_vr.yaml`)
- `--dataset-dir DIR` (기본: `data/<task_name>`)
- `--save-dir DIR` (기본: `checkpoints/<task_name>/e2c`)
- `--mode {decoupled,unified}`, `--z-dim INT`, `--epochs INT` (미지정 시 config `e2c.*` 사용)
- `--device DEV` (기본: GPU 있으면 `cuda`, 없으면 `cpu`)

#### 7) `scripts/2_train_bc.py` — Base Diffusion Policy 학습
```bash
docker compose --profile server-web run --rm web-server \
  python3 scripts/2_train_bc.py --config configs/piper_pico_vr.yaml --steps 50000 --batch-size 64
```
- `--config PATH` (기본: `configs/piper_pico_vr.yaml`)
- `--dataset-dir DIR` (기본: `data/<task_name>`)
- `--output FILE` (기본: `checkpoints/<task_name>/bc_policy.pt`)
- `--steps INT`, `--batch-size INT`, `--n-obs-steps INT`, `--horizon INT`, `--n-action-steps INT` (미지정 시 config `bc.*` 사용)
- `--device DEV` (기본: `cuda` 또는 `cpu`)

#### 8) `scripts/4_run_learner.py` — Server PC RL Learner 실행
```bash
docker compose --profile server-web run --rm web-server \
  python3 scripts/4_run_learner.py --config configs/piper_pico_vr.yaml --warmup-mode hybrid --resume
```
- `--config PATH` (기본: `configs/piper_pico_vr.yaml`)
- `--dataset-dir DIR` (기본: `data/<task_name>`), `--bc-ckpt FILE` (기본: `checkpoints/<task_name>/bc_policy.pt`), `--e2c-dir DIR` (기본: `checkpoints/<task_name>/e2c`), `--work-dir DIR` (기본: `outputs/<task_name>`)
- `--host IP` (기본: `ipc.bind_host` 또는 `0.0.0.0`), `--port PORT` (기본: `6120`), `--broadcast-port PORT` (기본: `port+1`)
- `--warmup-mode {hybrid,noisy_base,pure_base}`, `--warmup-pure-base-episodes INT`, `--noise-scale FLOAT`, `--learning-starts INT`, `--target-utd FLOAT`, `--e2c-mode {decoupled,unified}`, `--moving-avg-window INT`
- `--resume`: 저장된 `online_episodes/*.npz`, `metrics_history.jsonl`, `agent_latest.pt` 복원
- `--max-grad-steps INT` (기본: `200000`), `--device DEV` (`cuda`/`cpu`), `--wandb-project NAME`, `--wandb-name NAME`

#### 9) `scripts/5_run_actor.py` — Robot PC 터미널 RL Actor 실행
```bash
docker compose --profile robot-web run --rm web-robot \
  python3 scripts/5_run_actor.py --config configs/piper_pico_vr.yaml --server-host 192.168.0.10
```
- `--config PATH` (기본: `configs/piper_pico_vr.yaml`)
- `--server-host IP` (기본: `ipc.host`), `--server-port PORT` (기본: `6120`), `--broadcast-port PORT` (자동 탐색 가능)
- `--fp16-base`: Base Diffusion Policy를 CUDA FP16으로 추론
- `--device DEV` (`cuda`/`cpu`), `--mock`: 가상 하드웨어 드라이런
- 단축키: 대기 `[c]` train / `[e]` eval / `[b]` base-only eval / `[r]` safe reset / `[q]` 종료, 실행 중 `[s]` 성공(+1) / `[f]` 실패(0) / `[x]` 폐기

#### 10) `scripts/run_rl_single_pc.sh` — 단일 PC Learner+Actor 동시 실행
```bash
# Docker Compose 방식 (권장: learner + actor 동시 실행)
docker compose --profile single-pc up --build

# 로컬 Conda 방식
bash scripts/run_rl_single_pc.sh configs/piper_pico_vr.yaml --warmup-mode hybrid
```
- `bash scripts/run_rl_single_pc.sh [CONFIG] [LEARNER_ARGS...]` (기본: `configs/piper_pico_vr.yaml`)
- Learner를 백그라운드(`outputs/logs/learner_*.log`)로 띄우고 Actor를 `--server-host 127.0.0.1` 포그라운드로 실행

#### 11) `scripts/run_web_gui.py` — 통합 Web GUI 서버
```bash
# [Server PC] 기본 기동 (백그라운드)
docker compose --profile server-web up -d --build

# [Robot PC] 기본 기동 / 커스텀 옵션 예 (--mock 등)
docker compose --profile robot-web up --build
docker compose --profile robot-web run --rm web-robot \
  python3 scripts/run_web_gui.py --role robot --config configs/piper_pico_vr.yaml \
  --server-url http://192.168.0.10:8080 --learner-host 192.168.0.10 --mock
```
- `--config PATH` (기본: `configs/piper_pico_vr.yaml`)
- `--role {standalone,robot,server}` (기본: `standalone`)
- `--host IP` (기본: `0.0.0.0`), `--port PORT` (기본: `8080`)
- `--server-url URL` (`robot` 역할일 때 Server PC Web GUI 프록시 주소), `--learner-host IP` (기본: `ipc.host` 또는 `127.0.0.1`)
- `--device DEV` (`cuda`/`cpu`), `--fp16-base`, `--mock`

</details>

<details>
<summary>Docker Compose 주요 명령어 및 <code>docker-compose.yml</code> 옵션 정리</summary>

| 명령어 / 옵션 | 설명 |
| :--- | :--- |
| `--profile <이름>` | `docker-compose.yml`에서 특정 역할(`server-web`, `robot-web`, `bc`, `e2c`, `learner`, `actor`, `single-pc`)에 해당하는 서비스만 선택 |
| `up [-d] [--build]` | 서비스를 기동 (`-d`: 백그라운드 실행, `--build`: 코드/의존성 변경 시 이미지 재빌드, `--no-build`: 기존 이미지 그대로 실행) |
| `down` | 실행 중인 서비스 컨테이너 및 Compose 네트워크 중지·제거 (`./data`, `./checkpoints`, `./outputs` 호스트 볼륨 데이터는 유지) |
| `logs -f <service>` | 백그라운드로 실행 중인 서비스(예: `web-server`)의 실시간 출력 로그 추적 |
| `run --rm <service> <cmd>` | 해당 서비스 설정(볼륨, GPU, 네트워크, 권한)을 그대로 물려받아 일회성 명령 `<cmd>` 실행 후 컨테이너 자동 삭제(`--rm`) |
| `network_mode: host` | 컨테이너가 호스트 네트워크·SocketCAN(`can0`/`can_follower`)·Pico VR `RoboticsServiceProcess` 포트를 변환 없이 직접 공유 |
| `ipc: host` | PyTorch DataLoader / 멀티스레드 공유 메모리 크기 제한(`64MB`) 회피 |
| `privileged: true` + `/dev:/dev` | Robot PC 컨테이너가 USB UVC 카메라 및 USB-CAN 장치에 직접 접근 |
| `deploy` GPU 예약 (`gpu-deploy`) | `nvidia-container-toolkit`을 통해 호스트 GPU를 컨테이너로 패스스루 |

</details>

<details>
<summary>단일 PC 로컬 Conda 환경에서 직접 실행하는 경우</summary>

```bash
conda create -n cover_real python=3.10 -y
conda activate cover_real
pip install -e ".[piper,logging,dev]"

bash scripts/can_setup.sh can_follower
python scripts/run_web_gui.py --role standalone --config configs/piper_pico_vr.yaml
```
</details>

---

## 8. 실전 트러블슈팅 체크리스트

| 증상 | 원인 및 해결 방법 |
| :--- | :--- |
| **`Failed to enable PiPER arm on can_follower`** | 호스트에서 `bash scripts/can_setup.sh can_follower` 미실행 또는 USB-CAN 케이블 미인식. `ip -details link show can_follower`로 `UP` 상태 및 `1000000` bps 확인. |
| **재부팅 후 Main / Wrist 카메라 화면이 뒤바뀜** | `/dev/video0`, `/dev/video2` 번호 변동. `scripts/check_cameras.py`로 `/dev/v4l/by-path/*-video-index0` 경로를 조회해 `configs/piper_pico_vr.yaml`에 고정 기입. |
| **Robot Web GUI에서 Server 상태가 미연결(`Server PC unavailable`)** | `.env`의 `SERVER_HOST` 오기입, `web-server` 미기동, 또는 Server PC 방화벽에서 `8080/tcp`, `6120/tcp`, `6121/tcp` 차단. `curl http://<SERVER_IP>:8080/api/compute/state`로 확인. |
| **Robot PC GPU 메모리 부족 (OOM)** | `configs/piper_pico_vr.yaml`에서 `fp16_base: true`로 변경 후 `web-robot` 재시작. |
| **Pico VR 연결 실패 (`xrobotoolkit_sdk` 오류)** | Robot PC 호스트에서 `RoboticsServiceProcess` 실행 여부 및 PICO 앱 내 `WORKING` 상태 확인. `web-robot` 서비스에 `network_mode: host` 및 3.3단계 `xrobotoolkit_sdk` 커밋 여부 확인. |
| **실험 도중 재시작 후 기존 온라인 버퍼 유실 방지** | Web GUI 탭 4에서 **`--resume` 체크** 후 Learner 재시작 (CLI는 `scripts/4_run_learner.py --resume`). `outputs/<task>/online_episodes/`와 `checkpoints/agent_latest.pt`가 자동 복원됨. |
