# syntax=docker/dockerfile:1
# Supports both high-end Server GPUs (e.g. RTX 5090 sm_120 via CUDA 12.8)
# and smaller Robot PC GPUs (e.g. RTX 2060/3060/4060).
FROM nvidia/cuda:12.8.0-cudnn-runtime-ubuntu22.04 AS base

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    python3-dev \
    git \
    ca-certificates \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

RUN python3 -m pip install --upgrade pip setuptools wheel && \
    python3 -m pip install --index-url https://download.pytorch.org/whl/cu128 torch torchvision

COPY pyproject.toml README.md ./
COPY cover_real ./cover_real
COPY configs ./configs
COPY scripts ./scripts

RUN python3 -m pip install -e .

# ---------------------------------------------------------------------------
# Target 1: Server PC (HF Hub Download, LaNE E2C, Diffusion BC, RL Learner & Web GUI)
# ---------------------------------------------------------------------------
FROM base AS learner

RUN python3 -m pip install -e ".[logging,dev]"

CMD ["python3", "scripts/run_web_gui.py", "--role", "server", "--config", "configs/piper_pico_vr.yaml"]

# ---------------------------------------------------------------------------
# Target 2: Robot PC (InnoMaker V4L2 USB Cameras, SocketCAN PiPER, Pico VR Teleop, RL Actor & Web GUI)
# ---------------------------------------------------------------------------
FROM base AS actor

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    can-utils \
    iproute2 \
    v4l-utils \
    usbutils \
    libosmesa6 \
    libegl1 \
    libglfw3 \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install pybind11 python-can "mujoco>=3.1" -e ".[piper,sim,vr]"

CMD ["python3", "scripts/run_web_gui.py", "--role", "robot", "--config", "configs/piper_pico_vr.yaml"]
