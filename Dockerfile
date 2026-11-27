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
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

# Install PyTorch + TorchVision cu128 wheels first (Blackwell sm_120 + Ampere/Ada/Turing compatible)
RUN python3 -m pip install --upgrade pip setuptools wheel && \
    python3 -m pip install --index-url https://download.pytorch.org/whl/cu128 torch torchvision

COPY pyproject.toml README.md ./
COPY cover_real ./cover_real
COPY configs ./configs
COPY scripts ./scripts

RUN python3 -m pip install -e .

# ---------------------------------------------------------------------------
# Target 1: Server PC (Demo Data Server, BC Training, E2C Pretraining, RL Learner)
# ---------------------------------------------------------------------------
FROM base AS learner

RUN python3 -m pip install -e ".[logging,dev]"

CMD ["python3", "scripts/4_run_learner.py", "--config", "configs/piper_default.yaml"]

# ---------------------------------------------------------------------------
# Target 2: Robot PC (InnoMaker V4L2 USB Cameras, SocketCAN AgileX SDKs, Stateless Actor & Teleop)
# ---------------------------------------------------------------------------
FROM base AS actor

RUN apt-get update && apt-get install -y --no-install-recommends \
    can-utils \
    iproute2 \
    v4l-utils \
    usbutils \
    libsm6 \
    libxext6 \
    libxrender1 \
    libxcb1 \
    libx11-6 \
    libx11-xcb1 \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install python-can -e ".[piper,nero]"

CMD ["python3", "scripts/5_run_actor.py", "--config", "configs/piper_default.yaml", "--server-host", "127.0.0.1"]
