#!/usr/bin/env bash
# Single-PC launcher: starts 4_run_learner.py in the background and 5_run_actor.py in the foreground.
# Usage:
#   bash scripts/run_rl_single_pc.sh configs/piper_default.yaml
#   bash scripts/run_rl_single_pc.sh configs/nero_default.yaml
set -euo pipefail

CONFIG="${1:-configs/piper_default.yaml}"
shift || true

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

mkdir -p outputs/logs
LEARNER_LOG="outputs/logs/learner_$(date +%Y%m%d_%H%M%S).log"

echo "[Launcher] Starting Learner in background -> ${LEARNER_LOG}"
python scripts/4_run_learner.py --config "${CONFIG}" "$@" > "${LEARNER_LOG}" 2>&1 &
LEARNER_PID=$!

cleanup() {
    echo "[Launcher] Stopping Learner (PID=${LEARNER_PID})..."
    kill -INT "${LEARNER_PID}" 2>/dev/null || true
    wait "${LEARNER_PID}" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

sleep 2
echo "[Launcher] Starting Actor in foreground (Config: ${CONFIG})..."
python scripts/5_run_actor.py --config "${CONFIG}"
