#!/usr/bin/env bash
# Activate SocketCAN interface at 1 Mbps for single-arm AgileX PiPER.
# Usage:
#   bash scripts/can_setup.sh             # Defaults to can_follower
#   bash scripts/can_setup.sh can_follower   # Explicit interface name
set -euo pipefail

if [ "$#" -eq 0 ]; then
    CHANNELS=("can_follower")
else
    CHANNELS=("$@")
fi

sudo modprobe gs_usb || true

for IFACE in "${CHANNELS[@]}"; do
    echo "[CAN] Bringing up ${IFACE} at 1000000 bps..."
    sudo ip link set "${IFACE}" down 2>/dev/null || true
    sudo ip link set "${IFACE}" type can bitrate 1000000
    sudo ip link set "${IFACE}" txqueuelen 1000
    sudo ip link set "${IFACE}" up
    ip -details link show "${IFACE}" | head -n 3
done
echo "[CAN] Ready."
