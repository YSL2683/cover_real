#!/usr/bin/env bash
# Activate SocketCAN interface(s) at 1 Mbps for AgileX PiPER or Nero arms.
# Usage:
#   bash scripts/can_setup.sh can_slave                 # Single PiPER follower
#   bash scripts/can_setup.sh can_master can_slave      # PiPER leader + follower teleop
#   bash scripts/can_setup.sh can_left                  # Single Nero arm
set -euo pipefail

if [ "$#" -eq 0 ]; then
    CHANNELS=("can_slave")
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
