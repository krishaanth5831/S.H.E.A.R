#!/usr/bin/env bash
# Teleop the real arm through the Pi with the YOLO cut point drawn into the birdseye (no recording).
#   rig/scripts/teleop.sh            OVERLAY=none rig/scripts/teleop.sh  (raw cameras)
# The window (rerun) shows exactly what record.sh would record. Ctrl-C stops; the Pi then holds the arm.
set -euo pipefail
source "$(dirname "$0")/common.sh"
start_rescan_button
"$LEROBOT_BIN/lerobot-teleoperate" "${ROBOT_FLAGS[@]}" "${TELEOP_FLAGS[@]}" --display_data=true
