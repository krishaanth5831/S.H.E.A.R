# Shared settings for the real-rig scripts (teleop.sh, record.sh). Sourced, not run.
# The follower is on the Pi (so101-remote-teleop host, LIVE mode, started by K7 in their own SSH terminal);
# the leader is on this laptop. Pattern copied from B.L.U.S.H harvest/scripts/common.sh + config/hardware.env.

LEROBOT_BIN="${LEROBOT_BIN:-$HOME/miniforge3/envs/lerobot/bin}"     # the `lerobot` env (the plugin is installed there)
export PATH="$LEROBOT_BIN:$PATH"   # --display_data spawns the `rerun` viewer, which lives in that env's bin
PI_HOST="${PI_HOST:-so101-pi.local}"
# ⚠️ by-id only: ttyACM0/1 swap between boots (B.L.U.S.H CLAUDE.md)
LEADER_PORT="${LEADER_PORT:-/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B7B014877-if00}"
LEADER_ID=leader_black          # ⚠️ omitting --*.id writes None.json and silently uses the wrong calibration
FOLLOWER_ID=follower_white
USE_DEGREES=false               # ⚠️ never true: the degrees branch skips range clamping (wrist_roll runaway)
VCODEC=libsvtav1                # ⚠️ h264_nvenc dies on frame 1 on this laptop (B.L.U.S.H)
YOLO_DEVICE="${YOLO_DEVICE:-cpu}"   # 35 ms a frame on the CPU (12-13); the GPU is often busy with B.L.U.S.H training

ROBOT_FLAGS=(
  --robot.type=so101_remote_shear
  --robot.id="$FOLLOWER_ID"
  --robot.host="$PI_HOST"
  --robot.use_degrees="$USE_DEGREES"
  --robot.overlay="${OVERLAY:-yolo}"
  --robot.yolo_device="$YOLO_DEVICE"
)
TELEOP_FLAGS=(
  --teleop.type=so101_leader
  --teleop.port="$LEADER_PORT"
  --teleop.id="$LEADER_ID"
  --teleop.use_degrees="$USE_DEGREES"
)

if [[ ! -e "$LEADER_PORT" ]]; then
  echo "leader not found at $LEADER_PORT: plugged in?" >&2; exit 1
fi
if pgrep -f "rtele.teleop" >/dev/null; then
  echo "rtele.teleop is running: it holds the leader and also commands the Pi. Quit it first (q in its window)." >&2
  exit 1
fi

# The RESCAN button (rig/rescan_button.py): its own small window, closed again when the script ends.
start_rescan_button() {
  if [[ "${OVERLAY:-yolo}" == "yolo" ]]; then
    "$LEROBOT_BIN/python" "$(dirname "${BASH_SOURCE[0]}")/../rescan_button.py" &
    RESCAN_PID=$!
    trap 'kill "$RESCAN_PID" 2>/dev/null || true' EXIT
  fi
}
