#!/usr/bin/env bash
# Record teleop episodes on the real arm, the YOLO cut point drawn into the birdseye frames (what gets recorded).
#   rig/scripts/record.sh               a new session
#   rig/scripts/record.sh --resume      add episodes to the same dataset
# Keys (lerobot-record): -> ends the episode early, <- re-records it, Esc stops the session.
# Each episode: start with the arm folded at rest (that releases the old lock; the next cut point >= 0.65 locks),
# cut at the green box, fold back to rest during the reset time.
# Flags copied from B.L.U.S.H harvest/scripts/record.sh.
set -euo pipefail
source "$(dirname "$0")/common.sh"

DATASET="${DATASET:-krish5831/shear_real_teleop_v1}"   # <module>_<world>_<source>_v<N> (the HF naming rule)
# ⚠️ my placeholder wording, not K7's: change it with TASK="..." before the first session (it goes into every frame)
TASK="${TASK:-Cut the basil petiole at the green box}"
EPISODE_S="${EPISODE_S:-30}"          # copied from B.L.U.S.H harvest.env; unverified for basil
RESET_S="${RESET_S:-40}"              # copied from B.L.U.S.H harvest.env
SESSION_EPISODES="${SESSION_EPISODES:-25}"   # copied from B.L.U.S.H harvest.env

EXTRA=()
[[ "${1:-}" == "--resume" ]] && EXTRA+=(--resume=true)
start_rescan_button
"$LEROBOT_BIN/lerobot-record" "${ROBOT_FLAGS[@]}" "${TELEOP_FLAGS[@]}" \
  --dataset.repo_id="$DATASET" \
  --dataset.no_stamp=true \
  --dataset.single_task="$TASK" \
  --dataset.num_episodes="$SESSION_EPISODES" \
  --dataset.episode_time_s="$EPISODE_S" \
  --dataset.reset_time_s="$RESET_S" \
  --dataset.rgb_encoder.vcodec="$VCODEC" \
  --dataset.streaming_encoding=true \
  --dataset.encoder_threads=2 \
  --dataset.push_to_hub=false \
  --display_data=true \
  "${EXTRA[@]}"
