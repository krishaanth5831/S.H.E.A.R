#!/usr/bin/env bash
# train.sh: the basil leaf + cut-point model (YOLO11n-pose) on make_dataset.py's set. Run in the `ripeness` env.
#   vision/train.sh v1               -> vision/runs/basil_v1/weights/best.pt  (any name: synth_v0 -> basil_synth_v0)
#   EPOCHS=150 vision/train.sh v2
# Under the 9 GB cap (CLAUDE.md). DATA= points at another basil.yaml (check_pipeline.py uses that).
set -euo pipefail
VISION="$(cd "$(dirname "$0")" && pwd)"
DATA=${DATA:-$VISION/data/yolo/basil.yaml}
RUNS=$VISION/runs              # ⚠️ absolute: Ultralytics puts a relative project under its stale global runs_dir
BATCH=${BATCH:-16}             # ⚠️ the 6 GB laptop GPU may OOM at 16 (B.L.U.S.H sim/yolo_truss/train.sh)
HSV_H=0.005                    # ⚠️ hue tells green from yellow leaves: keep the hue jitter small (B.L.U.S.H ripeness)
DEVICE=${DEVICE:-}             # empty = GPU if torch sees one, else CPU. ⚠️ DEVICE=cpu while a B.L.U.S.H run holds the GPU
WORKERS=${WORKERS:-8}          # data-loader processes (Ultralytics default 8); 2 when sharing the CPU with a training
MODEL=${MODEL:-$VISION/weights/yolo11n-pose.pt}   # the starting weights: a run's best.pt to fine-tune it
MEM=${MEM:-9G}                 # memory cap; lower it while another job runs (K7 keeps >= 8 GB free)
case "${1:-}" in
  ?*)   # any run name: v1, synth_v0, ...
    systemd-run --user --scope -q -p MemoryMax="$MEM" -p MemorySwapMax=0 \
      yolo pose train model="$MODEL" data="$DATA" imgsz=640 epochs="${EPOCHS:-100}" \
        batch="$BATCH" patience=30 hsv_h=$HSV_H fliplr=0.5 project="$RUNS" name="basil_$1" exist_ok=true workers="$WORKERS" \
        ${DEVICE:+device=$DEVICE} ;;
  *) echo "usage: $0 <version, e.g. v1>"; exit 1 ;;
esac
