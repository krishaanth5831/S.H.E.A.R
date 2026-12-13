"""yolo_worker.py: runs the basil cut-point YOLO (vision/basil.py, YOLO11n-pose) for the real-rig recorder.

The recorder runs in the `lerobot` env, which has no ultralytics. yolo_client.py starts this script with the ripeness
env's python and talks to it over pipes. Not meant to be run by hand.

  python yolo_worker.py <weights> <conf floor> <frames file> <device>

Copied from B.L.U.S.H sim/yolo_worker.py (commit 5c84f8a), changed to return the pose model's rows (leaf class, box,
cut point + petiole-blade joint keypoints) instead of plain boxes. Protocol, one request at a time:
  in (pipe):  4 bytes n (little-endian uint32), then n x 8 bytes (height, width as uint32);
              the n RGB frames sit back to back at the start of the frames file (/dev/shm, made by the client)
  out (pipe): 4 bytes (length, uint32) + JSON: per frame {"rows": [[cls, [x0,y0,x1,y1], [[x,y,v],[x,y,v]]], ...],
              "conf": [...]}
The first message out is {"ready": true, "names": {...}} once the weights are loaded.
"""
import json
import os
import pathlib
import struct
import sys

PROTO = os.fdopen(os.dup(1), "wb")   # the pipe back to the client
os.dup2(2, 1)                        # ⚠️ anything ultralytics prints goes to stderr, not into the protocol

import numpy as np  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "vision"))


def send(obj):
    b = json.dumps(obj).encode()
    PROTO.write(struct.pack("<I", len(b)) + b)
    PROTO.flush()


def read_exact(n):
    buf = sys.stdin.buffer.read(n)
    return buf if buf is not None and len(buf) == n else None


def main():
    weights, conf, frames_path, device = sys.argv[1], float(sys.argv[2]), sys.argv[3], sys.argv[4]
    from basil import predict_rows
    from ultralytics import YOLO
    model = YOLO(weights)
    shared = np.memmap(frames_path, dtype=np.uint8, mode="r")
    send({"ready": True, "names": model.names})
    while True:
        head = read_exact(4)
        if head is None:
            return
        (n,) = struct.unpack("<I", head)
        sizes = [struct.unpack("<II", read_exact(8)) for _ in range(n)]
        frames, at = [], 0
        for h, w in sizes:
            rgb = shared[at:at + h * w * 3].reshape(h, w, 3)
            at += h * w * 3
            frames.append(np.ascontiguousarray(rgb[..., ::-1]))      # ultralytics takes numpy frames as BGR
        # ⚠️ save=False: the global ultralytics settings point runs_dir at a stale folder.
        results = model.predict(frames, conf=conf, verbose=False, save=False, device=device)
        out = []
        for r in results:
            rows, cf = predict_rows(r)
            out.append({"rows": [[c, list(box), [list(k) for k in kp]] for c, box, kp in rows], "conf": cf})
        send(out)


if __name__ == "__main__":
    main()
