"""Shared bits of the real-rig basil vision (K7, 2026-12-09: SHEAR moves to the real rig with a supermarket basil).

Label rows follow sim/labels.py (YOLO-pose): "cls cx cy w h  x0 y0 v0  x1 y1 v1", all normalised to the frame.
- box: the leaf (blade + petiole)
- keypoint 0: the CUT POINT, where the petiole meets the stem surface (the flush cut)
- keypoint 1: where the petiole meets the leaf BLADE (a point you can see and click), so the two give the
  petiole's direction in the picture; sim/cutpose.py needs only that direction (K7's labels, 2026-12-10)
Visibility v: 2 = seen, 1 = in frame but hidden, 0 = not labelled.

⚠️ A cut point here is a PIXEL. The arm needs a 3D point: that takes a calibrated camera plus a second view
(birdseye + claw) or a pot at a fixed, measured spot. Not built yet.
"""
import pathlib

import cv2

VISION = pathlib.Path(__file__).resolve().parent
DATA = VISION / "data"             # images/<session>/*.jpg, labels/<session>/*.txt, labels_pre/..., yolo/ (built)
RUNS = VISION / "runs"             # ⚠️ absolute: Ultralytics puts a relative project under its stale global runs_dir
BASE_WEIGHTS = VISION / "weights" / "yolo11n-pose.pt"   # Ultralytics release v8.4.0, sha256 869e83fc... (2026-12-09)

CLASSES = ("leaf_green", "leaf_yellow")   # names as sim/labels.py; basil has no trusses (K7 may add stem/scar)
KPT_SHAPE = (2, 3)
FLIP_IDX = (0, 1)                  # a mirrored leaf keeps its cut point as keypoint 0: nothing swaps
W, H = 640, 480                    # camera frames, as the B.L.U.S.H rig (harvest/README.md); unverified for SHEAR

GREEN = (0, 255, 0)                # the cut point's box (K7: "green boxes around cut points")
CUT_BOX_PX = 24                    # side of that box in px (design choice: visible, ~the jaw tip's width at 0.4 m)
LEAF_COLOURS = {0: (255, 200, 0), 1: (0, 220, 255)}   # BGR: green leaf = cyan-blue box, yellow leaf = yellow box


def read_rows(path, w=W, h=H):
    """A label file -> [(cls, (x0, y0, x1, y1) px, [(x, y, v), (x, y, v)] px)]."""
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text().split("\n"):
        p = line.split()
        if len(p) != 11:
            continue
        c, cx, cy, bw, bh = int(p[0]), *map(float, p[1:5])
        box = ((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h)
        kp = [(float(p[5 + 3 * i]) * w, float(p[6 + 3 * i]) * h, int(float(p[7 + 3 * i]))) for i in range(2)]
        rows.append((c, box, kp))
    return rows


def write_rows(path, rows, w=W, h=H):
    out = []
    for c, (x0, y0, x1, y1), kp in rows:
        x0, x1 = sorted((max(0, x0), min(w, x1)))
        y0, y1 = sorted((max(0, y0), min(h, y1)))
        s = f"{c} {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}"
        for x, y, v in kp:
            s += f" {x / w:.6f} {y / h:.6f} {v}" if v else " 0 0 0"
        out.append(s)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out) + ("\n" if out else ""))


def draw(img, rows, conf=None):
    """Leaf box (thin), the petiole line, and a GREEN box around each cut point."""
    for i, (c, (x0, y0, x1, y1), kp) in enumerate(rows):
        col = LEAF_COLOURS.get(c, (200, 200, 200))
        cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), col, 1)
        tag = CLASSES[c] if c < len(CLASSES) else str(c)
        if conf is not None:
            tag += f" {conf[i]:.2f}"
        cv2.putText(img, tag, (int(x0), int(y0) - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1)
        (ax, ay, av), (bx, by, bv) = kp
        if av and bv:
            cv2.line(img, (int(ax), int(ay)), (int(bx), int(by)), GREEN, 1)
        if av:
            r = CUT_BOX_PX // 2
            cv2.rectangle(img, (int(ax) - r, int(ay) - r), (int(ax) + r, int(ay) + r), GREEN, 2)
    return img


def predict_rows(result, kpt_conf=0.5):
    """An Ultralytics pose result -> (rows, confidences) in read_rows' form."""
    rows, conf = [], []
    if result.boxes is None or len(result.boxes) == 0:
        return rows, conf
    boxes = result.boxes.xyxy.cpu().numpy()
    cls = result.boxes.cls.cpu().numpy().astype(int)
    kxy = result.keypoints.xy.cpu().numpy()
    kc = result.keypoints.conf.cpu().numpy() if result.keypoints.conf is not None else None
    for i in range(len(boxes)):
        kp = [(float(kxy[i, j, 0]), float(kxy[i, j, 1]), 2 if kc is None or kc[i, j] >= kpt_conf else 0)
              for j in range(2)]
        rows.append((int(cls[i]), tuple(map(float, boxes[i])), kp))
        conf.append(float(result.boxes.conf[i]))
    return rows, conf
