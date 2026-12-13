"""check_pipeline.py: the whole basil chain on DRAWN pictures, where every cut point is known. PASS/FAIL.

    python vision/check_pipeline.py                 # draw -> make_dataset -> train -> score on held-out session
    python vision/check_pipeline.py --windowed      # then show held-out pictures with the model's green boxes

A PIPELINE check, not a basil model: the pictures are flat drawings (stems, opposite leaf pairs on short
petioles, plain backgrounds). It proves the label format, the session split, the pose training, the keypoint
order and the drawing agree end to end. It says nothing about real photos.

PASS when, on the held-out session, >= RECALL_BAR of the visible true cut points have a predicted cut point
within MATCH_PX, and >= PRECISION_BAR of the predicted ones sit within MATCH_PX of a true one.
"""
import argparse
import os
import pathlib
import subprocess
import sys

import cv2
import numpy as np
from basil import VISION, H, W, write_rows
from make_dataset import build

OUT = pathlib.Path(os.environ.get("TMPDIR", "/tmp")) / "shear_basil_check"
N_TRAIN, N_VAL = 240, 60       # pictures per session (design choice: enough for a drawn task)
EPOCHS = 40                    # design choice; the drawn task converges well before
MATCH_PX = 8                   # px; about a third of the green box (basil.CUT_BOX_PX 24)
RECALL_BAR = PRECISION_BAR = 0.8   # design choice for a drawn, uncluttered task
ALONG_PX = 15                  # keypoint 1 this far along the petiole: a stand-in for this check only (the real
                               # labels and synth.py put it where the petiole meets the blade)


def draw_scene(rng):
    """One picture + its rows. Returns (img, rows) in basil.read_rows form."""
    bg = rng.integers(40, 220, 3)
    img = np.full((H, W, 3), bg, np.uint8)
    img = cv2.add(img, rng.integers(0, 25, (H, W, 3), dtype=np.uint8))       # sensor-ish noise
    owner = np.full((H, W), -1, np.int32)                                    # which object painted each pixel
    rows, objs = [], []
    for _ in range(rng.integers(1, 3)):                                      # 1-2 stems
        sx, sw = int(rng.integers(140, W - 140)), int(rng.integers(5, 9))
        y_top, y_bot = int(rng.integers(20, 120)), H
        stem_col = tuple(int(v) for v in rng.integers([30, 90, 30], [70, 140, 70]))
        cv2.line(img, (sx, y_top), (sx, y_bot), stem_col, sw)
        cv2.line(owner, (sx, y_top), (sx, y_bot), -2, sw)                    # -2 = a stem
        y = y_bot - int(rng.integers(40, 80))
        while y > y_top + 30:
            for side in (-1, 1):                                             # basil: opposite leaf pairs
                if rng.random() < 0.15:
                    continue                                                 # a leaf already removed
                ang = np.deg2rad(rng.uniform(-60, 10))                       # petiole angle above horizontal
                d = np.array([side * np.cos(ang), np.sin(ang)])
                cut = np.array([sx + side * sw / 2, y], float)               # on the stem surface
                pet_len = rng.uniform(18, 35)
                end = cut + d * pet_len
                blade_len, blade_w = rng.uniform(35, 70), rng.uniform(18, 32)
                centre = end + d * blade_len / 2
                yellow = rng.random() < 0.2
                col = (tuple(int(v) for v in rng.integers([20, 160, 190], [60, 210, 240])) if yellow else
                       tuple(int(v) for v in rng.integers([20, 110, 20], [70, 190, 80])))
                k = len(objs)
                angle = np.degrees(np.arctan2(d[1], d[0]))
                for canvas, c in ((img, col), (owner, k)):
                    cv2.line(canvas, tuple(cut.astype(int)), tuple(end.astype(int)), c, 3)
                    cv2.ellipse(canvas, tuple(centre.astype(int)), (int(blade_len / 2), int(blade_w / 2)),
                                angle, 0, 360, c, -1)
                pts = np.array([cut, end, centre + d * blade_len / 2,
                                centre + np.array([-d[1], d[0]]) * blade_w / 2,
                                centre - np.array([-d[1], d[0]]) * blade_w / 2])
                objs.append((1 if yellow else 0, pts, cut, cut + d * ALONG_PX))
            y -= int(rng.integers(45, 75))
    for k, (c, pts, cut, along) in enumerate(objs):
        x0, y0 = pts.min(0)
        x1, y1 = pts.max(0)
        if x1 < 0 or y1 < 0 or x0 > W or y0 > H:
            continue
        kp = []
        for p in (cut, along):
            xi, yi = int(round(p[0])), int(round(p[1]))
            inside = 0 <= xi < W and 0 <= yi < H
            seen = inside and owner[yi, xi] in (k, -2)                       # not painted over by a later leaf
            kp.append((p[0], p[1], 2 if seen else (1 if inside else 0)))
        rows.append((c, (x0, y0, x1, y1), kp))
    return img, rows


def make(out, seed=0):
    rng = np.random.default_rng(seed)
    for session, n in (("s_check_a", N_TRAIN), ("s_check_b", N_VAL)):
        for i in range(n):
            img, rows = draw_scene(rng)
            p = out / "images" / session / f"{i:04d}.jpg"
            p.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(p), img)
            write_rows(out / "labels" / session / f"{i:04d}.txt", rows)


def score(weights, out):
    from basil import predict_rows, read_rows
    from ultralytics import YOLO
    model = YOLO(str(weights))
    tp_t = n_t = tp_p = n_p = 0
    errs = []
    for img_p in sorted((out / "images" / "s_check_b").glob("*.jpg")):
        truth = [kp[0][:2] for _, _, kp in read_rows(out / "labels" / "s_check_b" / (img_p.stem + ".txt"))
                 if kp[0][2] == 2]
        pred = [kp[0][:2] for _, _, kp in predict_rows(model.predict(str(img_p), conf=0.4, verbose=False)[0])[0]
                if kp[0][2]]
        T, P = np.array(truth).reshape(-1, 2), np.array(pred).reshape(-1, 2)
        if len(T) and len(P):
            dist = np.linalg.norm(T[:, None] - P[None], axis=2)
            tp_t += int((dist.min(1) <= MATCH_PX).sum())
            tp_p += int((dist.min(0) <= MATCH_PX).sum())
            errs += list(dist.min(1)[dist.min(1) <= MATCH_PX])
        n_t, n_p = n_t + len(T), n_p + len(P)
    return tp_t / max(n_t, 1), tp_p / max(n_p, 1), float(np.median(errs)) if errs else float("nan"), n_t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windowed", action="store_true")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    a = ap.parse_args()
    make(OUT)
    yaml = build(OUT, OUT / "yolo")
    env = dict(os.environ, DATA=str(yaml), EPOCHS=str(a.epochs))
    subprocess.run([str(VISION / "train.sh"), "vcheck"], env=env, check=True)
    weights = VISION / "runs" / "basil_vcheck" / "weights" / "best.pt"
    recall, precision, med, n = score(weights, OUT)
    ok = recall >= RECALL_BAR and precision >= PRECISION_BAR
    print(f"held-out drawn session: {n} visible cut points, recall {recall:.2f}, precision {precision:.2f}, "
          f"median error {med:.1f} px (match <= {MATCH_PX} px)")
    print("PASS" if ok else "FAIL")
    if a.windowed:
        subprocess.run([sys.executable, str(VISION / "live.py"), str(weights),
                        "--images", str(OUT / "images" / "s_check_b")])
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
