"""plant_from_look.py: where the plant stands and how big it is, from look.py's claw pictures -> survey/setup.json.

    python survey/plant_from_look.py survey/runs/look_<time>              # fit + PASS/FAIL, writes setup.json
    python survey/plant_from_look.py survey/runs/look_<time> --windowed   # each picture with the fitted outline

K7 2026-12-13: no measuring by hand; use what the cameras see. Each look picture was taken from a known camera pose
(the measured joints through the arm model), so a cylinder of canopy (centre x, y, radius, bottom, top in the arm's
base frame) can be drawn into every picture. The fit is the cylinder whose outline best matches the green in all of
them at once (shape from silhouettes, a grid search). The jaw hides the bottom of every picture: those pixels count
neither way.

Then, because the claw's mount and lens are the sim's guesses (rig.py), the keep-out is made BIGGER than the fit:
+PAD_R_M on the radius, +PAD_TOP_M on top. The pot stands under the canopy from the table up to the canopy's bottom.
PASS/FAIL: the fit must cover most of the green it explains (recall) and not much else (precision), in every view.
"""
import argparse
import itertools
import json
import pathlib
import sys

import cv2
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import rig as rg  # noqa: E402

SCALE = 0.125            # fit on 80 x 60 masks (speed)
PAD_R_M = 0.03           # keep-out radius = fit + 3 cm (the claw pose and lens are guesses). Design choice
PAD_TOP_M = 0.04         # keep-out top = fit + 4 cm. Design choice
MIN_RECALL, MIN_PRECISION = 0.6, 0.5     # my bars for "the cylinder explains the green", per view
JAW_S_MAX, JAW_V_MIN = 60, 120           # the cream jaw: low saturation, bright (in the bottom half). Guess
# Plant = excess green 2G - R - B > EXG_MIN. Picked by eye on look_20261213_185346/look_02.jpg (4 / 8 / 12 tried):
# HSV green missed the dark, dull leaves under the room light; ExG > 8 covers the leaves and little of the table.
EXG_MIN = 8


def masks(img, scale=1.0):
    """Full-size masks first (an opening at 1/8 size wiped the leaves out: 1.8 % green left), then shrunk."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    b, g, r = (img[..., k].astype(np.int32) for k in range(3))
    green = ((2 * g - r - b) > EXG_MIN).astype(np.uint8)
    green = cv2.morphologyEx(green, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    green = cv2.morphologyEx(green, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    jaw = (hsv[..., 1] < JAW_S_MAX) & (hsv[..., 2] > JAW_V_MIN)
    jaw[: img.shape[0] // 2] = False
    jaw = cv2.dilate(jaw.astype(np.uint8), np.ones((15, 15), np.uint8))
    if scale != 1.0:
        size = (int(img.shape[1] * scale), int(img.shape[0] * scale))
        green = cv2.resize(green.astype(np.float32), size, interpolation=cv2.INTER_AREA) > 0.3
        jaw = cv2.resize(jaw.astype(np.float32), size, interpolation=cv2.INTER_AREA) > 0.3
        return green, jaw
    return green > 0, jaw > 0


def cylinder_pts(x, y, rad, z0, z1, n=24):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.stack([x + rad * np.cos(a), y + rad * np.sin(a)], 1)
    return np.vstack([np.column_stack([ring, np.full(n, z)]) for z in (z0, (z0 + z1) / 2, z1)])


def silhouette(r, q, pts, shape, scale):
    uv = r.project(q, pts)
    ok = np.isfinite(uv).all(1)
    m = np.zeros(shape, np.uint8)
    if ok.sum() >= 3:
        hull = cv2.convexHull((uv[ok] * scale).astype(np.float32)).astype(np.int32)
        cv2.fillConvexPoly(m, hull, 1)
    return m > 0


def fit(r, views, grid):
    best = None
    for x, y, rad, z0, z1 in grid:
        if z1 <= z0 + 0.04:
            continue
        pts = cylinder_pts(x, y, rad, z0, z1)
        inter = union = 0
        for v in views:
            s = silhouette(r, v["q"], pts, v["g"].shape, SCALE)
            valid = ~v["jaw"]
            inter += (s & v["g"] & valid).sum()
            union += ((s | v["g"]) & valid).sum()
        iou = inter / max(union, 1)
        if best is None or iou > best[0]:
            best = (iou, (x, y, rad, z0, z1))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", type=pathlib.Path, nargs="+", help="look and/or survey run folders (views.json)")
    ap.add_argument("--windowed", action="store_true")
    a = ap.parse_args()
    r = rg.Rig(rg.Setup(pot_xy=(5.0, 5.0)))
    views = []
    for run in a.runs:
        for v in json.loads((run / "views.json").read_text())["views"]:
            if not v.get("image"):
                continue
            img = cv2.imread(str(run / v["image"]))
            g, jaw = masks(img, SCALE)
            print(f"{run.name}/{v['image']}: green {g.mean():.1%}, jaw {jaw.mean():.1%}")
            views.append(dict(q=np.array(v["q_rad"]), g=g, jaw=jaw, img=img, name=f"{run.name}/{v['image']}"))
    coarse = itertools.product(np.arange(0.15, 0.60, 0.03), np.arange(-0.30, 0.21, 0.03), np.arange(0.05, 0.22, 0.03),
                               np.arange(0.0, 0.25, 0.04), np.arange(0.12, 0.50, 0.04))
    iou, (x, y, rad, z0, z1) = fit(r, views, coarse)
    print(f"coarse: IoU {iou:.2f} at x {x:.2f} y {y:.2f} r {rad:.2f} z {z0:.2f}-{z1:.2f}")
    fine = itertools.product(np.arange(x - 0.03, x + 0.031, 0.01), np.arange(y - 0.03, y + 0.031, 0.01),
                             np.arange(max(rad - 0.03, 0.03), rad + 0.031, 0.01),
                             np.arange(max(z0 - 0.04, 0), z0 + 0.041, 0.02), np.arange(z1 - 0.04, z1 + 0.041, 0.02))
    iou, (x, y, rad, z0, z1) = fit(r, views, fine)
    print(f"fit: canopy centre ({x:.3f}, {y:.3f}) m from the base, radius {rad:.3f} m, from z {z0:.3f} to {z1:.3f} m;"
          f" IoU {iou:.2f}")
    ok_all = True
    pts = cylinder_pts(x, y, rad, z0, z1)
    for v in views:
        s = silhouette(r, v["q"], pts, v["g"].shape, SCALE)
        valid = ~v["jaw"]
        tp = (s & v["g"] & valid).sum()
        rec_, prec = tp / max((v["g"] & valid).sum(), 1), tp / max((s & valid).sum(), 1)
        ok = rec_ >= MIN_RECALL and prec >= MIN_PRECISION
        ok_all &= ok
        print(f"{'PASS' if ok else 'FAIL'}  {v['name']}: the outline covers {rec_:.0%} of the green (>= "
              f"{MIN_RECALL:.0%}), {prec:.0%} of it is green (>= {MIN_PRECISION:.0%})")
    soil = max(z0, 0.03)
    s = rg.Setup(pot_xy=(round(float(x), 3), round(float(y), 3)), table_z=0.0, pot_h=round(float(soil), 3),
                 pot_r=round(float(min(0.07, rad)), 3), plant_h=round(float(z1 - soil + PAD_TOP_M), 3),
                 plant_r=round(float(rad + PAD_R_M), 3))
    if ok_all:
        s.save()
        print(f"ALL PASS: keep-out {s} -> {rg.SETUP_FILE}")
    else:
        print(f"SOME FAIL: nothing written (would have been {s})")
    if a.windowed:
        for v in views:
            img = v["img"].copy()
            uv = r.project(v["q"], cylinder_pts(x, y, rad, z0, z1, 48))
            ok = np.isfinite(uv).all(1)
            if ok.sum() >= 3:
                cv2.polylines(img, [cv2.convexHull(uv[ok].astype(np.float32)).astype(np.int32)], True, (0, 255, 255), 2)
            cv2.imshow("fitted canopy (yellow) - any key", img)
            if cv2.waitKey(0) & 0xFF == ord("q"):
                break
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
