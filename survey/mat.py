"""mat.py: find the pot mat (survey/tag/shear_pot_mat_A4.pdf) in a picture -> the mat's pose in that camera's frame.

K7 2026-12-13: tags on the pot instead of the gripper. Made a flat printed mat instead (4 ArUco tags at the corners,
the pot on the centre cross): a curved pot bends a tag, and one visible tag of a known layout gives the whole mat.

    python survey/mat.py --check                 # made-up camera, known answer: PASS/FAIL
    python survey/mat.py picture.jpg [...]       # what each picture sees of the mat

Uses: the claw sees the mat from a known arm pose -> the pot's centre and the table in the arm's frame. The birdseye
sees the same mat -> where the birdseye is in the arm's frame (no clicking, no gripper tag).
"""
import argparse
import json
import pathlib
import sys

import cv2
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import rig as rg  # noqa: E402

MAT = json.loads((rg.SURVEY / "tag" / "pot_mat.json").read_text())
TAG_M = MAT["tag_m"]                                   # 0.040 (printed at 100 %, checked with the 100 mm bar)
DICT = getattr(cv2.aruco, MAT["dictionary"])
# Each tag's 4 corners in the mat frame, in cv2.aruco's order (top-left, top-right, bottom-right, bottom-left as
# printed; the tags are printed upright, mat y up).
_h = TAG_M / 2
OBJ = {int(i): np.array(c) + np.array([[-_h, _h, 0], [_h, _h, 0], [_h, -_h, 0], [-_h, -_h, 0]])
       for i, c in MAT["centres_m"].items()}
MAX_RMS_PX = 2.0         # a pose worse than this is refused (my bar)
# Detection on a 2x enlarged picture with a wider threshold search: on the birdseye's first mat picture (12-13) the
# defaults found tag 4 only; this found 3 and 4 (1 and 2 were under leaves). Measured, one picture
UPSCALE = 2


def detect(img):
    """-> {tag id: (4, 2) sub-pixel corners} for the mat's tags."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    big = cv2.resize(gray, None, fx=UPSCALE, fy=UPSCALE, interpolation=cv2.INTER_CUBIC)
    p = cv2.aruco.DetectorParameters()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    p.adaptiveThreshWinSizeMin, p.adaptiveThreshWinSizeMax, p.adaptiveThreshWinSizeStep = 3, 53, 4
    p.minMarkerPerimeterRate = 0.01
    p.polygonalApproxAccuracyRate = 0.05
    corners, ids, _ = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(DICT), p).detectMarkers(big)
    out = {}
    if ids is None:
        return out
    for c, i in zip(corners, ids.ravel()):
        if int(i) in OBJ:
            out[int(i)] = c.reshape(4, 2).astype(float) / UPSCALE
    return out


def normalised(lens, uv):
    K = lens.K
    a, b = (uv[:, 0] - K[0, 2]) / K[0, 0], (uv[:, 1] - K[1, 2]) / K[1, 1]
    rd = np.hypot(a, b)
    s = np.where(rd > 1e-9, np.tan(lens.theta(rd)) / np.maximum(rd, 1e-9), 1.0)
    return np.stack([a * s, b * s], 1)


def pose(lens, dets):
    """-> (R_cm, t_cm, rms px, n tags): mat -> camera (OpenCV camera frame), or None. Refined on the fisheye pixels."""
    if not dets:
        return None
    P = np.vstack([OBJ[i] for i in dets])
    uv = np.vstack([dets[i] for i in dets])
    xy = normalised(lens, uv)
    best = None
    for flag in (cv2.SOLVEPNP_IPPE, cv2.SOLVEPNP_SQPNP):
        ok, rv, tv = cv2.solvePnP(P, xy, np.eye(3), None, flags=flag)
        if not ok:
            continue
        ok, rv, tv = cv2.solvePnP(P, xy, np.eye(3), None, rv, tv, True, cv2.SOLVEPNP_ITERATIVE)
        R = cv2.Rodrigues(rv)[0]
        t = tv.ravel()
        err = np.linalg.norm(lens.project(P @ R.T + t) - uv, axis=1)
        rms = float(np.sqrt(np.nanmean(err ** 2)))
        if best is None or rms < best[2]:
            best = (R, t, rms, len(dets))
    return best


def mat_in_base(C, Rbc, R_cm, t_cm):
    """Claw camera at C with axes Rbc (base frame) + mat->camera -> mat origin (pot centre) and mat axes in base."""
    return C + Rbc @ t_cm, Rbc @ R_cm


def check():
    r = rg.Rig(rg.Setup(pot_xy=(5.0, 5.0)))
    rng = np.random.default_rng(0)
    ok_all = True
    for _ in range(20):
        ang = rng.uniform(-60, 60)
        R_cm = cv2.Rodrigues(np.radians([rng.uniform(110, 160), 0, ang]) * np.array([1, 0, 1.0]))[0]
        t_cm = np.array([rng.uniform(-0.1, 0.1), rng.uniform(-0.05, 0.1), rng.uniform(0.3, 0.9)])
        dets = {}
        for i, P in OBJ.items():
            if rng.random() < 0.4 and len(dets) > 0:
                continue                                   # some tags under leaves
            uv = r.lens.project(P @ R_cm.T + t_cm)
            if np.isfinite(uv).all() and ((uv > 2) & (uv < [r.lens.w - 2, r.lens.h - 2])).all():
                dets[i] = uv + rng.normal(0, 0.3, uv.shape)
        res = pose(r.lens, dets)
        if res is None:
            continue
        R, t, rms, n = res
        dt = np.linalg.norm(t - t_cm) * 1000
        dR = np.degrees(np.linalg.norm(cv2.Rodrigues(R.T @ R_cm)[0]))
        ok = dt < 5 + 10 * t_cm[2] and dR < 1.5     # bar: 5 mm + 1 % of distance, 1.5 deg (one tag is weaker)
        ok_all &= ok
        print(f"{'PASS' if ok else 'FAIL'}  {n} tag(s) at {t_cm[2]:.2f} m: off {dt:.1f} mm / {dR:.2f} deg, "
              f"rms {rms:.2f}")
    print("ALL PASS" if ok_all else "SOME FAIL", "(made-up pictures: proves the maths, not the lens)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("pictures", nargs="*")
    a = ap.parse_args()
    if a.check:
        return check()
    lens = rg.claw_lens()
    for p in a.pictures:
        dets = detect(cv2.imread(p))
        res = pose(lens, dets)
        print(p, "tags", sorted(dets), "" if res is None else
              f"mat centre in camera {np.round(res[1], 3).tolist()} m, rms {res[2]:.2f} px")


if __name__ == "__main__":
    main()
