"""check_lock.py: PASS/FAIL for cut_lock.py, the one-cut-point lock.

A real photo of the basil (data/lock_test/, the rig camera, 2026-12-13) is moved by known amounts, as if
the camera moved; the true spot of the cut point is then known exactly in every frame.

    python vision/check_lock.py              # prints PASS/FAIL per case
    python vision/check_lock.py --windowed   # also shows the camera-move case: BLUE = truth, GREEN = lock
Run in the `ripeness` env (no model needed).
"""
import argparse
import math
import pathlib

import cv2
import numpy as np
from basil import H, W
from cut_lock import CutLock

HERE = pathlib.Path(__file__).resolve().parent
PHOTO = HERE / "data/lock_test/plant_20261213.jpg"
NOISE = 3.0          # camera noise per frame, grey levels (sd). Guess for a USB webcam, unverified
STILL_PX = 0.5       # still camera: the point may wander at most this much (no visible flicker). My bar
MOVE_PX = 3.0        # moving camera: at most this far from the true spot (the cut box is 24 px). My bar
rng = np.random.default_rng(0)


def row(x, y, c, jx=None, jy=None):
    kp = [(x, y, 2), (jx or x + 20, jy or y - 20, 2 if jx is not None else 0)]
    return (0, (x - 30, y - 30, x + 30, y + 30), kp), c


def feed(lock, rows):
    return lock.update(np.zeros((H, W), np.uint8), [r for r, _ in rows], [c for _, c in rows])


def noisy(img):
    return np.clip(img + rng.normal(0, NOISE, img.shape), 0, 255).astype(np.uint8)


def moved(img, tx, ty, deg, s):
    m = cv2.getRotationMatrix2D((W / 2, H / 2), deg, s)
    m[:, 2] += (tx, ty)
    return cv2.warpAffine(img, m, (W, H), borderMode=cv2.BORDER_REFLECT), m


def path(k, n):
    """A smooth camera wander: shift up to 60 / 35 px, turn up to 8 deg, zoom 0.9-1.1."""
    t = 2 * math.pi * k / n
    return 60 * math.sin(t), 35 * math.sin(2 * t), 8 * math.sin(t + 1), 1 + 0.1 * math.sin(3 * t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windowed", action="store_true")
    a = ap.parse_args()
    base = cv2.cvtColor(cv2.resize(cv2.imread(str(PHOTO)), (W, H)), cv2.COLOR_BGR2GRAY).astype(np.float32)
    # the cut point for the camera cases: a real petiole/leaf corner near where the model locked (380, 110)
    c = cv2.goodFeaturesToTrack(base.astype(np.uint8), 200, 0.05, 10).reshape(-1, 2)
    cut = c[np.argmin(np.linalg.norm(c - (380, 110), axis=1))]
    results = []

    def check(name, ok, detail):
        results.append(ok)
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")

    # 1. the threshold: 0.64 does not lock, 0.65 does, the most confident of several wins
    lk = CutLock()
    feed(lk, [row(100, 100, 0.64), row(200, 100, 0.50)])
    a1 = lk.locked
    feed(lk, [row(100, 100, 0.66), row(300, 200, 0.80), row(200, 100, 0.65)])
    check("locks only at >= 0.65, picks the most confident",
          not a1 and lk.locked and tuple(lk.cut) == (300, 200), f"0.64 locked={a1}, then cut={lk.cut.tolist()}")

    # 2. after the lock: no more model, new cut points are ignored
    before = lk.cut.copy()
    feed(lk, [row(50, 50, 0.99)])
    check("no new cut points after the lock", not lk.needs_model and np.allclose(lk.cut, before),
          f"needs_model={lk.needs_model}, cut still {lk.cut.tolist()}")

    # 3. a cut point without a seen cut keypoint never locks
    lk2 = CutLock()
    (cl, box, kp), cf = row(100, 100, 0.9)
    lk2.update(np.zeros((H, W), np.uint8), [(cl, box, [(100, 100, 0), kp[1]])], [cf])
    check("an unseen cut keypoint does not lock", not lk2.locked, f"locked={lk2.locked}")

    # 4. still camera, only sensor noise, 150 frames: no flicker
    lk = CutLock()
    lk.update(noisy(base), [row(*cut, 0.7)[0]], [0.7])
    trace = []
    for _ in range(150):
        lk.update(noisy(base))
        trace.append(lk.cut.copy())
    wander = np.abs(np.array(trace) - cut).max()
    check("still camera: the point does not flicker", wander <= STILL_PX and not lk.held,
          f"max wander {wander:.2f} px over 150 frames (bar {STILL_PX})")

    # 5. moving camera, 180 frames of smooth wander: stays on the same spot of the plant
    lk = CutLock()
    lk.update(noisy(base), [row(*cut, 0.7)[0]], [0.7])
    errs, frames = [], []
    for k in range(1, 181):
        img, m = moved(base, *path(k, 180))
        truth = m[:, :2] @ cut + m[:, 2]
        lk.update(noisy(img))
        errs.append(np.linalg.norm(lk.cut - truth))
        frames.append((noisy(img), truth, lk.cut.copy(), lk.held))
    errs = np.array(errs)
    check("moving camera: the point stays on the plant spot", errs.max() <= MOVE_PX and not lk.held,
          f"error mean {errs.mean():.2f} / max {errs.max():.2f} px (bar {MOVE_PX}), "
          f"camera moved up to 60 px, 8 deg, zoom 0.9-1.1")

    # 6. a sudden 40 px jump in one frame
    lk = CutLock()
    lk.update(noisy(base), [row(*cut, 0.7)[0]], [0.7])
    img, m = moved(base, 40, -25, 3, 1.0)
    lk.update(noisy(img))
    e = np.linalg.norm(lk.cut - (m[:, :2] @ cut + m[:, 2]))
    check("sudden 40 px camera jump", e <= MOVE_PX, f"error {e:.2f} px")

    # 7. the view goes black for 10 frames: the point is HELD, it does not jump or vanish
    held_at = lk.cut.copy()
    for _ in range(10):
        lk.update(np.zeros((H, W), np.uint8))
    check("blank view: point held where it was", lk.locked and lk.held and np.allclose(lk.cut, held_at),
          f"locked={lk.locked} held={lk.held} moved {np.linalg.norm(lk.cut - held_at):.2f} px")

    # 8. release: back to searching
    lk.release()
    check("release (key r) starts the search again", not lk.locked and lk.needs_model, f"locked={lk.locked}")

    print(f"\n{'ALL PASS' if all(results) else 'SOME FAIL'}  ({sum(results)}/{len(results)})")

    if a.windowed:
        for img, truth, got, held in frames:
            v = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            cv2.drawMarker(v, tuple(int(round(x)) for x in truth), (255, 0, 0), cv2.MARKER_TILTED_CROSS, 22, 2)
            x, y = (int(round(q)) for q in got)
            cv2.rectangle(v, (x - 16, y - 16), (x + 16, y + 16), (0, 165, 255) if held else (0, 255, 0), 2)
            cv2.putText(v, "BLUE x = true spot, GREEN box = lock  (q = quit)", (10, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            cv2.imshow("check_lock: camera moving", v)
            if cv2.waitKey(40) & 0xFF == ord("q"):
                break
        cv2.destroyAllWindows()
    raise SystemExit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
