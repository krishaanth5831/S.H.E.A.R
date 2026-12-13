"""carve.py: where the plant is and how big, from claw pictures taken at known arm poses (space carving).

    python survey/carve.py survey/runs/look_<time> [survey/runs/<time> ...]             # -> keep-out, PASS/FAIL
    python survey/carve.py survey/runs/look_<time> --windowed                          # each picture with the result

Replaces plant_from_look.py's cylinder fit (2026-12-13): that fit put the top of the real plant at 0.10 m while leaf
pixels in the same pictures lie on rays that pass the plant's axis at 0.21-0.23 m (so the top is at least that):
an outline fit can trade height for width, and its error was in the unsafe direction.

Space carving (Kutulakos & Seitz 2000, "A theory of shape by space carving"): fill the space in front of the arm with
VOX_M cubes. A cube is removed when at least CARVE_MIN pictures show background where it would appear (no plant on
that whole ray in front of the background). What is left always contains the real plant, as long as the green mask
doesn't miss leaves: so the mask is grown by GROW_PX first, and one picture alone never removes a cube.
Kept = not removed AND seen green in at least one picture. The keep-out is the cylinder around the biggest connected
lump of kept cubes (the paper tomatoes on the table are green too: they form their own lumps), padded by PAD_M.
"""
import argparse
import json
import pathlib
import sys

import cv2
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import rig as rg  # noqa: E402

VOX_M = 0.01             # cube size (design choice: the planner's margin is 3 cm)
BOX = ((0.08, 0.60), (-0.40, 0.40), (0.0, 0.45))    # the space searched (m, base frame): in front of the base, the
                                                    # table up to 45 cm (design choice: the rig's table, unmeasured)
EXG_MIN = 8              # plant = 2G - R - B > 8 (picked by eye on look_20261213_185346; HSV missed the dark leaves)
GROW_PX = 12             # the plant mask grown by this before carving: a leaf the mask misses must not carve (guess)
CARVE_MIN = 2            # pictures that must show background before a cube is removed (design choice)
EDGE_PX = 4              # ignore the picture's border
JAW_S_MAX, JAW_V_MIN = 60, 120   # the cream jaw: low saturation, bright, lower half (guess; checked by eye 12-13)
PAD_M = 0.03             # keep-out = the lump's cylinder + 3 cm on radius and top (the claw pose and lens are sim
                         # guesses, rig.py). The planner adds its own 3 cm margin on top. Design choice
MIN_PICTURES_GREEN = 2   # FAIL if fewer pictures than this saw the plant at all


def masks(img):
    """Plant (grown) and jaw masks, full size."""
    b, g, r = (img[..., k].astype(np.int32) for k in range(3))
    plant = ((2 * g - r - b) > EXG_MIN).astype(np.uint8)
    plant = cv2.morphologyEx(plant, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    plant = cv2.dilate(plant, np.ones((2 * GROW_PX + 1,) * 2, np.uint8))
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    jaw = ((hsv[..., 1] < JAW_S_MAX) & (hsv[..., 2] > JAW_V_MIN)).astype(np.uint8)
    jaw[: img.shape[0] // 2] = 0
    jaw = cv2.dilate(jaw, np.ones((15, 15), np.uint8))
    return plant > 0, jaw > 0


def grid():
    axes = [np.arange(lo + VOX_M / 2, hi, VOX_M) for lo, hi in BOX]
    X, Y, Z = np.meshgrid(*axes, indexing="ij")
    return axes, np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)


def carve(r, views):
    """views: [dict(q=rad (5,), img=BGR)] -> axes, kept (bool grid), stats."""
    axes, P = grid()
    background = np.zeros(len(P), np.int32)
    green = np.zeros(len(P), np.int32)
    for v in views:
        plant, jaw = masks(v["img"])
        h, w = plant.shape
        uv = r.project(v["q"], P)
        ok = np.isfinite(uv).all(1)
        u = np.where(ok, np.round(uv[:, 0]), -1).astype(int)
        vv = np.where(ok, np.round(uv[:, 1]), -1).astype(int)
        ok &= (u >= EDGE_PX) & (u < w - EDGE_PX) & (vv >= EDGE_PX) & (vv < h - EDGE_PX)
        idx = np.nonzero(ok)[0]
        uu, vy = u[idx], vv[idx]
        seen = ~jaw[vy, uu]
        background[idx[seen & ~plant[vy, uu]]] += 1
        green[idx[seen & plant[vy, uu]]] += 1
    kept = (background < CARVE_MIN) & (green >= 1)
    return axes, kept.reshape([len(a) for a in axes]), dict(green=green, background=background)


def lump(axes, kept):
    """The biggest 26-connected lump of kept cubes -> its points (N, 3)."""
    from scipy import ndimage
    lab, n = ndimage.label(kept, structure=np.ones((3, 3, 3)))
    if n == 0:
        return None
    sizes = ndimage.sum(kept, lab, range(1, n + 1))
    ii = np.argwhere(lab == 1 + int(np.argmax(sizes)))
    return np.stack([axes[k][ii[:, k]] for k in range(3)], 1)


def keep_out(pts):
    """Cylinder around the lump: centre = middle of its footprint, radius to its furthest cube, top = its highest."""
    lo, hi = pts[:, :2].min(0), pts[:, :2].max(0)
    c = (lo + hi) / 2
    rad = float(np.linalg.norm(pts[:, :2] - c, axis=1).max()) + VOX_M / 2
    top = float(pts[:, 2].max()) + VOX_M / 2
    return c, rad, top


def to_setup(c, rad, top):
    """The keep-out as the planner's Setup: pot = the bottom 6 cm (unmeasured: the planner's pot is part of the same
    keep-out), canopy from there to the top. Both padded."""
    pot_h = 0.06
    return rg.Setup(pot_xy=(round(float(c[0]), 3), round(float(c[1]), 3)), table_z=0.0, pot_h=pot_h,
                    pot_r=round(min(0.07, rad), 3), plant_h=round(top + PAD_M - pot_h, 3),
                    plant_r=round(rad + PAD_M, 3))


def load(runs):
    views = []
    for run in runs:
        for v in json.loads((pathlib.Path(run) / "views.json").read_text())["views"]:
            if v.get("image"):
                views.append(dict(q=np.array(v["q_rad"]), img=cv2.imread(str(pathlib.Path(run) / v["image"])),
                                  name=f"{pathlib.Path(run).name}/{v['image']}"))
    return views


def measure(r, views, log=print):
    """-> (Setup or None, report dict)."""
    axes, kept, st = carve(r, views)
    pts = lump(axes, kept)
    n_green = sum(1 for v in views if (masks(v["img"])[0] & ~masks(v["img"])[1]).mean() > 0.005)
    if pts is None or n_green < MIN_PICTURES_GREEN:
        log(f"FAIL  the plant was seen in {n_green} pictures (>= {MIN_PICTURES_GREEN} needed): no keep-out")
        return None, dict(ok=False)
    c, rad, top = keep_out(pts)
    s = to_setup(c, rad, top)
    log(f"plant lump: {len(pts)} cubes, centre ({c[0]:.3f}, {c[1]:.3f}) m, radius {rad:.3f} m, top {top:.3f} m "
        f"(from {len(views)} pictures, {n_green} with plant)")
    log(f"keep-out (padded {PAD_M * 100:.0f} cm): {s}")
    return s, dict(ok=True, centre=c.tolist(), radius=rad, top=top, cubes=len(pts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", type=pathlib.Path, nargs="+")
    ap.add_argument("--windowed", action="store_true")
    a = ap.parse_args()
    r = rg.Rig(rg.Setup(pot_xy=(5.0, 5.0)))
    views = load(a.runs)
    s, rep = measure(r, views)
    if a.windowed and s is not None:
        from plant_from_look import cylinder_pts
        for v in views:
            img = v["img"].copy()
            uv = r.project(v["q"], cylinder_pts(*s.pot_xy, s.plant_r, 0.0, s.soil_z + s.plant_h, 48))
            ok = np.isfinite(uv).all(1)
            if ok.sum() >= 3:
                cv2.polylines(img, [cv2.convexHull(uv[ok].astype(np.float32)).astype(np.int32)], True, (0, 255, 255), 2)
            cv2.imshow("keep-out (yellow) - any key, q quits", img)
            if cv2.waitKey(0) & 0xFF == ord("q"):
                break
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
