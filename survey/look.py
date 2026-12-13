"""look.py: find the plant before any survey plan exists (K7 2026-12-13: "lift up the gripper to look at the plant
first, then make a plan"). Nothing about the plant is known yet, so every move stays close to the base.

    python survey/look.py --arm dry                       # the moves in the sim only, with the reach check
    python survey/look.py --arm remote --host so101-pi.local   # ⚠️ THE REAL ARM (the Pi host in live mode)

1. RRT route (rrt.py, K7's rule for every arm move) from where the arm is to LOOK_DEG: the arm upright, the claw
   camera ~40 cm over the table looking ~33 deg down and out. Every point of the route is checked: no arm part
   further than MAX_REACH_M from the base's axis (the folded rest pose already reaches 0.175 m), else it refuses.
2. Turns the base only (shoulder_pan) through PANS_DEG, a claw picture at each stop. Turning the base keeps the reach
   at LOOK's (0.12 m).
3. Writes runs/look_<time>/: look_XX.jpg (claw), bird_XX.jpg (birdseye), views.json (joints, camera pose, green
   share per picture). Ends holding at the view with the most green (the Pi holds when the commands stop).
Then: plant_from_look.py works out where the plant is from these pictures.
"""
import argparse
import json
import pathlib
import sys
import time

import cv2
import mujoco
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import rig as rg  # noqa: E402
import run as rn  # noqa: E402
import upright  # noqa: E402

import rrt  # noqa: E402

# From a grid search on the sim arm, 2026-12-13: camera z 0.360 m, pitch 53 deg down, heading +x, reach 0.154 m.
# ⚠️ The first try (z 0.403 m, pitch 33 deg, run look_20261213_185220) mostly saw the walls: the plant only showed
# at the bottom of the picture, behind the jaw, at pan 0 and +25.
LOOK_DEG = (0.0, -40.0, -25.0, 93.0, -95.0)
PANS_DEG = (-100, -75, -50, -25, 0, 25, 50, 75, 100)    # within the pan limits (+-110); --pans to choose
MAX_REACH_M = 0.18       # no arm part further than this from the base axis until the plant is found (design choice:
                         # the folded rest pose reaches 0.175 m; the plant stood well clear of the arm in the birdseye)
SETTLE_S = 1.0
# HSV green. The first try's (35-85, S >= 60, V >= 40) found 0 % on pictures with basil in them: the leaves are dark
# and dull under the room light. Widened 12-13, unverified.
GREEN_LO, GREEN_HI = (30, 35, 20), (90, 255, 255)
JAW_ROWS = 0.0           # the jaw is cream-white (not green): the whole picture counts


def reach(r, q, bodies):
    r.d.qpos[r.adr] = q
    mujoco.mj_kinematics(r.m, r.d)
    return max(float(np.hypot(*r.d.xpos[b][:2])) for b in bodies)


def route_ok(r, path, bodies):
    worst = 0.0
    for a, b in zip(path[:-1], path[1:]):
        for s in np.linspace(0, 1, 20):
            worst = max(worst, reach(r, a + (b - a) * s, bodies))
    return worst


def lift_off(r, chk, q0, bodies):
    """The smallest straight move (one or two of shoulder_lift / elbow / wrist_flex, up to 20 deg) that frees an arm
    resting on the table, staying within MAX_REACH_M."""
    best = None
    steps = np.radians(np.arange(-20, 21, 2))
    for dl in steps:
        for dw in steps:
            for joints in ((1, 3), (2, 3)):
                q = q0.copy()
                q[joints[0]] += dl
                q[joints[1]] += dw
                q = np.clip(q, r.lo, r.hi)
                cost = abs(dl) + abs(dw)
                if (best is None or cost < best[0]) and chk.free(q) and reach(r, q, bodies) <= MAX_REACH_M:
                    best = (cost, q)
    return None if best is None else best[1]


def green_share(img):
    h = img.shape[0]
    hsv = cv2.cvtColor(img[: int(h * (1 - JAW_ROWS))], cv2.COLOR_BGR2HSV)
    return float((cv2.inRange(hsv, GREEN_LO, GREEN_HI) > 0).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=("dry", "remote"), default="dry")
    ap.add_argument("--host", default="so101-pi.local")
    ap.add_argument("--pans", type=float, nargs="*", default=list(PANS_DEG))
    a = ap.parse_args()
    r = rg.Rig(rg.Setup(pot_xy=(5.0, 5.0)))      # the plant's place is unknown: only the arm, the base and the table
    bodies = [r.m.body(n).id for n in ("arm/gripper", "arm/moving_jaw_so101_v1", "arm/wrist_camera", "arm/wrist",
                                       "arm/lower_arm")]
    chk = r.checker()
    look = np.radians(LOOK_DEG)
    arm = rn.DryArm(r) if a.arm == "dry" else rn.RemoteArm(r, a.host)
    if a.arm == "dry":
        arm.q = r.from_norm([-4.6, -98.3, 99.4, 74.1, -57.2, 4.1])     # the rest pose seen 12-13
    out = rg.SURVEY / "runs" / time.strftime("look_%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    views = []
    try:
        q0 = arm.measured()
        print(f"arm now (deg): {np.degrees(q0).round(1).tolist()}, reach {reach(r, q0, bodies):.3f} m")
        if not chk.free(q0):                           # the folded rest pose sits on the table (the jaw touches)
            off = lift_off(r, chk, q0, bodies)
            if off is None:
                raise SystemExit(f"the arm touches {chk.hits(q0)} and no small move frees it: move it by hand")
            print(f"lifting off first (touches {chk.hits(q0)}): to {np.degrees(off).round(1).tolist()}")
            rn.drive(arm, [q0, off], print)
            q0 = off
        path = rrt.plan(chk, q0, look, np.random.default_rng(0), lo=r.lo, hi=r.hi)
        if path is None:
            raise SystemExit("no RRT route to the look pose")
        w = route_ok(r, path, bodies)
        print(f"route to the look pose: {len(path)} points, furthest reach {w:.3f} m (limit {MAX_REACH_M})")
        if w > MAX_REACH_M:
            raise SystemExit("the route reaches too far out: refusing")
        rn.drive(arm, path, print)
        for k, pan in enumerate(a.pans):
            goal = look.copy()
            goal[0] = np.radians(pan)
            seg = [arm.last if hasattr(arm, "last") else arm.measured(), goal]
            if route_ok(r, seg, bodies) > MAX_REACH_M or not chk.path_ok(seg):
                raise SystemExit(f"turning to pan {pan} is not clear: refusing")
            rn.drive(arm, seg, print)
            claw = bird = None
            if a.arm == "remote":
                arm.hold(SETTLE_S, goal)
                claw, bird = arm.frame("claw"), arm.frame("birdseye")
            q = arm.measured()
            C, R = r.camera_pose(q)
            v = dict(i=k, pan_deg=pan, q_rad=[float(x) for x in q], cam=C.tolist(), R=R.tolist(),
                     roll_deg=round(upright.roll_deg(R), 2), image=None, green=None)
            if claw is not None:
                v["image"] = f"look_{k:02d}.jpg"
                cv2.imwrite(str(out / v["image"]), claw)
                v["green"] = green_share(claw)
            if bird is not None:
                cv2.imwrite(str(out / f"bird_{k:02d}.jpg"), bird)
            views.append(v)
            print(f"pan {pan:+5.0f}: camera at {np.round(C, 3).tolist()}, green {v['green']}")
        if views and views[0]["green"] is not None:
            best = max(views, key=lambda v: v["green"])
            goal = look.copy()
            goal[0] = np.radians(best["pan_deg"])
            rn.drive(arm, [arm.last, goal], print)
            arm.hold(SETTLE_S, goal)
            print(f"most green at pan {best['pan_deg']:+.0f} ({best['green']:.1%}): holding there")
    finally:
        (out / "views.json").write_text(json.dumps(dict(made=time.strftime("%Y-%m-%d %H:%M:%S"), arm=a.arm,
                                                        look_deg=LOOK_DEG, views=views), indent=1) + "\n")
        print(f"-> {out}")
        arm.close()


if __name__ == "__main__":
    main()
