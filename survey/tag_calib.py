"""tag_calib.py: where the birdseye camera is (arm base frame), found by the arm itself with a tag on the gripper.

    python survey/tag_calib.py --check                                  # sim: made-up camera + tag, known answer
    python survey/tag_calib.py --arm remote --host so101-pi.local       # ⚠️ THE REAL ARM (K7 starts the live host)

The tag: survey/tag/shear_birdseye_tag_A4.pdf (ArUco 4x4 #0, 40 mm), stuck anywhere flat on the gripper. Nobody
measures where: the solver finds the tag's place on the gripper and the camera's place in one go (K7 2026-12-13
chose this over clicking by hand: it needs no person and is redone at every survey, so a bumped camera is no problem).

1. The arm visits POSES: near the base and high (the plant's place isn't known yet: every pose and every route
   between them stays within MAX_REACH_M of the base axis, measured on every arm part's bounding sphere).
2. At each pose the birdseye looks for the tag (sub-pixel corners). Poses without it are skipped.
3. Solve: 12 numbers (camera pose 6, tag-on-gripper pose 6) that best put the 4 tag corners where the birdseye saw
   them, through the arm model and the lens. Started from 24 square tag orientations, the best one kept.
4. PASS/FAIL: >= MIN_POSES poses, rms <= MAX_RMS_PX, and leave-one-out: dropping any one pose moves the camera by
   <= MAX_LOO_M (the answer doesn't hang on one picture). Writes survey/camera_birdseye.json (the format of
   calibrate_birdseye.py: vision/live_pi.py reads it) only on PASS.
⚠️ Rests on the arm model + joint calibration (sim, follower_white.json) and the lens (the claw's: same webcam model).
"""
import argparse
import itertools
import json
import pathlib
import sys
import time

import cv2
import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import rig as rg  # noqa: E402
import run as rn  # noqa: E402

import rrt  # noqa: E402

OUT = rg.SURVEY / "camera_birdseye.json"
TAG_M = 0.040            # tag side, black border included (survey/tag/shear_birdseye_tag_A4.pdf; printed 100 %)
TAG_ID = 0
DICT = cv2.aruco.DICT_4X4_50
# Tag corners in the tag's frame, in cv2.aruco's corner order (top-left, top-right, bottom-right, bottom-left;
# x right, y up, z out of the paper), as cv2.aruco's own pose code uses.
CORNERS = np.array([[-1, 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0]], float) * TAG_M / 2
MAX_REACH_M = 0.22       # no arm part's bounding sphere further than this from the base axis (the plant's place is
                         # unknown here). The folded rest pose itself measures 0.212 m this way (spheres overstate);
                         # rest + 1 cm. ⚠️ assumes the plant's nearest leaf is further out than that
SHAPES_DEG = ((-40.0, -41.0, 89.0), (-60.0, -10.0, 60.0), (-80.0, 30.0, 30.0))   # lift, elbow, flex (sim search)
PANS_DEG = (-90, -45, 0, 45, 90)
ROLLS_DEG = (-150, -95, -40, 15, 70, 125)
SETTLE_S = 0.8
MIN_POSES, MAX_RMS_PX, MAX_LOO_M = 6, 2.0, 0.01     # my bars


def reach(r, q):
    r.d.qpos[r.adr] = q
    mujoco.mj_kinematics(r.m, r.d)
    arm = [g for g in range(r.m.ngeom) if mujoco.mj_id2name(r.m, mujoco.mjtObj.mjOBJ_BODY,
                                                             r.m.geom_bodyid[g]).startswith("arm/")]
    return max(float(np.hypot(*r.d.geom_xpos[g][:2]) + r.m.geom_rbound[g]) for g in arm
               if r.m.geom_bodyid[g] > 2)          # bodies 0-2: world, base mount, base (they don't move)


class ReachChecker:
    """rrt.Checker plus the reach limit, so the route planner itself keeps every arm part within MAX_REACH_M
    (12-13: checking the limit only after planning threw away every route from a high pose: RRT swings wide)."""

    def __init__(self, r, limit=None):
        self.r, self.base, self.limit = r, r.checker(), limit or MAX_REACH_M

    def hits(self, q, **kw):
        return self.base.hits(q, **kw)

    def free(self, q, **kw):
        return self.base.free(q, **kw) and reach(self.r, q) <= self.limit

    def segment_free(self, q0, q1, **kw):
        n = max(2, int(np.ceil(np.abs(np.asarray(q1) - q0).max() / np.radians(2))) + 1)
        return all(self.free(q0 + (q1 - q0) * s, **kw) for s in np.linspace(0, 1, n)[1:])

    def path_ok(self, path, **kw):
        return all(self.segment_free(a, b, **kw) for a, b in zip(path[:-1], path[1:]))


def gripper_T(r, q):
    r.d.qpos[r.adr] = q
    mujoco.mj_kinematics(r.m, r.d)
    b = r.m.body("arm/gripper").id
    return r.d.xpos[b].copy(), r.d.xmat[b].reshape(3, 3).copy()


def poses(r):
    out = []
    for (lift, elbow, flex), pan, roll in itertools.product(SHAPES_DEG, PANS_DEG, ROLLS_DEG):
        q = np.radians([pan, lift, elbow, flex, roll])
        if np.all(q >= r.lo) and np.all(q <= r.hi) and reach(r, q) <= MAX_REACH_M and r.checker().free(q):
            out.append(q)
    return out


def predict(r, lens, x, qs):
    """x = [camera rotvec 3, camera centre 3, tag rotvec 3 (in the gripper), tag offset 3] -> pixels (n, 4, 2)."""
    Rc = Rotation.from_rotvec(x[:3]).as_matrix()
    C = x[3:6]
    Rt = Rotation.from_rotvec(x[6:9]).as_matrix()
    tt = x[9:12]
    out = []
    for q in qs:
        g, Rg = gripper_T(r, q)
        P = g + (tt + CORNERS @ Rt.T) @ Rg.T
        out.append(lens.project((P - C) @ Rc))
    return np.array(out)


def solve(r, lens, qs, uvs):
    """-> x, rms px, per-pose px."""
    uvs = np.asarray(uvs, float)
    norm = [_normalised(lens, uv) for uv in uvs]
    best = None
    for Rt0 in _square_rotations():
        # with this tag orientation (tag at the gripper's origin), every PnP gives a camera pose: take the median
        Cs, rvs = [], []
        for q, xy in zip(qs, norm):
            ok, rv, tv = cv2.solvePnP(CORNERS, xy, np.eye(3), None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if not ok:
                continue
            Rct = cv2.Rodrigues(rv)[0]                     # tag -> camera
            g, Rg = gripper_T(r, q)
            Rbt = Rg @ Rt0                                  # tag -> base
            Rbc = Rbt @ Rct.T                               # camera -> base
            Cs.append(g - Rbc @ tv.ravel())
            rvs.append(Rotation.from_matrix(Rbc).as_rotvec())
        if len(Cs) < 3:
            continue
        x0 = np.r_[np.median(rvs, 0), np.median(Cs, 0), Rotation.from_matrix(Rt0).as_rotvec(), 0, 0, 0]
        def resid(x):
            e = (predict(r, lens, x, qs) - uvs).ravel()
            return np.where(np.isfinite(e), e, 1000.0)     # a corner behind the camera = a big miss (not NaN)
        res = least_squares(resid, x0, loss="soft_l1", f_scale=2.0, max_nfev=400)
        if best is None or res.cost < best.cost:
            best = res
    err = np.linalg.norm(predict(r, lens, best.x, qs) - uvs, axis=2)
    return best.x, float(np.sqrt(np.mean(err ** 2))), err.mean(1)


def _normalised(lens, uv):
    K = lens.K
    a, b = (uv[:, 0] - K[0, 2]) / K[0, 0], (uv[:, 1] - K[1, 2]) / K[1, 1]
    rd = np.hypot(a, b)
    s = np.where(rd > 1e-9, np.tan(lens.theta(rd)) / np.maximum(rd, 1e-9), 1.0)
    return np.stack([a * s, b * s], 1)


def _square_rotations():
    out = []
    for p in itertools.permutations(range(3)):
        for sg in itertools.product((1, -1), repeat=3):
            M = np.zeros((3, 3))
            for i in range(3):
                M[i, p[i]] = sg[i]
            if np.linalg.det(M) > 0:
                out.append(M)
    return out                                              # the 24 rotations of a cube


def verdict(r, lens, qs, uvs, x, rms):
    C = x[3:6]
    loo = 0.0
    if len(qs) > MIN_POSES:
        for k in range(len(qs)):
            keep = [i for i in range(len(qs)) if i != k]
            xk, _, _ = solve(r, lens, [qs[i] for i in keep], [uvs[i] for i in keep])
            loo = max(loo, float(np.linalg.norm(xk[3:6] - C)))
    checks = [(len(qs) >= MIN_POSES, f"{len(qs)} poses saw the tag (>= {MIN_POSES})"),
              (rms <= MAX_RMS_PX, f"rms {rms:.2f} px (<= {MAX_RMS_PX})"),
              (len(qs) > MIN_POSES and loo <= MAX_LOO_M,
               f"leave-one-out: the camera moves at most {loo * 1000:.1f} mm (<= {MAX_LOO_M * 1000:.0f})")]
    return all(ok for ok, _ in checks), checks


def detect(img):
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(DICT), cv2.aruco.DetectorParameters())
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = det.detectMarkers(gray)
    if ids is None or TAG_ID not in ids.ravel():
        return None
    c = corners[list(ids.ravel()).index(TAG_ID)].reshape(4, 2).astype(np.float32)
    cv2.cornerSubPix(gray, c, (3, 3), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01))
    return c.astype(float)


def check():
    """Made-up birdseye (about where the real one stands) and a tag on the gripper's side: the solver must find them."""
    r = rg.Rig(rg.Setup(pot_xy=(5.0, 5.0)))
    rng = np.random.default_rng(1)
    C_true = np.array([0.85, -0.35, 0.45])
    look = np.array([0.15, 0.0, 0.15]) - C_true
    z = look / np.linalg.norm(look)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    R_true = np.stack([x, np.cross(z, x), z], 1)
    allok = True
    for trial, (Rt, tt) in enumerate([(Rotation.from_euler("xyz", [90, 0, 0], degrees=True).as_matrix(),
                                       np.array([0.0, -0.03, 0.04])),
                                      (Rotation.from_euler("xyz", [0, -90, 20], degrees=True).as_matrix(),
                                       np.array([0.025, 0.0, 0.05]))]):
        xt = np.r_[Rotation.from_matrix(R_true).as_rotvec(), C_true, Rotation.from_matrix(Rt).as_rotvec(), tt]
        qs, uvs = [], []
        for q in poses(r):
            g, Rg = gripper_T(r, q)
            n = Rg @ Rt @ [0, 0, 1.0]
            centre = g + Rg @ tt
            if n @ (C_true - centre) / np.linalg.norm(C_true - centre) < 0.3:
                continue                                    # the tag faces away from the camera
            uv = predict(r, r.lens, xt, [q])[0]
            if not np.isfinite(uv).all() or not ((uv >= 5) & (uv < [r.lens.w - 5, r.lens.h - 5])).all():
                continue
            qs.append(q)
            uvs.append(uv + rng.normal(0, 0.5, uv.shape))    # 0.5 px corner noise (guess for sub-pixel corners)
        x, rms, _ = solve(r, r.lens, qs, uvs)
        ok, checks = verdict(r, r.lens, qs, uvs, x, rms)
        dC = np.linalg.norm(x[3:6] - C_true) * 1000
        dR = np.degrees((Rotation.from_rotvec(x[:3]).inv() * Rotation.from_matrix(R_true)).magnitude())
        dt = np.linalg.norm(x[9:12] - tt) * 1000
        right = dC <= 10 and dR <= 1.0 and dt <= 3
        allok &= ok and right
        for c_ok, msg in checks:
            print(f"  {'PASS' if c_ok else 'FAIL'}  tag {trial}: {msg}")
        print(f"{'PASS' if right else 'FAIL'}  tag {trial}: camera off by {dC:.1f} mm / {dR:.2f} deg, tag place off "
              f"{dt:.1f} mm (bars 10 mm / 1 deg / 3 mm)")
    print("ALL PASS" if allok else "SOME FAIL",
          "(sim only: proves the solver and the pose set, not the arm model or the lens)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--arm", choices=("dry", "remote"), default="dry")
    ap.add_argument("--host", default="so101-pi.local")
    a = ap.parse_args()
    if a.check:
        return check()
    r = rg.Rig(rg.Setup(pot_xy=(5.0, 5.0)))
    chk = r.checker()
    todo = poses(r)
    print(f"{len(todo)} poses within {MAX_REACH_M} m of the base axis")
    arm = rn.DryArm(r) if a.arm == "dry" else rn.RemoteArm(r, a.host)
    out = rg.SURVEY / "runs" / time.strftime("tagcal_%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    qs, uvs, shots = [], [], []
    try:
        q_now = arm.measured()
        if not chk.free(q_now):
            import look
            off = look.lift_off(r, chk, q_now, [r.m.body(n).id for n in ("arm/gripper", "arm/moving_jaw_so101_v1",
                                                                        "arm/wrist_camera", "arm/wrist",
                                                                        "arm/lower_arm")])
            if off is None:
                raise SystemExit(f"the arm touches {chk.hits(q_now)} and no small move frees it")
            rn.drive(arm, [q_now, off], print)
        for k, goal in enumerate(todo):
            start = arm.measured()
            last = getattr(arm, "last", None)
            if not chk.free(start) and last is not None and np.degrees(np.abs(start - last)).max() <= rn.ARRIVE_DEG:
                start = last        # ⚠️ the real arm sags a few deg: its measured pose can read as touching the table
            if not chk.free(start):
                raise SystemExit(f"the arm reads as touching {chk.hits(start)}: stopping")
            path = rrt.plan(chk, start, goal, np.random.default_rng(k), lo=r.lo, hi=r.hi)
            if path is None:
                print(f"pose {k:2d}: no route, skipped")
                continue
            dense = [a_ + (b_ - a_) * s for a_, b_ in zip(path[:-1], path[1:]) for s in np.linspace(0, 1, 15)]
            w = max(reach(r, q) for q in dense)
            if w > MAX_REACH_M:
                print(f"pose {k:2d}: the route swings out to {w:.3f} m, skipped")
                continue
            rn.drive(arm, path, print)
            if a.arm == "dry":
                continue
            arm.hold(SETTLE_S, goal)
            img = arm.frame("birdseye")
            q = arm.measured()
            c = None if img is None else detect(img)
            if img is not None:
                cv2.imwrite(str(out / f"bird_{k:02d}.jpg"), img)
            print(f"pose {k:2d}/{len(todo)}: {'tag found' if c is not None else 'no tag'}")
            if c is not None:
                qs.append(q)
                uvs.append(c)
                shots.append(dict(i=k, q_rad=q.tolist(), corners=c.tolist(), image=f"bird_{k:02d}.jpg"))
        rn.drive(arm, rrt.plan(chk, arm.measured(), r.start_q(), np.random.default_rng(0), lo=r.lo, hi=r.hi)
                 or [arm.measured(), arm.measured()], print)
    finally:
        arm.close()
    (out / "shots.json").write_text(json.dumps(shots, indent=1) + "\n")
    if a.arm == "dry":
        print("dry run: all routes planned")
        return
    if len(qs) < MIN_POSES:
        raise SystemExit(f"FAIL  the tag was seen at {len(qs)} poses (>= {MIN_POSES} needed): is it on the gripper, "
                         f"flat, facing out? Pictures in {out}")
    x, rms, per = solve(r, r.lens, qs, uvs)
    ok, checks = verdict(r, r.lens, qs, uvs, x, rms)
    for c_ok, msg in checks:
        print(f"{'PASS' if c_ok else 'FAIL'}  {msg}")
    R = Rotation.from_rotvec(x[:3]).as_matrix()
    print(f"birdseye at {np.round(x[3:6], 3).tolist()} m, looking along {np.round(R[:, 2], 2).tolist()}; "
          f"tag on the gripper at {np.round(x[9:12] * 1000, 1).tolist()} mm; per pose px {np.round(per, 1).tolist()}")
    if ok:
        OUT.write_text(json.dumps(dict(C=x[3:6].tolist(), R=R.tolist(), rms_px=rms, n=len(qs), passed=True,
                                       lens=r.lens.source, method="tag_calib.py (ArUco on the gripper)",
                                       tag_in_gripper=dict(rotvec=x[6:9].tolist(), t=x[9:12].tolist()),
                                       made=time.strftime("%Y-%m-%d %H:%M:%S"), run=str(out)), indent=1) + "\n")
        print(f"saved {OUT}")
    else:
        print("nothing saved")


if __name__ == "__main__":
    main()
