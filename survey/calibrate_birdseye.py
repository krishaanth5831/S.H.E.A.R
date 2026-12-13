"""calibrate_birdseye.py: where the birdseye camera is, in the arm's base frame -> survey/camera_birdseye.json.

vision/pair_lock.py needs it: without it the claw camera can't be told which petiole the birdseye locked.

How: the arm itself is the target. With the Pi host READ-ONLY (torque off, the arm limp, it never moves by itself):
    # on the Pi:  cd so101-remote-teleop && source .venv/bin/activate && python -m rtele.host --mode readonly
    python survey/calibrate_birdseye.py          # ripeness or lerobot env (needs MuJoCo + pyzmq)
1. Pose the arm by hand so the FIXED fingertip (the jaw half that doesn't move) is in the birdseye's view.
2. Press SPACE: the picture and the joint angles freeze. Click the very tip of the fixed finger. (Any key but SPACE /
   c / q in the frozen picture = throw that one away.)
3. Do this for 8-12 poses spread out: left/right, near/far, HIGH and LOW (the points must not all lie in one plane).
4. Press c: the pose is solved (solvePnP on the fingertip's place from the joints, through the lens model) and the
   result printed with PASS/FAIL. q = quit without saving.

    python survey/calibrate_birdseye.py --check  # the solver on made-up points with known answer: PASS/FAIL

⚠️ Rests on: the arm model (sim, joint calibration from follower_white.json), the lens (the birdseye is the same
webcam model as the claw, Innomaker U20CAM: survey/camera_claw.json if measured, else sim/lens.py's guess), and how
precisely you click (a few px).
"""
import argparse
import json
import sys
import time

import cv2
import mujoco
import numpy as np
import rig as rg

sys.path.insert(0, str(rg.SHEAR / "sim"))
sys.path.insert(0, str(rg.SHEAR.parent / "so101-remote-teleop"))
import scene as sc  # noqa: E402

OUT = rg.SURVEY / "camera_birdseye.json"
MIN_POINTS = 6           # solvePnP needs >= 6 for a general (non-planar) set
MAX_RMS_PX = 5.0         # my bar: a few px of clicking + arm model error. Guess, unverified
MAX_PX = 12.0            # my bar for the worst point


def fingertip_body_point():
    """The fixed fingertip's end in the gripper body frame (sim/scene.jaw_geometry: measured on the stock mesh)."""
    jg = sc.jaw_geometry()
    lo, hi = jg["fixed"][0]
    return np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, jg["tip_z"]])


def fingertip(r, q, tip_body):
    r.d.qpos[r.adr] = q
    mujoco.mj_kinematics(r.m, r.d)
    b = r.m.body("arm/gripper").id
    return r.d.xpos[b] + r.d.xmat[b].reshape(3, 3) @ tip_body


def normalised(lens, uv):
    """Pixels -> ideal pinhole coordinates (x/z, y/z) through the fisheye model."""
    uv = np.atleast_2d(uv).astype(float)
    K = lens.K
    a, b = (uv[:, 0] - K[0, 2]) / K[0, 0], (uv[:, 1] - K[1, 2]) / K[1, 1]
    rd = np.hypot(a, b)
    s = np.where(rd > 1e-9, np.tan(lens.theta(rd)) / np.maximum(rd, 1e-9), 1.0)
    return np.stack([a * s, b * s], 1)


def solve(lens, P, uv):
    """Base-frame points (N, 3) + their pixels -> C (3,), R (columns = camera axes in the base frame), errors px."""
    xy = normalised(lens, uv)
    ok, rvec, tvec = cv2.solvePnP(P.astype(np.float64), xy.astype(np.float64), np.eye(3), None,
                                  flags=cv2.SOLVEPNP_SQPNP)
    if not ok:
        return None
    ok, rvec, tvec = cv2.solvePnP(P.astype(np.float64), xy.astype(np.float64), np.eye(3), None, rvec, tvec,
                                  useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
    Rcw, _ = cv2.Rodrigues(rvec)
    C = (-Rcw.T @ tvec).ravel()
    R = Rcw.T
    err = np.linalg.norm(lens.project((P - C) @ R) - uv, axis=1)
    return C, R, err


def verdict(err, n):
    rms, worst = float(np.sqrt(np.mean(err ** 2))), float(err.max())
    ok = n >= MIN_POINTS and rms <= MAX_RMS_PX and worst <= MAX_PX
    return ok, f"{n} points, reprojection rms {rms:.1f} px, worst {worst:.1f} px (bars: >= {MIN_POINTS}, " \
               f"<= {MAX_RMS_PX}, <= {MAX_PX})"


def check():
    """Made-up birdseye pose; fingertip points from random arm poses; clicks with 1.5 px noise. Solve, compare."""
    r = rg.Rig()
    rng = np.random.default_rng(0)
    tip = fingertip_body_point()
    C_true = np.array([0.15, -0.45, 0.55])
    z = np.array([0.22, 0.0, 0.05]) - C_true
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    R_true = np.stack([x, np.cross(z, x), z], 1)
    P, uv = [], []
    while len(P) < 10:
        q = rng.uniform(r.lo, r.hi)
        p = fingertip(r, q, tip)
        if p[2] < 0.02:
            continue
        u = r.lens.project((p[None] - C_true) @ R_true)[0]
        if np.isfinite(u).all() and 20 < u[0] < 620 and 20 < u[1] < 460:
            P.append(p)
            uv.append(u + rng.normal(0, 1.5, 2))
    C, R, err = solve(r.lens, np.array(P), np.array(uv))
    dC = np.linalg.norm(C - C_true) * 1000
    dR = np.degrees(np.arccos(np.clip((np.trace(R.T @ R_true) - 1) / 2, -1, 1)))
    ok, msg = verdict(err, len(P))
    ok2 = dC < 10 and dR < 1.0
    print(f"{'PASS' if ok else 'FAIL'}  fit: {msg}")
    print(f"{'PASS' if ok2 else 'FAIL'}  pose found: centre off {dC:.1f} mm, turned {dR:.2f} deg (bars 10 mm, 1 deg)")
    return ok and ok2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pi", default="so101-pi.local")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        raise SystemExit(0 if check() else 1)
    from rtele.client import RemoteFollower
    from rtele.protocol import KEYS
    r = rg.Rig()
    tip = fingertip_body_point()
    f = RemoteFollower(a.pi, units="m100")
    P, uv, shots = [], [], []
    click = []
    win = "birdseye calibration: SPACE = freeze, click the fixed fingertip, c = solve, q = quit"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, lambda ev, x, y, *_: click.append((x, y)) if ev == cv2.EVENT_LBUTTONDOWN else None)
    while True:
        f.poll(0.05)
        img, st = f.frames.get("birdseye"), (f.header or {}).get("state")
        if img is None or not st:
            continue
        v = img.copy()
        for p in uv:
            cv2.drawMarker(v, tuple(int(c) for c in p), (0, 255, 0), cv2.MARKER_CROSS, 14, 2)
        cv2.putText(v, f"{len(P)} points (want 8-12, high AND low)", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (0, 255, 0), 2)
        cv2.imshow(win, v)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            print("quit: nothing saved")
            return
        if k == ord(" "):
            frozen, q = img.copy(), r.from_norm([st[kk] for kk in KEYS])
            click.clear()
            while not click:
                fv = frozen.copy()
                cv2.putText(fv, "FROZEN: click the tip of the FIXED finger (any key = skip)", (8, 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 2)
                cv2.imshow(win, fv)
                if cv2.waitKey(20) & 0xFF not in (255,):
                    break
            if click:
                P.append(fingertip(r, q, tip))
                uv.append(np.array(click[-1], float))
                shots.append(dict(q_rad=[float(x) for x in q], uv=list(click[-1]), tip=P[-1].tolist()))
                print(f"point {len(P)}: fingertip at {np.round(P[-1], 3).tolist()} m, clicked {click[-1]}")
        if k == ord("c"):
            if len(P) < MIN_POINTS:
                print(f"need >= {MIN_POINTS} points, have {len(P)}")
                continue
            C, R, err = solve(r.lens, np.array(P), np.array(uv))
            ok, msg = verdict(err, len(P))
            print(f"{'PASS' if ok else 'FAIL'}  {msg}")
            print(f"birdseye camera at {np.round(C, 3).tolist()} m (arm base frame), looking along "
                  f"{np.round(R[:, 2], 2).tolist()}; per point px: {np.round(err, 1).tolist()}")
            OUT.write_text(json.dumps(dict(C=C.tolist(), R=R.tolist(), rms_px=float(np.sqrt(np.mean(err ** 2))),
                                           n=len(P), passed=bool(ok), lens=r.lens.source,
                                           made=time.strftime("%Y-%m-%d %H:%M:%S"), points=shots), indent=1) + "\n")
            print(f"saved {OUT}" + ("" if ok else "  (FAILED the bars: add or redo points, press c again)"))
    f.close()


if __name__ == "__main__":
    main()
