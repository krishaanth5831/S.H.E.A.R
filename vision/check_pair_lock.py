"""check_pair_lock.py: PASS/FAIL for pair_lock.py: do two cameras lock the SAME petiole? lerobot env (needs MuJoCo).

Drawn basil plants (vision/synth.py, through survey/synthplant.py) pictured from the survey planner's arm poses: one
pose plays the fixed birdseye camera, another the claw camera; every pair of poses, both ways round. The drawn
labels say which true leaf each cut point belongs to, so a wrong partner is caught.

The model is not run: the detections are the exact labels with KP_NOISE_PX of noise. The first camera's chosen leaf
gets confidence 0.8; every other cut point 0.30-0.60 (below the lock bar), so the second camera's partner can only be
found by the geometry. The claw camera then moves to the neighbouring pose: a pair is only CONFIRMED once the view
has turned (pair_lock.py point 4), and what counts is what is confirmed at the end.

    python vision/check_pair_lock.py               # PASS/FAIL
    python vision/check_pair_lock.py --windowed    # also shows the claw-moving case: GREEN box = lock, BLUE x = truth
    python vision/check_pair_lock.py --pose-err-mm 5 --pose-err-deg 1   # how far a mis-calibrated birdseye can be
"""
import argparse
import pathlib
import sys

import cv2
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "survey"))
import pair_lock  # noqa: E402
import rig as rg  # noqa: E402
import synthplant  # noqa: E402
import views as vw  # noqa: E402
from pair_lock import CamGeom, PairLock  # noqa: E402

TABLE_Z = -0.30           # the pot 30 cm below the arm base, as survey/check_survey.py (the planner's finding)
SEEDS = (3, 7, 11)
KP_NOISE_PX = 2.0         # the model's cut points wander about this much. Guess, unverified
CAM_NOISE = 3.0           # sensor noise per frame while the claw moves, grey levels. Guess, unverified
# ⚠️ synth.photometric gives every picture its own random colour cast: a sequence would flicker as no real camera does
# and break the tracking (12-13: 80 px off). So the pictures here are drawn with photo=False, plus CAM_NOISE.
MAX_WRONG = 0.05          # my bar: at most 5 % of the pairings pick another leaf
MIN_FOUND = 0.6           # my bar: when the petiole IS visible in the second camera, pair it in >= 60 % of the cases
MOVE_STEPS = 20           # the claw moves to the next survey pose in this many frames
MOVE_PX = 6.0             # my bar: the moving claw's lock stays within 6 px of the true cut point (median)
RIGHT_MM = 10.0           # a confirmed 3D cut point this close to the target's true one = right (the jaw tips are
                          # ~10 mm wide; basil's opposite leaves share a node, so a sibling's cut point counts too)


def dets_from(rows, target, rng, conf_target):
    out_rows, conf = [], []
    for c, box, kp, i in rows:
        if kp[0][2] != 2:
            continue                                            # the model only sees what's visible
        if kp[1][2] != 2:
            kp = [kp[0], (0, 0, 0)]
        kp = [(x + rng.normal(0, KP_NOISE_PX), y + rng.normal(0, KP_NOISE_PX), v) for x, y, v in kp]
        out_rows.append((c, box, kp))
        conf.append(conf_target if i == target else rng.uniform(0.30, 0.60))
    return out_rows, conf


def jitter(geom, rng, mm, deg):
    if mm == 0 and deg == 0:
        return geom
    ax = rng.normal(size=3)
    ax /= np.linalg.norm(ax)
    Rj, _ = cv2.Rodrigues(ax * np.radians(deg))
    off = rng.normal(size=3)
    return CamGeom(geom.lens, geom.C + off / np.linalg.norm(off) * mm / 1000, Rj @ geom.R)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windowed", action="store_true")
    ap.add_argument("--samples", type=int, default=30000)
    ap.add_argument("--pose-err-mm", type=float, default=0.0, help="birdseye pose error to add")
    ap.add_argument("--pose-err-deg", type=float, default=0.0)
    ap.add_argument("--pair-gap-mm", type=float, default=None, help="try another pair_lock.PAIR_GAP_M")
    a = ap.parse_args()
    if a.pair_gap_mm is not None:
        pair_lock.PAIR_GAP_M = a.pair_gap_mm / 1000
    rng = np.random.default_rng(0)
    r, views, _, _ = vw.plan_survey(rg.Setup(table_z=TABLE_Z), seed=0, samples=a.samples, log=lambda m: None)
    qs = [np.asarray(v["q"]) for v in views]

    def geom(q):
        C, R = r.camera_pose(q)
        return CamGeom(r.lens, C, R)

    stats = dict(cases=0, ok_right=0, ok_wrong=0, tentative=0, unpaired=0, visible_end=0, dropped=0)
    print(f"right = confirmed 3D cut point within {RIGHT_MM} mm of the target's")
    move_err, shown, apart, x_err = [], [], [], []
    for seed in SEEDS:
        plant = synthplant.SynthPlant(seed, r, backgrounds=False)
        pics = [plant.picture(q, np.random.default_rng(100), photo=False) for q in qs]
        truth = {t["i"]: t["cut"] for t in plant.truth()}
        for ia in range(len(qs)):
            for ib in range(len(qs)):
                if ia == ib:
                    continue
                img_a, rows_a = pics[ia]          # "birdseye": fixed
                seen_a = [row[3] for row in rows_a if row[2][0][2] == 2 and row[2][1][2] == 2]
                if not seen_a:
                    continue
                target = int(rng.choice(seen_a))
                ga = jitter(geom(qs[ia]), rng, a.pose_err_mm, a.pose_err_deg)
                pl = PairLock(names=("birdseye", "claw"))
                det_a = dets_from(rows_a, target, rng, 0.8)
                # the claw: starts at pose ib, then moves all the way to the next pose (the view turns), the model
                # running on it while it is not locked, as in live_pi.py
                ic = ib + 1 if ib + 1 < len(qs) and ib + 1 != ia else ib - 1
                if ic < 0 or ic == ia:
                    continue
                stats["cases"] += 1
                path = [qs[ib]] * 2 + [qs[ib] + (qs[ic] - qs[ib]) * k / MOVE_STEPS for k in range(1, MOVE_STEPS + 1)]
                errs, was_tentative = [], False
                for q in path:
                    img, rows = plant.picture(q, np.random.default_rng(100), photo=False)
                    img = np.clip(img + rng.normal(0, CAM_NOISE, img.shape), 0, 255).astype(np.uint8)
                    dets = {"birdseye": det_a}
                    if pl.needs_model("claw"):
                        dr, dc = dets_from(rows, target, rng, 0.8)
                        dets["claw"] = (dr, [min(c, 0.6) for c in dc])     # the partner stays below the bar
                    pl.update({"birdseye": img_a, "claw": img}, dets, {"birdseye": ga, "claw": geom(q)})
                    was_tentative |= pl.both and not pl.confirmed
                    if "dropped" in pl.note["claw"]:
                        stats["dropped"] += 1
                    if pl.confirmed:
                        uv = r.project(q, truth[target])[0]
                        errs.append(np.linalg.norm(pl.locks["claw"].cut - uv))
                    if a.windowed and pl.both and len(shown) < 6 * MOVE_STEPS:
                        shown.append((img, r.project(q, truth[target])[0], pl.locks["claw"].cut.copy(),
                                      pl.confirmed))
                stats["visible_end"] += any(row[3] == target and row[2][0][2] == 2 and row[2][1][2] == 2
                                            for row in rows)
                if pl.confirmed:
                    # what the policy gets: the confirmed 3D cut point, vs the target's true cut point
                    err3 = float(np.linalg.norm(pl.X - truth[target]) * 1000) if pl.X is not None else np.inf
                    right = err3 <= RIGHT_MM
                    stats["ok_right" if right else "ok_wrong"] += 1
                    (x_err if right else apart).append(err3)
                    if right:
                        move_err.append(float(np.median(errs)))
                else:
                    stats["tentative" if was_tentative or pl.both else "unpaired"] += 1
    s = stats
    conf_n = s["ok_right"] + s["ok_wrong"]
    print(f"{s['cases']} cases over {len(SEEDS)} drawn plants, {len(qs)} arm poses (claw moves pose to pose); "
          f"birdseye pose error {a.pose_err_mm} mm / {a.pose_err_deg} deg")
    print(f"  CONFIRMED {conf_n}: right {s['ok_right']}, WRONG {s['ok_wrong']}; still tentative {s['tentative']}, "
          f"never paired {s['unpaired']}; partners dropped on the way: {s['dropped']}")
    if x_err:
        print(f"  right: 3D cut point off by median {np.median(x_err):.1f} mm (max {max(x_err):.1f})")
    if apart:
        mm = ", ".join(f"{x:.0f}" for x in sorted(apart))
        print(f"  WRONG: 3D cut point off by {mm} mm")
    res = []

    def check(name, ok, detail):
        res.append(ok)
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")

    check(f"confirmed wrong partner <= {MAX_WRONG:.0%}", s["ok_wrong"] <= MAX_WRONG * max(conf_n, 1),
          f"{s['ok_wrong']}/{conf_n} = {s['ok_wrong'] / max(conf_n, 1):.1%}")
    check(f"confirmed right >= {MIN_FOUND:.0%} of the cases where the claw sees the petiole at the end",
          s["ok_right"] >= MIN_FOUND * max(s["visible_end"], 1),
          f"{s['ok_right']}/{s['visible_end']} = {s['ok_right'] / max(s['visible_end'], 1):.0%}")
    if move_err:
        check(f"claw moving: lock within {MOVE_PX} px of the petiole", np.median(move_err) <= MOVE_PX,
              f"median {np.median(move_err):.1f} px, worst case {max(move_err):.1f} px over {len(move_err)} moves")
    print(f"\n{'ALL PASS' if all(res) else 'SOME FAIL'}  ({sum(res)}/{len(res)})")
    if a.windowed:
        for img, uv, got, confirmed in shown:
            v = img.copy()
            if np.isfinite(uv).all():
                cv2.drawMarker(v, tuple(int(x) for x in uv), (255, 0, 0), cv2.MARKER_TILTED_CROSS, 22, 2)
            x, y = (int(q) for q in got)
            cv2.rectangle(v, (x - 14, y - 14), (x + 14, y + 14), (0, 255, 0) if confirmed else (0, 165, 255), 2)
            cv2.putText(v, "claw moving: ORANGE = tentative, GREEN = confirmed, BLUE x = true (q = quit)", (8, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.imshow("check_pair_lock", v)
            if cv2.waitKey(60) & 0xFF == ord("q"):
                break
        cv2.destroyAllWindows()
    raise SystemExit(0 if all(res) else 1)


if __name__ == "__main__":
    main()
