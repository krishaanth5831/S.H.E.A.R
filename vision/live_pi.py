"""live_pi.py: the rig's own cameras (claw + birdseye, on the Raspberry Pi) with the basil model and the pair lock.

    # on the Pi, the arm READ-ONLY (torque off: it never moves, you can pose it by hand):
    #   cd so101-remote-teleop && source .venv/bin/activate && python -m rtele.host --mode readonly
    python vision/live_pi.py runs/basil_synth_v1/weights/best.pt                 # ripeness env
    python vision/live_pi.py runs/basil_synth_v1/weights/best.pt --pi so101-pi.local --conf 0.4

The rule (pair_lock.py, K7 2026-12-13): the first petiole seen at >= 0.65 in either camera locks; the other camera
then locks the SAME petiole (found by geometry), all other cut points vanish and no new ones come. With both locked
the window shows the cut point in 3D (arm base frame, m).

Camera poses: the claw's from the arm's measured joints every frame (survey/rig.py: ⚠️ its wrist mount and lens are
the sim's, unverified); the birdseye's from survey/camera_birdseye.json (survey/calibrate_birdseye.py). Without that
file the birdseye still locks, but the claw can't be told which petiole is the same (it says so).

Keys: r = release the lock, s = save a survey view (the claw picture + the measured joints, into
survey/runs/hand_<time>/: then survey/detect.py and survey/fuse.py run on it as on an arm survey), q = quit.
"""
import argparse
import json
import pathlib
import sys
import time

import cv2
import numpy as np
from basil import VISION, draw, predict_rows
from cut_lock import LOCK_CONF
from pair_lock import CamGeom, PairLock
from ultralytics import YOLO

SHEAR = VISION.parent
sys.path.insert(0, str(SHEAR / "survey"))
sys.path.insert(0, str(SHEAR.parent / "so101-remote-teleop"))
import rig as rg  # noqa: E402
import upright  # noqa: E402

BIRDSEYE_FILE = SHEAR / "survey" / "camera_birdseye.json"
NAMES = ("claw", "birdseye")


def birdseye_geom(lens):
    if not BIRDSEYE_FILE.exists():
        return None
    v = json.loads(BIRDSEYE_FILE.read_text())
    return CamGeom(lens, v["C"], v["R"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights", type=pathlib.Path)
    ap.add_argument("--pi", default="so101-pi.local")
    ap.add_argument("--conf", type=float, default=0.4, help="cut points drawn while searching")
    ap.add_argument("--lock", type=float, default=LOCK_CONF)
    a = ap.parse_args()
    from rtele.client import RemoteFollower
    from rtele.protocol import KEYS

    weights = a.weights if a.weights.is_absolute() or a.weights.exists() else VISION / a.weights
    model = YOLO(str(weights))
    r = rg.Rig()
    geo_b = birdseye_geom(r.lens)
    f = RemoteFollower(a.pi, units="m100")
    pl = PairLock(NAMES, a.lock)
    survey_dir, survey_views = None, []
    print(f"birdseye pose: {'from ' + BIRDSEYE_FILE.name if geo_b else 'NONE (run survey/calibrate_birdseye.py)'}")
    t_last = time.monotonic()
    while True:
        f.poll(0.05)
        frames = {n: f.frames.get(n) for n in NAMES}
        st = f.header.get("state") if f.header else None
        if any(v is None for v in frames.values()) or not st:
            if time.monotonic() - t_last > 5:
                raise SystemExit(f"no pictures or arm state from {a.pi}: is rtele.host running (--mode readonly)?")
            continue
        t_last = time.monotonic()
        frames = {n: v.copy() for n, v in frames.items()}
        q = r.from_norm([st[k] for k in KEYS])
        C, R = r.camera_pose(q)
        geoms = {"claw": CamGeom(r.lens, C, R), "birdseye": geo_b}
        dets = {}
        for n in NAMES:
            # after the first lock the other camera's model only helps if the pair can be found (both poses known)
            if pl.needs_model(n) and (pl.first is None or all(g is not None for g in geoms.values())):
                dets[n] = predict_rows(model.predict(frames[n], conf=a.conf, verbose=False)[0])
        pl.update(frames, dets, geoms)
        views = []
        for n in NAMES:
            v = frames[n].copy()
            if pl.first is None and n in dets:
                draw(v, *dets[n])                       # searching: every cut point, as live.py
                msg = f"{n}: {len(dets[n][0])} cut points, searching (locks at >= {a.lock:.2f})"
            else:
                pl.draw(n, v)
                if pl.locks[n].locked:
                    msg = f"{n}: LOCKED" + ("" if pl.confirmed or not pl.both else " (tentative)")
                else:
                    msg = f"{n}: waiting for the same petiole"
            cv2.putText(v, msg, (8, v.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
            views.append(v)
        foot = "r = release   s = save survey view   q = quit"
        if survey_dir:
            foot += f"   ({len(survey_views)} survey views in {survey_dir.name})"
        img = np.hstack(views)
        cv2.putText(img, foot, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.imshow("basil: claw | birdseye (the Pi's cameras)", img)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if k == ord("r"):
            pl.release()
        if k == ord("s"):
            if survey_dir is None:
                survey_dir = rg.SURVEY / "runs" / time.strftime("hand_%Y%m%d_%H%M%S")
                survey_dir.mkdir(parents=True, exist_ok=True)
            i = len(survey_views)
            name = f"view_{i:02d}.jpg"
            cv2.imwrite(str(survey_dir / name), frames["claw"])
            survey_views.append(dict(i=i, image=name, q_rad=[float(x) for x in q], norm=[float(st[k]) for k in KEYS],
                                     cam=[float(x) for x in C], R=[[float(x) for x in row] for row in R],
                                     roll_deg=round(upright.roll_deg(R), 2)))
            rec = dict(plan=None, made=time.strftime("%Y-%m-%d %H:%M:%S"), arm="hand (read-only host)",
                       camera="remote:claw", setup=rg.Setup.load().__dict__, lens=r.lens.source, synth_seed=None,
                       views=survey_views)
            (survey_dir / "views.json").write_text(json.dumps(rec, indent=1) + "\n")
            print(f"survey view {i} saved: joints (deg) {np.degrees(q).round(1).tolist()}")
    f.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
