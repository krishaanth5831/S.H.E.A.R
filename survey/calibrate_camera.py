"""calibrate_camera.py: measure the claw camera's lens with a printed checkerboard -> survey/camera_claw.json.
Until this has run, the survey uses the sim's lens GUESS (sim/lens.py, from the InnoMaker spec), and every 3D cut
point carries that guess's error. lerobot env (OpenCV); the same fisheye model as sim/lens.py (k1..k4).

    python survey/calibrate_camera.py --source /dev/video2                    # a camera on the laptop
    python survey/calibrate_camera.py --source remote --host so101-pi.local   # the claw camera on the Pi (its host
                                                                              # must be running; the arm isn't moved)
SPACE = keep this frame (only when the board is found: its corners turn colourful), c = calibrate and save, q = quit.
Hold the board at many angles and distances, into every corner of the picture; ~20 frames.

The board: inner corners COLS x ROWS, squares SQUARE_M wide. Print it flat (no "fit to page"), measure a square with a
ruler and pass --square if it differs.
"""
import argparse
import json
import pathlib
import sys
import time

import cv2
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "camera_claw.json"
COLS, ROWS = 9, 6            # inner corners of OpenCV's standard 10 x 7 board (design choice)
SQUARE_M = 0.025             # printed square side (design choice: measure yours)
W, H = 640, 480              # the rig's camera frames (sim/lens.py)
TELEOP = pathlib.Path.home() / "Desktop/personal_projects/github/vinea-so101/so101-remote-teleop"


def frames(source, host):
    if source == "remote":
        sys.path.insert(0, str(TELEOP))
        from rtele.client import RemoteFollower
        f = RemoteFollower(host, units="m100")      # receives only: no command is ever sent from here
        try:
            while True:
                f.poll(0.1)
                img = f.frames.get("claw")
                if img is not None:
                    yield img.copy()
        finally:
            f.close()
    else:
        cap = cv2.VideoCapture(source, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
        try:
            while True:
                ok, img = cap.read()
                if not ok:
                    raise SystemExit(f"{source}: read failed")
                yield img
        finally:
            cap.release()


def calibrate(corners, size, square):
    obj = np.zeros((1, COLS * ROWS, 3), np.float64)
    obj[0, :, :2] = np.mgrid[0:COLS, 0:ROWS].T.reshape(-1, 2) * square
    K, D = np.zeros((3, 3)), np.zeros((4, 1))
    flags = cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_FIX_SKEW | cv2.fisheye.CALIB_CHECK_COND
    rms, K, D, _, _ = cv2.fisheye.calibrate([obj] * len(corners), [c.reshape(1, -1, 2).astype(np.float64)
                                                                  for c in corners], size, K, D, flags=flags,
                                            criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6))
    return rms, K, D.ravel()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="/dev/videoN or remote")
    ap.add_argument("--host", default="so101-pi.local")
    ap.add_argument("--square", type=float, default=SQUARE_M)
    a = ap.parse_args()
    kept, size = [], None
    for img in frames(a.source, a.host):
        size = (img.shape[1], img.shape[0])
        grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(grey, (COLS, ROWS), cv2.CALIB_CB_ADAPTIVE_THRESH
                                                   + cv2.CALIB_CB_NORMALIZE_IMAGE + cv2.CALIB_CB_FAST_CHECK)
        view = img.copy()
        if found:
            corners = cv2.cornerSubPix(grey, corners, (5, 5), (-1, -1),
                                       (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01))
            cv2.drawChessboardCorners(view, (COLS, ROWS), corners, found)
        for c in kept:
            for p in c.reshape(-1, 2)[::8]:
                cv2.circle(view, (int(p[0]), int(p[1])), 2, (0, 255, 255), -1)
        cv2.putText(view, f"kept {len(kept)}  SPACE keep  c calibrate  q quit", (8, 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255, 255, 255), 1)
        cv2.imshow("calibrate the claw camera", view)
        k = cv2.waitKey(1) & 0xFF
        if k == ord(" ") and found:
            kept.append(corners)
        elif k == ord("c") and len(kept) >= 8:
            break
        elif k == ord("q"):
            return
    cv2.destroyAllWindows()
    rms, K, D = calibrate(kept, size, a.square)
    print(f"rms reprojection error {rms:.2f} px over {len(kept)} frames  (under ~0.5 px is good)")
    OUT.write_text(json.dumps(dict(K=K.tolist(), D=D.tolist(), size=list(size), rms_px=rms,
                                   source=f"checkerboard {COLS}x{ROWS} @ {a.square} m, {len(kept)} frames, "
                                          f"{time.strftime('%Y-%m-%d')}, {a.source}"), indent=1) + "\n")
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
