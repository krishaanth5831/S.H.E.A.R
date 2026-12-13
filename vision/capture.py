"""capture.py: photos of the basil on the rig. SPACE saves one frame from EVERY camera at once, q quits.

Run in the `ripeness` env (Ultralytics + OpenCV), cameras plugged into the laptop:

    python vision/capture.py                              # every UVC camera except the laptop's own
    python vision/capture.py claw=/dev/video2 base=/dev/video4

Each run is one SESSION: vision/data/images/sYYYYMMDD_HHMM/<cam>_<ms>.jpg. Sessions are the unit of the
train/val split (make_dataset.py), so start a new run whenever the light, the plant or a camera spot changes.
Between saves: turn the pot, move the arm so it hides other leaves, change which side faces the camera.
⚠️ For 3D cut points later, the cameras must stay where they are once you start: mark their spots.
"""
import pathlib
import sys
import time

import cv2
import numpy as np
from basil import DATA, H, W

SKIP_NAMES = ("HP FHD Camera",)   # the laptop's built-in webcam (/sys/class/video4linux/video0/name, 2026-12-09)


def find_cameras():
    """name -> /dev/videoN for every capture node except the laptop's own camera."""
    cams = {}
    for node in sorted(pathlib.Path("/sys/class/video4linux").glob("video*")):
        name = (node / "name").read_text().strip()
        index = (node / "index").read_text().strip() if (node / "index").exists() else "0"
        if index != "0" or any(s in name for s in SKIP_NAMES):
            continue   # index 1 = the metadata node of the same camera
        cams[f"cam{len(cams)}"] = f"/dev/{node.name}"
    return cams


def open_cam(dev):
    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))   # ⚠️ YUYV + 2 cams can starve the USB bus
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)   # ⚠️ 1 drops every second frame (so101-remote-teleop, 2026-12-08)
    return cap


def main():
    cams = dict(a.split("=", 1) for a in sys.argv[1:]) if len(sys.argv) > 1 else find_cameras()
    if not cams:
        sys.exit("no camera found: plug the rig cameras into the laptop")
    caps = {name: open_cam(dev) for name, dev in cams.items()}
    print("cameras:", ", ".join(f"{n}={d}" for n, d in cams.items()))

    session = time.strftime("s%Y%m%d_%H%M")
    out = DATA / "images" / session
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    while True:
        frames = {}
        for name, cap in caps.items():
            ok, frame = cap.read()
            if not ok:
                sys.exit(f"{name} ({cams[name]}) read failed: wrong device, or another program holds it")
            frames[name] = cv2.resize(frame, (W, H)) if frame.shape[:2] != (H, W) else frame
        view = np.hstack([cv2.putText(f.copy(), k, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
                          for k, f in frames.items()])
        cv2.imshow(f"basil [{session}]  saved={n}  SPACE=save  q=quit", view)
        k = cv2.waitKey(1) & 0xFF
        if k == ord(" "):
            stamp = int(time.time() * 1000)
            for name, f in frames.items():
                cv2.imwrite(str(out / f"{name}_{stamp}.jpg"), f)
            n += 1
            print(f"saved set {n}")
        elif k == ord("q"):
            break
    for cap in caps.values():
        cap.release()
    cv2.destroyAllWindows()
    print(f"{n} sets in {out}")


if __name__ == "__main__":
    main()
