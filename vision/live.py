"""live.py: watch the basil model: a GREEN box at every cut point, a line along the petiole, a thin leaf box.

    python vision/live.py runs/basil_v1/weights/best.pt                   # every rig camera, live
    python vision/live.py runs/basil_v1/weights/best.pt --cam /dev/video2
    python vision/live.py runs/basil_v1/weights/best.pt --images data/images/s20261210_1400   # saved photos:
                                                                           any key = next, q = quit
    python vision/live.py runs/basil_v1/weights/best.pt --images data/real_test --save /tmp/out   # write, no window
Run in the `ripeness` env. --conf sets the leaf threshold (default 0.4, a starting guess, unverified).

Live cameras lock (cut_lock.py): the first cut point at >= --lock confidence (default 0.65) stays put and
follows the plant when the camera moves; every other cut point disappears and the model stops.
Keys: r = release the lock and search again, q = quit. --lock 0 = no lock (every cut point, every frame).
"""
import argparse
import pathlib

import cv2
import numpy as np
from basil import VISION, H, W, draw, predict_rows
from capture import find_cameras, open_cam
from cut_lock import LOCK_CONF, CutLock
from ultralytics import YOLO


def show(model, img, conf):
    rows, c = predict_rows(model.predict(img, conf=conf, verbose=False)[0])
    view = draw(img.copy(), rows, c)
    cv2.putText(view, f"{len(rows)} cut points", (10, H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return view


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights", type=pathlib.Path)
    ap.add_argument("--cam", nargs="*", default=None)
    ap.add_argument("--images", type=pathlib.Path, default=None)
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--lock", type=float, default=LOCK_CONF, help="live: lock confidence; 0 = no lock")
    ap.add_argument("--save", type=pathlib.Path, default=None, help="with --images: write the drawn pictures here")
    a = ap.parse_args()
    weights = a.weights if a.weights.is_absolute() or a.weights.exists() else VISION / a.weights
    model = YOLO(str(weights))

    if a.images:
        folder = a.images if a.images.exists() else VISION / a.images
        for p in sorted(folder.glob("*.jpg")) + sorted(folder.glob("*.png")):
            if a.save:
                a.save.mkdir(parents=True, exist_ok=True)
                img = cv2.imread(str(p))
                s = W / img.shape[1]                     # other cameras' photos: scale to the rig's width
                cv2.imwrite(str(a.save / p.name), show(model, cv2.resize(img, None, fx=s, fy=s), a.conf))
                continue
            cv2.imshow(f"basil model: {p.name}  (any key = next, q = quit)", show(model, cv2.imread(str(p)), a.conf))
            k = cv2.waitKey(0) & 0xFF
            cv2.destroyAllWindows()
            if k == ord("q"):
                break
        return

    cams = {d: d for d in a.cam} if a.cam else find_cameras()
    if not cams:
        raise SystemExit("no camera found: plug the rig cameras into the laptop")
    caps = {n: open_cam(d) for n, d in cams.items()}
    locks = {n: CutLock(a.lock) for n in caps} if a.lock > 0 else {}
    while True:
        views = []
        for n, cap in caps.items():
            ok, f = cap.read()
            if not ok:
                raise SystemExit(f"{n} read failed")
            img = cv2.resize(f, (W, H))
            lock = locks.get(n)
            if lock is None:
                views.append(show(model, img, a.conf))
                continue
            if lock.needs_model:
                rows, c = predict_rows(model.predict(img, conf=a.conf, verbose=False)[0])
                if not lock.update(img, rows, c):
                    view = draw(img.copy(), rows, c)
                    cv2.putText(view, f"{len(rows)} cut points, searching (locks at >= {a.lock:.2f})",
                                (10, H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    views.append(view)
                    continue
            else:
                lock.update(img)
            view = lock.draw(img.copy())
            cv2.putText(view, "1 cut point LOCKED  (r = release)", (10, H - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            views.append(view)
        cv2.imshow("basil model, live  (r = release lock, q = quit)", np.hstack(views))
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if k == ord("r"):
            for lock in locks.values():
                lock.release()
    for cap in caps.values():
        cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
