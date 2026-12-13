"""detect.py: the basil model on every picture of a survey run -> detections.json. Run in the `ripeness` env (it has
Ultralytics; the lerobot env, which has MuJoCo, doesn't).

    python survey/detect.py survey/runs/<time>                                   # vision/runs/basil_synth_v0 by default
    python survey/detect.py survey/runs/<time> --weights vision/runs/basil_v1/weights/best.pt --windowed

Each picture is turned upright first (the wrist rolls; the model only saw upright plants, upright.py), the model
runs, and the boxes and keypoints are mapped back to the original picture.
Keypoint visibility from the model's keypoint confidence: >= KP_SEEN = 2 (seen), >= KP_GUESS = 1 (placed but not
trusted as seen), below = 0.
"""
import argparse
import json
import pathlib
import sys

import cv2
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "vision"))
sys.path.insert(0, str(HERE))
import upright  # noqa: E402
from basil import draw  # noqa: E402

DEFAULT_WEIGHTS = HERE.parent / "vision" / "runs" / "basil_synth_v0" / "weights" / "best.pt"
CONF = 0.4               # leaf threshold (vision/live.py's default, a starting guess, unverified)
KP_SEEN = 0.5            # vision/basil.py predict_rows' kpt_conf
KP_GUESS = 0.2           # guess, unverified


def detect(model, img, roll_deg, conf=CONF):
    h, w = img.shape[:2]
    A = upright.turn_matrix(roll_deg, w, h)
    up = cv2.warpAffine(img, A, (w, h), borderMode=cv2.BORDER_CONSTANT)
    res = model.predict(up, conf=conf, verbose=False)[0]
    out = []
    if res.boxes is None or len(res.boxes) == 0:
        return out
    boxes = res.boxes.xyxy.cpu().numpy()
    cls = res.boxes.cls.cpu().numpy().astype(int)
    bconf = res.boxes.conf.cpu().numpy()
    kxy = res.keypoints.xy.cpu().numpy()
    kc = res.keypoints.conf.cpu().numpy() if res.keypoints.conf is not None else np.ones(kxy.shape[:2])
    for i in range(len(boxes)):
        x0, y0, x1, y1 = boxes[i]
        corners = upright.unturn(A, [[x0, y0], [x1, y0], [x0, y1], [x1, y1]])
        kp_xy = upright.unturn(A, kxy[i])
        kp = []
        for j in range(2):
            c = float(kc[i, j])
            v = 2 if c >= KP_SEEN else 1 if c >= KP_GUESS else 0
            kp.append([float(kp_xy[j, 0]), float(kp_xy[j, 1]), v, round(c, 3)])
        out.append(dict(cls=int(cls[i]), conf=round(float(bconf[i]), 3),
                        box=[float(corners[:, 0].min()), float(corners[:, 1].min()),
                             float(corners[:, 0].max()), float(corners[:, 1].max())], kp=kp))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=pathlib.Path)
    ap.add_argument("--weights", type=pathlib.Path, default=DEFAULT_WEIGHTS)
    ap.add_argument("--conf", type=float, default=CONF)
    ap.add_argument("--windowed", action="store_true")
    a = ap.parse_args()
    from ultralytics import YOLO
    model = YOLO(str(a.weights))
    rec = json.loads((a.run / "views.json").read_text())
    out = dict(weights=str(a.weights), conf=a.conf, views={})
    for v in rec["views"]:
        if not v.get("image"):
            continue
        img = cv2.imread(str(a.run / v["image"]))
        dets = detect(model, img, v["roll_deg"], a.conf)
        out["views"][str(v["i"])] = dets
        print(f"view {v['i']}: {len(dets)} leaves (picture turned {v['roll_deg']:+.0f} deg for the model)")
        if a.windowed:
            rows = [(d["cls"], tuple(d["box"]), [tuple(k[:3]) for k in d["kp"]]) for d in dets]
            cv2.imshow("detect (any key = next, q = quit)", draw(img.copy(), rows, [d["conf"] for d in dets]))
            if cv2.waitKey(0) & 0xFF == ord("q"):
                break
    (a.run / "detections.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"-> {a.run / 'detections.json'}")


if __name__ == "__main__":
    main()
