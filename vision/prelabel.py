"""prelabel.py: let a trained basil model draft the labels of the photos that have none, to fix in label.py.

    python vision/prelabel.py runs/basil_v1/weights/best.pt            # every session
    python vision/prelabel.py runs/basil_v1/weights/best.pt s20261211_0930

Writes data/labels_pre/<session>/<photo>.txt only. label.py opens those when a photo has no real label yet;
SPACE there saves your corrected version into data/labels/. A draft is never trained on by itself.
"""
import sys

from basil import DATA, VISION, predict_rows, write_rows
from label import label_path, photos
from ultralytics import YOLO

CONF = 0.25   # low on purpose: deleting a wrong box is quicker than drawing a missed one (design choice)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    w = sys.argv[1] if sys.argv[1].startswith("/") else str(VISION / sys.argv[1])
    model = YOLO(w)
    todo = [p for p in photos(sys.argv[2] if len(sys.argv) > 2 else None) if not label_path(p).exists()]
    for p in todo:
        rows, _ = predict_rows(model.predict(str(p), conf=CONF, verbose=False)[0])
        write_rows(label_path(p, "labels_pre"), rows)
    print(f"{len(todo)} drafts in {DATA / 'labels_pre'}")
