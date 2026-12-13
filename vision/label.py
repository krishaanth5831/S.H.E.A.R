"""label.py: click-label the basil photos (a leaf box + its cut point + a point along its petiole).

    python vision/label.py                 # every session, starting at the first photo without labels
    python vision/label.py s20261210_1400  # one session

Per leaf, in this order:
  1. drag a box around the whole leaf (blade + petiole)      left button down - drag - up
  2. click the CUT POINT: where the petiole meets the stem    left click
  3. click where the petiole meets the leaf BLADE              left click
Keys:
  y      the next leaf is YELLOW (toggles; shown top left)    h   the next point is HIDDEN (behind a leaf):
  u      undo the last step                                       click where it is anyway
  right click inside a box: delete that leaf                  e   delete every leaf on this photo
  SPACE  save + next photo        b  save + previous photo    q   save + quit
⚠️ Label EVERY leaf you can see on a photo, also small ones and ones you'd never cut: an unlabelled leaf
teaches the model "this is background". Too many leaves? Thin the pot to a few stems first.

Starts from the model's pre-labels (data/labels_pre/, written by prelabel.py) when a photo has no labels yet:
fix them, then SPACE. Saves to data/labels/<session>/<photo>.txt.
"""
import sys

import cv2
from basil import CLASSES, DATA, H, W, draw, read_rows, write_rows

SCALE = 2          # the photo is shown 2x for precise clicks (design choice: 1280x960 fits a 1080p screen)
WIN = "basil labels"


def closed():
    """True once the window was closed with X. ⚠️ Qt raises instead of returning -1 on some builds
    (so101-remote-teleop, 2026-12-08), so both count as closed."""
    try:
        return cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


class State:
    def __init__(self):
        self.rows, self.cls, self.hidden = [], 0, False
        self.box = None            # the leaf being made: [x0, y0, x1, y1]
        self.kp = []               # its keypoints so far
        self.drag = None


def photos(session=None):
    sessions = [DATA / "images" / session] if session else sorted((DATA / "images").glob("s*"))
    return [p for s in sessions for p in sorted(s.glob("*.jpg"))]


def label_path(photo, kind="labels"):
    return DATA / kind / photo.parent.name / (photo.stem + ".txt")


def on_mouse(ev, x, y, flags, st):
    x, y = x / SCALE, y / SCALE
    if ev == cv2.EVENT_RBUTTONDOWN:
        hits = [i for i, (_, (x0, y0, x1, y1), _) in enumerate(st.rows) if x0 <= x <= x1 and y0 <= y <= y1]
        if hits:   # the smallest box under the click
            st.rows.pop(min(hits, key=lambda i: (st.rows[i][1][2] - st.rows[i][1][0]) *
                                                (st.rows[i][1][3] - st.rows[i][1][1])))
    elif st.box is None:
        if ev == cv2.EVENT_LBUTTONDOWN:
            st.drag = [x, y, x, y]
        elif ev == cv2.EVENT_MOUSEMOVE and st.drag:
            st.drag[2:] = [x, y]
        elif ev == cv2.EVENT_LBUTTONUP and st.drag:
            st.drag[2:] = [x, y]
            if abs(st.drag[2] - st.drag[0]) > 4 and abs(st.drag[3] - st.drag[1]) > 4:   # not a stray click
                st.box = st.drag
            st.drag = None
    elif ev == cv2.EVENT_LBUTTONDOWN:
        st.kp.append((x, y, 1 if st.hidden else 2))
        st.hidden = False
        if len(st.kp) == 2:
            x0, y0, x1, y1 = st.box
            st.rows.append((st.cls, (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)), st.kp))
            st.box, st.kp = None, []


def main():
    session = sys.argv[1] if len(sys.argv) > 1 else None
    ps = photos(session)
    if not ps:
        sys.exit(f"no photos under {DATA / 'images'}: take some with vision/capture.py first")
    i = next((k for k, p in enumerate(ps) if not label_path(p).exists()), 0)
    st = State()
    cv2.namedWindow(WIN)
    cv2.setMouseCallback(WIN, on_mouse, st)

    def load(k):
        p = ps[k]
        st.rows = read_rows(label_path(p)) if label_path(p).exists() else read_rows(label_path(p, "labels_pre"))
        st.box, st.kp, st.drag = None, [], None
        return cv2.imread(str(p))

    img = load(i)
    while True:
        view = draw(img.copy(), st.rows)
        if st.drag or st.box:
            x0, y0, x1, y1 = st.drag or st.box
            cv2.rectangle(view, (int(x0), int(y0)), (int(x1), int(y1)), (255, 255, 255), 1)
        for x, y, v in st.kp:
            cv2.circle(view, (int(x), int(y)), 4, (0, 255, 0) if v == 2 else (0, 0, 255), -1)
        step = "drag a leaf box" if st.box is None else ("click the CUT POINT" if not st.kp else
                                                         "click where the petiole meets the BLADE")
        done = sum(label_path(p).exists() for p in ps)
        hud = (f"{i + 1}/{len(ps)} {ps[i].parent.name}/{ps[i].name}  labelled {done}  |  next: {CLASSES[st.cls]}"
               f"{'  HIDDEN' if st.hidden else ''}  |  {step}")
        view = cv2.resize(view, (W * SCALE, H * SCALE), interpolation=cv2.INTER_NEAREST)
        cv2.putText(view, hud, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
        cv2.putText(view, hud, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.imshow(WIN, view)
        k = cv2.waitKey(20) & 0xFF
        if k == ord("y"):
            st.cls = 1 - st.cls
        elif k == ord("h"):
            st.hidden = not st.hidden
        elif k == ord("u"):
            if st.kp:
                st.kp.pop()
            elif st.box:
                st.box = None
            elif st.rows:
                st.rows.pop()
        elif k == ord("e"):
            st.rows, st.box, st.kp = [], None, []
        elif k in (ord(" "), ord("b"), ord("q")):
            if st.box is None:     # a half-made leaf is dropped, never saved
                write_rows(label_path(ps[i]), st.rows)
            if k == ord("q") or closed():
                break
            i = min(i + 1, len(ps) - 1) if k == ord(" ") else max(i - 1, 0)
            img = load(i)
        if closed():   # closed with X: nothing more is saved
            break
    cv2.destroyAllWindows()
    print(f"{sum(label_path(p).exists() for p in ps)} of {len(ps)} photos labelled")


if __name__ == "__main__":
    main()
