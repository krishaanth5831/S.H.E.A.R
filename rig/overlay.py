"""overlay.py: the basil cut point drawn into the birdseye frames while teleop records (K7 2026-12-13: "record episodes
using the yolo in the camera feed"; the survey and the claw+birdseye pairing are dropped: the birdseye's cut point is
what counts).

    ov = CutOverlay(weights)        # starts the YOLO worker (ripeness env)
    rgb_drawn, state = ov.step(rgb) # every frame (~5 ms): the newest frame in, the drawn frame + lock state out
    ov.release()                    # forget the lock (also automatic, see RELEASE_LOST_S)
    ov.close()

What gets drawn (markers only, no words: words in the picture are noise to a policy):
- before a lock: a green box around every cut point the model sees (any confidence it returns), and the petiole line;
- once a cut point is seen at >= 0.65 (vision/cut_lock.py, K7's rule): only that one, followed by optical flow every
  frame, green; orange while tracking is lost (held where it was). No other cut point appears until it's released.

YOLO on the CPU takes longer than one 33 ms frame, so it runs in its own thread on the newest frame it can get. Its
answer is about one model-run old: a new lock is seeded on the very frame the model saw and then tracked to the
current frame (CutLock follows from its key frame), so it lands on the right spot.
"""
import pathlib
import sys
import threading
import time

import cv2

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "vision"))
sys.path.insert(0, str(HERE))
from basil import CUT_BOX_PX, GREEN  # noqa: E402
from cut_lock import LOCK_CONF, CutLock  # noqa: E402
from yolo_client import YoloClient  # noqa: E402

DEFAULT_WEIGHTS = HERE.parent / "vision" / "runs" / "basil_synth_v1" / "weights" / "best.pt"   # K7 12-13: "good enough"
RELEASE_LOST_S = 3.0     # a lock whose tracking has been lost this long is released (the leaf was cut or left the
                         # view): new cut points can appear. Design choice, unverified
DET_MAX_AGE_S = 1.0      # model answers older than this aren't drawn (the arm may have moved since). Design choice


class CutOverlay:
    def __init__(self, weights=DEFAULT_WEIGHTS, device="cpu", lock_conf=LOCK_CONF):
        self.yolo = YoloClient(weights, device=device)
        self.yolo.ready()
        self.lock = CutLock(lock_conf)
        self._latest = None                     # (t, rgb) for the model thread
        self._result = None                     # (t, rgb, rows, conf) from it
        self._cv = threading.Condition()
        self._stop = False
        self._held_since = None
        self.model_ms = None
        self._thread = threading.Thread(target=self._run, daemon=True, name="shear-yolo")
        self._thread.start()

    def _run(self):
        last = None
        while True:
            with self._cv:
                self._cv.wait_for(lambda last=last: self._stop or (self._latest is not None
                                                                   and self._latest[0] != last))
                if self._stop:
                    return
                t, rgb = self._latest
            last = t
            t0 = time.monotonic()
            rows, conf = self.yolo(rgb)
            self.model_ms = (time.monotonic() - t0) * 1000
            with self._cv:
                self._result = (t, rgb, rows, conf)

    def release(self):
        self.lock.release()
        self._held_since = None

    def step(self, rgb):
        """rgb: the newest birdseye frame (H, W, 3 uint8 RGB). -> (drawn copy, state dict)."""
        now = time.monotonic()
        with self._cv:
            self._latest = (now, rgb)
            self._cv.notify()
            res, self._result = self._result, None
        if res is not None:
            self._rows = res
        if not self.lock.locked and res is not None:
            _, frame, rows, conf = res
            self.lock.update(frame, rows, conf)        # locks (on the frame the model saw) if any cut >= 0.65
        if self.lock.locked:
            self.lock.update(rgb)                      # follow it to this frame
            if self.lock.held:
                self._held_since = self._held_since or now
                if now - self._held_since > RELEASE_LOST_S:
                    self.release()
            else:
                self._held_since = None
        out = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)       # the markers' colours are BGR (OpenCV's order)
        n = 0
        if self.lock.locked:
            self.lock.draw(out, text=False)
        else:
            rows_res = getattr(self, "_rows", None)
            if rows_res is not None and now - rows_res[0] <= DET_MAX_AGE_S:
                n = _draw_cuts(out, rows_res[2])
        out = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
        st = dict(locked=self.lock.locked, held=bool(self.lock.locked and self.lock.held),
                  conf=self.lock.conf if self.lock.locked else None,
                  cut=None if not self.lock.locked else [float(v) for v in self.lock.cut],
                  shown=n, model_ms=self.model_ms)
        return out, st

    def meta(self):
        return self.yolo.meta()

    def close(self):
        with self._cv:
            self._stop = True
            self._cv.notify()
        self._thread.join(timeout=5)
        self.yolo.close()


def _draw_cuts(img, rows):
    """Every visible cut point: the green box (vision/basil.draw's) + petiole line, no leaf box, no words."""
    r = CUT_BOX_PX // 2
    n = 0
    for _, _, kp in rows:
        (ax, ay, av), (bx, by, bv) = kp
        if av and bv:
            cv2.line(img, (int(ax), int(ay)), (int(bx), int(by)), GREEN, 1)
        if av:
            cv2.rectangle(img, (int(ax) - r, int(ay) - r), (int(ax) + r, int(ay) + r), GREEN, 2)
            n += 1
    return n
