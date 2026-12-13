"""cut_lock.py: hold ONE cut point steady for the policy (K7, 2026-12-13).

The rule:
  1. While nothing is locked, the model runs and every cut point is shown.
  2. The first cut point whose leaf confidence is >= LOCK_CONF becomes THE cut point (the most confident
     one if several pass in the same frame). From then on the model is not run at all: every other cut
     point disappears and no new one can appear.
  3. The locked point is not re-read from the model (that is what made it flicker). It is carried from
     frame to frame by the picture itself: small corners on the plant around the point are followed with
     optical flow, and the point moves the way they move (shift, turn, zoom). So when the camera moves, the
     point stays on the same spot of the plant.
  4. If those corners are lost (the view goes black, the spot leaves the picture), the point stays where it
     was and is drawn orange ("held"). It never jumps to another leaf.
  5. release() (key r in live.py) unlocks; the search starts again.

Plain 2-D image tracking: it does not know depth. A big camera move that shows the plant from a new side
(the near leaves slide past the far ones) can pull it off; it is meant for the small moves of a camera
watching the plant.
"""
import cv2
import numpy as np
from basil import CUT_BOX_PX

LOCK_CONF = 0.65    # K7 2026-12-13: a cut point at >= 65 % leaf confidence locks
WIN_PX = 40         # corners are taken from a (2 WIN_PX)^2 patch around the point. Guess, unverified
MAX_CORNERS = 60    # corners per patch. Guess, unverified
MIN_PTS = 6         # fewer corners left than this = re-take them (or hold the point if none come)
FB_PX = 1.0         # forward-backward check: a corner that does not track back to within 1 px is dropped
RANSAC_PX = 2.0     # corners more than 2 px off the common move (other leaves, background) are ignored
LK = dict(winSize=(21, 21), maxLevel=4,      # 4 pyramid levels: follows moves of up to ~100 px per frame
          criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))

GREEN, ORANGE = (0, 255, 0), (0, 165, 255)


def _gray(img):
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


class CutLock:
    def __init__(self, lock_conf=LOCK_CONF):
        self.lock_conf = lock_conf
        self.release()

    def release(self):
        self.locked = False
        self.cut = self.joint = None          # current spots, pixels (x, y)
        self.conf = None                      # the model's confidence when it locked
        self.held = False                     # True = tracking lost, point held where it was
        self._prev = None                     # previous grey frame
        self._key = None                      # (cut, joint, corners) in the frame the corners were taken in
        self._pts = None                      # those corners, now

    @property
    def needs_model(self):
        return not self.locked

    def update(self, frame, rows=None, conf=None):
        """One frame. Before the lock pass the model's rows/conf; after it they are ignored."""
        g = _gray(frame)
        if not self.locked:
            best = None
            for (_, _, kp), c in zip(rows or [], conf or []):
                (x, y, v), (jx, jy, jv) = kp
                if v and c >= self.lock_conf and (best is None or c > best[0]):
                    best = (c, (x, y), (jx, jy) if jv else None)
            if best is not None:
                self.lock_at(g, best[1], best[2], best[0])
            self._prev = g
            return self.locked
        self._track(g)
        self._prev = g
        return True

    def lock_at(self, frame, cut, joint, conf):
        """Lock on a given cut point (pair_lock.py: the same petiole another camera locked)."""
        self.release()
        self.locked, self.conf = True, float(conf)
        self.cut = np.float32(cut)
        self.joint = None if joint is None else np.float32(joint)
        self._prev = _gray(frame)
        self._seed(self._prev)

    # ---- tracking --------------------------------------------------------------------------------
    def _seed(self, g):
        """Take fresh corners around the current point; this frame becomes the key frame."""
        h, w = g.shape
        x, y = self.cut
        mask = np.zeros_like(g)
        cv2.rectangle(mask, (int(x) - WIN_PX, int(y) - WIN_PX), (int(x) + WIN_PX, int(y) + WIN_PX), 255, -1)
        p = cv2.goodFeaturesToTrack(g, MAX_CORNERS, 0.01, 4, mask=mask) if 0 <= x < w and 0 <= y < h else None
        if p is None or len(p) < MIN_PTS:
            self._key = self._pts = None
            return False
        p = p.reshape(-1, 2)
        self._key = (self.cut.copy(), None if self.joint is None else self.joint.copy(), p.copy())
        self._pts = p.copy()
        return True

    def _track(self, g):
        if self._pts is None and not self._seed(self._prev):
            self.held = True
            return
        p0 = self._pts.reshape(-1, 1, 2)
        p1, st, _ = cv2.calcOpticalFlowPyrLK(self._prev, g, p0, None, **LK)
        pb, st2, _ = cv2.calcOpticalFlowPyrLK(g, self._prev, p1, None, **LK)
        ok = (st.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm((pb - p0).reshape(-1, 2), axis=1) < FB_PX)
        key_cut, key_joint, key_pts = self._key
        if ok.sum() >= MIN_PTS:
            # the move from the KEY frame (not from the last frame): small errors do not add up over time
            m, inl = cv2.estimateAffinePartial2D(key_pts[ok], p1.reshape(-1, 2)[ok], method=cv2.RANSAC,
                                                 ransacReprojThreshold=RANSAC_PX)
            if m is not None and inl.sum() >= MIN_PTS:
                self.cut = (m[:, :2] @ key_cut + m[:, 2]).astype(np.float32)
                if key_joint is not None:
                    self.joint = (m[:, :2] @ key_joint + m[:, 2]).astype(np.float32)
                keep = np.flatnonzero(ok)[inl.ravel() == 1]
                self._key = (key_cut, key_joint, key_pts[keep])
                self._pts = p1.reshape(-1, 2)[keep]
                self.held = False
                if len(keep) < 2 * MIN_PTS:          # running low: re-take corners around where it is now
                    self._seed(g)
                return
        # lost this frame: hold the point, try fresh corners in this frame next time
        self.held = True
        self._seed(g)

    # ---- drawing ---------------------------------------------------------------------------------
    def draw(self, img, text=True):
        """text=False: the markers only (recorded frames: words in the picture are noise to a policy)."""
        col = ORANGE if self.held else GREEN
        x, y = (int(round(v)) for v in self.cut)
        if self.joint is not None:
            cv2.line(img, (x, y), tuple(int(round(v)) for v in self.joint), col, 2)
        r = CUT_BOX_PX // 2 + 4
        cv2.rectangle(img, (x - r, y - r), (x + r, y + r), col, 3)
        cv2.drawMarker(img, (x, y), col, cv2.MARKER_CROSS, 10, 1)
        if text:
            tag = f"LOCKED {self.conf:.2f}" + ("  (held: tracking lost)" if self.held else "")
            cv2.putText(img, tag, (x - r, y - r - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
        return img
