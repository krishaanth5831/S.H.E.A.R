"""pair_lock.py: the claw camera and the birdseye camera lock the SAME petiole (K7, 2026-12-13).

The rule (K7): no leaf picking. The plant is too dense and there's too little training data for a finer rule, so
the first petiole the model sees at >= 65 % confidence, in either camera, is THE cut. Then:
  1. That camera locks it (cut_lock.CutLock: it stays put and follows the plant, the model stops there).
  2. The other camera must lock the same petiole, not its own favourite. The locked point is a line of sight from
     the first camera (a ray in the arm's base frame). In the other camera that ray is a curve: the petiole is
     somewhere on it. The model runs there and, of its petioles (any confidence >= MATCH_CONF), the one whose rays
     meet the first camera's rays within PAIR_GAP_M at BOTH ends (the cut point and where the petiole meets the
     blade) is the same petiole. ⚠️ One end alone is not enough in a dense plant: on drawn plants another leaf's
     cut-point ray passed within 0.6 mm in 10 % of the cases (12-13); with both ends the closest wrong leaf was
     2.1 mm (5 %) / 0.8 mm (1 %) away. So the first lock needs both ends seen. If two petioles fit about equally,
     it waits (a wrong partner is worse than none). Nothing else is drawn in that camera meanwhile.
  3. Once both are locked, both follow the plant by themselves (optical flow), and the two rays give the cut point
     in 3D (base frame, m): `self.X`, what the policy needs. `self.gap` says how well the two still agree; past
     DRIFT_GAP_M the pair is flagged.
  4. A partner found in ONE frame is only TENTATIVE (drawn with "tentative"; `self.X` stays None, so nothing may
     cut it). Two rays can meet by coincidence; when a camera then looks from a new direction, a coincidental
     partner's ray slides off the first camera's ray while the true one stays on it. So the pair is CONFIRMED once
     one camera's view of the point has turned by CONFIRM_DEG with both ends' rays staying within CONFIRM_GAP_M all
     along; if they part by more, the partner is dropped and the search goes on. With both cameras still, it stays
     tentative: that is the honest answer. (Drawn plants 12-13: single-frame pairing picked a wrong leaf in 14 % of
     the pairs with exact camera poses, 20 % with the birdseye 3.5 mm / 0.5 deg off.)
  5. Confirmed, and one camera loses its petiole (hidden behind a leaf, moved off): it is put back where the 3D point
     projects (the claw's pose comes from the joints) and drawn "re-found by geometry" (only as good as the poses).

Camera poses: each camera needs a CamGeom (its lens, centre and axes in the arm's base frame). The claw's comes from
the measured joint angles every frame (survey/rig.py); the birdseye's from survey/calibrate_birdseye.py. Without a
pose for both cameras there is no way to tell which petiole is the same, so the second camera does not lock.

⚠️ Every pose rests on guesses until calibrated: the claw's mount on the wrist (rig.CLAW_*), the lens (both cameras are
the same model, Innomaker U20CAM: sim/lens.py's claw guess until survey/calibrate_camera.py has run).
"""
import pathlib
import sys

import cv2
import numpy as np
from cut_lock import LOCK_CONF, CutLock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "sim"))
from lens import Lens  # noqa: E402

MATCH_CONF = 0.25    # the other camera's partner may be seen less surely (it is found by geometry). Guess, unverified
PAIR_GAP_M = 0.003   # both ends' rays must pass this close. Drawn plants: right ~0-1 mm, wrong p5 2.1 mm (12-13).
                     # ⚠️ needs the cameras' poses to a few mm: with today's guessed poses expect "waiting"
AMBIGUOUS = 0.6      # with a runner-up inside PAIR_GAP_M too, the best gap must be < 0.6 x its gap. Guess
DRIFT_GAP_M = 0.012  # confirmed, and the rays now miss each other by this much: the pair is dropped. Guess
# A coincidental partner's gap grows only ~0.3 mm per degree the view turns (drawn plants 12-13: 1 mm at pairing,
# 2 at 9 deg, 4 at 15, 7 at 22), so the view must turn a LOT before a pair can be trusted.
CONFIRM_DEG = 20.0   # a camera's view of the pairing point must turn this much to confirm. From the drawn plants
MIN_RAY_DEG = 20.0   # the two cameras' rays must cross at >= this: nearly parallel rays "meet" all along their length,
                     # so any leaf on the line fits (survey/fuse.py WIDE_DEG, same value, from the drawn plants)
CONFIRM_GAP_M = 0.004   # ... with both ends' rays within this all along (PAIR_GAP_M + 1 mm: poses drift). Guess
DEPTH_M = (0.05, 1.5)   # the first camera's ray is searched between these distances (the rig's size)
GREEN, ORANGE, CYAN = (0, 255, 0), (0, 165, 255), (255, 255, 0)


class CamGeom:
    """A camera's lens and pose in the arm's base frame: C (3,), R (3x3, columns = OpenCV camera axes)."""

    def __init__(self, lens: Lens, C, R):
        self.lens, self.C, self.R = lens, np.asarray(C, float), np.asarray(R, float)

    def project(self, P):
        return self.lens.project((np.atleast_2d(P) - self.C) @ self.R)

    def ray(self, uv):
        """Pixel (2,) -> unit direction (3,) in the base frame (fisheye model, as survey/rig.Rig.ray)."""
        K = self.lens.K
        a, b = (uv[0] - K[0, 2]) / K[0, 0], (uv[1] - K[1, 2]) / K[1, 1]
        rd = np.hypot(a, b)
        s = np.tan(self.lens.theta(np.array([rd]))[0]) / rd if rd > 1e-9 else 1.0
        d = self.R @ np.array([a * s, b * s, 1.0])
        return d / np.linalg.norm(d)


def meet(C1, d1, C2, d2):
    """The point midway between two rays where they pass closest, the gap there, and both depths."""
    w = C1 - C2
    a, b, c, d, e = d1 @ d1, d1 @ d2, d2 @ d2, d1 @ w, d2 @ w
    den = a * c - b * b
    if den < 1e-9:                                  # parallel: no depth
        return None, np.inf, -1, -1
    t1, t2 = (b * e - c * d) / den, (a * e - b * d) / den
    p1, p2 = C1 + t1 * d1, C2 + t2 * d2
    return (p1 + p2) / 2, float(np.linalg.norm(p1 - p2)), t1, t2


def _angle(u, v):
    c = u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12)
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


class PairLock:
    def __init__(self, names=("claw", "birdseye"), lock_conf=LOCK_CONF):
        self.names = tuple(names)
        self.lock_conf = lock_conf
        self.release()

    def release(self):
        self.locks = {n: CutLock(self.lock_conf) for n in self.names}
        self.first = None          # the camera that saw the petiole at >= lock_conf
        self.X = self.gap = None   # the 3D cut point (base frame, m) and how far the two rays miss each other
        self._X_good = None        # the last 3D cut point the two cameras agreed on (re-finds a lost lock)
        self.confirmed = False     # the pair survived a change of view (point 4 above); only then is X set
        self._pair_C = None        # the cameras' centres when the pair was made
        # the point where the rays met then: the turn is measured around it. ⚠️ Not the current meeting point: a
        # coincidental one slides toward the camera and fakes a big turn (12-13: "9 deg" after 2 frames)
        self._X0 = None
        self.swept_deg = 0.0       # how far a camera's view of the point has turned since
        self.note = {n: "" for n in self.names}
        self._curve = {}

    def needs_model(self, n):
        return not self.locks[n].locked

    @property
    def both(self):
        return all(lk.locked for lk in self.locks.values())

    def update(self, frames, dets, geoms, track=True):
        """frames {name: image}; dets {name: (rows, conf)} for the cameras that needed the model;
        geoms {name: CamGeom or None} for this frame.
        track=False: only offer these detections (lock / pair), for a model that runs behind the cameras
        (rig/vision_worker.py): new locks are seeded on these older frames, and the next update() with the newest
        frames carries them forward. Existing locks are left alone."""
        if track:
            for n, lk in self.locks.items():
                if lk.locked:
                    lk.update(frames[n])
        if self.first is None:
            best = None
            for n in self.names:
                rows, conf = dets.get(n, ([], []))
                for (_, _, kp), c in zip(rows, conf):
                    if kp[0][2] and kp[1][2] and c >= self.lock_conf and (best is None or c > best[1]):
                        best = (n, c, kp)
            if best is not None:
                n, c, kp = best
                self.locks[n].lock_at(frames[n], kp[0][:2], kp[1][:2] if kp[1][2] else None, c)
                self.first = n
        if self.first is not None and not self.both:
            self._pair(frames, dets, geoms)
        if not track:
            return
        if self.both and self.confirmed and self._X_good is not None:
            for n, lk in self.locks.items():
                g = geoms.get(n)
                if lk.held and g is not None:          # lost: put it back where the agreed 3D point is now seen
                    uv = g.project(self._X_good)[0]
                    h, w = frames[n].shape[:2]
                    if np.isfinite(uv).all() and 0 <= uv[0] < w and 0 <= uv[1] < h:
                        lk.lock_at(frames[n], uv, None, lk.conf)
                        self.note[n] = "re-found by geometry"
        self.X = self.gap = None
        if self.both and all(geoms.get(n) is not None for n in self.names):
            a, b = self.names
            ga, gb = geoms[a], geoms[b]
            la, lb = self.locks[a], self.locks[b]
            X, gap, _, _ = meet(ga.C, ga.ray(la.cut), gb.C, gb.ray(lb.cut))
            if la.joint is not None and lb.joint is not None:
                gap = max(gap, meet(ga.C, ga.ray(la.joint), gb.C, gb.ray(lb.joint))[1])
            if X is None:
                return
            if self._pair_C is None:
                self._pair_C = {n: geoms[n].C.copy() for n in self.names}
                self._X0 = X.copy()
            self.swept_deg = max(_angle(self._X0 - self._pair_C[n], self._X0 - geoms[n].C) for n in self.names)
            if gap > (DRIFT_GAP_M if self.confirmed else CONFIRM_GAP_M):   # the rays parted as the view turned
                other = next(n for n in self.names if n != self.first)
                self.locks[other].release()
                self._pair_C = self._X0 = None
                self.confirmed = False
                self.note[other] = f"partner dropped: rays parted by {gap * 1000:.0f} mm as the view turned"
                return
            if not self.confirmed:
                if self.swept_deg >= CONFIRM_DEG:
                    self.confirmed = True
            self.gap = gap
            if self.confirmed:
                self.X = X
                if gap <= DRIFT_GAP_M:
                    self._X_good = X
            for n in self.names:
                if not self.confirmed:
                    self.note[n] = (f"tentative: turn the view {CONFIRM_DEG:.0f} deg to confirm "
                                    f"({self.swept_deg:.1f} so far, rays {gap * 1000:.1f} mm apart)")
                elif self.note[n] != "re-found by geometry":
                    self.note[n] = ""

    def _pair(self, frames, dets, geoms):
        a = self.first
        b = next(n for n in self.names if n != a)
        ga, gb = geoms.get(a), geoms.get(b)
        if ga is None or gb is None:
            self.note[b] = f"no pose for {'both cameras' if ga is None and gb is None else (a if ga is None else b)}:" \
                           " can't tell which petiole is the same"
            return
        la = self.locks[a]
        Ca, da = ga.C, ga.ray(la.cut)
        ts = np.linspace(*DEPTH_M, 60)
        self._curve[b] = gb.project(Ca + ts[:, None] * da)
        if la.joint is None:
            self.note[b] = "the first camera's petiole has no blade end: can't pair"
            return
        dj = ga.ray(la.joint)
        rows, conf = dets.get(b, ([], []))
        cands = []
        for (_, _, kp), c in zip(rows, conf):
            if not kp[0][2] or not kp[1][2] or c < MATCH_CONF:
                continue
            db = gb.ray(np.array(kp[0][:2]))
            X, gap, ta, tb = meet(Ca, da, gb.C, db)
            _, gap_j, tja, tjb = meet(Ca, dj, gb.C, gb.ray(np.array(kp[1][:2])))
            if X is not None and min(ta, tb, tja, tjb) > DEPTH_M[0] and _angle(da, db) >= MIN_RAY_DEG:
                cands.append((max(gap, gap_j), c, kp))
        cands.sort(key=lambda t: t[0])
        if not cands or cands[0][0] > PAIR_GAP_M:
            self.note[b] = "looking for the same petiole along the cyan line"
            if _angle(da, gb.ray(np.array(self._curve[b][len(ts) // 3]))) < MIN_RAY_DEG and \
                    np.isfinite(self._curve[b][len(ts) // 3]).all():
                self.note[b] += f" (the cameras look from nearly the same side: < {MIN_RAY_DEG:.0f} deg)"
            return
        if len(cands) > 1 and cands[1][0] <= PAIR_GAP_M and cands[0][0] > AMBIGUOUS * cands[1][0]:
            self.note[b] = f"{sum(t[0] <= PAIR_GAP_M for t in cands)} petioles fit equally: waiting"
            return
        gap, c, kp = cands[0]
        self.locks[b].lock_at(frames[b], kp[0][:2], kp[1][:2] if kp[1][2] else None, c)
        self.note[b] = ""

    def draw(self, n, img):
        lk = self.locks[n]
        if lk.locked:
            lk.draw(img)
        elif self.first is not None and n in self._curve:
            pts = self._curve[n]
            pts = pts[np.isfinite(pts).all(1)].astype(np.int32)
            if len(pts) > 1:
                cv2.polylines(img, [pts], False, CYAN, 1)
        msg = self.note[n]
        if n == self.first and self.X is not None:
            msg = f"CONFIRMED 3D cut point (m): {np.round(self.X, 3).tolist()}  rays {self.gap * 1000:.0f} mm apart " \
                  + msg
        if msg:
            cv2.putText(img, msg, (8, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.45, ORANGE if self.note[n] else GREEN, 1)
        return img
