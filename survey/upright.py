"""Turn a survey picture so the world's "up" points up, and map points back (numpy + OpenCV only: used by run.py in the
lerobot env and by detect.py in the ripeness env).

Why: the wrist camera rolls with the wrist, so a survey picture can be sideways or upside down. The basil model only
saw upright plants (vision/synth.py draws them upright), so detect.py turns each picture upright first.

    a = roll_deg(R)                    # R: camera rotation (columns = OpenCV camera axes in the base frame, z up)
    A = turn_matrix(a, w, h)           # 2x3, for cv2.warpAffine: picture -> upright picture
    pts = unturn(A, pts)               # upright-picture pixels -> the original picture's pixels
"""
import math

import numpy as np


def roll_deg(R):
    """The angle to turn the picture by (cv2.getRotationMatrix2D's sign: + = counter-clockwise on screen) so the
    world's up (+z) points to the picture's top."""
    up = R.T @ np.array([0.0, 0.0, 1.0])                   # world up in camera axes (x right, y down)
    if math.hypot(up[0], up[1]) < 1e-6:
        return 0.0                                        # looking straight up or down: any turn is as good
    # on screen, up is the direction (up[0], up[1]) in pixels (y down). We want it at (0, -1).
    return math.degrees(math.atan2(up[0], -up[1]))


def turn_matrix(angle_deg, w, h):
    import cv2
    return cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), angle_deg, 1.0)


def unturn(A, pts):
    pts = np.atleast_2d(np.asarray(pts, float))
    full = np.vstack([A, [0, 0, 1]])
    inv = np.linalg.inv(full)[:2]
    return pts @ inv[:, :2].T + inv[:, 2]


def check():
    """The sign: after turning, world up must point to the top of the picture."""
    rng = np.random.default_rng(0)
    for _ in range(50):
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        R = q * np.sign(np.linalg.det(q))
        a = roll_deg(R)
        up = (R.T @ [0, 0, 1])[:2]
        if np.linalg.norm(up) < 1e-3:
            continue
        A = turn_matrix(a, 640, 480)
        d = A[:, :2] @ (up / np.linalg.norm(up))
        if not np.allclose(d, [0, -1], atol=1e-6):
            return False
        p = rng.uniform(0, 640, (5, 2))
        if not np.allclose(unturn(A, p @ A[:, :2].T + A[:, 2]), p, atol=1e-6):
            return False
    return True


if __name__ == "__main__":
    print("PASS" if check() else "FAIL")
