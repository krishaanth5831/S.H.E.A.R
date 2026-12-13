"""A drawn basil plant (vision/synth.py) standing in the survey's pot, pictured from the arm's real camera poses.
Lets the whole survey run without the arm: run.py --camera synth, and check_survey.py, which also knows the truth.

    plant = SynthPlant(seed, rig)
    img, rows = plant.picture(q, rng)          # rows as vision/basil.py's, + the true leaf index as a 4th item
    plant.truth()                              # every leaf in the base frame: cut, joint, centre, size (m)

Frames: synth.py draws in mm, y up, the pot's soil centre at the origin. The base frame is m, z up:
    P_base = soil centre + M @ P_mm / 1000,  M: x -> x, y (up) -> z, z -> -y   (right-handed both ways)
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "vision"))
import synth  # noqa: E402

M = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])


class FixedCam:
    """synth.Cam's interface (C, f, r, u, F, project) for a camera pose from the arm, through the claw lens model, so
    the drawn pictures carry the real lens's distortion."""

    def __init__(self, rig, q, origin):
        C, R = rig.camera_pose(q)
        self.lens, self.R, self.Cb, self.origin = rig.lens, R, C, origin
        self.C = M.T @ (C - origin) * 1000
        self.f, self.r, self.u = M.T @ R[:, 2], M.T @ R[:, 0], -(M.T @ R[:, 1])
        self.F = float(rig.lens.K[0, 0])
        self.c = rig.lens.K[:2, 2]

    def project(self, P):
        Pb = self.origin + (np.atleast_2d(P) @ M.T) / 1000
        cam = (Pb - self.Cb) @ self.R
        z = np.maximum(cam[:, 2] * 1000, 1.0)
        uv = self.lens.project(cam)
        uv[~np.isfinite(uv).all(1)] = -1e4                   # behind the camera: far off the picture
        return uv, z


class SynthPlant:
    def __init__(self, seed, rig, backgrounds=True):
        self.rig = rig
        self.rng = np.random.default_rng(seed)
        self.seed = seed
        self.stems, self.leaves, self.plant_h = synth.make_plant(self.rng)
        s = rig.setup
        self.origin = np.array([*s.pot_xy, s.soil_z])
        self.bgs = synth.Backgrounds(self.rng) if backgrounds else None

    def to_base(self, P_mm):
        return self.origin + (np.atleast_2d(P_mm) @ M.T) / 1000

    def truth(self):
        """Every leaf: cut point, joint (petiole meets blade), blade centre (m, base frame), length (petiole+blade)."""
        out = []
        for i, g in enumerate(self.leaves):
            a, b = g["petiole"]
            mid = g["midrib"]
            length = float(np.linalg.norm(b - a) + np.linalg.norm(np.diff(mid, axis=0), axis=1).sum()) / 1000
            out.append(dict(i=i, cut=self.to_base(g["cut"])[0], joint=self.to_base(b)[0],
                            centre=self.to_base(g["center"])[0], size=length, yellow=bool(g["yellow"])))
        return out

    def picture(self, q, rng=None, photo=True):
        """photo=False: no random colour cast / blur / noise (synth.photometric). A sequence of frames then keeps one
        look, as a real camera's does (vision/check_pair_lock.py tracks through it)."""
        rng = rng or self.rng
        cam = FixedCam(self.rig, q, self.origin)
        if self.bgs is not None:
            img = self.bgs.get()
        else:
            img = np.full((synth.H, synth.W, 3), 200, np.uint8)
        owner = np.full((synth.H, synth.W), synth.BG, np.int32)
        synth.paint_pot(img, cam, rng)
        synth.paint_plant(img, owner, cam, self.stems, self.leaves, rng)
        kp3 = np.array([[g["cut"], g["petiole"][1]] for g in self.leaves]).reshape(-1, 3)
        kp2, _ = cam.project(kp3)
        rows = synth.label_rows(owner, cam, self.stems, self.leaves, kp2, keep_id=True)
        return (synth.photometric(img, rng) if photo else img), rows
