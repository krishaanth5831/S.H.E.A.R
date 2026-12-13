"""The survey's model of the real rig: the SO-101 with its claw camera, the table, and the basil pot with a keep-out
volume around the plant. Shared by views.py (plan), run.py (drive), fuse.py (3D) and check_survey.py.

    setup = Setup.load()                       # survey/setup.json if it exists, else the defaults below (unverified)
    rig = Rig(setup)                           # MuJoCo model; the arm's base is the world origin, z up, metres
    C, R = rig.camera_pose(q)                  # claw camera centre + rotation (OpenCV frame: x right, y down, z
                                               # forward) at 5 arm joint angles q (rad)
    chk = rig.checker()                        # sim/rrt.py Checker: the pot, the plant's keep-out and the table hard

Frames: everything is in the ARM BASE frame, the frame of sim/assets/so101/so101_new_calib_camera.xml with the base
at the origin: z up, shoulder_pan 0 points along +x. The real rig must put the pot where `Setup` says, measured
from the middle of the arm's base on the table.

Units on the wire: the real follower takes lerobot's normalised values (use_degrees=false, ~/teleop.sh, the Pi's
"m100"). sim/arm_map.py turns them into joint angles with the follower's own calibration, the same chain the sim
uses. ⚠️ Never send use_degrees=true values: the DEGREES branch of lerobot's _unnormalize doesn't clamp to the range
(memory: wrist_roll runaway, 2026-09-20).
"""
import dataclasses
import json
import pathlib
import sys

import numpy as np

SURVEY = pathlib.Path(__file__).resolve().parent
SHEAR = SURVEY.parent
sys.path.insert(0, str(SHEAR / "sim"))

import mujoco  # noqa: E402

import arm_map  # noqa: E402
import cutpose as cp  # noqa: E402
import plant as pl  # noqa: E402
import rrt  # noqa: E402
import scene as sc  # noqa: E402
from lens import LENSES, Lens  # noqa: E402

SETUP_FILE = SURVEY / "setup.json"
CAMERA_FILE = SURVEY / "camera_claw.json"     # calibrate_camera.py writes it; until then the sim's lens guess

# The claw camera on the stock wrist mount, as the sim has it (sim/layout.py CLAW_POS_IN_BODY / CLAW_XYAXES, dev
# ae574d6). ⚠️ unverified on the real arm: a hand-eye calibration would replace it. A few mm or degrees off here
# moves every triangulated cut point.
CLAW_POS_IN_BODY = (0.0, 0.0, 0.03)
CLAW_XYAXES = (1, 0, 0, 0, -1, 0)

# The pose every survey starts and ends in: the SHEAR passes' start pose (sim/cutter.py START_NORM, from
# B.L.U.S.H 41da64d), lerobot units. Folded low beside the base, turned away from the plant.
START_NORM = (-90.0, -40.0, 90.0, -40.0, 0.0, 50.0)
# The jaw stays SHUT during a survey: the blades sit at the tips, and a shut jaw is the smallest thing to steer
# around a plant (design choice). lerobot gripper units 0 = closed.
GRIPPER_SURVEY = 0.0


@dataclasses.dataclass
class Setup:
    """Where the pot stands and how big the plant is. ⚠️ Every default is a GUESS until measured on the rig."""
    pot_xy: tuple = (0.22, 0.0)    # m, pot centre from the arm base's middle (unverified: the sim's plant distance)
    table_z: float = 0.0           # m, the table under the pot, from the arm base's underside (same table = 0)
    pot_h: float = 0.10            # m, supermarket basil pot height (9-13 cm, vision/synth.py; unverified)
    pot_r: float = 0.06            # m, pot top radius (unverified)
    plant_h: float = 0.22          # m, the plant's top above the soil (15-25 cm, vision/synth.py; unverified)
    plant_r: float = 0.11          # m, canopy radius seen from above (unverified)
    margin: float = 0.03           # m, the arm keeps this far outside the canopy on survey routes (design choice)

    @property
    def soil_z(self):
        return self.table_z + self.pot_h

    @property
    def centre(self):
        """The point the survey cameras look at: the plant's middle."""
        return np.array([*self.pot_xy, self.soil_z + 0.5 * self.plant_h])

    @classmethod
    def load(cls, path=SETUP_FILE):
        path = pathlib.Path(path)
        if not path.exists():
            return cls()
        raw = json.loads(path.read_text())
        return cls(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in raw.items()})

    def save(self, path=SETUP_FILE):
        pathlib.Path(path).write_text(json.dumps(dataclasses.asdict(self), indent=1) + "\n")

    def is_default(self):
        return self == Setup()


def claw_lens():
    """The claw camera's intrinsics: calibrate_camera.py's file if it exists, else the sim's guess (lens.py)."""
    if CAMERA_FILE.exists():
        v = json.loads(CAMERA_FILE.read_text())
        return Lens(v["K"], v["D"], tuple(v.get("size", (640, 480))), source=v.get("source", "measured"))
    return LENSES["claw"]


def obstacles_xml(s):
    """The pot and the plant's keep-out volume, both hard for routes. ⚠️ The keep-out is a cylinder: real leaves
    stick out of it, so `margin` is what's left between the arm and a leaf tip."""
    bits = f'contype="{pl.PLANT_BITS[0]}" conaffinity="{pl.PLANT_BITS[1]}"'
    x, y = s.pot_xy
    canopy_r = s.plant_r + s.margin
    canopy_h = s.plant_h + s.margin
    return (f'<geom name="pot" type="cylinder" pos="{x} {y} {s.table_z + s.pot_h / 2}" size="{s.pot_r} {s.pot_h / 2}"'
            f' rgba="0.35 0.25 0.2 1" {bits}/>'
            f'<geom name="canopy" type="cylinder" pos="{x} {y} {s.soil_z + canopy_h / 2}" '
            f'size="{canopy_r} {canopy_h / 2}" rgba="0.2 0.7 0.2 0.25" {bits}/>')


class Rig:
    def __init__(self, setup=None):
        self.setup = setup or Setup.load()
        world = mujoco.MjSpec.from_string(sc.world_xml(obstacles_xml(self.setup)))
        world.worldbody.first_geom().pos = (0, 0, self.setup.table_z)      # the floor = the table top
        s = sc.arm_spec()
        cam = s.body("wrist_camera").add_camera(name="claw", pos=CLAW_POS_IN_BODY, fovy=LENSES["claw"].fovy)
        cam.alt.type = mujoco.mjtOrientation.mjORIENTATION_XYAXES
        cam.alt.xyaxes = CLAW_XYAXES
        world.attach(s, frame=world.worldbody.add_frame(), prefix="arm/")
        self.m = world.compile()
        self.d = mujoco.MjData(self.m)
        self.adr = np.array([self.m.joint("arm/" + j).qposadr[0] for j in cp.ARM5])
        self.cam = self.m.camera("arm/claw").id
        self.lo, self.hi, self.limits_src = cp.follower_limits()
        self.fmap = arm_map.FollowerMap()
        self.lens = claw_lens()
        self.hard = [self.m.geom(n).id for n in ("pot", "canopy", "floor")]
        self.set_gripper(self.fmap.norm_to_rad(np.array([0, 0, 0, 0, 0, GRIPPER_SURVEY]))[5])

    def set_gripper(self, rad):
        self.d.qpos[self.m.joint("arm/gripper").qposadr[0]] = rad

    def camera_pose(self, q):
        """5 arm joints (rad) -> camera centre (3,) and R (3x3, columns = the OpenCV camera axes in the base frame)."""
        self.d.qpos[self.adr] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_camlight(self.m, self.d)                      # ⚠️ mj_kinematics alone leaves cam_xpos at 0
        C = self.d.cam_xpos[self.cam].copy()
        R_mj = self.d.cam_xmat[self.cam].reshape(3, 3)          # MuJoCo camera: x right, y up, looking along -z
        return C, R_mj @ np.diag([1.0, -1.0, -1.0])

    def project(self, q, P):
        """(N, 3) base-frame points -> (N, 2) pixels through the claw lens (NaN behind the camera)."""
        C, R = self.camera_pose(q)
        return self.lens.project((np.atleast_2d(P) - C) @ R)

    def ray(self, q, uv):
        """Pixels (N, 2) -> camera centre (3,) and unit ray directions (N, 3) in the base frame."""
        C, R = self.camera_pose(q)
        uv = np.atleast_2d(np.asarray(uv, float))
        K = self.lens.K
        a, b = (uv[:, 0] - K[0, 2]) / K[0, 0], (uv[:, 1] - K[1, 2]) / K[1, 1]
        rd = np.hypot(a, b)
        th = self.lens.theta(rd)
        s = np.where(rd > 1e-9, np.tan(th) / np.maximum(rd, 1e-9), 1.0)
        d = np.stack([a * s, b * s, np.ones_like(a)], 1) @ R.T
        return C, d / np.linalg.norm(d, axis=1, keepdims=True)

    def checker(self):
        mujoco.mj_forward(self.m, self.d)
        return rrt.Checker(self.m, self.d, hard=self.hard)

    def start_q(self):
        return self.fmap.norm_to_rad(np.array(START_NORM))[:5]

    def to_norm(self, q5, gripper_norm=GRIPPER_SURVEY):
        """5 joint angles (rad) -> the follower's 6 lerobot values (use_degrees=false)."""
        g = self.fmap.norm_to_rad(np.array([0, 0, 0, 0, 0, gripper_norm]))[5]
        return self.fmap.rad_to_norm(np.array([*q5, g]))

    def from_norm(self, norm6):
        return self.fmap.norm_to_rad(np.asarray(norm6, float))[:5]
