"""The real SO-101 follower on the Pi (so101-remote-teleop, ZMQ), as a lerobot robot, for lerobot-record.

    lerobot-record --robot.type=so101_remote_shear --robot.id=follower_white --teleop.type=so101_leader ...
    (rig/scripts/record.sh)

The leader on this laptop -> lerobot-record -> send_action -> the Pi (it ramps, watches for stale commands and holds
the arm itself). get_observation -> the Pi's newest joint state + both camera frames (BGR JPEG -> RGB), with the basil
cut point drawn into the birdseye (rig/overlay.py). Same robot_type "so_follower" and the same units as the follower
on USB, so these datasets merge with B.L.U.S.H-style real data and with the S.H.E.A.R sim.
"""
import json
import pathlib
import sys
import time

import numpy as np
from lerobot.robots.robot import Robot

from .config_so101_remote_shear import SO101RemoteShearConfig

SHEAR = pathlib.Path(__file__).resolve().parents[3]
TELEOP = SHEAR.parent / "so101-remote-teleop"          # imported by path: that repo stays local (no copy)
CAMERAS = ("birdseye", "claw")                         # the order B.L.U.S.H's real recordings use
H, W = 480, 640                                        # the Pi's camera frames (so101-remote-teleop config/pi.toml)
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
FIRST_FRAME_S = 5.0                                    # connect() waits this long for the Pi's first frames
RESCAN = pathlib.Path("~/.cache/shear_rig/rescan").expanduser()   # touched by rig/rescan_button.py
REST_LIFT_BELOW, REST_ELBOW_ABOVE = -90.0, 90.0        # folded at rest (m100); rest read 12-13: lift -98.3, elbow 99.4


class SO101RemoteShear(Robot):
    config_class = SO101RemoteShearConfig
    name = "so_follower"        # ⚠️ the real follower's robot_type: datasets with another one don't merge

    def __init__(self, config: SO101RemoteShearConfig):
        super().__init__(config)
        if config.use_degrees:
            raise ValueError("so101_remote_shear only speaks use_degrees=false units (the Pi's m100)")
        if config.overlay not in ("yolo", "none"):
            raise ValueError(f"overlay={config.overlay!r}: 'yolo' or 'none'")
        self.config = config
        self.cameras = dict.fromkeys(CAMERAS)            # names only; lerobot counts them
        self._f = None
        self._ov = None
        self._ov_claw = None
        self._log = None
        self._at_rest = False
        self._rescan_mtime = None

    @property
    def observation_features(self) -> dict:
        ft = {f"{j}.pos": float for j in JOINTS}
        ft.update({c: (H, W, 3) for c in CAMERAS})
        return ft

    @property
    def action_features(self) -> dict:
        return {f"{j}.pos": float for j in JOINTS}

    @property
    def is_connected(self) -> bool:
        return self._f is not None

    @property
    def is_calibrated(self) -> bool:
        return True              # the Pi drives the follower with its own copy of follower_white.json

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        pass

    def connect(self, calibrate: bool = True) -> None:
        sys.path.insert(0, str(TELEOP))
        from rtele.client import RemoteFollower
        self._f = RemoteFollower(self.config.host, units="m100")
        t0 = time.monotonic()
        while not ((self._f.header or {}).get("state") and all(c in self._f.frames for c in CAMERAS)):
            self._f.poll(0.2)
            if time.monotonic() - t0 > FIRST_FRAME_S:
                self._f.close()
                self._f = None
                raise ConnectionError(f"no state + {CAMERAS} frames from {self.config.host} in {FIRST_FRAME_S} s: is "
                                      "the host running (live mode, started by K7)?")
        if self.config.overlay == "yolo":
            sys.path.insert(0, str(SHEAR / "rig"))
            from overlay import DEFAULT_WEIGHTS, CutOverlay
            w = self.config.yolo_weights or DEFAULT_WEIGHTS
            self._ov = CutOverlay(w, device=self.config.yolo_device, lock_conf=self.config.lock_conf)
            if self.config.overlay_claw:
                self._ov_claw = CutOverlay(w, device=self.config.yolo_device, lock_conf=self.config.lock_conf)
        self._rescan_mtime = _mtime(RESCAN)               # clicks from before this run don't count
        if self.config.log_dir:
            d = pathlib.Path(self.config.log_dir).expanduser()
            d.mkdir(parents=True, exist_ok=True)
            self._log = open(d / time.strftime("%Y%m%d_%H%M%S.jsonl"), "w")
            meta = dict(host=self.config.host, overlay=self.config.overlay, lock_conf=self.config.lock_conf,
                        overlay_claw=self.config.overlay_claw, yolo=self._ov.meta() if self._ov else None)
            self._log.write(json.dumps(dict(meta=meta)) + "\n")

    def get_observation(self):
        f = self._f
        f.poll(0.0)                                       # keeps only the newest message
        age = f.data_age()
        if age is None or age > self.config.stale_s:
            raise TimeoutError(f"the Pi's newest frame is {age} s old (> {self.config.stale_s}): stream stopped")
        hdr = f.header
        obs = {f"{j}.pos": float(hdr["state"][f"{j}.pos"]) for j in JOINTS}
        at_rest = obs["shoulder_lift.pos"] < REST_LIFT_BELOW and obs["elbow_flex.pos"] > REST_ELBOW_ABOVE
        if self.config.release_at_rest and at_rest and not self._at_rest:
            self.release_lock()                           # back at rest = a new episode: pick a new cut point
        self._at_rest = at_rest
        m = _mtime(RESCAN)
        if m != self._rescan_mtime:                       # the RESCAN button was clicked
            self._rescan_mtime = m
            self.release_lock()
        lock = None
        for c in CAMERAS:
            rgb = np.ascontiguousarray(f.frames[c][..., ::-1])          # the client decodes JPEG as BGR
            if c == "birdseye" and self._ov is not None:
                rgb, lock = self._ov.step(rgb)
            elif c == "claw" and self._ov_claw is not None:
                rgb, _ = self._ov_claw.step(rgb)
            obs[c] = rgb
        if self._log is not None:
            arm = hdr.get("arm", {})
            self._log.write(json.dumps(dict(t=time.time(), seq=hdr.get("seq"), age_s=round(age, 3), lock=lock,
                                            arm=dict(state=arm.get("state"), ramping=arm.get("ramping"),
                                                     cmd_age_s=arm.get("cmd_age_s")))) + "\n")
        return obs

    def send_action(self, action):
        act = {f"{j}.pos": float(action[f"{j}.pos"]) for j in JOINTS}
        self._f.send_action(act)
        return act

    def release_lock(self):
        """Forget the birdseye lock (new cut points may appear). Also automatic once tracking has been lost 3 s."""
        if self._ov is not None:
            self._ov.release()

    def disconnect(self) -> None:
        for ov in (self._ov, self._ov_claw):
            if ov is not None:
                ov.close()
        self._ov = self._ov_claw = None
        if self._log is not None:
            self._log.close()
            self._log = None
        if self._f is not None:
            self._f.close()                               # no more commands: the Pi's watchdog holds the arm
            self._f = None


def _mtime(p):
    try:
        return p.stat().st_mtime_ns
    except FileNotFoundError:
        return None
