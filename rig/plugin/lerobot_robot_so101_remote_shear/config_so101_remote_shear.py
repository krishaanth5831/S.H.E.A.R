from dataclasses import dataclass

from lerobot.robots.config import RobotConfig


@RobotConfig.register_subclass("so101_remote_shear")
@dataclass
class SO101RemoteShearConfig(RobotConfig):
    # The Pi running so101-remote-teleop's host in LIVE mode (K7 starts it in their own SSH terminal).
    host: str = "so101-pi.local"
    # Must stay false (B.L.U.S.H CLAUDE.md: the degrees branch skips range clamping -> the wrist_roll runaway). The
    # Pi host speaks range-normalised "m100" units, the same numbers the leader sends with use_degrees=false.
    use_degrees: bool = False
    # What gets drawn into the frames (rig/overlay.py):
    #   "yolo"  the basil cut-point YOLO + the >= 0.65 lock on the birdseye (markers only); the claw stays clean
    #           unless overlay_claw (SockBot / B.L.U.S.H rig "base": a box on the wrist camera is noise)
    #   "none"  raw camera images
    overlay: str = "yolo"
    # None = S.H.E.A.R/vision/runs/basil_synth_v1/weights/best.pt (K7 12-13: "good enough")
    yolo_weights: str | None = None
    # "cpu" by default: the GPU is often busy with B.L.U.S.H training (12-13: YOLO there ran out of GPU memory)
    yolo_device: str = "cpu"
    lock_conf: float = 0.65          # K7 2026-12-13
    overlay_claw: bool = False
    # lerobot-record tells the robot nothing about episodes. So the lock is released when the arm is folded back to
    # rest (each episode starts there): shoulder_lift below -90 and elbow_flex above +90 (m100; rest measured 12-13:
    # lift -98.3, elbow 99.4). Then the next cut point >= 0.65 is the new target. Also released after 3 s lost.
    release_at_rest: bool = True
    # A frame older than this = the Pi stopped sending: get_observation raises (the Pi's own watchdog is 0.5 s)
    stale_s: float = 0.5
    # Per frame: the lock's state and the Pi's arm status, one JSON line, for checking a dataset later. None = off.
    log_dir: str | None = "~/.cache/shear_rig/frames"
