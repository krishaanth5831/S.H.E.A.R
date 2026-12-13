"""run.py: carry out a survey plan (views.py) and save one picture + the MEASURED joint angles at every view.

    python survey/run.py                                  # dry run: no arm, no camera, prints the moves
    python survey/run.py --camera synth --seed 3          # dry run with a drawn basil plant pictured from each view
    python survey/run.py --arm remote --host so101-pi.local --camera remote      # ⚠️ THE REAL ARM (not used yet)

Writes survey/runs/<time>/: view_00.jpg ..., views.json (the setup, the lens, and per view the measured joints, the
camera pose they give and the picture's roll). Then: detect.py (ripeness env) -> fuse.py.

K7, 2026-12-13: build the survey but don't use it yet; the basil model must be good enough first. So the real-arm
path below has NEVER been run. Before its first run:
- follow so101-remote-teleop's README order (cameras, no-arm view, probe, readonly); start the Pi host yourself in
  your own SSH terminal, so Ctrl-C (park + torque off) is in your hands;
- measure the pot (survey/setup.json) and re-plan; the plan must have been made with that setup (checked here);
- stand by the arm. Stopping this script stops the commands; the Pi's watchdog then holds the arm where it is.

Units: commands are lerobot values with use_degrees=false ("m100", the Pi's units). ⚠️ Never "deg": lerobot's
DEGREES path doesn't clamp to the calibrated range.
"""
import argparse
import json
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import rig as rg  # noqa: E402
import upright  # noqa: E402

RUNS = rg.SURVEY / "runs"
SPEED_DEG_S = 20.0       # joint speed along a route (design choice: slower than the Pi's 30 deg/s catch-up ramp)
RATE_HZ = 30.0           # commands per second (the leader's rate in teleop; the Pi needs a steady stream)
SETTLE_S = 1.0           # wait at a view before the picture: the servos sag and the picture must be sharp (guess)
ARRIVE_DEG = 3.0         # every joint within this of the view's angles counts as arrived (guess, unverified)
ARRIVE_TIMEOUT_S = 8.0   # give up waiting on a joint that never arrives (it's blocked or the arm is held)
STREAM_STALE_S = 0.5     # no observation from the Pi for this long = stop (the Pi's own watchdog is 0.5 s)


class DryArm:
    """No hardware: the 'measured' angles are the commanded ones."""

    def __init__(self, r):
        self.r, self.q = r, r.start_q()

    def measured(self):
        return self.q.copy()

    def command(self, q5):
        self.q = np.asarray(q5, float)

    def hold(self, seconds, q5=None):
        pass

    def close(self):
        pass


class RemoteArm:
    """The follower on the Pi, through so101-remote-teleop's client (laptop side). Commands at RATE_HZ."""

    def __init__(self, r, host):
        tele = pathlib.Path.home() / "Desktop/personal_projects/github/vinea-so101/so101-remote-teleop"
        sys.path.insert(0, str(tele))
        from rtele.client import RemoteFollower
        from rtele.protocol import KEYS
        self.r, self.keys = r, KEYS
        self.f = RemoteFollower(host, units="m100")
        t0 = time.monotonic()
        while self.f.poll(0.2) is None or not self.f.header.get("state"):
            if time.monotonic() - t0 > 5:
                raise SystemExit(f"no observation from the Pi at {host} in 5 s: is the host running?")
        self.gripper = float(self.f.header["state"]["gripper.pos"])

    def measured(self):
        if self.f.data_age() is None or self.f.data_age() > STREAM_STALE_S:
            raise SystemExit("the Pi stopped sending observations: stopping (its watchdog holds the arm)")
        st = self.f.header["state"]
        return self.r.from_norm([st[k] for k in self.keys])

    def command(self, q5):
        norm = self.r.to_norm(q5, rg.GRIPPER_SURVEY)
        self.f.send_action({k: float(v) for k, v in zip(self.keys, norm)})
        self.f.poll(0.0)

    def hold(self, seconds, q5=None):
        """Keep sending the same pose (the Pi holds on its watchdog otherwise, and wants a steady stream)."""
        q5 = self.last if q5 is None else q5
        t_end = time.monotonic() + seconds
        while time.monotonic() < t_end:
            self.command(q5)
            time.sleep(1 / RATE_HZ)

    def frame(self, name):
        img = self.f.frames.get(name)
        return None if img is None else img.copy()

    def close(self):
        self.f.close()


def drive(arm, path, log):
    """Follow one RRT route at SPEED_DEG_S, then wait until the arm has arrived."""
    for a, b in zip(path[:-1], path[1:]):
        steps = max(1, int(np.ceil(np.degrees(np.abs(b - a).max()) / SPEED_DEG_S * RATE_HZ)))
        for s in np.linspace(0, 1, steps + 1)[1:]:
            arm.command(a + (b - a) * s)
            arm.last = a + (b - a) * s
            if not isinstance(arm, DryArm):
                time.sleep(1 / RATE_HZ)
    goal = path[-1]
    t0 = time.monotonic()
    while np.degrees(np.abs(arm.measured() - goal)).max() > ARRIVE_DEG:
        if time.monotonic() - t0 > ARRIVE_TIMEOUT_S:
            err = np.degrees(arm.measured() - goal).round(1)
            log(f"⚠️ not arrived after {ARRIVE_TIMEOUT_S} s (deg off per joint: {err.tolist()}); picture taken anyway")
            break
        arm.hold(1 / RATE_HZ, goal)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", type=pathlib.Path, default=rg.SURVEY / "plan.json")
    ap.add_argument("--arm", choices=("dry", "remote"), default="dry")
    ap.add_argument("--host", default="so101-pi.local")
    ap.add_argument("--camera", default="none",
                    help="none | synth | remote (the Pi's 'claw' camera) | remote:<name> | /dev/videoN (laptop camera)")
    ap.add_argument("--seed", type=int, default=0, help="--camera synth: which drawn plant")
    ap.add_argument("--out", type=pathlib.Path, default=None)
    a = ap.parse_args()

    plan = json.loads(a.plan.read_text())
    setup = rg.Setup(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in plan["setup"].items()})
    if a.arm == "remote":
        if setup != rg.Setup.load() or rg.Setup.load().is_default():
            raise SystemExit("the real arm needs a measured survey/setup.json, and a plan made with it (views.py)")
        print("⚠️ REAL ARM. Ctrl-C stops the commands; the Pi's watchdog then holds the arm.")
    r = rg.Rig(setup)
    arm = DryArm(r) if a.arm == "dry" else RemoteArm(r, a.host)
    out = a.out or RUNS / time.strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)

    cam = None
    plant = None
    if a.camera == "synth":
        import synthplant
        plant = synthplant.SynthPlant(a.seed, r)
    elif a.camera.startswith("/dev/"):
        import cv2
        cam = cv2.VideoCapture(a.camera, cv2.CAP_V4L2)
        cam.set(cv2.CAP_PROP_FRAME_WIDTH, r.lens.w)
        cam.set(cv2.CAP_PROP_FRAME_HEIGHT, r.lens.h)
        print("⚠️ a laptop camera: the lens model and its mount on the wrist are the claw camera's, unverified for it")
    elif a.camera.startswith("remote") and a.arm != "remote":
        raise SystemExit("--camera remote needs --arm remote")

    routes = [[np.array(p["rad"]) for p in path] for path in plan["routes"]]
    record = dict(plan=str(a.plan), made=time.strftime("%Y-%m-%d %H:%M:%S"), arm=a.arm, camera=a.camera,
                  setup=plan["setup"], lens=r.lens.source, synth_seed=a.seed if plant else None, views=[])

    def log(msg):
        print(msg, flush=True)

    try:
        # From wherever the arm is to the start pose first: an RRT route too.
        q_now = arm.measured()
        if np.degrees(np.abs(q_now - r.start_q())).max() > ARRIVE_DEG:
            import rrt
            path = rrt.plan(r.checker(), q_now, r.start_q(), np.random.default_rng(0), lo=r.lo, hi=r.hi)
            if path is None:
                raise SystemExit("no RRT route from where the arm is to the start pose: move it there first")
            drive(arm, path, log)
        for k, path in enumerate(routes):
            drive(arm, path, log)
            if k == len(routes) - 1:
                break                                            # the last route goes home: no picture
            if a.arm == "remote":
                arm.hold(SETTLE_S, path[-1])
            q_meas = arm.measured()
            C, R = r.camera_pose(q_meas)
            img = None
            if plant is not None:
                img, rows = plant.picture(q_meas)
            elif cam is not None:
                for _ in range(3):
                    cam.read()                                   # drop the frames buffered while moving
                ok, img = cam.read()
                img = img if ok else None
            elif a.camera.startswith("remote"):
                name = a.camera.split(":", 1)[1] if ":" in a.camera else "claw"
                arm.hold(0.3, path[-1])                          # a frame from after the arm stopped
                img = arm.frame(name)
            name = f"view_{k:02d}.jpg"
            if img is not None:
                import cv2
                cv2.imwrite(str(out / name), img)
            v = dict(i=k, image=name if img is not None else None, q_rad=[float(x) for x in q_meas],
                     norm=[float(x) for x in r.to_norm(q_meas)], cam=[float(x) for x in C],
                     R=[[float(x) for x in row] for row in R], roll_deg=round(upright.roll_deg(R), 2))
            if plant is not None:
                v["truth_rows"] = [[c, list(map(float, box)), [list(map(float, p)) for p in kp], int(i)]
                                   for c, box, kp, i in rows]
            record["views"].append(v)
            log(f"view {k}: joints (deg) {np.degrees(q_meas).round(1).tolist()}, roll {v['roll_deg']:+.0f} deg"
                + (f", {name}" if img is not None else ", no picture"))
    except KeyboardInterrupt:
        log("stopped by Ctrl-C: no more commands; the Pi's watchdog holds the arm")
    finally:
        arm.close()
        if cam is not None:
            cam.release()
        if plant is not None:
            record["truth"] = [dict(i=t["i"], cut=t["cut"].tolist(), joint=t["joint"].tolist(),
                                    centre=t["centre"].tolist(), size=t["size"], yellow=t["yellow"])
                               for t in plant.truth()]
        (out / "views.json").write_text(json.dumps(record, indent=1) + "\n")
        log(f"{len(record['views'])} views -> {out}")


if __name__ == "__main__":
    main()
