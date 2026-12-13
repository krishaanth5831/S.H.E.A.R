"""yolo_client.py: the basil cut-point YOLO from the lerobot env, via yolo_worker.py in the ripeness env.

    yolo = YoloClient(weights)     # starts the worker; loading the weights takes a few seconds
    rows, conf = yolo(rgb)         # 640x480 RGB uint8 -> vision/basil.read_rows-style rows + confidences
    yolo.close()

Copied from B.L.U.S.H sim/yolo_client.py (commit 5c84f8a): frames go through a shared-memory file in /dev/shm
(pushing 900 KB frames through the pipe cost ~4 ms each), deleted again by close(); stale files from crashed runs are
swept. Changed: S.H.E.A.R file names, rows instead of boxes, a device argument.
"""
import json
import os
import pathlib
import struct
import subprocess
import tempfile

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
RIPENESS_PYTHON = os.environ.get("SHEAR_RIPENESS_PYTHON",
                                 str(pathlib.Path.home() / "miniforge3/envs/ripeness/bin/python"))
CONF_FLOOR = 0.25        # lowest leaf confidence returned (the drawing and the 0.65 lock filter later). Design choice
MAX_FRAMES, MAX_H, MAX_W = 2, 480, 640
PREFIX = "shear_yolo_"


def _sweep_stale(folder):
    """Delete frames files left by clients whose process is gone (B.L.U.S.H: a crash left 3.7 MB in /dev/shm)."""
    for p in pathlib.Path(folder).glob(f"{PREFIX}*_*.u8"):
        try:
            pid = int(p.name[len(PREFIX):].split("_")[0])
        except ValueError:
            continue
        if not pathlib.Path(f"/proc/{pid}").exists():
            p.unlink(missing_ok=True)


class YoloClient:
    def __init__(self, weights, device="cpu", python=RIPENESS_PYTHON, conf=CONF_FLOOR):
        if not pathlib.Path(python).exists():
            raise FileNotFoundError(f"ripeness env python not found at {python} (set SHEAR_RIPENESS_PYTHON)")
        self.weights = pathlib.Path(weights).expanduser()
        if not self.weights.exists():
            raise FileNotFoundError(f"YOLO weights not found: {self.weights}")
        shm = "/dev/shm" if os.path.isdir("/dev/shm") else tempfile.gettempdir()
        _sweep_stale(shm)
        fd, self.frames_path = tempfile.mkstemp(prefix=f"{PREFIX}{os.getpid()}_", suffix=".u8", dir=shm)
        os.close(fd)
        self.shared = np.memmap(self.frames_path, dtype=np.uint8, mode="w+", shape=(MAX_FRAMES * MAX_H * MAX_W * 3,))
        self.p = subprocess.Popen([python, str(HERE / "yolo_worker.py"), str(self.weights), str(conf),
                                   self.frames_path, device], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.names = None

    def _recv(self):
        head = self.p.stdout.read(4)
        if len(head) < 4:
            raise RuntimeError(f"yolo_worker exited (code {self.p.poll()}); its error is above in stderr")
        (n,) = struct.unpack("<I", head)
        return json.loads(self.p.stdout.read(n))

    def ready(self):
        if self.names is None:
            self.names = {int(k): v for k, v in self._recv()["names"].items()}
        return self.names

    def __call__(self, rgb):
        self.ready()
        h, w = rgb.shape[:2]
        assert rgb.dtype == np.uint8 and h <= MAX_H and w <= MAX_W, (rgb.shape, rgb.dtype)
        self.shared[:h * w * 3] = np.ascontiguousarray(rgb).reshape(-1)
        self.p.stdin.write(struct.pack("<I", 1) + struct.pack("<II", h, w))
        self.p.stdin.flush()
        out = self._recv()[0]
        rows = [(int(c), tuple(box), [tuple(k) for k in kp]) for c, box, kp in out["rows"]]
        return rows, out["conf"]

    def meta(self):
        import hashlib
        return dict(weights=str(self.weights), weights_sha256=hashlib.sha256(self.weights.read_bytes()).hexdigest())

    def close(self):
        if self.p.poll() is None:
            self.p.stdin.close()
            try:
                self.p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.p.kill()
        del self.shared
        try:
            os.unlink(self.frames_path)
        except FileNotFoundError:
            pass

    def __del__(self):
        try:
            if os.path.exists(self.frames_path):
                os.unlink(self.frames_path)
        except Exception:  # noqa: BLE001
            pass
