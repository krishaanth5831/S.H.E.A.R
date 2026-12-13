"""views.py: plan the survey. The claw camera looks at the plant from several sides; every move between two views is
an RRT route around the pot, the plant's keep-out volume and the table (K7 2026-11-01: RRT for every arm move).

    python survey/views.py                         # -> survey/plan.json (lerobot env)
    python survey/views.py --windowed              # then watch the arm walk the routes (MuJoCo viewer, no sandbox)
    python survey/views.py --pot 0.24 0.02 --n 10  # the pot measured elsewhere, more views

K7, 2026-12-13: the plant is dense, so the arm surveys it first and comes up with a few cut points; the policy goes
in and cuts them afterwards. This file only moves the camera around the OUTSIDE of the plant: no view is inside the
keep-out cylinder (rig.Setup.plant_r + margin), and nothing here touches a leaf.

How (rewritten 2026-12-13 after the first design found 0 of 54 ring spots): random arm poses (FK samples inside the
follower's limits) are scored by how much of the plant their camera sees: a cloud of points filling the canopy
cylinder, counted when a point lands in the picture, 12-40 cm from the lens and not behind the jaw (the jaw sits ~10
cm in front of the lens). Collision-free poses are picked greedily so that as many points as possible are seen from
TWO views at least `MIN_BASELINE_DEG` apart (fuse.py needs two rays per leaf), then ordered by shoulder_pan and joined
by RRT from the start pose and back to it. plan.json reports the coverage and how many canopy points the jaw can
reach at all: the survey and the cutting share one pot spot.

⚠️ Finding (2026-12-13, sim model): with the pot on the arm's own table the wrist camera can hardly see the plant from
outside its keep-out (the jaw is in the way and the arm is too short to stand back). Poses appear once the pot
stands 20-30 cm LOWER than the arm's base (arm on a riser): then it looks down on the plant. K7's call.
"""
import argparse
import json
import math
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import rig as rg  # noqa: E402

import rrt  # noqa: E402  (sim/, via rig's path)

PLAN_FILE = rg.SURVEY / "plan.json"

N_VIEWS = 8                          # views kept (K7 didn't pick; more views = more leaves seen twice, a longer run)
N_SAMPLES = 30000                    # random arm poses scored (design choice; ~1 min)
N_POINTS = 400                       # points filling the canopy cylinder, for coverage (design choice)
NEAR, FAR = 0.12, 0.40               # m from the lens: nearer is blurry / behind the jaw, farther is too small
EDGE_PX = 20                         # a point this close to the picture's edge doesn't count
MIN_SHARE = 0.10                     # a pose must see this share of the points to be a candidate (design choice)
MIN_BASELINE_DEG = 10.0              # two views of a point count as a pair only this far apart (design choice)
MIN_SEP_DEG = 12.0                   # two views must see the plant's middle from directions this far apart: near-twins
                                     # add no depth and let fuse.py match wrong leaves (2026-12-13: 2-4 deg twins)
RRT_ITERS = 3000                     # per route (sim/rrt.py's default is 4000)


def canopy_points(setup, n=N_POINTS, seed=0):
    """Points spread through the canopy cylinder (where leaves can be), base frame."""
    rng = np.random.default_rng(seed)
    rr = setup.plant_r * np.sqrt(rng.uniform(0, 1, n))
    a = rng.uniform(0, 2 * math.pi, n)
    z = setup.soil_z + rng.uniform(0.05, 1.0, n) * setup.plant_h
    return np.stack([setup.pot_xy[0] + rr * np.cos(a), setup.pot_xy[1] + rr * np.sin(a), z], 1)


def jaw_mask(r):
    """The closed jaw's outline in the picture (a convex polygon, px) and its nearest depth: points behind it are
    hidden. The camera rides on the gripper, so the jaw sits still in the picture (apart from opening)."""
    import cv2
    import mujoco
    q = r.start_q()
    C, R = r.camera_pose(q)
    mujoco.mj_kinematics(r.m, r.d)
    pts = []
    for body in ("arm/gripper", "arm/moving_jaw_so101_v1"):
        b = r.m.body(body).id
        for g in range(r.m.ngeom):
            if r.m.geom_bodyid[g] != b:
                continue
            if r.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                mid = r.m.geom_dataid[g]
                v = r.m.mesh_vert[r.m.mesh_vertadr[mid]:r.m.mesh_vertadr[mid] + r.m.mesh_vertnum[mid]]
            else:
                v = np.zeros((1, 3))
            pts.append(r.d.geom_xpos[g] + v @ r.d.geom_xmat[g].reshape(3, 3).T)
    P = (np.vstack(pts) - C) @ R
    P = P[P[:, 2] > 0.02]                                    # in front of the lens
    uv = r.lens.project(P)
    uv = uv[np.isfinite(uv).all(1)]
    hull = cv2.convexHull(uv.astype(np.float32)) if len(uv) >= 3 else None
    return hull, float(P[:, 2].min()) if len(P) else 1.0


def seen(r, q, pts, mask):
    """Which canopy points the camera at q sees (bool per point), and the view direction to each (unit, base)."""
    import cv2
    C, R = r.camera_pose(q)
    P = (pts - C) @ R
    dist = np.linalg.norm(P, axis=1)
    uv = r.lens.project(P)
    ok = np.isfinite(uv).all(1) & (P[:, 2] > 0) & (dist > NEAR) & (dist < FAR)
    ok &= (uv[:, 0] > EDGE_PX) & (uv[:, 0] < r.lens.w - EDGE_PX)
    ok &= (uv[:, 1] > EDGE_PX) & (uv[:, 1] < r.lens.h - EDGE_PX)
    hull, jaw_z = mask
    if hull is not None:
        for i in np.flatnonzero(ok):
            if P[i, 2] > jaw_z and cv2.pointPolygonTest(hull, (float(uv[i, 0]), float(uv[i, 1])), False) >= 0:
                ok[i] = False
    return ok, (pts - C) / np.maximum(dist, 1e-9)[:, None]


def pick(cands, n):
    """Greedy: each next view adds the most points seen from 2+ views a baseline apart (plus a little for points
    seen at all)."""
    cos_min = math.cos(math.radians(MIN_BASELINE_DEG))
    chosen = []
    npts = len(cands[0]["ok"])
    for _ in range(min(n, len(cands))):
        best, best_score = None, -1
        for k, c in enumerate(cands):
            if k in chosen or any(_sep_deg(c, cands[j]) < MIN_SEP_DEG for j in chosen):
                continue
            views = [cands[j] for j in chosen] + [c]
            score = _coverage(views, npts, cos_min)
            score = score[1] + 0.3 * score[0]
            if score > best_score:
                best, best_score = k, score
        if best is None:
            break
        chosen.append(best)
    return [cands[k] for k in chosen]


def _sep_deg(a, b):
    """Angle between two views' directions to the plant's middle."""
    return math.degrees(math.acos(np.clip(a["to_centre"] @ b["to_centre"], -1, 1)))


def _coverage(views, npts, cos_min):
    """(points seen by 1+ view, points seen by 2 views a baseline apart)."""
    seen1 = np.zeros(npts, bool)
    pair = np.zeros(npts, bool)
    for i, a in enumerate(views):
        seen1 |= a["ok"]
        for b in views[:i]:
            both = a["ok"] & b["ok"] & ~pair
            if both.any():
                pair[both] = np.einsum("ij,ij->i", a["dirs"][both], b["dirs"][both]) < cos_min
    return int(seen1.sum()), int(pair.sum())


def cut_reach(r, pts, n=60):
    """Share of canopy points the jaw tip can be put on at all (position IK, sim/ik.py; no approach, no plant)."""
    import ik
    hit = 0
    for p in pts[:n]:
        _, err = ik.reach(r.m, r.d, p)
        hit += err < 0.005
    return hit / min(n, len(pts))


def plan_survey(setup=None, n=N_VIEWS, seed=0, samples=N_SAMPLES, log=print):
    r = rg.Rig(setup)
    chk = r.checker()
    rng = np.random.default_rng(seed)
    q0 = r.start_q()
    if not chk.free(q0):
        raise SystemExit(f"the start pose touches {chk.hits(q0)}: move the pot (rig.Setup.pot_xy)")
    pts = canopy_points(r.setup, seed=seed)
    mask = jaw_mask(r)
    cands = []
    for q in rng.uniform(r.lo, r.hi, (samples, 5)):
        ok, dirs = seen(r, q, pts, mask)
        if ok.mean() < MIN_SHARE or not chk.free(q):
            continue
        C, R = r.camera_pose(q)
        tc = r.setup.centre - C
        cands.append(dict(q=q, ok=ok, dirs=dirs, C=C, fwd=R[:, 2], share=float(ok.mean()),
                          to_centre=tc / np.linalg.norm(tc)))
    log(f"{len(cands)} of {samples} random arm poses see >= {MIN_SHARE:.0%} of the plant and touch nothing")
    if len(cands) < 2:
        raise SystemExit("fewer than 2 usable views: the camera can't see this plant from outside its keep-out. "
                         "Lower the pot below the arm's base (rig.Setup.table_z) or move it (--pot).")
    # A view RRT can't reach from the start pose is dropped and the next best candidate tried (the start pose sits
    # folded beside the base; some views lie in a pocket under the canopy it can't route into).
    reachable = []
    for c in sorted(cands, key=lambda c: -c["share"]):
        if rrt.plan(chk, q0, c["q"], rng, lo=r.lo, hi=r.hi, iters=RRT_ITERS) is not None:
            reachable.append(c)
        if len(reachable) >= 4 * n:
            break
    log(f"{len(reachable)} of them reachable by RRT from the start pose")
    if len(reachable) < 2:
        raise SystemExit("fewer than 2 views reachable from the start pose: move the pot (--pot / --table-z)")
    views = pick(reachable, n)
    views.sort(key=lambda v: v["q"][0])                            # one sweep across by shoulder_pan
    stops, routes = [q0], []
    for v in views + [None]:
        goal = q0 if v is None else v["q"]
        path = rrt.plan(chk, stops[-1], goal, rng, lo=r.lo, hi=r.hi, iters=RRT_ITERS)
        if path is None and v is not None:                         # go back via the start pose instead
            back = rrt.plan(chk, stops[-1], q0, rng, lo=r.lo, hi=r.hi, iters=RRT_ITERS)
            fwd = rrt.plan(chk, q0, goal, rng, lo=r.lo, hi=r.hi, iters=RRT_ITERS)
            path = None if back is None or fwd is None else back + fwd[1:]
        if path is None:
            log("  dropped a view: no RRT route to it")
            v["dropped"] = True
            continue
        routes.append([np.asarray(p) for p in path])
        stops.append(goal)
    views = [v for v in views if not v.get("dropped")]
    cov1, cov2 = _coverage(views, len(pts), math.cos(math.radians(MIN_BASELINE_DEG)))
    stats = dict(points=len(pts), seen_once=round(cov1 / len(pts), 3), seen_twice=round(cov2 / len(pts), 3),
                 jaw_reach=round(cut_reach(r, pts), 3), candidates=len(cands))
    return r, views, routes, stats

def to_json(r, views, routes, stats):
    def qn(q):
        return {"rad": [round(float(x), 6) for x in q], "norm": [round(float(x), 3) for x in r.to_norm(q)]}
    return {
        "made": time.strftime("%Y-%m-%d %H:%M:%S"),
        "setup": r.setup.__dict__ | {"pot_xy": list(r.setup.pot_xy)},
        "setup_is_default": r.setup.is_default(),
        "limits": r.limits_src,
        "lens": r.lens.source,
        "start": qn(r.start_q()),
        "gripper_norm": rg.GRIPPER_SURVEY,
        "coverage": stats,
        "views": [dict(i=i, **qn(v["q"]), cam=[round(float(x), 4) for x in v["C"]],
                       fwd=[round(float(x), 4) for x in v["fwd"]], sees=round(v["share"], 3))
                  for i, v in enumerate(views)],
        # routes[k] goes from stop k to stop k+1; stops = start, view 0 .. view n-1, start
        "routes": [[qn(q) for q in path] for path in routes],
    }


def watch(r, routes, views):
    """Walk the routes in the MuJoCo viewer: the camera's view direction drawn as a line at every stop."""
    import mujoco
    import mujoco.viewer
    m, d = r.m, r.d
    with mujoco.viewer.launch_passive(m, d) as v:
        v.cam.lookat[:] = r.setup.centre
        v.cam.distance, v.cam.elevation, v.cam.azimuth = 0.9, -25, 200
        while v.is_running():
            for k, path in enumerate(routes):
                for a, b in zip(path[:-1], path[1:]):
                    steps = max(2, int(np.abs(b - a).max() / np.radians(1.5)))
                    for s in np.linspace(0, 1, steps):
                        d.qpos[r.adr] = a + (b - a) * s
                        mujoco.mj_forward(m, d)
                        v.sync()
                        time.sleep(0.01)
                        if not v.is_running():
                            return
                if k < len(views):
                    with v.lock():
                        v.user_scn.ngeom = 0
                        for vw in views[:k + 1]:
                            g = v.user_scn.geoms[v.user_scn.ngeom]
                            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_LINE, np.zeros(3), np.zeros(3),
                                                np.zeros(9), np.array([0, 1, 0, 1], np.float32))
                            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_LINE, 3, vw["C"], r.setup.centre)
                            v.user_scn.ngeom += 1
                    time.sleep(0.6)
            time.sleep(1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pot", nargs=2, type=float, default=None, help="pot centre x y (m) from the arm base's middle")
    ap.add_argument("--table-z", type=float, default=None, help="pot's table height (m) from the arm base's underside")
    ap.add_argument("--samples", type=int, default=N_SAMPLES)
    ap.add_argument("--n", type=int, default=N_VIEWS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=pathlib.Path, default=PLAN_FILE)
    ap.add_argument("--windowed", action="store_true")
    a = ap.parse_args()
    setup = rg.Setup.load()
    if a.pot:
        setup.pot_xy = tuple(a.pot)
    if a.table_z is not None:
        setup.table_z = a.table_z
    if setup.is_default():
        print("⚠️ survey/setup.json missing: the pot spot and plant size are GUESSES (rig.Setup). Measure them first.")
    t = time.time()
    r, views, routes, stats = plan_survey(setup, a.n, a.seed, a.samples)
    out = to_json(r, views, routes, stats)
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    moves = sum(len(p) - 1 for p in routes)
    print(f"{len(views)} views, {moves} route segments, {time.time() - t:.1f} s -> {a.out}")
    print(f"canopy points seen at all {stats['seen_once']:.0%}, from two angles {stats['seen_twice']:.0%}; "
          f"the jaw tip reaches {stats['jaw_reach']:.0%} of them")
    for v in out["views"]:
        print(f"  view {v['i']}: camera at {v['cam']}, sees {v['sees']:.0%} of the plant")
    if a.windowed:
        watch(r, routes, [dict(C=np.array(v["cam"])) for v in out["views"]])


if __name__ == "__main__":
    main()
