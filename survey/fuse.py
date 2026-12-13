"""fuse.py: the survey's pictures -> one 3D list of leaves -> the cut rule -> the cut points for the policy.

    python survey/fuse.py survey/runs/<time>                  # detections.json (detect.py) -> cutpoints.json
    python survey/fuse.py survey/runs/<time> --truth-labels   # a synth run's exact labels instead of the model
    python survey/fuse.py survey/runs/<time> --windowed       # every view with the picked cut points drawn
    python survey/fuse.py survey/runs/hand_<time> --no-bounds # a hand-posed survey (vision/live_pi.py, key s)

How:
1. Every detection's keypoint 1 (where the petiole meets the blade: the point the model sees most often) becomes a
   ray from the camera, through the claw lens model, from the MEASURED joint angles (rig.Rig.ray).
2. Two detections in different views whose rays nearly cross (within GAP_M) inside the plant's cylinder make a
   candidate 3D point; it's projected into every other view and the detections near it there (within PX) join it.
   Candidates are taken biggest first; a detection belongs to one leaf only.
3. Per leaf, least squares over all its rays: the joint point, the cut point (keypoint 0, from views where it was
   placed; `cut_views` counts the views where it was SEEN), the blade's middle (the box centres), and the length
   (box diagonal in px x distance / focal length, the largest over views: ⚠️ rough, ~0.8x the true length on the
   drawn plants).
4. The cut rule (K7, 2026-12-13, replaces rule/select_basil.py's "largest 10 shading leaves", now unused): the plant
   is too dense and the model too young for a finer rule, so EVERY fused leaf whose cut point the model saw with
   leaf confidence >= CUT_CONF in at least one view is a cut. cutpoints.json carries, per cut: the cut point, the
   petiole's direction (away from the stem: sim/cutpose.py needs it), the length, the confidence and the views.

⚠️ Every 3D point rests on the claw camera's pose on the wrist (rig.CLAW_*, the sim's, unverified) and the lens
(rig.claw_lens: the sim's guess until calibrate_camera.py has run). A hand-eye calibration is still to build.
"""
import argparse
import itertools
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rig as rg  # noqa: E402

GAP_M = 0.005            # two rays this close count as crossing (design choice; 8 mm let ghost pairs through)
CUT_GAP_M = 0.010        # ... and their cut-point rays, when both views placed one (design choice)
PX = 15.0                # a detection this close to a projected candidate joins it (design choice, unverified)
MIN_VIEWS = 2            # a leaf needs this many views: one ray alone has no depth
CUT_CONF = 0.65          # K7 2026-12-13: a cut point seen at >= 65 % leaf confidence is cut (vision/cut_lock.py too)
# Two views close together give nearly parallel rays: they "cross" within GAP_M over a long stretch of depth, and in a
# dense plant a wrong partner is usually somewhere along it (2026-12-13: 38 % of fused leaves were mixed). A leaf seen
# in only 2 views counts only if their rays meet at this angle or more; otherwise a third view must confirm it.
WIDE_DEG = 20.0          # design choice, from the drawn plants
SIZE_FIT = (0.4, 2.5)    # a joining box's leaf length vs the pair's: a box can be foreshortened, rarely bigger (guess)
BOUND_M = 0.05           # candidates outside the plant's cylinder by more than this are dropped


def rays_point(C, D):
    """Least-squares point nearest to rays (C[i] + t D[i]); returns the point and the rms distance to the rays."""
    A = np.zeros((3, 3))
    b = np.zeros(3)
    for c, d in zip(C, D):
        P = np.eye(3) - np.outer(d, d)
        A += P
        b += P @ c
    X = np.linalg.solve(A + 1e-12 * np.eye(3), b)
    dist = [np.linalg.norm((np.eye(3) - np.outer(d, d)) @ (X - c)) for c, d in zip(C, D)]
    return X, float(np.sqrt(np.mean(np.square(dist))))


NO_BOUNDS = False        # --no-bounds: keep 3D points anywhere (the pot's place not measured yet: survey/setup.json)


def in_bounds(P, s):
    if NO_BOUNDS:
        return True
    rad = np.hypot(P[0] - s.pot_xy[0], P[1] - s.pot_xy[1])
    return rad < s.plant_r + BOUND_M and s.soil_z - BOUND_M < P[2] < s.soil_z + s.plant_h + BOUND_M


def _ray_dist(C, ray, X):
    v = X - C
    return float(np.linalg.norm(v - (v @ ray) * ray))


def _size(r, qs, d, X):
    """The leaf's length from this detection's box (diagonal px x distance / focal length), m."""
    C, R = r.camera_pose(qs[d.view])
    return float(np.hypot(*(d.box[2:] - d.box[:2])) * ((X - C) @ R[:, 2]) / r.lens.K[0, 0])


class Det:
    def __init__(self, view, k, d):
        self.view, self.k, self.d = view, k, d
        self.cls, self.conf, self.box = d["cls"], d.get("conf", 1.0), np.array(d["box"], float)
        self.kp = [np.array(p[:2], float) for p in d["kp"]]
        self.v = [int(p[2]) for p in d["kp"]]
        self.truth = d.get("truth")


def fuse(r, views, dets_by_view, log=print):
    """views: [{i, q_rad}], dets_by_view: {i: [detection dicts]} -> list of leaf dicts (base frame)."""
    s = r.setup
    qs = {v["i"]: np.array(v["q_rad"]) for v in views}
    dets = []
    for i, ds in dets_by_view.items():
        dets += [Det(int(i), k, d) for k, d in enumerate(ds)]
    usable = [d for d in dets if d.v[1] > 0]
    for d in usable:
        d.C, d.ray = r.ray(qs[d.view], d.kp[1])
        d.ray = d.ray[0]
        if d.v[0]:
            d.cut_C, d.cut_ray = r.ray(qs[d.view], d.kp[0])
            d.cut_ray = d.cut_ray[0]
    cands = []
    for a, b in itertools.combinations(usable, 2):
        if a.view == b.view:
            continue
        X, gap = rays_point([a.C, b.C], [a.ray, b.ray])
        if gap > GAP_M or not in_bounds(X, s):
            continue
        if (X - a.C) @ a.ray <= 0 or (X - b.C) @ b.ray <= 0:
            continue
        Xc = None
        if a.v[0] and b.v[0]:                  # two leaves' joint rays can cross by chance; cut rays rarely do too
            Xc, cgap = rays_point([a.cut_C, b.cut_C], [a.cut_ray, b.cut_ray])
            if cgap > CUT_GAP_M:
                continue
        size = np.mean([_size(r, qs, d, X) for d in (a, b)])
        members = {a.view: a, b.view: b}
        for vi, q in qs.items():
            if vi in members:
                continue
            uv = r.project(q, X)[0]
            if not np.isfinite(uv).all():
                continue
            # ⚠️ a leaf hidden behind this one projects to the same pixel and its ray passes right through X: so the
            # cut point's ray and the box's size must fit too (2026-12-13: half the fused leaves were mixed without)
            near = [d for d in usable if d.view == vi and np.linalg.norm(d.kp[1] - uv) < PX
                    and _ray_dist(d.C, d.ray, X) < GAP_M
                    and (Xc is None or not d.v[0] or _ray_dist(d.cut_C, d.cut_ray, Xc) < CUT_GAP_M)
                    and SIZE_FIT[0] < _size(r, qs, d, X) / size < SIZE_FIT[1]]
            if near:
                members[vi] = min(near, key=lambda d: np.linalg.norm(d.kp[1] - uv))
        cands.append((len(members), -gap, members))
    cands.sort(key=lambda c: (c[0], c[1]), reverse=True)
    used, leaves = set(), []
    for _, _, members in cands:
        free = [d for d in members.values() if id(d) not in used]
        if len(free) < MIN_VIEWS:
            continue
        X, rms = rays_point([d.C for d in free], [d.ray for d in free])
        if rms > GAP_M:                         # the free ones alone don't agree any more
            continue
        if len(free) == 2 and np.degrees(np.arccos(np.clip(free[0].ray @ free[1].ray, -1, 1))) < WIDE_DEG:
            continue
        used.update(id(d) for d in free)
        leaves.append(_leaf(r, qs, free, X, rms, len(leaves)))
    log(f"{len(dets)} detections in {len(dets_by_view)} views -> {len(leaves)} leaves seen in >= {MIN_VIEWS} views "
        f"({len(dets) - len(used)} detections unmatched)")
    return leaves


def _leaf(r, qs, members, joint, rms, n):
    cut_C, cut_D, seen, conf = [], [], 0, 0.0
    for d in members:
        if d.v[0] > 0:
            C, D = r.ray(qs[d.view], d.kp[0])
            cut_C.append(C)
            cut_D.append(D[0])
            seen += d.v[0] == 2
            conf = max(conf, d.conf)            # the best leaf confidence among views that saw its cut point
    if len(cut_C) >= 2:
        cut, _ = rays_point(cut_C, cut_D)
    elif len(cut_C) == 1:                       # one ray: the point on it nearest the joint point
        t = (joint - cut_C[0]) @ cut_D[0]
        cut = cut_C[0] + t * cut_D[0]
    else:
        cut = None
    cC, cD, sizes = [], [], []
    for d in members:
        ctr = (d.box[:2] + d.box[2:]) / 2
        C, D = r.ray(qs[d.view], ctr)
        cC.append(C)
        cD.append(D[0])
    centre, _ = rays_point(cC, cD)
    for d in members:
        Cc, R = r.camera_pose(qs[d.view])
        z = (centre - Cc) @ R[:, 2]
        sizes.append(np.hypot(*(d.box[2:] - d.box[:2])) * z / r.lens.K[0, 0])
    truths = [d.truth for d in members if d.truth is not None]
    # The most face-on view shows the whole leaf; the others foreshorten it, so the largest estimate is the best one.
    return dict(id=f"L{n:02d}", joint=joint, cut=cut, centre=centre, size=float(np.max(sizes)),
                n_views=len(members), cut_views=seen, conf=float(conf), rms_m=rms,
                yellow=bool(np.mean([d.cls for d in members]) > 0.5),
                views=sorted(d.view for d in members), truth=truths)


class Selection:
    def __init__(self, cuts, decision):
        self.cuts, self.decision = cuts, decision


def pick_cuts(leaves, min_conf=CUT_CONF):
    """K7's rule: every leaf with a 3D cut point, seen in a view at >= min_conf. Most confident first."""
    cuts, decision = [], {}
    for lf in sorted(leaves, key=lambda lf: -lf["conf"]):
        if lf["cut"] is None or lf["cut_views"] == 0:
            decision[lf["id"]] = "cut point never seen"
        elif lf["conf"] < min_conf:
            decision[lf["id"]] = f"confidence {lf['conf']:.2f} < {min_conf}"
        else:
            cuts.append(lf["id"])
            decision[lf["id"]] = f"CUT (confidence {lf['conf']:.2f})"
    return Selection(cuts, decision)


def load_run(run, truth_labels=False):
    rec = json.loads((run / "views.json").read_text())
    if truth_labels:
        dets = {v["i"]: [dict(cls=c, conf=1.0, box=box, kp=kp, truth=t) for c, box, kp, t in v["truth_rows"]]
                for v in rec["views"]}
    else:
        dd = json.loads((run / "detections.json").read_text())["views"]
        dets = {int(i): ds for i, ds in dd.items()}
    setup = rg.Setup(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in rec["setup"].items()})
    return rec, setup, dets


def write_cutpoints(run, leaves, sel):
    def vec(x):
        return None if x is None else [round(float(v), 5) for v in x]
    by_id = {lf["id"]: lf for lf in leaves}
    cuts = []
    for i in sel.cuts:
        lf = by_id[i]
        a = np.asarray(lf["joint"]) - np.asarray(lf["cut"])
        cuts.append(dict(id=i, cut=vec(lf["cut"]), petiole_dir=vec(a / (np.linalg.norm(a) + 1e-12)),
                         joint=vec(lf["joint"]), size_m=round(lf["size"], 4), views=lf["views"],
                         cut_seen_in=lf["cut_views"], conf=round(lf["conf"], 3)))
    out = dict(frame="arm base (m, z up; rig.py)", rule=f"cut point seen at confidence >= {CUT_CONF}", cuts=cuts,
               leaves=[dict(id=lf["id"], cut=vec(lf["cut"]), joint=vec(lf["joint"]), centre=vec(lf["centre"]),
                            size_m=round(lf["size"], 4), n_views=lf["n_views"], cut_views=lf["cut_views"],
                            decision=sel.decision.get(lf["id"], "")) for lf in leaves])
    (run / "cutpoints.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


def show(run, r, rec, leaves, sel):
    import cv2
    by_id = {lf["id"]: lf for lf in leaves}
    for v in rec["views"]:
        if not v.get("image"):
            continue
        img = cv2.imread(str(run / v["image"]))
        q = np.array(v["q_rad"])
        for lf in leaves:
            if lf["cut"] is None:
                continue
            uv = r.project(q, lf["cut"])[0]
            if not np.isfinite(uv).all():
                continue
            x, y = int(uv[0]), int(uv[1])
            if lf["id"] in sel.cuts:
                cv2.rectangle(img, (x - 12, y - 12), (x + 12, y + 12), (0, 255, 0), 2)
                cv2.putText(img, lf["id"], (x + 14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
            else:
                cv2.circle(img, (x, y), 3, (180, 180, 180), -1)
        cv2.putText(img, f"view {v['i']}: green = cut ({len(sel.cuts)}), grey = kept", (8, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.imshow("survey cut points (any key = next, q = quit)", img)
        if cv2.waitKey(0) & 0xFF == ord("q"):
            break
    cv2.destroyAllWindows()
    _ = by_id


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=pathlib.Path)
    ap.add_argument("--truth-labels", action="store_true", help="a synth run: the exact labels, not detections.json")
    ap.add_argument("--windowed", action="store_true")
    ap.add_argument("--no-bounds", action="store_true",
                    help="don't drop points outside the plant's cylinder (survey/setup.json not measured yet)")
    a = ap.parse_args()
    global NO_BOUNDS
    NO_BOUNDS = a.no_bounds
    rec, setup, dets = load_run(a.run, a.truth_labels)
    r = rg.Rig(setup)
    leaves = fuse(r, rec["views"], dets)
    sel = pick_cuts(leaves)
    write_cutpoints(a.run, leaves, sel)
    print(f"{len(sel.cuts)} cut points -> {a.run / 'cutpoints.json'}")
    for i in sel.cuts:
        lf = next(lf for lf in leaves if lf["id"] == i)
        print(f"  {i}: cut at {np.round(lf['cut'], 3).tolist()}, length {lf['size'] * 100:.1f} cm, "
              f"seen in views {lf['views']}, confidence {lf['conf']:.2f}")
    if a.windowed:
        show(a.run, r, rec, leaves, sel)


if __name__ == "__main__":
    main()
