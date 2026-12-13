"""check_survey.py: the survey chain on drawn basil plants, scored against the truth. PASS/FAIL. lerobot env.

    python survey/check_survey.py                       # plan -> pictures -> exact labels -> 3D -> cuts, 3 plants
    python survey/check_survey.py --yolo                # also the basil model's detections (runs detect.py in the
                                                        # ripeness env): a score, not PASS/FAIL (synth_v0 is a starter)
    python survey/check_survey.py --windowed            # each view with the picked cut points (fuse.py's window)

The pot stands TABLE_Z below the arm's base: on the arm's own table the planner finds no usable view (views.py's
docstring). What it checks, with the exact labels (so the geometry is tested, not the model):
- planner: >= 4 views, every route collision-free, >= MIN_TWICE of the canopy seen from two angles
- matching: of the leaves whose joint point lands in >= 2 pictures, >= MIN_RECALL found as one leaf; >= MIN_PURITY of
  the found BIG leaves (the possible cuts: at least half the largest leaf's length) made of one true leaf only. Small
  shoot leaves bunched at a node do get mixed up (2026-12-13: 2-3 shoot leaves within 13 mm); the all-leaf purity is
  printed too.
- 3D: median joint point error <= MAX_JOINT_MM, median cut point error <= MAX_CUT_MM
- the cut rule (fuse.pick_cuts: cut point seen at >= 0.65) on the survey's leaves picks mostly the true leaves whose
  cut point is in a picture and whose joint is in >= 2 (>= MIN_AGREE overlap)
"""
import argparse
import json
import pathlib
import subprocess
import sys
import tempfile

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fuse as fu  # noqa: E402
import rig as rg  # noqa: E402
import views as vw  # noqa: E402

TABLE_Z = -0.30          # m: the pot 30 cm below the arm's base (the planner's finding, 2026-12-13)
SEEDS = (3, 7, 11)
MIN_TWICE = 0.5
MIN_RECALL = 0.7
MIN_PURITY = 0.9
MAX_JOINT_MM = 5.0
MAX_CUT_MM = 8.0
MIN_AGREE = 0.5
RIPENESS_PY = pathlib.Path.home() / "miniforge3/envs/ripeness/bin/python"


def truth_cuts(rec):
    """The true leaves the rule should cut: joint in >= 2 pictures, cut point seen in >= 1 (exact labels)."""
    n_views, cut_views = {}, {}
    for v in rec["views"]:
        for _c, _box, kp, t in v["truth_rows"]:
            if kp[1][2] > 0:
                n_views[t] = n_views.get(t, 0) + 1
            if kp[0][2] == 2:
                cut_views[t] = cut_views.get(t, 0) + 1
    return {f"T{t['i']}" for t in rec["truth"] if n_views.get(t["i"], 0) >= 2 and cut_views.get(t["i"], 0) >= 1}


def score(rec, leaves):
    truth = {t["i"]: t for t in rec["truth"]}
    seen = {}
    for v in rec["views"]:
        for _c, _box, kp, t in v["truth_rows"]:
            seen[t] = seen.get(t, 0) + (kp[1][2] > 0)
    want = {t for t, n in seen.items() if n >= 2}
    found, pure, jerr, cerr, label = set(), 0, [], [], {}
    big_pure, n_big = 0, 0
    largest = max(t["size"] for t in rec["truth"])
    for lf in leaves:
        ids = lf["truth"]
        top = max(set(ids), key=ids.count)
        pure += ids.count(top) == len(ids)
        if truth[top]["size"] >= 0.5 * largest:
            n_big += 1
            big_pure += ids.count(top) == len(ids)
        found.add(top)
        label[lf["id"]] = f"T{top}"
        jerr.append(np.linalg.norm(lf["joint"] - truth[top]["joint"]) * 1000)
        if lf["cut"] is not None and lf["cut_views"] > 0:
            cerr.append(np.linalg.norm(lf["cut"] - np.array(truth[top]["cut"])) * 1000)
    picked_f = {label[i] for i in fu.pick_cuts(leaves).cuts}
    picked_t = truth_cuts(rec)
    agree = len(picked_f & picked_t) / max(len(picked_f | picked_t), 1)
    sizes = [(lf["size"], truth[int(label[lf["id"]][1:])]["size"]) for lf in leaves]
    size_ratio = float(np.median([a / b for a, b in sizes])) if sizes else float("nan")
    return dict(want=len(want), recall=len(found & want) / max(len(want), 1), purity=pure / max(len(leaves), 1),
                big_purity=big_pure / max(n_big, 1),
                joint_mm=float(np.median(jerr)) if jerr else float("inf"),
                cut_mm=float(np.median(cerr)) if cerr else float("inf"), agree=agree,
                cuts_found=sorted(picked_f), cuts_true=sorted(picked_t), size_ratio=size_ratio)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yolo", action="store_true")
    ap.add_argument("--windowed", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="*", default=list(SEEDS))
    ap.add_argument("--samples", type=int, default=60000)
    a = ap.parse_args()
    results = []

    def check(name, ok, detail=""):
        results.append(ok)
        print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f": {detail}" if detail else ""))

    setup = rg.Setup(table_z=TABLE_Z)
    r, views, routes, stats = vw.plan_survey(setup, seed=0, samples=a.samples)
    chk = r.checker()
    check("planner: at least 4 views", len(views) >= 4, f"{len(views)}")
    check("planner: every route collision-free", all(chk.path_ok(p) for p in routes))
    check(f"planner: >= {MIN_TWICE:.0%} of the canopy seen from two angles", stats["seen_twice"] >= MIN_TWICE,
          f"{stats['seen_twice']:.0%} (once: {stats['seen_once']:.0%})")
    plan_file = pathlib.Path(tempfile.mkdtemp()) / "plan.json"
    plan_file.write_text(json.dumps(vw.to_json(r, views, routes, stats)))

    for seed in a.seeds:
        run = pathlib.Path(tempfile.mkdtemp(prefix=f"survey_check_{seed}_"))
        subprocess.run([sys.executable, str(HERE / "run.py"), "--plan", str(plan_file), "--camera", "synth",
                        "--seed", str(seed), "--out", str(run)], check=True, stdout=subprocess.DEVNULL)
        rec, setup_run, dets = fu.load_run(run, truth_labels=True)
        leaves = fu.fuse(r, rec["views"], dets, log=lambda m: None)
        s = score(rec, leaves)
        print(f"plant {seed}: {len(rec['truth'])} leaves, {s['want']} in >= 2 pictures, {len(leaves)} found; "
              f"cuts {len(s['cuts_found'])} vs true {len(s['cuts_true'])}; length found/true {s['size_ratio']:.2f}")
        check(f"plant {seed}: recall >= {MIN_RECALL:.0%}", s["recall"] >= MIN_RECALL, f"{s['recall']:.0%}")
        check(f"plant {seed}: big-leaf purity >= {MIN_PURITY:.0%}", s["big_purity"] >= MIN_PURITY,
              f"{s['big_purity']:.0%} (all leaves {s['purity']:.0%})")
        check(f"plant {seed}: joint point error <= {MAX_JOINT_MM} mm", s["joint_mm"] <= MAX_JOINT_MM,
              f"median {s['joint_mm']:.1f} mm")
        check(f"plant {seed}: cut point error <= {MAX_CUT_MM} mm", s["cut_mm"] <= MAX_CUT_MM,
              f"median {s['cut_mm']:.1f} mm")
        check(f"plant {seed}: cut picks agree >= {MIN_AGREE:.0%}", s["agree"] >= MIN_AGREE, f"{s['agree']:.0%}")
        if a.yolo:
            subprocess.run([str(RIPENESS_PY), str(HERE / "detect.py"), str(run)], check=True,
                           stdout=subprocess.DEVNULL)
            rec2, _, dets2 = fu.load_run(run)
            for v in rec2["views"]:                 # the model's detections carry no truth: borrow it by overlap
                tr = v["truth_rows"]
                for d in dets2.get(v["i"], []):
                    d["truth"] = _nearest_truth(d, tr)
            leaves2 = fu.fuse(r, rec2["views"], dets2, log=lambda m: None)
            leaves2 = [lf for lf in leaves2 if any(t is not None for t in lf["truth"])]
            for lf in leaves2:
                lf["truth"] = [t if t is not None else -1 for t in lf["truth"]]
            s2 = score(rec2, [lf for lf in leaves2 if max(set(lf["truth"]), key=lf["truth"].count) >= 0])
            print(f"   basil model: found {s2['recall']:.0%} of the leaves, purity {s2['purity']:.0%}, joint "
                  f"{s2['joint_mm']:.1f} mm, cut {s2['cut_mm']:.1f} mm, rule agrees {s2['agree']:.0%} (info only)")
        if a.windowed:
            fu.show(run, r, rec, leaves, fu.pick_cuts(leaves))
    fails = results.count(False)
    print("ALL PASS" if not fails else f"{fails} FAIL")
    sys.exit(1 if fails else 0)


def _nearest_truth(d, truth_rows):
    """The true leaf whose keypoint 1 is nearest the detection's (within 15 px), or None."""
    best, bd = None, 15.0
    for _c, _box, kp, t in truth_rows:
        if kp[1][2] == 0 or d["kp"][1][2] == 0:
            continue
        dist = np.hypot(kp[1][0] - d["kp"][1][0], kp[1][1] - d["kp"][1][1])
        if dist < bd:
            best, bd = t, dist
    return best


if __name__ == "__main__":
    main()
