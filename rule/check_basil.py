"""check_basil.py: hand-made basil plants through rule/select_basil.py. Prints PASS/FAIL per case.

    python rule/check_basil.py                 # any python 3 (no mujoco)
    python rule/check_basil.py --windowed      # each case from above and from the side (needs OpenCV)
"""
import argparse
import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from select_basil import BasilSettings, Leaf3D, select_basil  # noqa: E402

AXIS = (0.0, 0.0)


def leaf(i, r, az_deg, z, size, n_views=3, cut_views=2):
    """A leaf whose blade centre sits r out from the stem axis at azimuth az and height z."""
    a = math.radians(az_deg)
    c = (r * math.cos(a), r * math.sin(a), z)
    cut = (0.004 * math.cos(a), 0.004 * math.sin(a), z - 0.01)
    joint = (0.4 * r * math.cos(a), 0.4 * r * math.sin(a), z)
    return Leaf3D(id=i, cut=cut, joint=joint, centre=c, size=size, n_views=n_views, cut_views=cut_views)


def ring_of_big(n, z=0.15, size=0.07, r=0.03, start=0):
    return [leaf(f"B{start + k}", r, k * 360 / n, z, size - 0.001 * k) for k in range(n)]


def young_tops(n, z=0.12, size=0.02, r=0.003):   # the shoot tip, in the middle
    return [leaf(f"y{k}", r, k * 360 / n, z, size) for k in range(n)]


def cases():
    out = []
    # 1. one big leaf over a young one, nearer the middle: cut it.
    out.append(("big over a young inner leaf", [leaf("B", 0.06, 0, 0.15, 0.07), leaf("y", 0.02, 0, 0.12, 0.02),
                                                 leaf("m1", 0.05, 180, 0.08, 0.06), leaf("m2", 0.05, 90, 0.05, 0.06)],
                BasilSettings(), ["B"]))
    # 2. same height: no shade.
    out.append(("same height, no shade", [leaf("B", 0.06, 0, 0.12, 0.07), leaf("y", 0.02, 0, 0.12, 0.02),
                                          leaf("m", 0.05, 180, 0.08, 0.06)], BasilSettings(), []))
    # 3. the young leaf is OUTSIDE the big one: not inner.
    out.append(("young leaf outside, not inner", [leaf("B", 0.03, 0, 0.15, 0.07), leaf("y", 0.06, 0, 0.12, 0.02),
                                                   leaf("m", 0.05, 180, 0.08, 0.06)], BasilSettings(), []))
    # 4. 14 big shaders over 6 young leaves among 40 leaves: the 10 largest shaders, largest first.
    many = ring_of_big(14) + young_tops(6) + [leaf(f"o{k}", 0.08, k * 18, 0.04, 0.05) for k in range(20)]
    out.append(("14 shaders -> the 10 largest", many, BasilSettings(), [f"B{k}" for k in range(10)]))
    # 5. the third-of-the-plant cap: 14 shaders among 20 leaves -> 6.
    few = ring_of_big(14) + young_tops(6)
    out.append(("cap at a third of 20 leaves", few, BasilSettings(), [f"B{k}" for k in range(6)]))
    # 6. a shader seen in one picture only is skipped, the next one moves up.
    one = [leaf("B", 0.06, 0, 0.15, 0.08, n_views=1), leaf("C", 0.06, 20, 0.15, 0.07), leaf("y", 0.02, 10, 0.12, 0.02),
           leaf("m1", 0.05, 180, 0.05, 0.06), leaf("m2", 0.05, 200, 0.05, 0.06), leaf("m3", 0.05, 220, 0.05, 0.06)]
    out.append(("one picture only -> skipped", one, BasilSettings(), ["C"]))
    # 7. a shader whose cut point was never seen is skipped.
    hid = [leaf("B", 0.06, 0, 0.15, 0.08, cut_views=0), leaf("y", 0.02, 0, 0.12, 0.02),
           leaf("m1", 0.05, 180, 0.05, 0.06), leaf("m2", 0.05, 200, 0.05, 0.06)]
    out.append(("cut point never seen -> skipped", hid, BasilSettings(), []))
    # 8. pick_from="largest": the 3 largest are not shaders, so nothing from the top 3.
    top = [leaf("L1", 0.06, 180, 0.05, 0.09), leaf("L2", 0.06, 200, 0.05, 0.085), leaf("L3", 0.06, 220, 0.05, 0.08),
           leaf("S", 0.06, 0, 0.15, 0.07), leaf("y", 0.02, 0, 0.12, 0.02)] + \
          [leaf(f"o{k}", 0.08, k * 30, 0.03, 0.04) for k in range(10)]
    out.append(('pick_from="largest", n 3', top, BasilSettings(n_largest=3, pick_from="largest"), []))
    out.append(('pick_from="shaders", n 3', top, BasilSettings(n_largest=3), ["S"]))
    # 9. no leaves.
    out.append(("no leaves", [], BasilSettings(), []))
    return out


def draw_case(name, leaves, sel):
    import cv2
    import numpy as np
    img = np.full((360, 720, 3), 255, np.uint8)
    S = 1800                                   # px per m

    def top(p):
        return int(180 + p[0] * S), int(180 - p[1] * S)

    def side(p):
        return int(540 + p[0] * S), int(320 - p[2] * S)

    cv2.circle(img, top(AXIS), 3, (0, 0, 0), -1)
    cv2.line(img, (360, 0), (360, 360), (200, 200, 200), 1)
    for lf in sorted(leaves, key=lambda lf: lf.centre[2]):
        col = (0, 180, 0) if lf.id in sel.cuts else (180, 180, 180)
        r = max(2, int(lf.size * S / 2))
        cv2.circle(img, top(lf.centre), r, col, 2 if lf.id in sel.cuts else 1)
        cv2.putText(img, lf.id, top(lf.centre), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 1)
        cv2.line(img, (side(lf.centre)[0] - r, side(lf.centre)[1]), (side(lf.centre)[0] + r, side(lf.centre)[1]),
                 col, 2)
    cv2.putText(img, f"{name}: cut {sel.cuts}", (8, 350), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    cv2.putText(img, "from above", (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    cv2.putText(img, "from the side", (368, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    cv2.imshow("check_basil (any key = next, q = quit)", img)
    return cv2.waitKey(0) & 0xFF


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windowed", action="store_true")
    a = ap.parse_args()
    fails = 0
    for name, leaves, s, want in cases():
        sel = select_basil(leaves, AXIS, s)
        ok = sel.cuts == want
        fails += not ok
        print(f"{'PASS' if ok else 'FAIL'}  {name}: cut {sel.cuts}" + ("" if ok else f"  (want {want})"))
        if not ok:
            for i, why in sel.decision.items():
                print(f"        {i}: {why}")
        if a.windowed and draw_case(name, leaves, sel) == ord("q"):
            break
    print("ALL PASS" if not fails else f"{fails} FAIL")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
