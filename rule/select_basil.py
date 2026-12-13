"""The basil leaf rule for the real rig: which leaves the survey hands to the cutting policy.

    sel = select_basil(leaves, axis_xy, BasilSettings())
    sel.cuts              leaf ids to cut, largest first
    sel.decision[id]      what happened to each leaf, and why
    sel.shades[id]        the small leaves that leaf shades

K7, 2026-12-13: "the model should give cutpoints only for the largest 10 leaves which are also blocking sunlight for
the inner small leaves which are growing." The model (vision/, YOLO-pose) still finds EVERY leaf: this rule needs the
small inner leaves to know which big ones shade them, and a leaf left unlabelled in training is learnt as background.
The rule runs on the survey's 3D leaf list (survey/fuse.py), not on one picture: a near leaf looks big in a picture,
so size has to be measured in 3D.

Plain Python, no mujoco and no vision, like rule/select_leaves.py (the tomato rule, untouched).

What "shades" means here (⚠️ Claude's reading of K7's words, every threshold unverified):
- The light comes from straight above (sun through the roof, or a lamp over the rig).
- A leaf is SMALL (a young, growing leaf) when its length is at most `small_frac` of the plant's largest leaf.
- Big leaf B shades small leaf S when B's blade sits at least `shade_dz` above S, and S lies under B's blade seen
  from above: horizontally closer to B's blade centre than `shade_reach` x B's length.
- INNER: S is nearer the plant's middle (the pot's axis) than B's blade centre, so B is the outer leaf over it.
"""
import math
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Leaf3D:
    """One leaf as the survey sees it, in the arm base frame (m, z up)."""
    id: str
    cut: Optional[tuple]           # where the petiole meets the stem (the cut point); None = never seen
    joint: Optional[tuple]         # where the petiole meets the blade (keypoint 1)
    centre: tuple                  # the blade's middle
    size: float                    # leaf length, m (fuse.py: from the box and the distance)
    n_views: int = 1               # pictures it was found in
    cut_views: int = 0             # pictures its cut point was SEEN in (visibility 2)
    yellow: bool = False


@dataclass
class BasilSettings:
    n_largest: int = 10            # K7, 2026-12-13: "the largest 10 leaves"
    # "shaders": the 10 largest of the leaves that shade a small one (Claude's reading). "largest": the 10 largest
    # leaves, of which only those that shade are cut. K7 to pick.
    pick_from: str = "shaders"
    small_frac: float = 0.5        # small = at most half the largest leaf's length (guess, unverified)
    shade_dz: float = 0.01         # m the big blade sits above the small leaf (guess, unverified)
    shade_reach: float = 0.6       # x the big leaf's length: the footprint radius of its blade from above (guess)
    inner_only: bool = True        # the small leaf must be nearer the plant's middle (K7: "inner small leaves")
    # Never more than this share of the leaves found comes off in one pass. ⚠️ Claude's safety cap, from common
    # gardening advice for basil ("never remove more than a third"), not from K7 or a grower.
    max_share: float = 1 / 3
    min_views: int = 2             # a leaf found in fewer survey pictures has no trusted 3D point (design choice)
    min_cut_views: int = 1         # ... and its cut point must have been SEEN at least once (design choice)


@dataclass
class Selection:
    cuts: list = field(default_factory=list)
    decision: dict = field(default_factory=dict)
    shades: dict = field(default_factory=dict)


def _hdist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def shaded_by(big, leaves, axis_xy, largest, s):
    """Ids of the small leaves `big` shades (see the module docstring)."""
    out = []
    for o in leaves:
        if o.id == big.id or o.size > s.small_frac * largest:
            continue
        if big.centre[2] - o.centre[2] < s.shade_dz:
            continue
        if _hdist(big.centre, o.centre) > s.shade_reach * big.size:
            continue
        if s.inner_only and _hdist(o.centre, axis_xy) >= _hdist(big.centre, axis_xy):
            continue
        out.append(o.id)
    return out


def select_basil(leaves, axis_xy, s=None):
    s = s or BasilSettings()
    sel = Selection()
    if not leaves:
        return sel
    trusted = []
    for lf in leaves:
        if lf.n_views < s.min_views:
            sel.decision[lf.id] = f"skip: seen in {lf.n_views} picture(s) < {s.min_views}"
        else:
            trusted.append(lf)
    if not trusted:
        return sel
    largest = max(lf.size for lf in trusted)
    for lf in trusted:
        sel.shades[lf.id] = [] if lf.size <= s.small_frac * largest else shaded_by(lf, trusted, axis_xy, largest, s)
    by_size = sorted(trusted, key=lambda lf: -lf.size)
    if s.pick_from == "largest":
        pool = by_size[:s.n_largest]
        for lf in by_size[s.n_largest:]:
            sel.decision[lf.id] = f"keep: not among the {s.n_largest} largest"
    elif s.pick_from == "shaders":
        pool = by_size
    else:
        raise ValueError(f"pick_from must be 'shaders' or 'largest', not {s.pick_from!r}")
    cap = min(s.n_largest, int(math.floor(s.max_share * len(leaves))))
    for lf in pool:
        if lf.id in sel.decision:
            continue
        if not sel.shades[lf.id]:
            small = lf.size <= s.small_frac * largest
            sel.decision[lf.id] = "keep: small (growing)" if small else "keep: shades no small leaf"
        elif lf.cut is None or lf.cut_views < s.min_cut_views:
            sel.decision[lf.id] = "skip: shades, but its cut point was never seen"
        elif len(sel.cuts) >= cap:
            why = (f"the {s.n_largest} largest shaders are picked" if cap == s.n_largest
                   else f"cap: at most {s.max_share:.0%} of {len(leaves)} leaves")
            sel.decision[lf.id] = f"keep: {why}"
        else:
            sel.cuts.append(lf.id)
            sel.decision[lf.id] = f"CUT: shades {len(sel.shades[lf.id])} small leaf(s)"
    for lf in trusted:
        sel.decision.setdefault(lf.id, "keep")
    return sel
