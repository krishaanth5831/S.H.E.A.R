"""synth.py: DRAWN basil pictures with exact labels, for a starter model before any real photo exists (K7, 2026-12-10).

    python vision/synth.py                  # -> data/synth/{images,labels}/s_synth_a (train) + s_synth_b (val)
    python vision/synth.py --n 40 --peek         # a contact sheet of 12 labelled pictures in $TMPDIR/synth_peek.jpg

A small 3D plant, projected through a perspective camera and painted back to front:
- 1-4 stems from a pot of soil, leaning and curving; basil's leaf pairs sit opposite each other and each pair is
  turned ~90 deg from the one below (decussate), so from the side half the leaves point at or away from the camera
- each leaf: a petiole rising out of the stem, then an ovate blade with a pointed tip that bends down and cups;
  veins, shading from a random light, a glossy highlight, a paler underside; small shoots in some leaf axils;
  a tight cluster of young leaves at the top
- cameras from a claw close-up (~15 cm) to across the rig (~70 cm), 70-120 deg lenses, some barrel distortion
- backgrounds: Open Images photos (B.L.U.S.H ripeness negatives, CC BY 2.0, filtered to near no leaf-green) or a
  plain wall + table; aluminium profiles and white/black arm-like shapes, some in front of the plant; other green
  objects; ~8 % pictures with no plant
- blur, noise, white balance, brightness, JPEG

Labels as basil.py: box = the leaf's visible pixels; keypoint 0 = the cut point on the stem surface (hidden when it
faces away or something covers it); keypoint 1 = where the petiole meets the blade.
⚠️ Drawings, not photos: a model trained on these is a STARTER for the live view and prelabel.py's drafts.
"""
import argparse
import math
import os
import pathlib

import cv2
import numpy as np
from basil import DATA, H, W, draw, write_rows

OI = (pathlib.Path.home() / "Desktop/personal_projects/github/vinea-so101/B.L.U.S.H"
      / "ripeness/data/public/negatives_oi/images")
OUT = DATA / "synth"
MAX_GREEN = 0.02           # share of leaf-green pixels allowed in a background photo (design choice)
P_EMPTY = 0.08             # pictures with no plant (design choice)
MIN_VIS_PX = 40            # a leaf with fewer visible pixels gets no label (design choice)
MIN_VIS_SHARE = 0.15       # ... or with less than this share of itself visible
POT_SHARE = 0.7            # --style mix: share of supermarket-pot pictures (design choice)
STEM, ARM, BG = -2, -3, -1  # owner-map ids for what isn't a leaf (stems carry -10 - stem index)


# ---------------------------------------------------------------- camera
class Cam:
    def __init__(self, rng, plant_h, style="v0"):
        self.F = (W / 2) / math.tan(math.radians(rng.uniform(60, 115)) / 2)   # rig lenses: 130 deg (InnoMaker), cropped
        if style == "pot":
            # K7's USB camera on 2026-12-13: from the side at about pot-rim height, 30-50 cm, the whole pot in frame
            close = rng.random() < 0.2
            D = rng.uniform(150, 260) if close else rng.uniform(260, 480)
            el = math.radians(rng.uniform(-15, 35))
            az = rng.uniform(0, 2 * math.pi)
            T = np.array([rng.uniform(-40, 40), rng.uniform(0.1, 0.85) * plant_h, rng.uniform(-40, 40)])
        else:
            close = rng.random() < 0.35                                      # claw-like close-ups
            D = rng.uniform(110, 230) if close else rng.uniform(230, 550)    # mm (claw ~15 cm, across the rig ~50 cm)
            el = math.radians(rng.uniform(-10, 45))                          # + = looking down at the plant
            az = rng.uniform(0, 2 * math.pi)
            T = np.array([rng.uniform(-40, 40), rng.uniform(0.15, 0.95) * plant_h, rng.uniform(-40, 40)])
        self.C = T + D * np.array([math.sin(az) * math.cos(el), math.sin(el), math.cos(az) * math.cos(el)])
        f = (T - self.C) / np.linalg.norm(T - self.C)
        r = np.cross(f, [0, 1, 0])
        r /= np.linalg.norm(r)
        self.f, self.r, self.u = f, r, np.cross(r, f)
        self.c = np.array([W / 2 + rng.uniform(-60, 60), H / 2 + rng.uniform(-50, 50)])

    def project(self, P):
        """(n, 3) world mm -> (n, 2) px, (n,) depth mm."""
        d = np.atleast_2d(P) - self.C
        z = np.maximum(d @ self.f, 1.0)
        return np.stack([self.c[0] + self.F * (d @ self.r) / z, self.c[1] - self.F * (d @ self.u) / z], 1), z


# ---------------------------------------------------------------- plant
def rot_y(v, a):
    c, s = math.cos(a), math.sin(a)
    return np.array([c * v[0] + s * v[2], v[1], -s * v[0] + c * v[2]])


def leaf_geometry(rng, base, az, size, droop_extra=0.0, cup_range=(-0.3, 0.1)):
    """Petiole from `base` (on the stem axis), blade beyond. Returns dict of 3D parts."""
    horiz = np.array([math.sin(az), 0, math.cos(az)])
    side = np.array([math.cos(az), 0, -math.sin(az)])
    e_p = math.radians(rng.uniform(15, 55))
    Lp = size * rng.uniform(0.25, 0.45)
    pdir = horiz * math.cos(e_p) + np.array([0, math.sin(e_p), 0])
    p_end = base + pdir * Lp
    Lb, Wb = size, size * rng.uniform(0.6, 0.85)   # basil: broad ovate (by eye, real_test photos)
    e0 = e_p - math.radians(rng.uniform(0, 30))
    bend = math.radians(rng.uniform(20, 70)) + droop_extra
    roll = math.radians(rng.uniform(-30, 30))
    cup = rng.uniform(*cup_range)   # < 0: the edges curl down, as basil does
    n_u = 14
    us = np.linspace(0, 1, n_u)
    axis, axis_dirs = [p_end], []
    for k in range(1, n_u):
        e = e0 - bend * us[k]
        dvec = horiz * math.cos(e) + np.array([0, math.sin(e), 0])
        axis_dirs.append(dvec)
        axis.append(axis[-1] + dvec * Lb / (n_u - 1))
    axis = np.array(axis)
    lat = side * math.cos(roll) + np.array([0, math.sin(roll), 0])
    half = Wb / 2 * np.sin(np.pi * us ** 0.75) ** 0.85                 # ovate: widest in the lower third
    normal = np.cross(lat, axis_dirs[len(axis_dirs) // 2])
    normal /= np.linalg.norm(normal) + 1e-9
    if normal[1] < 0:
        normal = -normal
    left = axis + lat * half[:, None] + normal * (cup * half[:, None])
    right = axis - lat * half[:, None] + normal * (cup * half[:, None])
    outline = np.vstack([left, right[::-1]])
    veins = []
    for k in range(2, n_u - 3, 2):                                      # lateral veins, angled to the tip
        k2 = min(k + 2, n_u - 1)
        for sgn in (1, -1):
            veins.append((axis[k], axis[k2] + sgn * lat * half[k2] * 0.85 + normal * cup * half[k2] * 0.85))
    return dict(petiole=(base, p_end), outline=outline, midrib=axis, veins=veins, normal=normal, center=axis[n_u // 2],
                horiz=horiz)


def make_plant(rng):
    """-> stems [(polyline (n,3), radius)], leaves [dict + stem index, cut point 3D], plant height."""
    stems, leaves = [], []
    n_stems = int(rng.choice([1, 2, 2, 3, 3, 4, 5]))
    plant_h = rng.uniform(130, 280)     # supermarket basil: ~15-25 cm above the pot (unverified)
    for s in range(n_stems):
        base = np.array([rng.uniform(-30, 30), 0.0, rng.uniform(-30, 30)])
        hgt = plant_h * rng.uniform(0.7, 1.0)
        lean = np.array([rng.uniform(-0.25, 0.25), 1.0, rng.uniform(-0.25, 0.25)])
        curve = np.array([rng.uniform(-0.2, 0.2), 0, rng.uniform(-0.2, 0.2)])
        ts = np.linspace(0, 1, 24)
        pts = base + np.outer(ts, lean / np.linalg.norm(lean)) * hgt + np.outer(ts ** 2, curve) * hgt
        radius = rng.uniform(1.5, 3.2)
        stems.append((pts, radius))
        n_nodes = int(rng.integers(4, 8))
        t_nodes = np.sort(1 - rng.uniform(0, 0.8, n_nodes) ** 1.5)   # nodes crowd towards the top
        t_nodes = np.clip(t_nodes + np.linspace(0, 0.1, n_nodes), 0, 1)
        az0 = rng.uniform(0, 2 * math.pi)
        for j, t in enumerate(t_nodes):
            node = pts[min(int(t * 23), 23)]
            top = t > 0.92
            size = (rng.uniform(14, 30) if top else rng.uniform(40, 85) * (1.2 - 0.45 * t))   # mm blade length (guess)
            yellow_p = 0.25 if j == 0 else 0.04
            for k in (0, 1):
                if rng.random() < (0.12 if j else 0.3):                       # already removed / lost
                    continue
                az = az0 + j * math.pi / 2 + k * math.pi + rng.normal(0, 0.2)
                g = leaf_geometry(rng, node, az, size, droop_extra=math.radians(20) if j == 0 else 0.0)
                g["cut"] = node + g["horiz"] * radius
                g["stem"] = s
                g["yellow"] = rng.random() < yellow_p
                leaves.append(g)
                if not top and rng.random() < 0.5:                            # a small shoot in the axil
                    az2 = az + rng.uniform(-0.6, 0.6)
                    sh = leaf_geometry(rng, node + np.array([0, 2.0, 0]), az2, size * rng.uniform(0.25, 0.4))
                    sh["cut"] = node + sh["horiz"] * radius + np.array([0, 2.0, 0])
                    sh["stem"], sh["yellow"] = s, False
                    leaves.append(sh)
    return stems, leaves, plant_h


def make_plant_pot(rng):
    """A supermarket basil pot (K7's plant, USB camera 2026-12-13): 8-21 seedlings close together, long bare pale
    stems, big cupped leaves crowded on the top half, a tight cluster of young leaves on each tip. Sizes by eye
    from that picture, unverified."""
    stems, leaves = [], []
    n_stems = int(rng.integers(8, 22))
    plant_h = rng.uniform(180, 320)
    for s in range(n_stems):
        rr, a = 55 * math.sqrt(rng.uniform(0, 1)), rng.uniform(0, 2 * math.pi)
        base = np.array([rr * math.cos(a), 0.0, rr * math.sin(a)])
        out = base / (np.linalg.norm(base) + 1e-6)
        fan = rng.uniform(0.05, 0.35)                                  # seedlings lean out of the crowd
        lean = np.array([out[0] * fan + rng.normal(0, 0.08), 1.0, out[2] * fan + rng.normal(0, 0.08)])
        curve = np.array([rng.uniform(-0.15, 0.15), 0, rng.uniform(-0.15, 0.15)])
        hgt = plant_h * rng.uniform(0.6, 1.0)
        ts = np.linspace(0, 1, 24)
        pts = base + np.outer(ts, lean / np.linalg.norm(lean)) * hgt + np.outer(ts ** 2, curve) * hgt
        radius = rng.uniform(1.0, 2.2)
        stems.append((pts, radius))
        t_nodes = list(np.sort(rng.uniform(0.4, 0.97, int(rng.integers(3, 7))))) + [1.0]
        az0 = rng.uniform(0, 2 * math.pi)
        for j, t in enumerate(t_nodes):
            node = pts[min(int(t * 23), 23)]
            top = t >= 1.0
            size = rng.uniform(12, 28) if top else rng.uniform(50, 100)
            for k in (0, 1):
                if rng.random() < 0.1:
                    continue
                az = az0 + j * math.pi / 2 + k * math.pi + rng.normal(0, 0.25)
                g = leaf_geometry(rng, node, az, size, cup_range=(-0.6, 0.0))
                g["cut"] = node + g["horiz"] * radius
                g["stem"] = s
                g["yellow"] = rng.random() < 0.03
                leaves.append(g)
    return stems, leaves, plant_h


# ---------------------------------------------------------------- painting
def leaf_colour(rng, yellow):
    if yellow:
        hsv = (rng.uniform(20, 30), rng.uniform(120, 220), rng.uniform(150, 235))
    else:
        # real_test leaf pixels (2026-12-10): H 37-50, S 90-240, V 50-210
        hsv = (rng.uniform(36, 49), rng.uniform(110, 240), rng.uniform(80, 225))
    return np.array(cv2.cvtColor(np.uint8([[hsv]]), cv2.COLOR_HSV2BGR)[0, 0], float)


def paint_leaf(img, owner, lid, cam, g, rng, light, base_col):
    o2, _ = cam.project(g["outline"])
    poly = np.round(o2).astype(np.int32)
    x0, y0 = np.maximum(poly.min(0) - 3, 0)
    x1, y1 = np.minimum(poly.max(0) + 4, [W, H])
    if x1 <= x0 or y1 <= y0:
        return
    sub = img[y0:y1, x0:x1]
    mask = np.zeros(sub.shape[:2], np.uint8)
    cv2.fillPoly(mask, [poly - [x0, y0]], 255, cv2.LINE_AA)
    view = cam.C - g["center"]
    view /= np.linalg.norm(view)
    n = g["normal"]
    under = n @ view < 0
    shade = 0.6 + 0.5 * abs(n @ light)
    col = base_col * shade
    if under:
        col = col * 0.75 + np.array([150, 170, 150]) * 0.25                 # the underside: paler, greyer
    layer = np.empty_like(sub, dtype=float)
    layer[:] = col
    # gradient along the blade + speckle
    yy, xx = np.mgrid[0:sub.shape[0], 0:sub.shape[1]]
    gdir = rng.normal(size=2)
    gdir /= np.linalg.norm(gdir) + 1e-9
    grad = ((xx - xx.mean()) * gdir[0] + (yy - yy.mean()) * gdir[1]) / max(sub.shape)
    layer *= (1 + rng.uniform(0.1, 0.35) * grad)[..., None]
    layer += rng.normal(0, 4, layer.shape)
    lines = np.zeros(sub.shape[:2], np.uint8)
    mid, _ = cam.project(g["midrib"])
    lw = max(1, int(round(cam.F * 0.007)))   # midrib width in px (design choice; basil_synth_v0 was drawn with it)
    cv2.polylines(lines, [np.round(mid - [x0, y0]).astype(np.int32)], False, 255, lw, cv2.LINE_AA)
    for a, b in g["veins"]:
        ab, _ = cam.project(np.array([a, b]))
        cv2.line(lines, tuple(np.round(ab[0] - [x0, y0]).astype(int)), tuple(np.round(ab[1] - [x0, y0]).astype(int)),
                 160, 1, cv2.LINE_AA)
    layer += (lines[..., None] / 255.0) * rng.uniform(6, 22)   # veins: faint on basil
    if not under and rng.random() < 0.7:                                    # glossy highlight
        hl = np.zeros(sub.shape[:2], np.float32)
        c = (int(rng.uniform(0.2, 0.8) * sub.shape[1]), int(rng.uniform(0.2, 0.8) * sub.shape[0]))
        ax = (max(2, int(sub.shape[1] * rng.uniform(0.08, 0.3))), max(2, int(sub.shape[0] * rng.uniform(0.05, 0.2))))
        cv2.ellipse(hl, c, ax, rng.uniform(0, 180), 0, 360, 1.0, -1)
        hl = cv2.GaussianBlur(hl, (0, 0), max(ax) / 2 + 1)
        layer += hl[..., None] * rng.uniform(40, 110)
    edge = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, np.ones((2, 2), np.uint8))
    layer -= (edge[..., None] / 255.0) * 25
    a = mask[..., None] / 255.0
    sub[:] = np.clip(sub * (1 - a) + layer * a, 0, 255).astype(np.uint8)
    osub = owner[y0:y1, x0:x1]
    osub[mask > 127] = lid


def paint_tube(img, owner, oid, cam, P, radius, col, rng):
    p2, z = cam.project(P)
    for k in range(len(P) - 1):
        wpx = max(1, int(round(2 * radius * cam.F / z[k])))
        a, b = tuple(np.round(p2[k]).astype(int)), tuple(np.round(p2[k + 1]).astype(int))
        shade = col * rng.uniform(0.9, 1.05)
        cv2.line(img, a, b, tuple(float(c) for c in shade), wpx, cv2.LINE_AA)
        cv2.line(owner, a, b, oid, wpx)
        if wpx >= 4:   # a lighter line down one side: a round stem
            cv2.line(img, a, b, tuple(float(min(255, c * 1.25)) for c in shade), max(1, wpx // 4), cv2.LINE_AA)


def paint_pot(img, cam, rng, r_range=(45, 65), h_range=(70, 110)):
    R, Hp = rng.uniform(*r_range), rng.uniform(*h_range)   # a 9-13 cm supermarket pot
    ang = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    top = np.stack([R * np.cos(ang), np.zeros_like(ang), R * np.sin(ang)], 1)
    bot = np.stack([0.8 * R * np.cos(ang), np.full_like(ang, -Hp), 0.8 * R * np.sin(ang)], 1)
    t2, _ = cam.project(top)
    b2, _ = cam.project(bot)
    hull = cv2.convexHull(np.round(np.vstack([t2, b2])).astype(np.int32))
    pot_col = [(30, 30, 30), (40, 80, 170), (90, 90, 90), (200, 200, 200), (50, 60, 40)][rng.integers(5)]
    cv2.fillPoly(img, [hull], tuple(float(c * rng.uniform(0.8, 1.2)) for c in pot_col), cv2.LINE_AA)
    soil = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(soil, [np.round(t2).astype(np.int32)], 255, cv2.LINE_AA)
    tex = np.clip(rng.normal(1, 0.35, img.shape[:2]), 0.3, 1.8)
    soil_col = np.array([25, 35, 50]) * rng.uniform(0.7, 1.4)
    a = (soil / 255.0)[..., None]
    img[:] = np.clip(img * (1 - a) + (soil_col * tex[..., None]) * a, 0, 255).astype(np.uint8)


def paint_rig(img, owner, rng, front):
    """Aluminium profiles, arm-like links, cables; `front` ones also hide what's behind (owner = ARM)."""
    for _ in range(rng.integers(0, 3)):
        w = int(rng.uniform(10, 45))
        if rng.random() < 0.5:
            x = int(rng.uniform(0, W))
            p, q = (x, 0), (x + int(rng.normal(0, 20)), H)
        else:
            y = int(rng.uniform(0, H))
            p, q = (0, y), (W, y + int(rng.normal(0, 20)))
        g = rng.uniform(140, 210)
        cv2.line(img, p, q, (g, g, g + 5), w, cv2.LINE_AA)
        cv2.line(img, p, q, (g * 0.55,) * 3, max(1, w // 6), cv2.LINE_AA)   # the T-slot
        if front:
            cv2.line(owner, p, q, ARM, w)
    for _ in range(rng.integers(0, 3)):
        c = np.array([rng.uniform(0, W), rng.uniform(0, H)])
        ln, wd, ang = rng.uniform(40, 220), rng.uniform(18, 60), rng.uniform(0, 180)
        box = cv2.boxPoints(((float(c[0]), float(c[1])), (float(ln), float(wd)), float(ang))).astype(np.int32)
        col = (rng.uniform(215, 250),) * 3 if rng.random() < 0.6 else (rng.uniform(15, 45),) * 3
        cv2.fillPoly(img, [box], col, cv2.LINE_AA)
        if rng.random() < 0.5:   # a servo on the link
            sb = cv2.boxPoints(((float(c[0]), float(c[1])), (float(wd), float(wd * 1.3)), float(ang))).astype(np.int32)
            cv2.fillPoly(img, [sb], (25, 25, 25), cv2.LINE_AA)
        if front:
            cv2.fillPoly(owner, [box], ARM)
    for _ in range(rng.integers(0, 2)):
        pts = np.cumsum(rng.normal(0, 40, (6, 2)), 0) + [rng.uniform(0, W), rng.uniform(0, H)]
        cv2.polylines(img, [pts.astype(np.int32)], False, (20, 20, 20), int(rng.integers(2, 5)), cv2.LINE_AA)


def paint_green_things(img, rng):
    """Green objects that aren't leaves: cups, balls, tape, boxes."""
    for _ in range(rng.integers(0, 3) if rng.random() < 0.4 else 0):
        col = leaf_colour(rng, False) * rng.uniform(0.8, 1.2)
        c = (int(rng.uniform(0, W)), int(rng.uniform(0, H)))
        if rng.random() < 0.5:
            cv2.circle(img, c, int(rng.uniform(8, 50)), tuple(col.tolist()), -1, cv2.LINE_AA)
        else:
            s = rng.uniform(15, 90, 2)
            box = cv2.boxPoints((c, (float(s[0]), float(s[1])), float(rng.uniform(0, 90)))).astype(np.int32)
            cv2.fillPoly(img, [box], tuple(col.tolist()), cv2.LINE_AA)


class Backgrounds:
    def __init__(self, rng):
        self.paths = []
        for p in sorted(OI.rglob("*.jpg")) if OI.exists() else []:
            im = cv2.imread(str(p), cv2.IMREAD_REDUCED_COLOR_4)
            if im is None:
                continue
            hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
            green = ((hsv[..., 0] > 30) & (hsv[..., 0] < 90) & (hsv[..., 1] > 60) & (hsv[..., 2] > 40)).mean()
            if green < MAX_GREEN:
                self.paths.append(p)
        self.rng = rng

    def get(self):
        rng = self.rng
        if self.paths and rng.random() < 0.5:
            im = cv2.imread(str(self.paths[rng.integers(len(self.paths))]))
            h, w = im.shape[:2]
            s = max(W / w, H / h) * rng.uniform(1.0, 1.8)
            im = cv2.resize(im, (int(w * s) + 1, int(h * s) + 1))
            y, x = rng.integers(0, im.shape[0] - H + 1), rng.integers(0, im.shape[1] - W + 1)
            im = im[y:y + H, x:x + W].copy()
            if rng.random() < 0.7:
                im = cv2.GaussianBlur(im, (0, 0), rng.uniform(1, 7))   # out of focus behind the plant
            return im
        wall = np.array([rng.uniform(60, 240)] * 3) + rng.normal(0, 18, 3)
        im = np.empty((H, W, 3), float)
        im[:] = wall
        im *= np.linspace(rng.uniform(0.7, 1.1), rng.uniform(0.8, 1.2), H)[:, None, None]
        horizon = int(rng.uniform(0.45, 0.9) * H)
        im[horizon:] = np.array([rng.uniform(40, 220)] * 3) + rng.normal(0, 25, 3)   # a table / floor
        im += rng.normal(0, 3, im.shape)
        return np.clip(im, 0, 255).astype(np.uint8)


def distort(img, owner, pts, k1):
    """Barrel distortion of the picture, the owner map and points (n, 2)."""
    cx, cy, s = W / 2, H / 2, max(W, H) / 2
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    xn, yn = (xx - cx) / s, (yy - cy) / s
    f = 1 + k1 * (xn ** 2 + yn ** 2)
    mx, my = (xn * f * s + cx).astype(np.float32), (yn * f * s + cy).astype(np.float32)
    img = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    owner = cv2.remap(owner.astype(np.float32), mx, my, cv2.INTER_NEAREST, borderValue=BG).astype(np.int32)
    q = (pts - [cx, cy]) / s                    # solve q * (1 + k1 |q|^2) = p for each point
    p = q.copy()
    for _ in range(20):
        q = p / (1 + k1 * (q ** 2).sum(1, keepdims=True))
    return img, owner, q * s + [cx, cy]


def photometric(img, rng):
    im = img.astype(np.float32)
    im *= np.array([rng.uniform(0.85, 1.15), rng.uniform(0.9, 1.1), rng.uniform(0.85, 1.15)])   # white balance
    im = 255 * (np.clip(im, 0, 255) / 255) ** rng.uniform(0.7, 1.4)
    im = im * rng.uniform(0.6, 1.3) + rng.uniform(-20, 20)
    if rng.random() < 0.3:
        im = cv2.GaussianBlur(im, (0, 0), rng.uniform(0.5, 2.0))
    if rng.random() < 0.15:   # motion blur
        k = int(rng.integers(3, 9))
        ker = np.zeros((k, k), np.float32)
        ker[k // 2] = 1 / k
        im = cv2.filter2D(im, -1, cv2.warpAffine(ker, cv2.getRotationMatrix2D((k / 2, k / 2), rng.uniform(0, 180), 1),
                                                 (k, k)))
    im += rng.normal(0, rng.uniform(1, 8), im.shape)
    im = np.clip(im, 0, 255).astype(np.uint8)
    ok, enc = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(45, 96))])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


POT_STEM_HSV = ((35, 50), (40, 110), (150, 230))   # pale seedling stems (K7's plant, by eye, unverified)


def scene(rng, bgs, style="v0"):
    img = bgs.get()
    owner = np.full((H, W), BG, np.int32)
    paint_rig(img, owner, rng, front=False)
    paint_green_things(img, rng)
    if rng.random() < P_EMPTY:
        paint_rig(img, owner, rng, front=True)
        return photometric(img, rng), []
    if style == "pot":
        stems, leaves, plant_h = make_plant_pot(rng)
        cam = Cam(rng, plant_h, style)
        paint_pot(img, cam, rng, (60, 85), (100, 150))                   # a 12-17 cm pot (K7's, by eye)
        paint_plant(img, owner, cam, stems, leaves, rng, POT_STEM_HSV)
    else:
        stems, leaves, plant_h = make_plant(rng)
        cam = Cam(rng, plant_h)
        paint_pot(img, cam, rng)
        paint_plant(img, owner, cam, stems, leaves, rng)
    if rng.random() < 0.3:
        paint_rig(img, owner, rng, front=True)

    # keypoints, before distortion
    kp3 = np.array([[g["cut"], g["petiole"][1]] for g in leaves]).reshape(-1, 3)
    kp2, kz = cam.project(kp3)
    if rng.random() < 0.3:
        img, owner, kp2 = distort(img, owner, kp2, rng.uniform(-0.3, -0.05))
    return photometric(img, rng), label_rows(owner, cam, stems, leaves, kp2)


def paint_plant(img, owner, cam, stems, leaves, rng, stem_hsv=((38, 50), (90, 170), (110, 200))):
    """Stems, petioles and blades, back to front, into img; each leaf's pixels into owner (survey/check_survey.py
    paints a plant from the arm's camera poses with it)."""
    light = rng.normal(size=3)
    light[1] = abs(light[1]) + 0.5
    light /= np.linalg.norm(light)
    stem_col = np.array(cv2.cvtColor(np.uint8([[tuple(rng.uniform(*r) for r in stem_hsv)]]),
                                     cv2.COLOR_HSV2BGR)[0, 0], float)
    # paint back to front: stem chunks, petioles and blades, each with its own depth
    items = []
    for s, (pts, rad) in enumerate(stems):
        for k in range(0, len(pts) - 1, 2):
            seg = pts[k:k + 3]
            items.append((cam.project(seg.mean(0))[1][0], "stem", s, seg, rad))
    cols = {}
    for i, g in enumerate(leaves):
        cols[i] = leaf_colour(rng, g["yellow"])
        items.append((cam.project(np.array(g["petiole"]).mean(0))[1][0], "petiole", i, None, None))
        items.append((cam.project(g["center"])[1][0], "blade", i, None, None))
    items.sort(key=lambda t: -t[0])
    for _, kind, i, seg, rad in items:
        if kind == "stem":
            paint_tube(img, owner, -10 - i, cam, seg, rad, stem_col, rng)
        elif kind == "petiole":
            a, b = leaves[i]["petiole"]
            paint_tube(img, owner, i, cam, np.array([a + (b - a) * t for t in np.linspace(0, 1, 4)]),
                       stems[leaves[i]["stem"]][1] * 0.45, cols[i] * 0.85 + stem_col * 0.15, rng)
        else:
            paint_leaf(img, owner, i, cam, leaves[i], rng, light, cols[i])


def label_rows(owner, cam, stems, leaves, kp2, keep_id=False):
    """The exact labels from the owner map. kp2: every leaf's two keypoints in px, (2 x n_leaves, 2).
    keep_id: add the leaf's index as a 4th item of each row (survey/check_survey.py scores the 3D match with it)."""
    rows = []
    for i, g in enumerate(leaves):
        vis = owner == i
        n_vis = int(vis.sum())
        o2, _ = cam.project(g["outline"])
        area = max(cv2.contourArea(np.round(o2).astype(np.float32)), 1.0)
        if n_vis < MIN_VIS_PX or n_vis / area < MIN_VIS_SHARE:
            continue
        ys, xs = np.nonzero(vis)
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        kp = []
        for j in (0, 1):
            x, y = kp2[2 * i + j]
            xi, yi = int(round(x)), int(round(y))
            if not (0 <= xi < W and 0 <= yi < H):
                kp.append((0, 0, 0))
                continue
            o = owner[yi, xi]
            if j == 0:
                # the cut point faces the camera when it's nearer than the stem axis at that node
                axis_pt = g["cut"] - g["horiz"] * stems[g["stem"]][1]
                facing = cam.project(g["cut"])[1][0] < cam.project(axis_pt)[1][0]
                seen = facing and o in (i, -10 - g["stem"])
            else:
                seen = o == i
            kp.append((x, y, 2 if seen else 1))
        if kp[0][2]:
            x0, x1 = min(x0, kp[0][0]), max(x1, kp[0][0])
            y0, y1 = min(y0, kp[0][1]), max(y1, kp[0][1])
        rows.append((1 if g["yellow"] else 0, (x0, y0, x1, y1), kp) + ((i,) if keep_id else ()))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1200, help="training pictures (val gets a fifth of that)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--peek", action="store_true")
    ap.add_argument("--style", choices=("v0", "pot", "mix"), default="v0",
                    help="v0 = basil_synth_v0's plants; pot = a supermarket pot (2026-12-13); mix = POT_SHARE pot")
    ap.add_argument("--out", type=pathlib.Path, default=OUT)
    a = ap.parse_args()

    def style():
        if a.style != "mix":
            return a.style
        return "pot" if rng.random() < POT_SHARE else "v0"

    rng = np.random.default_rng(a.seed)
    bgs = Backgrounds(rng)
    print(f"{len(bgs.paths)} background photos (Open Images, <= {MAX_GREEN:.0%} leaf-green)")
    if a.peek:
        views = []
        for _ in range(4):
            img, rows = scene(rng, bgs, style())
            views.append(np.hstack([img, draw(img.copy(), rows)]))
        sheet = np.vstack(views)
        out = pathlib.Path(os.environ.get("TMPDIR", "/tmp")) / "synth_peek.jpg"
        cv2.imwrite(str(out), sheet)
        print(out)
        return
    for session, n in (("s_synth_a", a.n), ("s_synth_b", max(a.n // 5, 1))):
        for i in range(n):
            img, rows = scene(rng, bgs, style())
            (a.out / "images" / session).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(a.out / "images" / session / f"{i:05d}.jpg"), img)
            write_rows(a.out / "labels" / session / f"{i:05d}.txt", rows)
        print(session, n)


if __name__ == "__main__":
    main()
