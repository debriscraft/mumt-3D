# =============================================================================
#  Mavyn Chown  *  2026
#  3D Air-Combat Engagement Visualizer  (MUM-T battle replay suite)
#  Copyright (c) 2026 Mavyn Chown. All rights reserved.
#  Simulator engine: bvr_sim (JSBSim 6-DoF), GPL-3.0 -- see bvr_sim/LICENSE
# =============================================================================
# -*- coding: utf-8 -*-
"""Paper-style storyboard renderer for BVR engagements.

Target: reproduce the look of Li et al. (Neurocomputing 584:127591, 2024) Figs.
10-13 -- a row of engine-view frames with white callouts ("Beginning", "Shooting",
"Turn to escape", "Hit") and one caption underneath -- not a cinematic render.

What makes it different from render_battle.py (the schematic one):
  * real airframe meshes from bvr_sim/resources/visualization/meshes
    (FixedWing.F-15/F-16/F-18C/F-22.obj, Missile.AIM-120C.obj), flat-shaded with
    a Lambert term and back-face culling, drawn painter-algorithm style;
  * sky gradient with a horizon line, plus a perspective ground grid that fades
    with distance -- the paper frames read as "in the world", not on a board;
  * missile trails as tapered ribbons, red/blue callout text with an outline;
  * output is a single storyboard PNG (5 frames + caption), ready to paste into
    the LaTeX figure environment.

No GPU and no OpenGL: meshes are rasterised with PIL polygons on the CPU, so it
runs in this environment (matplotlib/OpenGL/moderngl are all absent here).

Usage (bvr env):
  C:/ProgramData/anaconda3/envs/bvr/python.exe render_paper_fig.py \
      --config configs/E5_4v4_fivemix.json --seed 7 --steps 600 \
      --out renders/fig_E5_4v4.png
"""
import argparse
import json
import math
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

_HERE = os.path.dirname(os.path.abspath(__file__))
MESH_DIR = os.environ.get("BVR_MESH_DIR") or os.path.join(
    _HERE, "bvr_sim", "bvr_sim", "resources", "visualization", "meshes")
MODEL_MESH = {"F16": "FixedWing.F-16.obj", "F15": "FixedWing.F-15.obj",
              "F18": "FixedWing.F-18C.obj", "F22": "FixedWing.F-22.obj",
              "F4N": "FixedWing.F-15.obj"}   # no F-4 mesh shipped; use F-15 silhouette
MODEL_LEN = {"F16": 15.0, "F15": 19.4, "F18": 17.1, "F22": 18.9, "F4N": 19.2}
MISSILE_MESH = "Missile.AIM-120C.obj"
MISSILE_LEN = 3.66

RED = np.array([0.97, 0.20, 0.24])      # r51: higher saturation for team separation
BLUE = np.array([0.18, 0.55, 1.00])     # r51
MANNED = np.array([0.98, 0.85, 0.12])   # r55: bright yellow-gold, clearly apart from UAV red
SKY_TOP = np.array([24, 44, 74])
SKY_HOR = np.array([176, 196, 212])
GROUND = np.array([104, 116, 126])
WHITE = (255, 255, 255)


def load_cfg(path):
    import commentjson
    return commentjson.load(open(path, encoding="utf-8"))


def build_env(cfg, logdir):
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "envs", "bvr_sim")
    sys.path.insert(0, os.path.abspath(root))
    from bvr_sim.bvr_env import BVR3DEnv
    return BVR3DEnv(cfg, logdir)


def get_font(size, bold=True):
    for p in ((r"C:/Windows/Fonts/msyhbd.ttc" if bold else r"C:/Windows/Fonts/msyh.ttc"),
              r"C:/Windows/Fonts/arialbd.ttf", r"C:/Windows/Fonts/consola.ttf"):
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


# ---------------------------------------------------------------- meshes
class Mesh:
    def __init__(self, path):
        verts, faces = [], []
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.startswith("v "):
                    p = line.split()
                    verts.append((float(p[1]), float(p[2]), float(p[3])))
                elif line.startswith("f "):
                    idx = []
                    for tok in line.split()[1:]:
                        i = int(tok.split("/")[0])
                        idx.append(i - 1 if i > 0 else len(verts) + i)
                    for k in range(1, len(idx) - 1):
                        faces.append((idx[0], idx[k], idx[k + 1]))
        V = np.array(verts, dtype=float)
        F = np.array(faces, dtype=int)
        c = (V.min(0) + V.max(0)) / 2.0
        V = V - c
        span = V.max(0) - V.min(0)
        self.axis = int(np.argmax(span))          # longest axis == fuselage axis
        V = V / (np.linalg.norm(span) + 1e-9)     # scale to unit diagonal
        self.V, self.F = V, F
        self._subdivide(1)      # r51: one midpoint subdivision (tri -> 4)
        self._normals()

    def _subdivide(self, levels=1):
        """Midpoint subdivision: every triangle becomes four, doubling mesh resolution
        so the smooth-shaded hull reads as a curved airframe instead of a coarse one."""
        V, F = self.V, self.F
        for _ in range(levels):
            cache = {}
            verts = [tuple(v) for v in V]

            def mid(i, j):
                key = (i, j) if i < j else (j, i)
                idx = cache.get(key)
                if idx is None:
                    verts.append(tuple(((V[i] + V[j]) * 0.5).tolist()))
                    idx = len(verts) - 1
                    cache[key] = idx
                return idx

            faces = []
            for i0, i1, i2 in F:
                i0, i1, i2 = int(i0), int(i1), int(i2)
                a, b, c = mid(i0, i1), mid(i1, i2), mid(i2, i0)
                faces.extend([(i0, a, c), (i1, b, a), (i2, c, b), (a, b, c)])
            V = np.asarray(verts, dtype=float)
            F = np.asarray(faces, dtype=int)
        self.V, self.F = V, F

    def _normals(self):
        p0, p1, p2 = self.V[self.F[:, 0]], self.V[self.F[:, 1]], self.V[self.F[:, 2]]
        n = np.cross(p1 - p0, p2 - p0)
        n /= (np.linalg.norm(n, axis=1, keepdims=True) + 1e-9)
        self.N = n
        self.C = (p0 + p1 + p2) / 3.0
        vn = np.zeros_like(self.V)
        for k in range(3):
            np.add.at(vn, self.F[:, k], n)
        vn /= (np.linalg.norm(vn, axis=1, keepdims=True) + 1e-9)
        self.VN = vn      # vertex normals -> smooth (Gouraud-like) shading


_cache = {}


def get_mesh(path):
    if path not in _cache:
        _cache[path] = Mesh(path)
    return _cache[path]


def model_basis(mesh, forward, up_hint=np.array([0.0, 0.0, 1.0])):
    """Map a JSBSim/VSP mesh onto the velocity frame.

    All meshes shipped with bvr_sim share one convention, confirmed from their
    silhouettes: fuselage along local Z with the nose at -Z, span along X,
    height along Y (canopy and fin at +Y).  The earlier version guessed
    "longest axis == nose, first remaining axis == up", so the nose pointed
    backwards and the body was rolled 90 deg onto its side.
    """
    F = np.column_stack([np.array([0.0, 0.0, -1.0]),    # forward: towards the nose
                         np.array([1.0, 0.0, 0.0]),     # side: span axis
                         np.array([0.0, 1.0, 0.0])])    # up: canopy / fin side
    # target frame: forward along velocity, up near world up
    f = forward / (np.linalg.norm(forward) + 1e-9)
    s = np.cross(f, up_hint)
    if np.linalg.norm(s) < 1e-6:
        s = np.array([1.0, 0.0, 0.0])
    s /= np.linalg.norm(s)
    u = np.cross(s, f)
    T = np.column_stack([f, s, u])
    return T @ F.T


# ---------------------------------------------------------------- capture
def capture(env, steps):
    snaps = []
    for step in range(steps):
        obs, rew, done, info = env.step({})
        agents = {}
        for uid, a in env.agents.items():
            roll = 0.0
            if hasattr(a, "get_roll"):
                try:
                    roll = float(a.get_roll())
                except Exception:
                    roll = 0.0
            agents[uid] = dict(model=a.aircraft_model, color=str(getattr(a, "color", "")),
                               pos=np.array(a.position, float), vel=np.array(a.velocity, float),
                               alive=bool(a.is_alive), bloods=float(getattr(a, "bloods", 0.0)),
                               left=int(getattr(a, "num_left_missiles", 0)), roll=roll)
        missiles = {}
        for muid, m in getattr(env, "missiles", {}).items():
            missiles[muid] = dict(pos=np.array(m.position, float),
                                  vel=np.array(m.velocity, float),
                                  target=getattr(getattr(m, "target", None), "uid", None))
        snaps.append(dict(t=(step + 1) * float(getattr(env, "dt", 0.4)), step=step + 1,
                          agents=agents, missiles=missiles,
                          done=bool(info.get("episode_done", False))))
        if snaps[-1]["done"]:
            break
    return snaps


# ---------------------------------------------------------------- camera
class Cam:
    def __init__(self, eye, target, w, h, fov=55.0):
        self.eye = np.asarray(eye, float)
        f = np.asarray(target, float) - self.eye
        f /= (np.linalg.norm(f) + 1e-9)
        up = np.array([0.0, 0.0, 1.0])
        s = np.cross(f, up)
        s /= (np.linalg.norm(s) + 1e-9)
        u = np.cross(s, f)
        self.M = np.vstack([s, u, f])
        self.f = (w / 2.0) / math.tan(math.radians(fov) / 2.0)
        self.cx, self.cy = w / 2.0, h / 2.0
        self.w, self.h = w, h

    def project(self, p):
        q = self.M @ (np.asarray(p, float) - self.eye)
        d = float(q[2])
        if d <= 50.0:
            return None
        return (self.cx + self.f * q[0] / d, self.cy - self.f * q[1] / d, d)


def make_cam(snap, w, h):
    """Reference-figure framing.

    Geometry worked out explicitly instead of guessing: the camera sits 12 km
    behind/above the flight centroid at 40 deg elevation, looking down 49 deg at
    a point 3 km below the centroid. With a 50 deg vertical FOV both the ground
    grid (centre of frame) and the aircraft (about 9 deg above centre) stay in
    view, which is what makes the paper frames readable.
    """
    pts = np.array([a["pos"] for a in snap["agents"].values()])
    center = pts.mean(0)
    az = math.radians(200.0)
    el = math.radians(40.0)
    dirv = np.array([math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)])
    eye = center + dirv * 12000.0
    target = center + np.array([0.0, 0.0, -3000.0])
    return Cam(eye, target, w, h, fov=50.0), center


# ---------------------------------------------------------------- painting
def sky_image(w, h, horizon_y):
    top = np.array([18, 34, 62], float)
    mid = np.array([92, 126, 158], float)
    hor = np.array([196, 210, 220], float)
    col = np.zeros((h, w, 3), np.uint8)
    for y in range(h):
        if y < horizon_y:
            t = y / max(horizon_y, 1)
            c = top + (mid - top) * t if t < 0.6 else mid + (hor - mid) * ((t - 0.6) / 0.4)
        else:
            t = (y - horizon_y) / max(h - horizon_y, 1)
            c = np.array([150, 160, 172], float) * (1 - 0.22 * t) + np.array([104, 116, 130], float) * (0.22 * t)
        col[y, :, :] = np.clip(c, 0, 255)
    return Image.fromarray(col)


def draw_ground_grid(img, cam, center, half_km=25, step_km=5):
    """Perspective grid on z=0, drawn opaque so it always shows on the ground."""
    d = ImageDraw.Draw(img)
    for k in range(-half_km, half_km + 1, step_km):
        f = max(0.0, 1.0 - abs(k) / float(half_km))
        col = (int(168 + 70 * f), int(176 + 66 * f), int(186 + 56 * f))
        for a, b in ((np.array([k * 1e3, -half_km * 1e3, 0.0]), np.array([k * 1e3, half_km * 1e3, 0.0])),
                     (np.array([-half_km * 1e3, k * 1e3, 0.0]), np.array([half_km * 1e3, k * 1e3, 0.0]))):
            p1 = cam.project(center + a)
            p2 = cam.project(center + b)
            if p1 and p2:
                d.line([p1[:2], p2[:2]], fill=col, width=1)
    return img


def shade(base, normal_world, light=np.array([0.35, -0.45, 0.82]), amb=0.30):
    lam = max(0.0, float(np.dot(normal_world, light)))
    spec = lam ** 8                      # r51: specular rim -> body form reads at small size
    k = amb + 0.82 * lam               # r55: amb is raised for the manned node
    return tuple(int(255 * min(1.0, c * k + 0.30 * spec)) for c in base)


def _hull(points):
    """Andrew monotone chain; used for the silhouette outline."""
    pts = sorted(set(points))
    if len(pts) <= 2:
        return pts

    def half(seq):
        out = []
        for p in seq:
            while len(out) >= 2:
                (x1, y1), (x2, y2) = out[-2], out[-1]
                if (x2 - x1) * (p[1] - y1) - (y2 - y1) * (p[0] - x1) <= 0:
                    out.pop()
                else:
                    break
            out.append(p)
        return out

    return half(pts)[:-1] + half(pts[::-1])[:-1]


def draw_mesh(d, cam, mesh, pos, forward, scale_len, base_rgb, up_hint=None, cull=True, amb=None):
    """Draw one rigid body with painter's algorithm (faces sorted far -> near).

    r51: shading uses interpolated vertex normals (smooth), and the visible hull
    gets a 1-px dark silhouette so the airframe outline stays crisp on screen.
    """
    if up_hint is None:
        up_hint = np.array([0.0, 0.0, 1.0])
    R = model_basis(mesh, forward, up_hint)
    Vw = (mesh.V @ R.T) * scale_len + pos
    Cw = (mesh.C @ R.T) * scale_len + pos
    Nw = mesh.N @ R.T
    VNw = mesh.VN @ R.T
    proj = np.array([cam.project(v) or (np.nan, np.nan, np.nan) for v in Vw])
    if np.isnan(proj[:, 0]).any():
        return
    order = np.argsort(-np.linalg.norm(Cw - cam.eye, axis=1))
    tris = []
    vis = []
    for fi in order:
        i0, i1, i2 = mesh.F[fi]
        if cull and float(np.dot(Nw[fi], cam.eye - Cw[fi])) <= 0:
            continue
        pts = [(proj[i0][0], proj[i0][1]), (proj[i1][0], proj[i1][1]), (proj[i2][0], proj[i2][1])]
        if max(p[0] for p in pts) < -50 or min(p[0] for p in pts) > cam.w + 50:
            continue
        n = VNw[i0] + VNw[i1] + VNw[i2]
        n /= (float(np.linalg.norm(n)) + 1e-9)
        tris.append((pts, shade(base_rgb, n, amb=0.30 if amb is None else amb)))
        vis.extend(pts)
    for pts, col in tris:
        d.polygon(pts, fill=col)


def team_glow(img, cam, pos, color_rgb, radius_px):
    """r51: soft team-coloured halo behind an aircraft so red/blue stays readable
    even when the body is only a few pixels across."""
    p = cam.project(pos)
    if not p:
        return img
    r = max(9.0, float(radius_px))
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    for k, a in ((1.00, 40), (0.70, 62), (0.44, 88)):
        rr = r * k
        od.ellipse([p[0] - rr, p[1] - rr, p[0] + rr, p[1] + rr],
                   fill=tuple(int(255 * c) for c in color_rgb) + (a,))
    out = Image.alpha_composite(img.convert("RGBA"), ov)
    return out.convert(img.mode)


def draw_trail(d, cam, pts, color, width=2):
    if len(pts) < 2:
        return
    for i in range(1, len(pts)):
        p1, p2 = cam.project(pts[i - 1]), cam.project(pts[i])
        if p1 and p2:
            a = i / float(len(pts))
            c = tuple(int(v * (0.25 + 0.75 * a)) for v in color)
            d.line([p1[:2], p2[:2]], fill=c, width=width)


def callout(d, text, xy, font, size_px=30):
    x, y = xy
    for dx in (-2, -1, 0, 1, 2):
        for dy in (-2, -1, 0, 1, 2):
            d.text((x + dx, y + dy), text, font=font, fill=(12, 16, 22))
    d.text((x, y), text, font=font, fill=WHITE)


# ---------------------------------------------------------------- frame
def render_frame(snap, w, h, label, trails, font_big, font_small):
    cam, center = make_cam(snap, w, h)
    horizon_y = int(h * 0.42)
    img = sky_image(w, h, horizon_y).convert("RGBA")
    img = draw_ground_grid(img, cam, center)
    d = ImageDraw.Draw(img)

    items = []
    for uid, a in snap["agents"].items():
        items.append((float(np.linalg.norm(a["pos"] - cam.eye)), "a", uid, a))
    for muid, m in snap["missiles"].items():
        items.append((float(np.linalg.norm(m["pos"] - cam.eye)), "m", muid, m))
    items.sort(key=lambda z: -z[0])   # far -> near

    for _, kind, key, obj in items:
        if kind == "a":
            mesh = get_mesh(os.path.join(MESH_DIR, MODEL_MESH.get(obj["model"], "FixedWing.F-16.obj")))
            base = RED if obj["color"].lower().startswith("r") else BLUE
            if not obj["alive"]:
                base = np.array([0.45, 0.45, 0.45])
            draw_mesh(d, cam, mesh, obj["pos"], obj["vel"], 40.0 * MODEL_LEN.get(obj["model"], 15.0), base)
            p = cam.project(obj["pos"])
            if p and p[2] < 40000:
                d.text((p[0] + 10, p[1] - 26), key, font=font_small, fill=(235, 240, 245))
        else:
            mesh = get_mesh(os.path.join(MESH_DIR, MISSILE_MESH))
            base = np.array([0.95, 0.86, 0.55])
            draw_mesh(d, cam, mesh, obj["pos"], obj["vel"], 12.0 * MISSILE_LEN, base)
            draw_trail(d, cam, trails.get(key, []), (255, 150, 90), width=3)

    callout(d, label, (28, h - 78), font_big)
    return img.convert("RGB")


# ---------------------------------------------------------------- main
def pick_moments(snaps):
    """Choose five representative steps: start, first shot, defence, kill, late."""
    first_shot = next((i for i, s in enumerate(snaps) if s["missiles"]), len(snaps) // 3)
    first_kill = None
    prev = {u: a["alive"] for u, a in snaps[0]["agents"].items()}
    for i, s in enumerate(snaps):
        for u, a in s["agents"].items():
            if prev.get(u, True) and not a["alive"]:
                first_kill = i
                break
        prev = {u: a["alive"] for u, a in s["agents"].items()}
        if first_kill is not None:
            break
    idx = [0,
           max(0, first_shot - 2),
           min(len(snaps) - 1, first_shot + 12),
           first_kill if first_kill is not None else int(len(snaps) * 0.75),
           len(snaps) - 1]
    labels = ["Beginning", "Missile launch", "Defensive turn", "Hit", "Disengagement"]
    return list(zip(idx, labels))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--out", required=True)
    ap.add_argument("--framew", type=int, default=768)
    ap.add_argument("--frameh", type=int, default=432)
    a = ap.parse_args()

    cfg = load_cfg(a.config)
    outdir = os.path.dirname(os.path.abspath(a.out))
    os.makedirs(outdir, exist_ok=True)
    logdir = os.path.join(outdir, "_logs")
    os.makedirs(logdir, exist_ok=True)

    env = build_env(cfg, logdir)
    env.reset(seed=a.seed)
    print("capturing ...", flush=True)
    snaps = capture(env, a.steps)
    env.close()
    print("captured %d steps" % len(snaps), flush=True)

    trails = {}
    for s in snaps:
        for muid, m in s["missiles"].items():
            trails.setdefault(muid, []).append(m["pos"])
            trails[muid] = trails[muid][-30:]

    font_big, font_small = get_font(40), get_font(17)
    moments = pick_moments(snaps)
    frames = []
    for i, (idx, label) in enumerate(moments):
        img = render_frame(snaps[idx], a.framew, a.frameh, label, trails, font_big, font_small)
        single = "%s_p%d.png" % (os.path.splitext(a.out)[0], i + 1)
        img.save(single)
        frames.append(img)
        print("  frame %d -> step %d (t=%.1fs) '%s'" % (i + 1, snaps[idx]["step"], snaps[idx]["t"], label))

    # storyboard: 5 frames in one row + caption
    cols = len(frames)
    gap = 8
    cap_h = 64
    W = cols * a.framew + (cols - 1) * gap
    H = a.frameh + cap_h
    board = Image.new("RGB", (W, H), (255, 255, 255))
    for i, img in enumerate(frames):
        board.paste(img, (i * (a.framew + gap), 0))
        d = ImageDraw.Draw(board)
        d.text((i * (a.framew + gap) + 10, 8), "(%s)" % "abcde"[i], font=get_font(26), fill=(20, 24, 30))
    d = ImageDraw.Draw(board)
    cap = ("Fig. X. %s. Frames at t = %s s; airframes: %s."
           % (os.path.basename(a.config),
              ", ".join("%.0f" % snaps[i]["t"] for i, _ in moments),
              ", ".join("%s=%s" % (u, v["model"]) for u, v in sorted(snaps[0]["agents"].items()))))
    d.text((10, a.frameh + 14), cap, font=get_font(20, bold=False), fill=(30, 34, 40))
    board.save(a.out)
    print("storyboard:", os.path.abspath(a.out), board.size)


if __name__ == "__main__":
    main()