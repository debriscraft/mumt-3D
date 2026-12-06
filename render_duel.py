# =============================================================================
#  Mavyn Chown  *  2026
#  3D Air-Combat Engagement Visualizer  (MUM-T battle replay suite)
#  Copyright (c) 2026 Mavyn Chown. All rights reserved.
#  Simulator engine: bvr_sim (JSBSim 6-DoF), GPL-3.0 -- see bvr_sim/LICENSE
# =============================================================================
# -*- coding: utf-8 -*-
"""Dual-panel duel renderer.

Right-hand panel: top-down tactical plot (range rings, headings, missile track).
Left panel: side-on 3D view that always frames both aircraft, so closing speed,
turn rate and aspect are visible instead of two far-apart dots.

Adds what the 5-still storyboard could not show:
  * continuous motion of both aircraft in one frame (side-on camera on the LOS);
  * launch flash, missile body, dashed seeker line, hit fireball;
  * closure rate, aspect angle, phase label, timestamped event log;
  * freeze + result banner after the kill.

Usage (bvr env):
  C:/ProgramData/anaconda3/envs/bvr/python.exe render_duel.py \
      --config configs/fig_1v1.json --seed 22 --steps 197 \
      --out renders/duel_1v1_tactical.mp4 --subframes 2
"""
import argparse
import math
import os
import shutil
import subprocess
import sys
import time

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import render_paper_fig as R  # noqa: E402

MAIN_W, MAIN_H = 900, 660
PANEL_X = MAIN_W
PANEL_W = 380
W, H = MAIN_W + PANEL_W, 720
TRAIL_KEEP = 200
AIRCRAFT_SCALE = 40.0        # r51: exaggerated body so subdivided airframe detail reads
MISSILE_SCALE = 30.0
FOOTER_H = 60
BANK_MAX = math.radians(48)   # cap on drawn roll; avoids reading as inverted flight


# ------------------------------------------------------------------ helpers
def blend(img, box, drawer):
    """Draw translucent content on a local RGBA overlay and composite back."""
    x0, y0, x1, y1 = [int(v) for v in box]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(img.size[0], x1), min(img.size[1], y1)
    if x1 <= x0 or y1 <= y0:
        return img
    ov = Image.new("RGBA", (x1 - x0, y1 - y0), (0, 0, 0, 0))
    drawer(ImageDraw.Draw(ov), x0, y0)
    base = img.convert("RGBA")
    base.paste(Image.alpha_composite(base.crop((x0, y0, x1, y1)), ov), (x0, y0))
    return base.convert("RGB")


def panel(d, x0, y0, x1, y1, fill=(14, 19, 27), edge=(52, 66, 84)):
    d.rectangle([x0, y0, x1 - 1, y1 - 1], fill=fill, outline=edge)


def dashed(d, p1, p2, fill, dash=10, gap=8, width=1):
    if not p1 or not p2:
        return
    x1, y1 = p1[:2]
    x2, y2 = p2[:2]
    L = math.hypot(x2 - x1, y2 - y1)
    if L < 1:
        return
    n = int(L / (dash + gap)) + 1
    for i in range(n):
        a = i * (dash + gap) / L
        b = min(1.0, (i * (dash + gap) + dash) / L)
        d.line([(x1 + (x2 - x1) * a, y1 + (y2 - y1) * a),
                (x1 + (x2 - x1) * b, y1 + (y2 - y1) * b)], fill=fill, width=width)


def trail3d(d, cam, pts, color, width=2, keep_fade=True, floor=0.20):
    if len(pts) < 2:
        return
    n = len(pts)
    for i in range(1, n):
        p1, p2 = cam.project(pts[i - 1]), cam.project(pts[i])
        if not p1 or not p2:
            continue
        a = i / float(n)
        c = tuple(int(v * (floor + (1.0 - floor) * a)) for v in color)
        d.line([p1[:2], p2[:2]], fill=c, width=width)


def banking_up(vel, bank):
    """World-up vector tilted about the velocity axis by `bank` radians.

    Passing this as up_hint rolls the body so a turn shows bank instead of a
    flat skid; the sign is chosen from the turn acceleration in Duel.update.
    """
    up = np.array([0.0, 0.0, 1.0])
    if abs(bank) < 1e-3:
        return up
    k = vel / (np.linalg.norm(vel) + 1e-9)
    return (up * math.cos(bank)
            + np.cross(k, up) * math.sin(bank)
            + k * float(np.dot(k, up)) * (1.0 - math.cos(bank)))


def side_cam(pa, pb, w, h, fov=50.0, up_frac=0.34, margin=95):
    """Camera placed perpendicular to the LOS, so the pair spans the screen."""
    mid = (pa + pb) / 2.0
    los = pb - pa
    L = float(np.linalg.norm(los))
    L = max(L, 350.0)
    los = los / L
    side = np.cross(np.array([0.0, 0.0, 1.0]), los)
    if np.linalg.norm(side) < 1e-6:
        side = np.array([1.0, 0.0, 0.0])
    side = side / np.linalg.norm(side)
    cam = None
    for k in (2.05, 2.4, 2.9, 3.6, 4.6, 6.0):
        dist = max(900.0, L * k * 0.5)
        eye = mid + side * dist + np.array([0.0, 0.0, dist * up_frac])
        cam = R.Cam(eye, mid, w, h, fov=fov)
        ok = True
        for p in (pa, pb, mid):
            pr = cam.project(p)
            if pr is None or not (margin * 0.6 < pr[0] < w - margin * 0.6) \
                    or not (margin * 0.7 < pr[1] < h - margin * 1.4):
                ok = False
                break
        if ok:
            break
    return cam, side


def ground_grid_clipped(img, cam, center, horizon_y, half_km=30, step_km=5):
    """Perspective grid on z=0 with segments clipped at the horizon."""
    d = ImageDraw.Draw(img)

    def clip(p1, p2):
        if p1[1] < horizon_y and p2[1] < horizon_y:
            return None
        if p1[1] < horizon_y < p2[1]:
            t = (horizon_y - p1[1]) / (p2[1] - p1[1])
            p1 = (p1[0] + (p2[0] - p1[0]) * t, horizon_y)
        elif p2[1] < horizon_y < p1[1]:
            t = (horizon_y - p2[1]) / (p1[1] - p2[1])
            p2 = (p2[0] + (p1[0] - p2[0]) * t, horizon_y)
        return p1, p2

    for k in range(-half_km, half_km + 1, step_km):
        f = max(0.0, 1.0 - abs(k) / float(half_km))
        col = (int(178 + 60 * f), int(186 + 58 * f), int(196 + 50 * f))
        for a, b in ((np.array([k * 1e3, -half_km * 1e3, 0.0]), np.array([k * 1e3, half_km * 1e3, 0.0])),
                     (np.array([-half_km * 1e3, k * 1e3, 0.0]), np.array([half_km * 1e3, k * 1e3, 0.0]))):
            p1 = cam.project(center + a)
            p2 = cam.project(center + b)
            if not p1 or not p2:
                continue
            seg = clip(p1, p2)
            if seg:
                d.line([seg[0][:2], seg[1][:2]], fill=col, width=1)
    return img


# ------------------------------------------------------------ tactical plot
def plot_rect(d, rect, snaps_pos, missiles, t, fonts):
    x0, y0, x1, y1 = rect
    fb, fs, fss = fonts
    panel(d, x0, y0, x1, y1)
    d.text((x0 + 8, y0 + 5), "TACTICAL PLOT  top-down, N up", font=fss, fill=(120, 190, 235))
    ax0, ay0, ax1, ay1 = x0 + 6, y0 + 22, x1 - 6, y1 - 6
    cx, cy = (ax0 + ax1) / 2.0, (ay0 + ay1) / 2.0

    pts = [a["pos"] for a in snaps_pos["agents"].values()]
    pts += [m["pos"] for m in missiles.values()]
    if not pts:
        return
    P = np.array(pts)
    north, west = P[:, 0], P[:, 1]
    cN, cW = float(north.mean()), float(west.mean())
    span = max(float(north.max() - north.min()), float(west.max() - west.min()), 1400.0) * 0.62 + 1800.0
    k = min((ax1 - ax0), (ay1 - ay0)) / 2.0 / span
    k = min(k, 0.09)          # 90 px per km max
    k = max(k, 0.006)

    def to_px(p):
        return cx - k * (p[1] - cW), cy - k * (p[0] - cN)

    # grid every 2 km
    step = 2000.0
    gx = np.arange(-20, 21) * step
    for gv in gx:
        p1 = to_px(np.array([cN + gv, cW - 12e3, 0]))
        p2 = to_px(np.array([cN + gv, cW + 12e3, 0]))
        if p1[1] < ay0 or p1[1] > ay1:
            continue
        d.line([p1, p2], fill=(34, 46, 60), width=1)
        d.line([to_px(np.array([cN - 12e3, cW + gv, 0])), to_px(np.array([cN + 12e3, cW + gv, 0]))],
               fill=(34, 46, 60), width=1)

    # trails
    for uid, hist in snaps_pos["hist"].items():
        ag = snaps_pos["agents"].get(uid)
        if ag is not None and ag.get("role") == "manned":
            col = (255, 226, 110)
        else:
            col = (230, 90, 90) if (ag and ag["color"].lower().startswith("r")) else (110, 165, 255)
        if ag and not ag["alive"]:
            col = (120, 120, 120)
        if len(hist) < 2:
            continue
        pts_px = [to_px(p) for p in hist]
        for i in range(1, len(pts_px)):
            a = i / float(len(pts_px))
            c = tuple(int(v * (0.18 + 0.82 * a)) for v in col)
            d.line([pts_px[i - 1], pts_px[i]], fill=c, width=2)

    # range rings around the first aircraft (red)
    reds = [(u, a) for u, a in snaps_pos["agents"].items() if a["color"].lower().startswith("r")]
    if reds:
        ru, ra = reds[0]
        rc = to_px(ra["pos"])
        for ring_km, lab in ((5, "5"), (10, "10"), (20, "20")):
            rp = ring_km * 1000.0 * k
            if rp < 8 or rp > (ax1 - ax0) * 1.2:
                continue
            d.ellipse([rc[0] - rp, rc[1] - rp, rc[0] + rp, rc[1] + rp],
                      outline=(56, 78, 96), width=1)
            d.text((rc[0] + rp + 2, rc[1] - 8), lab, font=fss, fill=(96, 120, 140))

    # aircraft triangles with heading
    for uid, ag in snaps_pos["agents"].items():
        is_red = ag["color"].lower().startswith("r")
        if ag.get("role") == "manned":
            col = (255, 226, 110)
        elif is_red:
            col = (255, 92, 92)
        else:
            col = (96, 160, 255)
        if not ag["alive"]:
            col = (110, 110, 110)
        p = to_px(ag["pos"])
        v = ag["vel"]
        ang = math.atan2(-v[0], -v[1]) if np.linalg.norm(v) > 1e-6 else 0.0
        size = 11
        tip = (p[0] + size * math.cos(ang), p[1] + size * math.sin(ang))
        l = (p[0] + size * 0.72 * math.cos(ang + 2.5), p[1] + size * 0.72 * math.sin(ang + 2.5))
        r = (p[0] + size * 0.72 * math.cos(ang - 2.5), p[1] + size * 0.72 * math.sin(ang - 2.5))
        back = (p[0] + size * 0.35 * math.cos(ang), p[1] + size * 0.35 * math.sin(ang))
        d.polygon([tip, l, back, r], fill=col, outline=(16, 22, 30))
        d.text((p[0] + 12, p[1] - 16), uid, font=fs, fill=col)

    # missiles
    for mu, m in missiles.items():
        p = to_px(m["pos"])
        d.ellipse([p[0] - 4, p[1] - 4, p[0] + 4, p[1] + 4], fill=(255, 214, 92),
                  outline=(255, 240, 190))
        tgt = m.get("target")
        if tgt and tgt in snaps_pos["agents"]:
            dashed(d, p, to_px(snaps_pos["agents"][tgt]["pos"]), (255, 170, 90), dash=5, gap=5)

    # LOS line with range
    if len(snaps_pos["agents"]) >= 2:
        arr = list(snaps_pos["agents"].values())
        p1, p2 = to_px(arr[0]["pos"]), to_px(arr[1]["pos"])
        d.line([p1, p2], fill=(120, 140, 160), width=1)
        rng = np.linalg.norm(arr[0]["pos"] - arr[1]["pos"]) / 1000.0
        d.text(((p1[0] + p2[0]) / 2 - 14, (p1[1] + p2[1]) / 2 - 14), "%.1f km" % rng,
               font=fs, fill=(220, 226, 236))

    d.text((ax1 - 40, ay1 - 14), "N", font=fb, fill=(140, 160, 180))


# --------------------------------------------------------------- 3D overlay
def draw_explosion(img, cam, pos, age, radius_px=26):
    p = cam.project(pos)
    if not p or age < 0 or age > 2.4:
        return img
    x, y = p[0], p[1]
    s = 1.0 + 3.2 * min(age, 2.4)          # grows
    fade = max(0.0, 1.0 - age / 2.4)

    def paint(od, ox, oy):
        cxp, cyp = x - ox, y - oy
        for frac, col in ((1.0, (255, 120, 40)), (0.72, (255, 196, 90)),
                          (0.45, (255, 246, 200)), (0.22, (255, 255, 255))):
            r = radius_px * s * frac
            a = int(210 * fade * (0.55 + 0.45 * frac))
            od.ellipse([cxp - r, cyp - r, cxp + r, cyp + r], fill=col + (a,))
        # debris specks
        for i in range(7):
            ang = i * 0.9 + age
            rr = radius_px * s * 1.25
            px = cxp + rr * math.cos(ang)
            py = cyp + rr * math.sin(ang)
            od.ellipse([px - 2, py - 2, px + 2, py + 2], fill=(255, 220, 160, int(160 * fade)))

    return blend(img, (x - radius_px * s * 2.4, y - radius_px * s * 2.4,
                       x + radius_px * s * 2.4, y + radius_px * s * 2.4), paint)


# ------------------------------------------------------------------- state
class Duel:
    def __init__(self, snaps, fonts):
        self.snaps = snaps
        self.fb, self.fs, self.fss = fonts
        self.hist = {u: [] for u in snaps[0]["agents"]}
        self.mtrail = {}
        self.events = []
        self.death_t = {}
        self.launch_t = {}
        self.seen_m = set()
        self.prev_alive = {u: ag["alive"] for u, ag in snaps[0]["agents"].items()}
        self.prev_rng = None
        self.closure = 0.0
        self.banner = None
        self.prev_vel = {}
        self.bank = {}
        # r53: human-state tracker for the manned command node. Fatigue follows
        # mcg.py FatigueModel (w0=0.2, w1=0.1, alpha=0.05, beta=0.02, kappa=0.15);
        # kappa is an UNCALIBRATED placeholder -> the panel says "simulated".
        self.phi = 0.0
        self.dphi = 0.0
        self.t_prev = 0.0
        self.hstate = None
        self.gbias = None      # r56: option-logit bias produced by the fatigue gate

    def update(self, snap, freeze=False):
        dt = max(0.0, min(2.0, float(snap["t"]) - self.t_prev))
        self.t_prev = float(snap["t"])
        if not freeze:
            n_uav = sum(1 for a in snap["agents"].values()
                        if str(a.get("role", "")) == "uav" and a["alive"])
            n_enemy = sum(1 for a in snap["agents"].values()
                          if str(a["color"]).lower().startswith("b") and a["alive"])
            n_inc = len(snap["missiles"])
            # supervision load: tracks to hold + threat pressure, capped so a
            # three-minute engagement does not saturate the fatigue state
            n_eff = min(8.0, n_uav + 1.0 * n_enemy + 0.5 * n_inc)
            # alpha reduced vs mcg.py so phi rises over minutes, not seconds
            w0, w1, al, be, kap = 0.2, 0.1, 0.012, 0.02, 0.15
            W = w0 + w1 * n_eff
            if snap.get("phi") is not None:
                # r56: phi is produced by the policy-side FatigueTracker, so the
                # panel shows exactly the state that fed the option gate
                self.phi = float(snap["phi"])
                self.dphi = float((snap.get("hstate") or {}).get("dphi", 0.0))
                self.gbias = snap.get("gbias")
            else:
                self.phi += dt * (al * W - be * self.phi)
                self.phi = min(max(self.phi, 0.0), 1.6)
                self.dphi = al * W - be * self.phi
            perclos = min(1.0, 0.15 + 0.60 * self.phi)
            kss = 1.0 + 8.0 * min(1.0, self.phi)
            gq = 1.0 / (1.0 + kap * self.phi)
            stat = "NORMAL" if self.phi < 0.35 else ("WATCH" if self.phi < 0.65 else "FATIGUED")
            self.hstate = dict(phi=self.phi, perclos=perclos, kss=kss, W=W, g=gq,
                               status=stat, n_uav=n_uav, n_enemy=n_enemy, n_inc=n_inc)
        for u, ag in snap["agents"].items():
            self.hist.setdefault(u, []).append(ag["pos"])
            self.hist[u] = self.hist[u][-TRAIL_KEEP:]
            pv = self.prev_vel.get(u)
            if pv is not None and not freeze:
                acc = (ag["vel"] - pv) / 0.4
                f = ag["vel"] / (np.linalg.norm(ag["vel"]) + 1e-9)
                ah = acc - float(np.dot(acc, f)) * f          # drop speed change
                m = float(np.linalg.norm(ah))
                roll = float(ag.get("roll", 0.0))
                if abs(roll) > 1e-3:
                    # bank taken straight from JSBSim's roll, capped so a
                    # sustained knife-edge turn is not drawn as inverted flight
                    target = max(-BANK_MAX, min(BANK_MAX, roll))
                elif m > 0.4:
                    mag = min(BANK_MAX, math.atan2(m, 9.81))
                    # no roll available: lean towards the centripetal acceleration
                    cand = [(float(np.dot(banking_up(ag["vel"], s * mag), ah)), s * mag)
                            for s in (1.0, -1.0)]
                    cand.sort()
                    target = cand[-1][1]
                else:
                    target = self.bank.get(u, 0.0)
                self.bank[u] = 0.72 * self.bank.get(u, 0.0) + 0.28 * target
            self.prev_vel[u] = ag["vel"]
            if self.prev_alive.get(u, True) and not ag["alive"]:
                self.death_t[u] = snap["t"]
                self.events.append((snap["t"], "%s shot down" % u))
                self.banner = "%s SHOT DOWN" % u
            self.prev_alive[u] = ag["alive"]
        if not freeze:
            for mu, m in snap["missiles"].items():
                self.mtrail.setdefault(mu, []).append(m["pos"])
                self.mtrail[mu] = self.mtrail[mu][-40:]
                if mu not in self.seen_m:
                    self.seen_m.add(mu)
                    tgt = m.get("target") or "?"
                    self.events.append((snap["t"], "AIM-120 launch -> %s" % tgt))
                    self.launch_t[mu] = snap["t"]
        arr = list(snap["agents"].values())
        if len(arr) == 2:
            rng = float(np.linalg.norm(arr[0]["pos"] - arr[1]["pos"]))
            if self.prev_rng is not None and not freeze:
                inst = (self.prev_rng - rng) / 0.4
                self.closure = 0.7 * self.closure + 0.3 * inst
            self.prev_rng = rng

    # ---------------------------------------------------------------- frame
    def render(self, snap, t_now, hold=0.0):
        img = R.sky_image(MAIN_W, MAIN_H, int(MAIN_H * 0.40)).convert("RGB")
        arr = list(snap["agents"].values())
        if len(arr) >= 2:
            # r52: frame the two FARTHEST-apart aircraft so multi-aircraft scenes
            # (manned + wingmen vs enemy) are neither cropped nor over-zoomed
            pa, pb, best = arr[0], arr[1], -1.0
            for i in range(len(arr)):
                for j in range(i + 1, len(arr)):
                    dd = float(np.linalg.norm(arr[i]["pos"] - arr[j]["pos"]))
                    if dd > best:
                        best, pa, pb = dd, arr[i], arr[j]
            cam, side = side_cam(pa["pos"], pb["pos"], MAIN_W, MAIN_H)
            center = (pa["pos"] + pb["pos"]) / 2.0
        else:
            cam, center = R.make_cam(snap, MAIN_W, MAIN_H)
        img = ground_grid_clipped(img, cam, np.array([center[0], center[1], 0.0]),
                                  int(MAIN_H * 0.40), half_km=30, step_km=5)

        # r51: team-coloured halo behind each aircraft (before trails/bodies) so the
        # red/blue side stays identifiable even when the body is a few pixels wide
        for u, ag in snap["agents"].items():
            spd = float(np.linalg.norm(ag["vel"])) + 1e-9
            fwd = ag["vel"] / spd
            sv = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
            sv /= (float(np.linalg.norm(sv)) + 1e-9)
            blen = AIRCRAFT_SCALE * R.MODEL_LEN.get(ag["model"], 15.0)
            p1 = cam.project(ag["pos"])
            p2 = cam.project(ag["pos"] + sv * blen * 0.5)
            px = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1])) if (p1 and p2) else 6.0
            if ag.get("role") == "manned":
                col = (1.00, 0.86, 0.18)
            elif ag["color"].lower().startswith("r"):
                col = (0.97, 0.22, 0.26)
            else:
                col = (0.20, 0.55, 1.0)
            if not ag["alive"]:
                col = (0.45, 0.45, 0.48)
            img = R.team_glow(img, cam, ag["pos"], col, min(max(10.0, 1.5 * px), 36.0))
        d = ImageDraw.Draw(img)

        # LOS line between the two aircraft
        if len(arr) >= 2:
            p1, p2 = cam.project(arr[0]["pos"]), cam.project(arr[1]["pos"])
            if p1 and p2:
                dashed(d, p1, p2, (200, 214, 230), dash=7, gap=9, width=1)

        # trails
        for u, hist in self.hist.items():
            ag = snap["agents"].get(u)
            if ag is not None and ag.get("role") == "manned":
                col = (255, 226, 110)
            elif ag and ag["color"].lower().startswith("r"):
                col = (255, 92, 92)
            else:
                col = (96, 160, 255)
            if ag and not ag["alive"]:
                col = (120, 120, 120)
            trail3d(d, cam, hist, col, width=3)

        # bodies, far to near
        items = [(float(np.linalg.norm(ag["pos"] - cam.eye)), "a", u, ag)
                 for u, ag in snap["agents"].items()]
        items += [(float(np.linalg.norm(m["pos"] - cam.eye)), "m", u, m)
                  for u, m in snap["missiles"].items()]
        items.sort(key=lambda z: -z[0])
        for _, kind, key, obj in items:
            if kind == "a":
                mesh = R.get_mesh(os.path.join(R.MESH_DIR, R.MODEL_MESH.get(obj["model"], "FixedWing.F-16.obj")))
                is_cmd = str(obj.get("role", "")) == "manned"
                if is_cmd:
                    base = R.MANNED
                elif obj["color"].lower().startswith("r"):
                    base = R.RED
                else:
                    base = R.BLUE
                if not obj["alive"]:
                    base = np.array([0.42, 0.42, 0.45])
                # r55: the manned node keeps a higher ambient term so its yellow body
                # stays readable (not near-black) on the shadowed side
                R.draw_mesh(d, cam, mesh, obj["pos"], obj["vel"],
                            AIRCRAFT_SCALE * R.MODEL_LEN.get(obj["model"], 15.0), base,
                            up_hint=banking_up(obj["vel"], self.bank.get(key, 0.0)),
                            amb=(0.58 if (is_cmd and obj["alive"]) else None))
                # heading arrow in the team colour (nose direction, even edge-on)
                spd = float(np.linalg.norm(obj["vel"])) + 1e-9
                fwd = obj["vel"] / spd
                blen = AIRCRAFT_SCALE * R.MODEL_LEN.get(obj["model"], 15.0)
                is_red = obj["color"].lower().startswith("r")
                is_manned = str(obj.get("role", "")) == "manned"
                hc = ((255, 246, 172) if is_manned
                      else ((255, 178, 168) if is_red else (168, 208, 255)))
                q0 = cam.project(obj["pos"] + fwd * blen * 0.60)
                q1 = cam.project(obj["pos"] + fwd * blen * 1.35)
                if q0 and q1:
                    d.line([q0[:2], q1[:2]], fill=hc, width=2)
                    ang = math.atan2(q1[1] - q0[1], q1[0] - q0[0])
                    for da in (2.6, -2.6):
                        d.line([q1[:2], (q1[0] + 10 * math.cos(ang + da),
                                        q1[1] + 10 * math.sin(ang + da))], fill=hc, width=2)

                # r52: manned / UAV role encoding
                role = str(obj.get("role", ""))
                px = 6.0
                sv2 = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
                sv2 /= (float(np.linalg.norm(sv2)) + 1e-9)
                pa = cam.project(obj["pos"])
                pb = cam.project(obj["pos"] + sv2 * blen * 0.5)
                if pa and pb:
                    px = float(np.hypot(pb[0] - pa[0], pb[1] - pa[1]))
                p = cam.project(obj["pos"])
                if p:
                    # r55: no ring / frame is drawn around an aircraft any more --
                    # the role is carried by the body colour and the MANNED / UAV tag.
                    # Only the manned command node keeps a small canopy dot.
                    if role == "manned":
                        off = cam.project(obj["pos"] + fwd * blen * 0.16)
                        if off:
                            d.ellipse([off[0] - 3, off[1] - 2, off[0] + 4, off[1] + 2],
                                      fill=(255, 255, 255))
                    tag = "MANNED" if role == "manned" else ("UAV" if role == "uav" else "")
                    lbl = "%s  %s  %.0f m/s  %s" % (key, obj["model"],
                                                    float(np.linalg.norm(obj["vel"])), tag)
                    lx = min(p[0] + 19, MAIN_W - 182)
                    d.line([(p[0], p[1]), (lx - 3, p[1] - 22)], fill=hc, width=1)
                    tw = d.textlength(lbl, font=self.fs)
                    lx = min(lx, MAIN_W - tw - 14)      # r52: keep chips inside the panel
                    chip = ((176, 108, 10) if is_manned
                            else ((168, 28, 34) if is_red else (26, 86, 190)))
                    d.rounded_rectangle([lx - 4, p[1] - 42, lx + tw + 6, p[1] - 16],
                                        radius=5, fill=chip)
                    d.text((lx, p[1] - 38), lbl, font=self.fs, fill=(255, 255, 255))
            else:
                mesh = R.get_mesh(os.path.join(R.MESH_DIR, R.MISSILE_MESH))
                R.draw_mesh(d, cam, mesh, obj["pos"], obj["vel"], MISSILE_SCALE * R.MISSILE_LEN,
                            np.array([0.98, 0.90, 0.62]))
                trail3d(d, cam, self.mtrail.get(key, []), (255, 158, 96), width=2, floor=0.45)
                tgt = obj.get("target")
                if tgt and tgt in snap["agents"]:
                    dashed(d, cam.project(obj["pos"]), cam.project(snap["agents"][tgt]["pos"]),
                           (255, 170, 90), dash=8, gap=7, width=1)
                p = cam.project(obj["pos"])
                if p:
                    d.ellipse([p[0] - 7, p[1] - 7, p[0] + 7, p[1] + 7], outline=(255, 214, 92), width=1)

        # launch flashes
        for mu, t0 in self.launch_t.items():
            if 0 <= t_now - t0 <= 0.8 and mu in snap["missiles"]:
                p = cam.project(snap["missiles"][mu]["pos"])
                if p:
                    r = 8 + 26 * (t_now - t0) / 0.8
                    img = blend(img, (p[0] - r, p[1] - r, p[0] + r, p[1] + r),
                                lambda od, ox, oy, cx=p[0], cy=p[1], r=r: od.ellipse(
                                    [cx - ox - r, cy - oy - r, cx - ox + r, cy - oy + r],
                                    fill=(255, 226, 150, int(180 * (1 - (t_now - t0) / 0.8)))))

        # fireballs
        for u, t0 in self.death_t.items():
            if u in snap["agents"]:
                img = draw_explosion(img, cam, snap["agents"][u]["pos"], t_now - t0)

        d = ImageDraw.Draw(img)
        # HUD block (top-left, inside the 3D view)
        self.hud3d(d, snap, t_now)

        # banner
        if self.banner and (t_now - max(self.death_t.values() or [t_now])) >= 0.0:
            txt = self.banner
            tw = d.textlength(txt, font=self.fb)
            img2 = blend(img, (MAIN_W / 2 - tw / 2 - 26, MAIN_H - 150,
                               MAIN_W / 2 + tw / 2 + 26, MAIN_H - 96),
                         lambda od, ox, oy: od.rectangle(
                             [MAIN_W / 2 - tw / 2 - 26 - ox, MAIN_H - 150 - oy,
                              MAIN_W / 2 + tw / 2 + 26 - ox, MAIN_H - 96 - oy],
                             fill=(120, 20, 20, 170)))
            img = img2
            d = ImageDraw.Draw(img)
            R.callout(d, txt, (MAIN_W / 2 - tw / 2, MAIN_H - 142), self.fb)

        if any(str(ag.get("role", "")) for ag in snap["agents"].values()):
            d.text((12, MAIN_H - 40),
                   "ROLE    manned = YELLOW (command node)   UAV = RED (wingman)   enemy = BLUE",
                   font=self.fss, fill=(206, 214, 228))

        canvas = Image.new("RGB", (W, H), (10, 14, 20))
        canvas.paste(img.convert("RGB"), (0, 0))
        return canvas

    def hud3d(self, d, snap, t_now):
        d.rectangle([0, 0, 470, 74], fill=(10, 14, 20))
        _map = {"F16": "F-16", "F15": "F-15", "F18": "F/A-18", "F22": "F-22", "F4N": "F-4N"}
        _ag = list(snap["agents"].values())
        _red = next((a["model"] for a in _ag if str(a["color"]).lower().startswith("r")), "?")
        _blu = next((a["model"] for a in _ag if str(a["color"]).lower().startswith("b")), "?")
        _nr = sum(1 for a in _ag if str(a["color"]).lower().startswith("r"))
        _nb = sum(1 for a in _ag if str(a["color"]).lower().startswith("b"))
        d.text((12, 5), "%dv%d BVR DUEL   RED %s  vs  BLUE %s"
               % (_nr, _nb, _map.get(_red, _red), _map.get(_blu, _blu)),
               font=self.fs, fill=(226, 232, 240))
        d.text((12, 24), "t = %5.1f s   step %d" % (snap["t"], snap["step"]), font=self.fss, fill=(170, 186, 202))
        arr = list(snap["agents"].values())
        if len(arr) == 2:
            rng = float(np.linalg.norm(arr[0]["pos"] - arr[1]["pos"])) / 1000.0
            dh = (arr[0]["pos"][2] - arr[1]["pos"][2]) / 1000.0

            def ata(a, b):
                v = a["vel"] / (np.linalg.norm(a["vel"]) + 1e-9)
                los = (b["pos"] - a["pos"]) / (np.linalg.norm(b["pos"] - a["pos"]) + 1e-9)
                return math.degrees(math.acos(float(np.clip(np.dot(v, los), -1, 1))))

            a1 = ata(arr[0], arr[1])
            a2 = ata(arr[1], arr[0])
            d.text((12, 44), "range %.1f km  closure %+.0f m/s  dAlt %+.1f km  ATA %.0f/%.0f deg  missiles %d"
                   % (rng, -self.closure, dh, a1, a2, len(snap["missiles"])),
                   font=self.fss, fill=(150, 200, 240))
            # phase label
            if snap["missiles"]:
                ph = "MISSILE IN FLIGHT"
            elif rng < 20 and a1 < 60 and a2 < 60:
                ph = "HEAD-ON"
            elif a1 > 130 or a2 > 130:
                ph = "TAIL CHASE"
            elif rng > 30:
                ph = "SEEK / CRUISE"
            else:
                ph = "MANEUVER"
            d.text((12, 58), ph, font=self.fss, fill=(255, 214, 92))


# ----------------------------------------------------------------- readouts
def human_panel(img, snap, st, rect, fonts):
    """r53: human-state (fatigue) panel for the manned command node.

    Driven by a simulated FatigueModel (kappa_f = 0.15 PLACEHOLDER, uncalibrated).
    Displays fatigue phi, a PERCLOS proxy, a KSS proxy, the supervision load and
    the resulting decision-quality factor g(phi).
    """
    fb, fs, fss = fonts
    x0, y0, x1, y1 = rect
    d = ImageDraw.Draw(img)
    panel(d, x0, y0, x1, y1)
    d.text((x0 + 8, y0 + 4), "HUMAN STATE - manned A01", font=fss, fill=(255, 226, 120))
    d.text((x1 - 82, y0 + 4), "simulated", font=fss, fill=(152, 142, 120))
    hs = getattr(st, "hstate", None)
    if hs is None:
        return
    bx0, bx1 = x0 + 96, x1 - 52

    def bar(yy, label, frac, txt, col):
        d.text((x0 + 9, yy), label, font=fss, fill=(196, 204, 214))
        d.rectangle([bx0, yy + 1, bx1, yy + 9], outline=(58, 72, 90), fill=(22, 30, 42))
        wpx = max(0, min(bx1 - bx0, int((bx1 - bx0) * max(0.0, min(1.0, frac)))))
        if wpx > 2:
            d.rectangle([bx0 + 1, yy + 2, bx0 + wpx - 1, yy + 8], fill=col)
        d.text((x1 - 48, yy - 1), txt, font=fss, fill=(232, 238, 246))

    y = y0 + 17
    pc = (86, 200, 120) if hs["phi"] < 0.35 else ((240, 190, 70) if hs["phi"] < 0.65 else (235, 92, 92))
    bar(y, "fatigue fi", hs["phi"], "%.0f%%" % (100 * min(1.0, hs["phi"])), pc); y += 13
    bar(y, "PERCLOS", hs["perclos"], "%.0f%%" % (100 * hs["perclos"]), (92, 170, 235)); y += 13
    bar(y, "KSS 1-9", (hs["kss"] - 1) / 8.0, "%.1f" % hs["kss"], (170, 152, 235)); y += 13
    d.text((x0 + 9, y), "%s  g %.2f  W %.2f  (k_f=0.15, uncalibrated)"
           % (hs["status"], hs["g"], hs["W"]), font=fss, fill=(226, 232, 240))
    # r56: the gate output that actually multiplies the option logits
    gb = getattr(st, "gbias", None)
    if gb is not None:
        w = np.exp(np.asarray(gb, dtype=float))
        d.text((x0 + 9, y + 13), "GATE  ATTACK x%.2f  EVADE x%.2f  GUIDE x%.2f"
               % (w[2], w[0], w[1]), font=fss, fill=(255, 226, 120))


def right_panel(img, snap, st, t_now, fonts, rect):
    fb, fs, fss = fonts
    x0, y0, x1, y1 = rect
    d = ImageDraw.Draw(img)
    panel(d, x0, y0, x1, y1)
    d.text((x0 + 8, y0 + 5), "ENGAGEMENT STATUS", font=fss, fill=(120, 190, 235))
    y = y0 + 24
    arr = list(snap["agents"].values())
    for uid, ag in sorted(snap["agents"].items()):
        is_red = ag["color"].lower().startswith("r")
        if ag.get("role") == "manned":
            col = (255, 226, 110)
        elif is_red:
            col = (255, 92, 92)
        else:
            col = (96, 160, 255)
        if not ag["alive"]:
            col = (130, 130, 130)
        d.text((x0 + 10, y), "%s  %-4s" % (uid, ag["model"]), font=fs, fill=col)
        d.text((x0 + 110, y), "spd %4.0f m/s" % float(np.linalg.norm(ag["vel"])), font=fss, fill=(200, 208, 218))
        d.text((x0 + 240, y), "alt %4.1f km" % (ag["pos"][2] / 1000.0), font=fss, fill=(200, 208, 218))
        d.text((x0 + 10, y + 15), "AAM left %d" % int(ag["left"])
               + ("   (lost)" if not ag["alive"] else ""), font=fss, fill=(160, 170, 182))
        y += 34

    d.line([x0 + 6, y, x1 - 6, y], fill=(52, 66, 84), width=1)
    y += 4
    d.text((x0 + 8, y), "EVENTS", font=fss, fill=(120, 190, 235))
    y += 18
    shown = st.events[-8:]
    for t0, txt in shown:
        age = t_now - t0
        a = 1.0 if age < 6 else max(0.35, 1.0 - (age - 6) / 8.0)
        c = tuple(int(v * (0.45 + 0.55 * a)) for v in (236, 226, 206))
        d.text((x0 + 10, y), "%6.1f  %s" % (t0, txt), font=fss, fill=c)
        y += 15
    if st.banner:
        d.text((x0 + 8, y1 - 22), "RESULT: %s  |  RED WINS" % st.banner, font=fss, fill=(255, 200, 120))


def footer(img, snap, t_now, fonts, fps_note):
    fb, fs, fss = fonts
    d = ImageDraw.Draw(img)
    d.rectangle([0, H - 28, W, H], fill=(10, 14, 20))
    d.text((12, H - 22), "bvr_sim  JSBSim 6-DoF  |  frame %s  |  %.2f s sim time"
           % (fps_note, t_now), font=fss, fill=(140, 154, 170))


# --------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=22)
    ap.add_argument("--steps", type=int, default=197)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--subframes", type=int, default=2)
    ap.add_argument("--hold", type=int, default=80)
    a = ap.parse_args()

    cfg = R.load_cfg(a.config)
    logdir = os.path.join("renders", "_logs")
    os.makedirs(logdir, exist_ok=True)
    outdir = os.path.dirname(os.path.abspath(a.out))
    os.makedirs(outdir, exist_ok=True)

    env = R.build_env(cfg, logdir)
    env.reset(seed=a.seed)
    print("capturing seed=%d ..." % a.seed, flush=True)
    snaps = R.capture(env, a.steps)
    env.close()
    print("captured %d steps, t=%.1f s, done=%s" % (len(snaps), snaps[-1]["t"], snaps[-1]["done"]), flush=True)

    fonts = (R.get_font(24), R.get_font(15), R.get_font(13))
    st = Duel(snaps, fonts)

    # PNG sequence -> ffmpeg: cv2's VideoWriter has no encoder in this env
    seq = os.path.join(outdir, "_seq_" + os.path.basename(a.out).replace(".mp4", "")
                       + "_" + str(int(time.time())))
    os.makedirs(seq, exist_ok=True)
    nframe = 0

    def emit(im):
        im.save(os.path.join(seq, "f_%05d.png" % nframe))
    for snap in snaps:
        st.update(snap)
        for k in range(a.subframes):
            t_sub = snap["t"]
            img = st.render(snap, t_sub)
            plot_rect(ImageDraw.Draw(img), (PANEL_X, 0, W, 300), dict(agents=snap["agents"],
                                                                      hist=st.hist),
                      snap["missiles"], t_sub, fonts)
            human_panel(img, snap, st, (PANEL_X, 304, W, 392), fonts)
            right_panel(img, snap, st, t_sub, fonts, (PANEL_X, 396, W, H - 28))
            footer(img, snap, t_sub, fonts, str(nframe))
            emit(img)
            nframe += 1
        print("  step %d/%d" % (snap["step"], len(snaps)), end="\r", flush=True)

    # freeze frame with fireball growth + result banner
    last = snaps[-1]
    st.update(last, freeze=True)
    for j in range(a.hold):
        t_sub = last["t"] + 0.1 * j
        img = st.render(last, t_sub)
        plot_rect(ImageDraw.Draw(img), (PANEL_X, 0, W, 300), dict(agents=last["agents"], hist=st.hist),
                  last["missiles"], last["t"], fonts)
        human_panel(img, last, st, (PANEL_X, 304, W, 392), fonts)
        right_panel(img, last, st, last["t"], fonts, (PANEL_X, 396, W, H - 28))
        footer(img, last, t_sub, fonts, str(nframe))
        emit(img)
        nframe += 1

    ff = shutil.which("ffmpeg")
    if not ff:
        raise SystemExit("ffmpeg not found on PATH; install ffmpeg and retry")
    cmd = [ff, "-y", "-framerate", str(a.fps), "-i", os.path.join(seq, "f_%05d.png"),
           "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", a.out]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print("\nffmpeg failed:\n" + (r.stderr or "")[-2000:])
        raise SystemExit(1)
    print("\nvideo: %s | %d frames | %.1f s | %.1f MB"
          % (os.path.abspath(a.out), nframe, nframe / float(a.fps), os.path.getsize(a.out) / 1e6))


if __name__ == "__main__":
    main()