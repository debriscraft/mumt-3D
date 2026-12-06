# =============================================================================
#  Mavyn Chown  *  2026
#  3D Air-Combat Engagement Visualizer  (MUM-T battle replay suite)
#  Copyright (c) 2026 Mavyn Chown. All rights reserved.
#  Simulator engine: bvr_sim (JSBSim 6-DoF), GPL-3.0 -- see bvr_sim/LICENSE
# =============================================================================
"""Policy-driven 3-D render: trained policy (red) vs tactical (blue), with
manned/UAV role encoding for MUM-T scenes (r52).

Two policy kinds are accepted:
  * option net  (ckpt has "obs_dim", e.g. runs/G_LEAGUE/option_ppo_league.pt)
    -> single-red scenarios only (208-d flat obs).
  * entity net  (ckpt has "arch", e.g. runs/G_C_entity_attn/entity_bc.pt)
    -> any number of red agents (slot-structured obs, cardinality agnostic).

Optional "roles" map in the config labels every aircraft:
  {"A01": "manned", "D01": "uav", ...}.  The renderer draws a MANNED / UAV tag,
  a canopy marker for the manned aircraft and a dashed ring for UAVs.

Usage:
  python render_duel_policy.py --config configs/E6_mumt_3v2.json \
      --ckpt runs/G_C_entity_attn/entity_bc.pt --seed 30000 --scan 12 \
      --steps 750 --out renders/mumt_1m2u_vs_2.mp4
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from PIL import ImageDraw

import render_paper_fig as R
import render_duel as RD
from bvr_sim import BVR3DEnv
from option_policy import OptionExecutor, OPTION_NAMES, load_option_net, pick_option
from entity_policy import load_entity_net
import fatigue_policy as FP


def build_env(cfg, logdir):
    os.makedirs(logdir, exist_ok=True)
    return BVR3DEnv(cfg, logdir=logdir)


def run_episode(env, net, mean, std, seed, h, max_steps, capture, kind, roles):
    obs, info = env.reset(seed=seed)
    red_ids = env.red_ids
    execs = [OptionExecutor() for _ in red_ids]
    opts = [None] * len(red_ids)
    ages = [0] * len(red_ids)
    opt_hist = np.zeros(len(OPTION_NAMES), np.int64)
    snaps = []
    done = False
    steps = 0
    while not done and steps < max_steps:
        acts = []
        for i, uid in enumerate(red_ids):
            agent = env.agents[uid]
            if not agent.is_alive:
                acts.append(np.zeros(4, dtype=np.int64))
                continue
            mtm = [m for m in env.missiles.values()
                   if m.is_alive and m.target == agent and m.color != agent.color]
            if opts[i] is None or ages[i] >= h:
                if kind == "entity":
                    from entity_policy import pick_option_entity
                    opts[i] = pick_option_entity(net, np.asarray(obs[i]), mean, std)
                else:
                    opts[i] = pick_option(net, np.asarray(obs[i]), mean, std)
                ages[i] = 0
            opt_hist[opts[i]] += 1
            d = execs[i].execute(agent, mtm, opts[i])
            ages[i] += 1
            q = env.act_manager.legacy_norm_campus_action(d, to_std1=False, quantilize=True)
            a = np.array([q["delta_heading"], q["delta_altitude"], q["delta_speed"], q["shoot"]],
                         dtype=np.int64)
            acts.append(a)
        obs, rew, dones, info = env.step(np.stack(acts))
        steps += 1
        if capture:
            agents = {}
            for uid, ag in env.agents.items():
                roll = 0.0
                if hasattr(ag, "get_roll"):
                    try:
                        roll = float(ag.get_roll())
                    except Exception:
                        roll = 0.0
                agents[uid] = dict(model=ag.aircraft_model, color=str(getattr(ag, "color", "")),
                                   pos=np.array(ag.position, float), vel=np.array(ag.velocity, float),
                                   alive=bool(ag.is_alive), bloods=float(getattr(ag, "bloods", 0.0)),
                                   left=int(getattr(ag, "num_left_missiles", 0)), roll=roll,
                                   role=roles.get(uid, ""))
            missiles = {}
            for muid, m in getattr(env, "missiles", {}).items():
                missiles[muid] = dict(pos=np.array(m.position, float),
                                      vel=np.array(m.velocity, float),
                                      target=getattr(getattr(m, "target", None), "uid", None))
            snaps.append(dict(t=steps * float(getattr(env, "dt", 0.4)), step=steps,
                              agents=agents, missiles=missiles,
                              done=bool(info.get("episode_done", False))))
        done = bool(info.get("episode_done", False)) or bool(np.all(dones))
    rk = info.get("team_ranking", [-1, -1])
    oc = "win" if rk[0] == 0 else "loss" if rk[0] == 1 else "draw"
    usage = {name: float(opt_hist[i] / max(steps, 1)) for i, name in enumerate(OPTION_NAMES)}
    return snaps, dict(seed=seed, outcome=oc, steps=steps, option_usage=usage)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--seed", type=int, default=30000)
    ap.add_argument("--scan", type=int, default=12)
    ap.add_argument("--h", type=int, default=10)
    ap.add_argument("--steps", type=int, default=750)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--subframes", type=int, default=2)
    ap.add_argument("--hold", type=int, default=80)
    ap.add_argument("--scale", type=float, default=None,
                    help="override AIRCRAFT_SCALE (exaggerated body size in metres/m)")
    ap.add_argument("--gate", default=None,
                    help="r56 fatigue gate ckpt; phi then drives the option logits")
    a = ap.parse_args()
    if a.scale:
        RD.AIRCRAFT_SCALE = float(a.scale)

    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    roles = {str(k): str(v) for k, v in (cfg.get("roles") or {}).items()}
    probe = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    kind = "entity" if "arch" in probe else "option"
    if kind == "entity":
        net, mean, std, ck = load_entity_net(a.ckpt, device="cpu")
    else:
        net, mean, std, ck = load_option_net(a.ckpt, device="cpu")
    print("ckpt kind=%s roles=%s" % (kind, roles), flush=True)
    env = build_env(cfg, os.path.join("renders", "_logs_policy"))
    gate = FP.load_gate(a.gate) if a.gate else None
    if gate is not None:
        print("fatigue gate: %s (phi drives the option logits)" % a.gate, flush=True)

    def run_ep(seed, capture):
        if gate is not None:
            snaps, inf, _ = FP.run_episode_fatigue(env, net, mean, std, seed, h=a.h,
                                                   max_steps=a.steps, gate=gate,
                                                   roles=roles, capture=capture)
            return snaps, inf
        return run_episode(env, net, mean, std, seed, a.h, a.steps, capture, kind, roles)

    chosen = None
    itry = None
    try:
        for k in range(max(1, a.scan)):
            seed = a.seed + k
            _, inf = run_ep(seed, False)
            print("scan seed=%d -> %s (%d steps)" % (seed, inf["outcome"], inf["steps"]), flush=True)
            itry = inf
            if inf["outcome"] == "win":
                chosen = seed
                break
        if chosen is None:
            chosen = a.seed
            print("no win within %d seeds; rendering seed %d (%s)" % (a.scan, chosen, itry["outcome"]),
                  flush=True)
        snaps, inf = run_ep(chosen, True)
    finally:
        env.close()
    print("rendering seed=%d outcome=%s steps=%d snaps=%d" % (
        chosen, inf["outcome"], inf["steps"], len(snaps)), flush=True)

    fonts = (R.get_font(24), R.get_font(15), R.get_font(13))
    WM_FONT = R.get_font(15)

    def brand(img):
        d = ImageDraw.Draw(img)
        d.text((596, 10), "MAVYN CHOWN · 2026", font=WM_FONT,
               fill=(238, 238, 242))
    st = RD.Duel(snaps, fonts)
    outdir = os.path.dirname(os.path.abspath(a.out))
    os.makedirs(outdir, exist_ok=True)
    seq = os.path.join(outdir, "_seq_" + os.path.basename(a.out).replace(".mp4", "")
                       + "_" + str(int(time.time())))
    os.makedirs(seq, exist_ok=True)
    nframe = 0

    def emit(im):
        im.save(os.path.join(seq, "f_%05d.png" % nframe))

    def panels(img_np, snap, t_sub):
        nonlocal nframe
        RD.plot_rect(ImageDraw.Draw(img_np), (RD.PANEL_X, 0, RD.W, 300),
                     dict(agents=snap["agents"], hist=st.hist), snap["missiles"], t_sub, fonts)
        RD.human_panel(img_np, snap, st, (RD.PANEL_X, 304, RD.W, 392), fonts)
        RD.right_panel(img_np, snap, st, t_sub, fonts, (RD.PANEL_X, 396, RD.W, RD.H - 28))
        RD.footer(img_np, snap, t_sub, fonts, str(nframe))
        brand(img_np)
        emit(img_np)
        nframe += 1

    for snap in snaps:
        st.update(snap)
        for _ in range(a.subframes):
            panels(st.render(snap, snap["t"]), snap, snap["t"])
        if snap["step"] % 50 == 0:
            print("  step %d/%d (frames %d)" % (snap["step"], len(snaps), nframe), flush=True)

    last = snaps[-1]
    st.update(last, freeze=True)
    for j in range(a.hold):
        t_sub = last["t"] + 0.1 * j
        panels(st.render(last, t_sub), last, t_sub)

    ff = shutil.which("ffmpeg")
    if not ff:
        raise SystemExit("ffmpeg not found on PATH; install ffmpeg and retry")
    cmd = [ff, "-y", "-framerate", str(a.fps), "-i", os.path.join(seq, "f_%05d.png"),
           "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", a.out]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print("ffmpeg failed:\n" + (r.stderr or "")[-2000:])
        raise SystemExit(1)
    shutil.rmtree(seq, ignore_errors=True)

    info_out = dict(seed=chosen, outcome=inf["outcome"], steps=inf["steps"], frames=nframe,
                    fps=a.fps, duration_s=nframe / float(a.fps), h=a.h, policy_kind=kind,
                    roles=roles, ckpt=a.ckpt, config=a.config, option_usage=inf["option_usage"],
                    fatigue_gate=a.gate, phi_end=inf.get("phi_end"))
    Path(a.out + ".json").write_text(json.dumps(info_out, indent=2), encoding="utf-8")
    print("video: %s | %d frames | %.1f s | %.1f MB" % (
        os.path.abspath(a.out), nframe, nframe / float(a.fps), os.path.getsize(a.out) / 1e6))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())