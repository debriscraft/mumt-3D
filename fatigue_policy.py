# =============================================================================
#  Mavyn Chown  *  2026
#  3D Air-Combat Engagement Visualizer  (MUM-T battle replay suite)
#  Copyright (c) 2026 Mavyn Chown. All rights reserved.
#  Simulator engine: bvr_sim (JSBSim 6-DoF), GPL-3.0 -- see bvr_sim/LICENSE
# =============================================================================
"""Fatigue-conditioned option selection (r56).

The pilot-fatigue state phi of the manned command node is fed into the policy
as a learned additive bias on the option logits:

    pi(a | s, phi) = softmax( z_base(s) + B_theta(c(phi, W, n_inc, n_uav)) )

* z_base        : the trained entity-attention option net (unchanged, frozen)
* c             : 6-d fatigue context vector built from the FatigueModel state
* B_theta       : small MLP, LAST LAYER ZERO-INITIALISED, so the gated policy
                  starts out *bit-identical* to the baseline (no behaviour drift
                  from wiring fatigue in)
* kappa_f=0.15 and alpha=0.012 are still UNCALIBRATED placeholders (P0 item);
  everything here is therefore "mechanism wired + falsifiable effect", not a
  calibrated human-performance claim.

B_theta is trained (supervised, on-policy states) to reproduce a DECLARED
fatigue-aware target distribution

    q(a | s, phi) is proportional to p_base(a | s) * w_a(phi)
    w = [1 + 0.9*phi, 1 + 0.5*phi, 1 / (1 + 2.0*phi), 1]
        EVADE        GUIDE        ATTACK                DEFAULT

i.e. a tired supervisor suppresses ATTACK and leans towards EVADE / GUIDE.
The rule is declared up front (falsifiable), the gate is what is learned.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from option_policy import OptionExecutor, OPTION_NAMES
from entity_policy import N_OPTIONS

# ---- FatigueModel parameters (mcg.py FatigueModel + r53 render scaling) ----
W0, W1 = 0.2, 0.1          # load: W = w0 + w1 * n_eff
ALPHA, BETA = 0.012, 0.02  # phi_dot = alpha * W - beta * phi  (r53 scale)
PHI_MAX = 1.6
KAPPA_F = 0.15             # PLACEHOLDER, uncalibrated
G_MIN = 0.6

# r59: physiological time scale (COG-BCI says tau is minutes, not seconds).
# legacy per-step constants above are kept for reproducibility of r56/r57 runs.
TAU_MIN_DEFAULT = 20.0     # 1/beta expressed in minutes
GAIN_DEFAULT = 1.0         # alpha/beta ratio; COG-BCI estimate (1.095) was NOT usable

CTX_DIM = 6
# declared fatigue-aware target weights
K_ATTACK = 2.0
K_EVADE = 0.9
K_GUIDE = 0.5


def n_eff_of(n_uav: float, n_enemy: float, n_inc: float) -> float:
    return min(8.0, float(n_uav) + 1.0 * float(n_enemy) + 0.5 * float(n_inc))


def load_of(n_uav: float, n_enemy: float, n_inc: float) -> float:
    return W0 + W1 * n_eff_of(n_uav, n_enemy, n_inc)


def g_of(phi: float) -> float:
    return 1.0 / (1.0 + KAPPA_F * phi)


class FatigueTracker:
    """Per-episode fatigue state, stepped every frame (dt seconds)."""

    def __init__(self, tau_min: float | None = None, gain: float | None = None,
                 phi0: float = 0.0) -> None:
        # tau_min=None keeps the legacy per-step constants (reproduces r56/r57);
        # passing tau_min switches to the physiological scale (beta = 1/tau_min
        # per minute, alpha = gain * beta).
        self.legacy = tau_min is None
        self.tau_min = TAU_MIN_DEFAULT if tau_min is None else float(tau_min)
        self.gain = GAIN_DEFAULT if gain is None else float(gain)
        self.phi0 = float(phi0)
        self.phi = float(phi0)
        self.dphi = 0.0
        self.phi_fixed = None   # r57: do(phi) intervention value (None = free)

    def reset(self) -> None:
        self.phi = float(self.phi0) if self.phi_fixed is None else float(self.phi_fixed)
        self.dphi = 0.0

    def step(self, dt: float, n_uav: float, n_enemy: float, n_inc: float) -> None:
        if self.phi_fixed is not None:
            # do(phi = phi0): the exogenous clamp removes the load->phi feedback so
            # phi stays orthogonal to the team size N (otherwise N and phi confound)
            self.phi = float(self.phi_fixed)
            self.dphi = 0.0
            return
        W = load_of(n_uav, n_enemy, n_inc)
        if self.legacy:
            d = ALPHA * W - BETA * self.phi
            self.phi = min(max(self.phi + dt * d, 0.0), PHI_MAX)
        else:
            beta_min = 1.0 / max(self.tau_min, 1e-6)
            alpha_min = self.gain * beta_min
            d_min = alpha_min * W - beta_min * self.phi
            self.phi = min(max(self.phi + (dt / 60.0) * d_min, 0.0), PHI_MAX)
            d = d_min / 60.0
        self.dphi = d

    def sortie_phi(self, n_sorties: int, W: float = 0.5) -> float:
        """phi after k sorties of about tau_min each (63% approach per sortie).

        Short engagements (minutes) cannot accumulate fatigue on the
        physiological scale, so the operational reading is cross-sortie
        accumulation: phi_0 of sortie k is this value.
        """
        if self.legacy:
            phi_inf = min(PHI_MAX, ALPHA * W / max(BETA, 1e-9))
        else:
            phi_inf = min(PHI_MAX, self.gain * W)
        phi = float(self.phi0)
        for _ in range(max(0, int(n_sorties))):
            phi = phi + (phi_inf - phi) * (1.0 - math.exp(-1.0))
        return min(PHI_MAX, phi)

    def ctx(self, n_uav: float, n_enemy: float, n_inc: float) -> np.ndarray:
        W = load_of(n_uav, n_enemy, n_inc)
        return np.array([self.phi,
                         self.phi / PHI_MAX,
                         W / 1.2,
                         g_of(self.phi),
                         float(n_inc) / 6.0,
                         float(n_uav) / 3.0], dtype=np.float32)

    def state(self, n_uav: float, n_enemy: float, n_inc: float) -> dict:
        W = load_of(n_uav, n_enemy, n_inc)
        return dict(phi=self.phi, W=W, g=g_of(self.phi), dphi=self.dphi,
                    n_uav=float(n_uav), n_enemy=float(n_enemy), n_inc=float(n_inc))


def teacher_weights(phi: float) -> np.ndarray:
    return np.array([1.0 + K_EVADE * phi,
                     1.0 + K_GUIDE * phi,
                     1.0 / (1.0 + K_ATTACK * phi),
                     1.0], dtype=np.float32)


def teacher_q(p_base: np.ndarray, phi: float) -> np.ndarray:
    q = np.asarray(p_base, dtype=np.float64) * teacher_weights(phi)
    q /= max(q.sum(), 1e-12)
    return q.astype(np.float32)


class FatigueGate(nn.Module):
    """ctx -> additive option-logit bias. Zero-initialised output layer."""

    def __init__(self, ctx_dim: int = CTX_DIM, hidden: int = 16,
                 n_options: int = N_OPTIONS):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(ctx_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, n_options))
        last = self.net[-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        self.ctx_dim = ctx_dim

    def forward(self, c: torch.Tensor) -> torch.Tensor:
        return self.net(c)


def save_gate(gate: FatigueGate, path: str, meta: dict | None = None) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state_dict=gate.state_dict(), ctx_dim=gate.ctx_dim,
                    meta=meta or {}), str(p))


def load_gate(path: str, device: str = "cpu") -> FatigueGate:
    ck = torch.load(path, map_location=device, weights_only=False)
    gate = FatigueGate(ctx_dim=int(ck.get("ctx_dim", CTX_DIM)))
    gate.load_state_dict(ck["state_dict"])
    gate.eval()
    return gate


def gate_bias(gate: FatigueGate | None, ctx: np.ndarray) -> np.ndarray:
    if gate is None:
        return np.zeros(N_OPTIONS, dtype=np.float32)
    with torch.no_grad():
        out = gate(torch.from_numpy(np.asarray(ctx, dtype=np.float32)).unsqueeze(0))
    return out[0].numpy()


def base_logits(net, slots_np, mean, std) -> np.ndarray:
    x = (np.asarray(slots_np, dtype=np.float32) - mean) / std
    with torch.no_grad():
        z = net(torch.from_numpy(x).unsqueeze(0))
    return z[0].numpy()


def pick_option_fatigue(net, slots_np, mean, std, gate=None, ctx=None):
    """Return (option, base_logits, bias). gate=None reproduces the baseline."""
    z = base_logits(net, slots_np, mean, std)
    b = gate_bias(gate, ctx) if ctx is not None else np.zeros(N_OPTIONS, np.float32)
    return int(np.argmax(z + b)), z, b


def counts(env, roles: dict) -> tuple:
    n_uav = sum(1 for uid, a in env.agents.items()
                if str(roles.get(uid, "")) == "uav" and a.is_alive)
    n_enemy = sum(1 for a in env.agents.values()
                  if a.is_alive and str(getattr(a, "color", "")).lower().startswith("b"))
    n_inc = sum(1 for m in getattr(env, "missiles", {}).values() if m.is_alive)
    return float(n_uav), float(n_enemy), float(n_inc)


def run_episode_fatigue(env, net, mean, std, seed, h=10, max_steps=460,
                        gate=None, roles=None, collect=False, capture=False,
                        phi_fixed=None, tau_min=None, gain=None, phi0=0.0):
    """Roll one episode with (optional) fatigue-gated option selection.

    Returns (snaps, inf, records). records: list of dicts with the state that
    the gate saw at every decision point (used to train the gate).
    """
    roles = {str(k): str(v) for k, v in (roles or {}).items()}
    obs, info = env.reset(seed=seed)
    red_ids = env.red_ids
    execs = [OptionExecutor() for _ in red_ids]
    opts = [None] * len(red_ids)
    ages = [0] * len(red_ids)
    opt_hist = np.zeros(len(OPTION_NAMES), np.int64)
    tracker = FatigueTracker(tau_min=tau_min, gain=gain, phi0=phi0)
    tracker.phi_fixed = None if phi_fixed is None else float(phi_fixed)
    tracker.reset()
    records = []
    snaps = [] if capture else None
    done = False
    steps = 0
    dt = float(getattr(env, "dt", 0.4))
    while not done and steps < max_steps:
        acts = []
        nu, ne, ni = counts(env, roles)
        tracker.step(dt, nu, ne, ni)
        ctx = tracker.ctx(nu, ne, ni)
        for i, uid in enumerate(red_ids):
            agent = env.agents[uid]
            if not agent.is_alive:
                acts.append(np.zeros(4, dtype=np.int64))
                continue
            mtm = [m for m in env.missiles.values()
                   if m.is_alive and m.target == agent and m.color != agent.color]
            if opts[i] is None or ages[i] >= h:
                o, z, b = pick_option_fatigue(net, np.asarray(obs[i]), mean, std, gate, ctx)
                if collect:
                    p = torch.softmax(torch.from_numpy(z), dim=-1).numpy()
                    records.append(dict(step=steps, uid=uid, ctx=ctx.copy(),
                                        logits=z.copy(), p_base=p.copy(),
                                        q=teacher_q(p, tracker.phi), phi=tracker.phi,
                                        option=int(o), bias=b.copy()))
                opts[i] = o
                ages[i] = 0
            opt_hist[opts[i]] += 1
            d = execs[i].execute(agent, mtm, opts[i])
            ages[i] += 1
            q = env.act_manager.legacy_norm_campus_action(d, to_std1=False, quantilize=True)
            acts.append(np.array([q["delta_heading"], q["delta_altitude"],
                                  q["delta_speed"], q["shoot"]], dtype=np.int64))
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
                agents[uid] = dict(model=ag.aircraft_model,
                                   color=str(getattr(ag, "color", "")),
                                   pos=np.array(ag.position, float),
                                   vel=np.array(ag.velocity, float),
                                   alive=bool(ag.is_alive),
                                   bloods=float(getattr(ag, "bloods", 0.0)),
                                   left=int(getattr(ag, "num_left_missiles", 0)),
                                   roll=roll, role=roles.get(uid, ""))
            missiles = {}
            for muid, m in getattr(env, "missiles", {}).items():
                missiles[muid] = dict(pos=np.array(m.position, float),
                                      vel=np.array(m.velocity, float),
                                      target=getattr(getattr(m, "target", None), "uid", None))
            hs = tracker.state(nu, ne, ni)
            snaps.append(dict(t=steps * dt, step=steps, agents=agents, missiles=missiles,
                              done=bool(info.get("episode_done", False)),
                              phi=float(hs["phi"]), hstate=hs,
                              gbias=gate_bias(gate, ctx)))
        done = bool(info.get("episode_done", False)) or bool(np.all(dones))
    rk = info.get("team_ranking", [-1, -1])
    oc = "win" if rk[0] == 0 else "loss" if rk[0] == 1 else "draw"
    usage = {name: float(opt_hist[i] / max(steps, 1)) for i, name in enumerate(OPTION_NAMES)}
    inf = dict(seed=seed, outcome=oc, steps=steps, option_usage=usage,
               phi_end=tracker.phi, ckpt=None)
    return snaps, inf, records