# =============================================================================
#  Mavyn Chown  *  2026
#  3D Air-Combat Engagement Visualizer  (MUM-T battle replay suite)
#  Copyright (c) 2026 Mavyn Chown. All rights reserved.
#  Simulator engine: bvr_sim (JSBSim 6-DoF), GPL-3.0 -- see bvr_sim/LICENSE
# =============================================================================
"""Option-level policy components for gate G-A (stage 1, labeled options only).

OptionNet: obs -> 4-way option logits (0=EVADE, 1=GUIDE, 2=ATTACK, 3=DEFAULT).
OptionExecutor: reuses the tactical low-level primitives verbatim; given a
chosen option it dispatches to the corresponding branch of TacticalOpponent3D.
If the chosen option is infeasible in the current state, it falls back along
the expert priority chain EVADE -> GUIDE -> ATTACK -> DEFAULT. No new low-level
behavior is introduced (claim discipline: low-level primitives are components).
"""
from __future__ import annotations

from typing import List

import numpy as np
import torch
import torch.nn as nn

from bvr_sim.src_py.baseline_opponents.tactical_opponent import TacticalOpponent3D

N_OPTIONS = 4
OPTION_NAMES = ("EVADE", "GUIDE", "ATTACK", "DEFAULT")


class OptionNet(nn.Module):
    def __init__(self, obs_dim: int, n_options: int = N_OPTIONS, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_options),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class OptionExecutor(TacticalOpponent3D):
    """Execute an externally chosen option via the tactical branch primitives."""

    def execute(self, agent, missiles_targeting_me: List, option: int) -> dict:
        self.time_counter += agent.dt
        if not agent.is_alive:
            return self._get_default_action(agent)

        alive_enemies = [e for e in agent.enemies_lock if e.is_alive]
        if len(alive_enemies) == 0:
            alive_enemies = [e for e in agent.enemies if e.is_alive]
        if len(alive_enemies) == 0:
            return self._get_default_action(agent)

        target = min(
            alive_enemies,
            key=lambda e: np.linalg.norm(e.position - agent.position)
            + len(e.under_missiles) * 10_000,
        )
        missiles_in_flight = [
            m for m in agent.launched_missiles
            if (m.is_alive and m.target.uid == target.uid)
        ]
        active_missiles = self._get_active_missile(missiles_targeting_me)

        can_evade = len(active_missiles) > 0
        can_guide = len(missiles_in_flight) > 0
        can_attack = agent.num_left_missiles > 0

        order = [int(option)] + [o for o in (0, 1, 2, 3) if o != int(option)]
        for o in order:
            if o == 0 and can_evade:
                return self._evade_missiles(agent, active_missiles)
            if o == 1 and can_guide:
                return self._guide_missiles(agent, missiles_in_flight, alive_enemies)
            if o == 2 and can_attack:
                return self._tactical_attack(agent, target, alive_enemies)
            if o == 3:
                return self._get_default_action(agent)
        return self._get_default_action(agent)


def load_option_net(ckpt_path: str, device: str = "cpu"):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    net = OptionNet(int(ck["obs_dim"]), int(ck.get("n_options", N_OPTIONS)))
    net.load_state_dict(ck["state_dict"])
    net.eval()
    mean = np.asarray(ck["obs_mean"], dtype=np.float32)
    std = np.asarray(ck["obs_std"], dtype=np.float32)
    return net, mean, std, ck


def pick_option(net: OptionNet, obs_vec: np.ndarray, mean: np.ndarray,
                std: np.ndarray) -> int:
    x = (np.asarray(obs_vec, dtype=np.float32).reshape(-1) - mean) / std
    with torch.no_grad():
        logits = net(torch.from_numpy(x).unsqueeze(0))
    return int(torch.argmax(logits, dim=-1).item())