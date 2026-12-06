# =============================================================================
#  Mavyn Chown  *  2026
#  3D Air-Combat Engagement Visualizer  (MUM-T battle replay suite)
#  Copyright (c) 2026 Mavyn Chown. All rights reserved.
#  Simulator engine: bvr_sim (JSBSim 6-DoF), GPL-3.0 -- see bvr_sim/LICENSE
# =============================================================================
"""Cardinality-agnostic entity-attention option policies (gate G-C, r28-4).

TextObsSpace gives each agent (n_entities, 26) slots:
  [self, enemies..., allies..., 4 team-missiles, 2 enemy-missiles]
with type flags self[17]/enemy[20]/ally[21]/missile[22]; dead/empty slots are
all-zero -> mask. n_entities = 1 + N_opp + (N-1) + 6 varies with team size N
(1v1=8, 2v2=10, 4v4=14). An attention/mean-pool encoder over masked slots is
cardinality-agnostic; a flat MLP on the flattened vector is not.

Architectures (one class, flags):
  entity_attn : slot encoder + type embedding + masked attention pool (ours)
  plain_attn  : slot encoder + masked attention pool, NO type embedding
  mean_pool   : slot encoder + type embedding + masked mean pool (no attention)
All accept variable slot count; self slot (index 0) is the attention query.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_OPTIONS = 4
OPTION_NAMES = ("EVADE", "GUIDE", "ATTACK", "DEFAULT")
FEAT_DIM = 26

ARCHS = {
    "entity_attn": dict(use_type=True, pool="attn"),
    "plain_attn": dict(use_type=False, pool="attn"),
    "mean_pool": dict(use_type=True, pool="mean"),
}


def slot_mask(slots: torch.Tensor) -> torch.Tensor:
    return slots.abs().sum(-1) > 0


def slot_type(slots: torch.Tensor) -> torch.Tensor:
    t = torch.zeros(slots.shape[:-1], dtype=torch.long, device=slots.device)
    t[slots[..., 20] > 0] = 1  # enemy
    t[slots[..., 21] > 0] = 2  # ally
    t[slots[..., 22] > 0] = 3  # missile
    t[slots[..., 17] > 0] = 0  # self
    return t


class EntityOptionNet(nn.Module):
    def __init__(self, feat_dim=FEAT_DIM, d=64, n_options=N_OPTIONS,
                 use_type=True, pool="attn"):
        super().__init__()
        self.use_type = use_type
        self.pool = pool
        self.d = d
        self.encoder = nn.Sequential(
            nn.Linear(feat_dim, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU())
        if use_type:
            self.type_emb = nn.Embedding(4, d)
        if pool == "attn":
            self.q = nn.Linear(d, d)
            self.k = nn.Linear(d, d)
            self.v = nn.Linear(d, d)
        self.head = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(), nn.Linear(d, n_options))

    def forward(self, slots, mask=None):
        # slots: (B, S, 26)
        if mask is None:
            mask = slot_mask(slots)
        mask = mask.clone()
        mask[:, 0] = True  # self slot always valid (avoids all-masked NaN)
        h = self.encoder(slots)
        if self.use_type:
            h = h + self.type_emb(slot_type(slots))
        self_h = h[:, 0, :]
        if self.pool == "attn":
            q = self.q(self_h).unsqueeze(1)
            k = self.k(h)
            v = self.v(h)
            att = (q @ k.transpose(-1, -2)) / (self.d ** 0.5)
            att = att.masked_fill(~mask.unsqueeze(1), float("-inf"))
            att = F.softmax(att, dim=-1)
            ctx = (att @ v).squeeze(1)
        else:
            m = mask.unsqueeze(-1).float()
            ctx = (h * m).sum(1) / m.sum(1).clamp(min=1.0)
        return self.head(torch.cat([self_h, ctx], dim=-1))


def build_net(arch: str, d=64, feat_dim=FEAT_DIM, n_options=N_OPTIONS) -> EntityOptionNet:
    cfg = ARCHS[arch]
    return EntityOptionNet(feat_dim=feat_dim, d=d, n_options=n_options, **cfg)


def load_entity_net(ckpt_path: str, device="cpu"):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    net = build_net(ck["arch"], d=int(ck.get("d", 64)),
                    feat_dim=int(ck.get("feat_dim", FEAT_DIM)),
                    n_options=int(ck.get("n_options", N_OPTIONS)))
    net.load_state_dict(ck["state_dict"])
    net.eval()
    mean = np.asarray(ck["feat_mean"], dtype=np.float32)
    std = np.asarray(ck["feat_std"], dtype=np.float32)
    return net, mean, std, ck


def pick_option_entity(net, slots_np, mean, std) -> int:
    x = (np.asarray(slots_np, dtype=np.float32) - mean) / std  # (S,26)
    with torch.no_grad():
        logits = net(torch.from_numpy(x).unsqueeze(0))
    return int(torch.argmax(logits, dim=-1).item())