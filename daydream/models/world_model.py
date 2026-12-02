"""Latent world model: "if I execute this action chunk, what will I see H steps from now?"

Predicts the frozen-encoder embedding of the future frame, as a residual on the current one,
on the unit sphere. Working in latent space (not pixels) is what keeps it cheap enough to
roll out K imagined futures per decision.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import encoder, mlp


class LatentWorldModel(nn.Module):
    def __init__(self, img_dim, action_dim, chunk_size, d_model, n_heads, n_layers, dropout):
        super().__init__()
        self.act_proj = nn.Linear(2 * action_dim, d_model)
        self.act_pos = nn.Parameter(torch.zeros(1, chunk_size, d_model))
        self.query = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.act_pos, std=0.02)
        nn.init.trunc_normal_(self.query, std=0.02)
        self.encoder = encoder(d_model, n_heads, n_layers, dropout)
        self.head = mlp(d_model, d_model, img_dim)

    def forward(self, context, actions, dim_mask, z_now):
        b = actions.shape[0]
        m = dim_mask[:, None, :].expand_as(actions)
        a = self.act_proj(torch.cat([actions * m, m], dim=-1)) + self.act_pos
        h = self.encoder(torch.cat([context, a, self.query.expand(b, -1, -1)], dim=1))
        delta = self.head(h[:, -1]).float()
        return F.normalize(z_now + delta, dim=-1)

    @staticmethod
    def surprise(z_pred, z_observed):
        """1 - cos: how far reality diverged from the imagined future. High -> replan."""
        return 1.0 - F.cosine_similarity(z_pred, z_observed, dim=-1)
