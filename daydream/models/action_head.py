"""Flow-matching action head, written from scratch (the JD's "action branch from scratch").

Learns a velocity field v(x_tau, tau | context) that transports Gaussian noise (tau=0) to the
expert action chunk (tau=1) along straight lines (rectified flow). Padded action dims (the
smaller embodiment's missing DoF) and chunk steps past the episode end are masked out.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .layers import SinusoidalEmbedding, decoder


class FlowMatchingActionHead(nn.Module):
    def __init__(self, action_dim, chunk_size, d_model, n_heads, n_layers, dropout, num_steps=10,
                 tau_sampling="beta"):
        super().__init__()
        self.A, self.H, self.num_steps, self.tau_sampling = action_dim, chunk_size, num_steps, tau_sampling
        self.in_proj = nn.Linear(2 * action_dim, d_model)  # noisy action + dim mask
        self.time_emb = nn.Sequential(SinusoidalEmbedding(d_model), nn.Linear(d_model, d_model), nn.GELU(),
                                      nn.Linear(d_model, d_model))
        self.pos = nn.Parameter(torch.zeros(1, chunk_size, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.decoder = decoder(d_model, n_heads, n_layers, dropout)
        self.out = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, action_dim))

    def velocity(self, x, tau, dim_mask, context):
        m = dim_mask[:, None, :].expand_as(x)
        h = self.in_proj(torch.cat([x, m], dim=-1)) + self.pos + self.time_emb(tau)[:, None, :]
        return self.out(self.decoder(h, context))

    def _sample_tau(self, b, device):
        if self.tau_sampling == "beta":
            # Put more training mass near the noisy end (tau ~ 0), where the flow is hardest.
            return 1.0 - torch.distributions.Beta(1.5, 1.0).sample((b,)).to(device)
        return torch.rand(b, device=device)

    def loss(self, actions, dim_mask, time_mask, context):
        b = actions.shape[0]
        x1 = actions
        x0 = torch.randn_like(x1) * dim_mask[:, None, :]
        tau = self._sample_tau(b, x1.device)
        x_tau = (1 - tau)[:, None, None] * x0 + tau[:, None, None] * x1
        v = self.velocity(x_tau, tau, dim_mask, context)
        m = dim_mask[:, None, :] * time_mask[:, :, None]
        return (((v.float() - (x1 - x0)) ** 2) * m).sum() / m.sum().clamp(min=1)

    @torch.no_grad()
    def sample(self, dim_mask, context, num_steps=None, generator=None):
        b = context.shape[0]
        n = num_steps or self.num_steps
        x = torch.randn(b, self.H, self.A, device=context.device, generator=generator) * dim_mask[:, None, :]
        dt = 1.0 / n
        for i in range(n):
            tau = torch.full((b,), i * dt, device=context.device)
            x = (x + dt * self.velocity(x, tau, dim_mask, context).float()) * dim_mask[:, None, :]
        return x
