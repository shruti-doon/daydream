"""Shared trunk: fuses (embodiment, instruction, image, state) into context tokens.

Stage 1 uses cached frozen-encoder features (cheap, fits free GPUs).
Stage 2 swaps this for a LoRA-tuned VLM with the same output interface (see vlm_trunk.py).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .layers import encoder


class CachedFeatureTrunk(nn.Module):
    num_tokens = 4

    def __init__(self, img_dim, text_dim, max_state_dim, num_embodiments, d_model, n_heads, n_layers, dropout,
                 use_embodiment_token: bool = True):
        super().__init__()
        self.use_embodiment_token = use_embodiment_token
        self.img_proj = nn.Sequential(nn.LayerNorm(img_dim), nn.Linear(img_dim, d_model))
        self.text_proj = nn.Sequential(nn.LayerNorm(text_dim), nn.Linear(text_dim, d_model))
        self.state_proj = nn.Linear(2 * max_state_dim, d_model)  # values + padding mask
        self.emb_token = nn.Embedding(num_embodiments, d_model)
        self.pos = nn.Parameter(torch.zeros(1, self.num_tokens, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.encoder = encoder(d_model, n_heads, n_layers, dropout)
        self.out_norm = nn.LayerNorm(d_model)

    def forward(self, img, text, state, state_mask, emb_id) -> torch.Tensor:
        if not self.use_embodiment_token:
            emb_id = torch.zeros_like(emb_id)  # one shared token: the model is not told which body it has
        tokens = torch.stack(
            [
                self.emb_token(emb_id),
                self.text_proj(text),
                self.img_proj(img),
                self.state_proj(torch.cat([state * state_mask, state_mask], dim=-1)),
            ],
            dim=1,
        )
        return self.out_norm(self.encoder(tokens + self.pos))  # [B, 4, d]
