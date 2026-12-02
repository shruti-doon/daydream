"""Scores imagined futures: "which of these futures is what an expert would produce for this instruction?"

Two heads:
  * align(text, z_now, z_future)    trained contrastively: the future imagined from the EXPERT
                                    chunk vs futures imagined from shuffled / noise-perturbed chunks.
  * progress(text, z_now, z_future) regresses how far through the task the future frame is.
Selection score = align + progress_weight * progress.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .layers import mlp


class FutureScorer(nn.Module):
    def __init__(self, img_dim, text_dim, d_hidden, dropout=0.0):
        super().__init__()
        d_in = text_dim + 3 * img_dim
        self.align_head = mlp(d_in, d_hidden, 1, dropout)
        self.progress_head = mlp(d_in, d_hidden, 1, dropout)

    @staticmethod
    def _features(text, z_now, z_fut):
        # text, z_now: [B, D]; z_fut: [B, M, D] -> [B, M, text + 3*img]
        m = z_fut.shape[1]
        text = text[:, None].expand(-1, m, -1)
        z_now = z_now[:, None].expand(-1, m, -1)
        return torch.cat([text, z_now, z_fut, z_fut - z_now], dim=-1)

    def align(self, text, z_now, z_fut):
        return self.align_head(self._features(text, z_now, z_fut)).squeeze(-1).float()  # [B, M]

    def progress(self, text, z_now, z_fut):
        return torch.sigmoid(self.progress_head(self._features(text, z_now, z_fut)).squeeze(-1).float())

    def score(self, text, z_now, z_fut, progress_weight: float = 0.5):
        f = self._features(text, z_now, z_fut)
        return (self.align_head(f).squeeze(-1).float()
                + progress_weight * torch.sigmoid(self.progress_head(f).squeeze(-1).float()))
