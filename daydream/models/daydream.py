"""DAYDREAM policy: trunk + flow-matching action head + latent world model + future scorer.

    act(K=1)  -> a plain VLA (one sampled chunk)
    act(K>1)  -> imagine-then-act: sample K chunks, imagine each one's future with the world
                 model, execute the chunk whose imagined future scores best
    surprise  -> compare the imagined future with what the camera actually saw; replan if high
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .action_head import FlowMatchingActionHead
from .scorer import FutureScorer
from .trunk import CachedFeatureTrunk
from .world_model import LatentWorldModel


class DaydreamPolicy(nn.Module):
    def __init__(self, model_cfg, data_cfg):
        super().__init__()
        mc, dc = model_cfg, data_cfg
        self.cfg = mc
        if mc.trunk != "cached":
            from .vlm_trunk import VLMTrunk
            VLMTrunk()  # raises NotImplementedError until stage 2 exists
        self.trunk = CachedFeatureTrunk(mc.img_dim, mc.text_dim, dc.max_state_dim, mc.num_embodiments, mc.d_model,
                                        mc.n_heads, mc.trunk_layers, mc.dropout, mc.use_embodiment_token)
        self.action_head = FlowMatchingActionHead(dc.max_action_dim, dc.chunk_size, mc.d_model, mc.n_heads,
                                                  mc.action_layers, mc.dropout, mc.flow_steps, mc.tau_sampling)
        self.use_world_model = bool(mc.use_world_model)
        if self.use_world_model:
            self.world_model = LatentWorldModel(mc.img_dim, dc.max_action_dim, dc.chunk_size, mc.d_model,
                                                mc.n_heads, mc.world_layers, mc.dropout)
            self.scorer = FutureScorer(mc.img_dim, mc.text_dim, mc.d_model, mc.dropout)

    # ------------------------------------------------------------------ helpers
    def context(self, b):
        return self.trunk(b["img"], b["text"], b["state"], b["state_mask"], b["emb_id"])

    def _negative_actions(self, actions, dim_mask):
        """Hard negatives for the scorer: other samples' chunks + noise-perturbed expert chunks."""
        negs = []
        for _ in range(self.cfg.scorer_negatives_shuffled):
            negs.append(actions[torch.randperm(actions.shape[0], device=actions.device)] * dim_mask[:, None, :])
        for _ in range(self.cfg.scorer_negatives_noisy):
            negs.append((actions + self.cfg.scorer_noise_std * torch.randn_like(actions)) * dim_mask[:, None, :])
        return negs

    # ------------------------------------------------------------------ training
    def losses(self, b: dict) -> dict:
        ctx = self.context(b)
        out = {"action": self.action_head.loss(b["actions"], b["dim_mask"], b["time_mask"], ctx)}
        if not self.use_world_model:
            return out

        wm_ctx = ctx if self.cfg.wm_grad_to_trunk else ctx.detach()
        z_pred = self.world_model(wm_ctx, b["actions"], b["dim_mask"], b["img"])
        out["world"] = (1.0 - F.cosine_similarity(z_pred, b["future_img"], dim=-1)).mean()
        with torch.no_grad():
            out["world_cos"] = F.cosine_similarity(z_pred, b["future_img"], dim=-1).mean()

        # Scorer sees imagined futures (detached), exactly like at inference time.
        with torch.no_grad():
            negs = [self.world_model(ctx.detach(), a, b["dim_mask"], b["img"])
                    for a in self._negative_actions(b["actions"], b["dim_mask"])]
        cands = torch.stack([z_pred.detach(), *negs], dim=1)  # [B, 1+M, D], index 0 = expert
        logits = self.scorer.align(b["text"], b["img"], cands)
        target = torch.zeros(logits.shape[0], dtype=torch.long, device=logits.device)
        out["scorer"] = F.cross_entropy(logits, target)
        with torch.no_grad():
            out["scorer_acc"] = (logits.argmax(1) == 0).float().mean()

        futs = torch.stack([b["future_img"], z_pred.detach()], dim=1)
        prog = self.scorer.progress(b["text"], b["img"], futs)
        out["progress"] = F.mse_loss(prog, b["progress"][:, None].expand_as(prog))
        return out

    # ------------------------------------------------------------------ inference
    @torch.no_grad()
    def act(self, b: dict, k: int = 1, progress_weight: float = 0.5, generator=None) -> dict:
        ctx = self.context(b)
        B = ctx.shape[0]
        if k == 1 or not self.use_world_model:
            a = self.action_head.sample(b["dim_mask"], ctx, generator=generator)
            return {"actions": a, "candidates": a[:, None]}

        rep = lambda x: x.repeat_interleave(k, dim=0)  # noqa: E731
        ctx_k, mask_k, img_k = rep(ctx), rep(b["dim_mask"]), rep(b["img"])
        cands = self.action_head.sample(mask_k, ctx_k, generator=generator)        # [B*K, H, A]
        imagined = self.world_model(ctx_k, cands, mask_k, img_k).view(B, k, -1)    # [B, K, D]
        scores = self.scorer.score(b["text"], b["img"], imagined, progress_weight)  # [B, K]
        cands = cands.view(B, k, *cands.shape[1:])
        best = scores.argmax(dim=1)
        return {
            "actions": cands[torch.arange(B), best],
            "candidates": cands,
            "scores": scores,
            "imagined": imagined,
            "best_idx": best,
        }

    @torch.no_grad()
    def imagine(self, b: dict, actions: torch.Tensor) -> torch.Tensor:
        return self.world_model(self.context(b), actions, b["dim_mask"], b["img"])
