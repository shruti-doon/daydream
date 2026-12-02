"""Offline evaluation on held-out episodes (cheap: no simulator needed).

Per embodiment:
  mse_k{K}          action-chunk MSE (normalised units) of the chunk DAYDREAM chose out of K
  oracle_mse_k{K}   MSE of the best of the K candidates (upper bound on what a perfect scorer gets)
  wm_cos            cosine(imagined future | expert chunk, real future)
  surprise_auroc_shuffled  can surprise tell the real future from another sample's future?
  surprise_auroc_stalled   can surprise detect "nothing happened" (e.g. a failed grasp)?

Lower MSE at K>1 than at K=1 means imagination is helping action selection.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .models.world_model import LatentWorldModel


def masked_mse(pred, target, dim_mask, time_mask):
    m = dim_mask[:, None, :] * time_mask[:, :, None]
    return (((pred - target) ** 2) * m).sum((1, 2)) / m.sum((1, 2)).clamp(min=1)


def auroc(normal: torch.Tensor, anomaly: torch.Tensor) -> float:
    """P(anomaly score > normal score), via the Mann-Whitney U statistic."""
    if len(normal) == 0 or len(anomaly) == 0:
        return float("nan")
    scores = torch.cat([normal, anomaly]).float()
    ranks = scores.argsort().argsort().float() + 1
    n_n, n_a = len(normal), len(anomaly)
    r_a = ranks[n_n:].sum()
    return float((r_a - n_a * (n_a + 1) / 2) / (n_n * n_a))


@torch.no_grad()
def evaluate(model, val_by_name: dict, cfg, device, max_batches: int | None = None) -> dict:
    model.eval()
    ks = [k for k in cfg.eval.ks if k == 1 or model.use_world_model]
    results = {}
    for name, ds in val_by_name.items():
        loader = DataLoader(ds, batch_size=cfg.trainer.batch_size, shuffle=True,
                            generator=torch.Generator().manual_seed(0), num_workers=0)
        gen = torch.Generator(device=device).manual_seed(cfg.seed)
        sums: dict[str, list] = {}
        surprise_normal, surprise_shuf, surprise_stall = [], [], []

        for i, b in enumerate(loader):
            if max_batches is not None and i >= max_batches:
                break
            b = {k: v.to(device) for k, v in b.items()}
            for k in ks:
                out = model.act(b, k=k, progress_weight=cfg.eval.progress_weight, generator=gen)
                sums.setdefault(f"mse_k{k}", []).append(masked_mse(out["actions"], b["actions"], b["dim_mask"], b["time_mask"]))
                if k > 1:
                    c = out["candidates"]
                    B, K = c.shape[:2]
                    per = masked_mse(c.flatten(0, 1), b["actions"].repeat_interleave(K, 0),
                                     b["dim_mask"].repeat_interleave(K, 0), b["time_mask"].repeat_interleave(K, 0))
                    sums.setdefault(f"oracle_mse_k{k}", []).append(per.view(B, K).min(1).values)

            if model.use_world_model:
                z_pred = model.imagine(b, b["actions"])
                sums.setdefault("wm_cos", []).append(F.cosine_similarity(z_pred, b["future_img"], dim=-1))
                normal = LatentWorldModel.surprise(z_pred, b["future_img"])
                perm = torch.randperm(len(normal), device=device)
                surprise_normal.append(normal)
                surprise_shuf.append(LatentWorldModel.surprise(z_pred, b["future_img"][perm]))
                moved = F.cosine_similarity(b["img"], b["future_img"], dim=-1) < 0.99
                surprise_stall.append(LatentWorldModel.surprise(z_pred, b["img"])[moved])

        r = {k: float(torch.cat(v).mean()) for k, v in sums.items()}
        if surprise_normal:
            n = torch.cat(surprise_normal).cpu()
            r["surprise_auroc_shuffled"] = auroc(n, torch.cat(surprise_shuf).cpu())
            r["surprise_auroc_stalled"] = auroc(n, torch.cat(surprise_stall).cpu())
        results[name] = r
    model.train()
    return results
