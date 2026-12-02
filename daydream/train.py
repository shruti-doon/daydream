"""Training loop. Plain PyTorch so every step is visible; Hydra handles configs.

Each run directory gets: the resolved config, metrics.jsonl, last.pt, best.pt, eval.json.
Every checkpoint stores config + normalisation stats + git commit, so any historical
result can be re-run and re-evaluated exactly.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from .data.chunk_dataset import build_datasets
from .evaluate import evaluate
from .models.daydream import DaydreamPolicy
from .utils.repro import git_info, seed_everything


def _param_groups(model, weight_decay):
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.ndim < 2 or "emb_token" in n or "pos" in n or "query" in n else decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


def _lr_lambda(warmup, total):
    def f(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total - warmup)
        return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))
    return f


def _infinite(loader):
    while True:
        yield from loader


def run_training(cfg, run_dir: str | Path) -> Path:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(cfg.seed, cfg.deterministic)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(cfg.trainer.amp) and device.type == "cuda"
    (run_dir / "config.yaml").write_text(OmegaConf.to_yaml(cfg, resolve=True))
    git = git_info()
    print(f"device={device} amp={use_amp} run_dir={run_dir} git={git}")

    train_ds, sampler, val_by_name, stats = build_datasets(cfg.data)
    print(f"train frames={len(train_ds)}  val: " + ", ".join(f"{k}={len(v)}" for k, v in val_by_name.items()))
    loader = DataLoader(train_ds, batch_size=cfg.trainer.batch_size, sampler=sampler,
                        num_workers=cfg.trainer.num_workers, drop_last=True,
                        pin_memory=device.type == "cuda", persistent_workers=cfg.trainer.num_workers > 0)

    model = DaydreamPolicy(cfg.model, cfg.data).to(device)
    print(f"params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    opt = torch.optim.AdamW(_param_groups(model, cfg.trainer.weight_decay), lr=cfg.trainer.lr, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda(cfg.trainer.warmup_steps, cfg.trainer.steps))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    step, best = 0, float("inf")
    if cfg.trainer.resume:
        ck = torch.load(cfg.trainer.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        step, best = ck["step"], ck.get("best", best)
        print(f"resumed from {cfg.trainer.resume} at step {step}")

    wandb_run = None
    if cfg.wandb.enabled:
        import wandb
        wandb_run = wandb.init(project=cfg.wandb.project, entity=cfg.wandb.entity, mode=cfg.wandb.mode,
                               name=f"{cfg.run_name}-s{cfg.seed}", config=OmegaConf.to_container(cfg, resolve=True),
                               dir=str(run_dir))
        wandb_run.config.update({"git": git}, allow_val_change=True)

    def save(path):
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                    "scaler": scaler.state_dict(), "step": step, "best": best, "stats": stats, "git": git,
                    "config": OmegaConf.to_container(cfg, resolve=True)}, path)

    weights = {k: float(v) for k, v in cfg.loss.items()}
    metrics_file = open(run_dir / "metrics.jsonl", "a")
    it = _infinite(loader)
    model.train()
    t0, start_step = time.time(), step
    while step < cfg.trainer.steps:
        b = {k: v.to(device, non_blocking=True) for k, v in next(it).items()}
        with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
            losses = model.losses(b)
        total = sum(weights[k] * v for k, v in losses.items() if k in weights)
        opt.zero_grad(set_to_none=True)
        scaler.scale(total).backward()
        scaler.unscale_(opt)
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.trainer.grad_clip)
        scaler.step(opt)
        scaler.update()
        sched.step()
        step += 1

        if step % cfg.trainer.log_every == 0 or step == 1:
            row = {"step": step, "loss": float(total.detach()), "lr": sched.get_last_lr()[0], "grad_norm": float(gnorm),
                   "steps_per_s": (step - start_step) / (time.time() - t0),
                   **{f"train/{k}": float(v.detach()) for k, v in losses.items()}}
            print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
            metrics_file.write(json.dumps(row) + "\n")
            metrics_file.flush()
            if wandb_run:
                wandb_run.log(row, step=step)

        if step % cfg.trainer.eval_every == 0 or step == cfg.trainer.steps:
            res = evaluate(model, val_by_name, cfg, device, max_batches=cfg.trainer.eval_batches)
            flat = {f"val/{e}/{k}": v for e, r in res.items() for k, v in r.items()}
            print(json.dumps(flat, indent=1), flush=True)
            metrics_file.write(json.dumps({"step": step, **flat}) + "\n")
            if wandb_run:
                wandb_run.log(flat, step=step)
            score = sum(r["mse_k1"] for r in res.values()) / max(len(res), 1)
            if score < best:
                best = score
                save(run_dir / "best.pt")

        if step % cfg.trainer.save_every == 0 or step == cfg.trainer.steps:
            save(run_dir / "last.pt")

    final = evaluate(model, val_by_name, cfg, device, max_batches=None)
    (run_dir / "eval.json").write_text(json.dumps(final, indent=2))
    print("final eval:", json.dumps(final, indent=2))
    if wandb_run:
        wandb_run.summary.update({f"final/{e}/{k}": v for e, r in final.items() for k, v in r.items()})
        wandb_run.finish()
    metrics_file.close()
    return run_dir / "last.pt"
