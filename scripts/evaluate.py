"""Re-evaluate any saved checkpoint with exactly the config + normalisation it was trained with.

    python scripts/evaluate.py runs/daydream/2026.../best.pt --ks 1 4 8 16
"""
import argparse
import json
import sys
from pathlib import Path

import torch
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from daydream.data.chunk_dataset import build_datasets  # noqa: E402
from daydream.evaluate import evaluate  # noqa: E402
from daydream.models.daydream import DaydreamPolicy  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("--ks", type=int, nargs="+", default=None)
    p.add_argument("--cache-dir", default=None, help="override data.cache_dir (e.g. on a different machine)")
    p.add_argument("--progress-weight", type=float, default=None)
    p.add_argument("--max-batches", type=int, default=None)
    args = p.parse_args()

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = OmegaConf.create(ck["config"])
    if args.ks:
        cfg.eval.ks = args.ks
    if args.cache_dir:
        cfg.data.cache_dir = args.cache_dir
    if args.progress_weight is not None:
        cfg.eval.progress_weight = args.progress_weight

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _, val_by_name, _ = build_datasets(cfg.data, stats_override=ck["stats"])
    model = DaydreamPolicy(cfg.model, cfg.data).to(device)
    model.load_state_dict(ck["model"])
    res = evaluate(model, val_by_name, cfg, device, max_batches=args.max_batches)
    print(json.dumps({"checkpoint": args.checkpoint, "step": ck["step"], "git": ck["git"], "results": res}, indent=2))


if __name__ == "__main__":
    main()
