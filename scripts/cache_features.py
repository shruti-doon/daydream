"""Encode every frame of each LeRobot dataset ONCE with a frozen SigLIP encoder.

Run this on a Kaggle GPU (notebooks/01_cache_features.ipynb), then save /kaggle/working/cache
as a Kaggle Dataset. Every later training run reads these small tensors instead of decoding
video, which is the main trick that makes the project fit in free GPU hours.

    python scripts/cache_features.py out_dir=/kaggle/working/cache max_episodes=200
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from daydream.data.cache_format import save_cache  # noqa: E402
from scripts.inspect_dataset import load_lerobot_dataset  # noqa: E402


def _features(out):
    """transformers versions differ: get_*_features returns a tensor or a ModelOutput."""
    if isinstance(out, torch.Tensor):
        return out
    return out.pooler_output


@torch.no_grad()
def encode_dataset(spec, model, processor, cfg) -> dict:
    kwargs = {}
    if cfg.max_episodes:
        kwargs["episodes"] = list(range(int(cfg.max_episodes)))
    ds = load_lerobot_dataset(spec.repo_id, **kwargs)
    loader = DataLoader(ds, batch_size=cfg.batch_size, num_workers=cfg.num_workers, shuffle=False)

    img, state, action, ep, fr, task_strings = [], [], [], [], [], []
    t0 = time.time()
    for i, batch in enumerate(loader):
        pixels = list(batch[spec.image_key])  # float CHW in [0, 1]
        inputs = processor(images=pixels, return_tensors="pt", do_rescale=False)
        with torch.autocast("cuda", dtype=torch.float16, enabled=cfg.device == "cuda"):
            feats = _features(model.get_image_features(pixel_values=inputs["pixel_values"].to(cfg.device)))
        img.append(feats.half().cpu())
        state.append(batch[spec.state_key].float().reshape(len(pixels), -1))
        action.append(batch[spec.action_key].float().reshape(len(pixels), -1))
        ep.append(batch["episode_index"].long().reshape(-1))
        fr.append(batch["frame_index"].long().reshape(-1))
        task_strings.extend(batch["task"])
        if i % 50 == 0:
            done = sum(len(x) for x in ep)
            print(f"[{spec.name}] {done}/{len(ds)} frames  ({done / (time.time() - t0):.0f} fr/s)", flush=True)

    tasks = sorted(set(task_strings))
    lookup = {t: j for j, t in enumerate(tasks)}
    text_in = processor(text=tasks, padding="max_length", truncation=True, return_tensors="pt")
    text_in = {k: v.to(cfg.device) for k, v in text_in.items()}
    task_emb = _features(model.get_text_features(**text_in)).half().cpu()

    state_t, action_t = torch.cat(state), torch.cat(action)
    return {
        "img_emb": torch.cat(img),
        "task_emb": task_emb,
        "task_id": torch.tensor([lookup[t] for t in task_strings]),
        "tasks": tasks,
        "state": state_t,
        "action": action_t,
        "episode_index": torch.cat(ep),
        "frame_index": torch.cat(fr),
        "meta": {"repo_id": spec.repo_id, "encoder": cfg.encoder, "image_key": spec.image_key,
                 "action_dim": action_t.shape[1], "state_dim": state_t.shape[1],
                 "num_episodes": int(torch.cat(ep).unique().numel())},
    }


@hydra.main(config_path="../configs", config_name="cache", version_base="1.3")
def main(cfg: DictConfig) -> None:
    from transformers import AutoModel, AutoProcessor

    print(OmegaConf.to_yaml(cfg))
    model = AutoModel.from_pretrained(cfg.encoder).to(cfg.device).eval()
    processor = AutoProcessor.from_pretrained(cfg.encoder)
    for spec in cfg.datasets:
        cache = encode_dataset(spec, model, processor, cfg)
        out = Path(cfg.out_dir) / f"{spec.name}.pt"
        save_cache(cache, out)
        m = cache["meta"]
        print(f"saved {out}: {len(cache['img_emb'])} frames, {m['num_episodes']} episodes, "
              f"action_dim={m['action_dim']}, state_dim={m['state_dim']}, tasks={len(cache['tasks'])}")


if __name__ == "__main__":
    main()
