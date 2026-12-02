"""On-disk format of a feature cache (one .pt file per embodiment).

Frames are stored sorted by (episode_index, frame_index). Keys:

    img_emb        float16 [N, D_img]   frozen-encoder image embedding per frame
    task_emb       float16 [T, D_txt]   text embedding per unique task string
    task_id        int64   [N]          index into task_emb / tasks
    tasks          list[str]            unique task strings
    state          float32 [N, S]       proprio state (native dim)
    action         float32 [N, A]       action (native dim)
    episode_index  int64   [N]
    frame_index    int64   [N]
    meta           dict                 repo_id, encoder, action_dim, state_dim, ...
"""
from __future__ import annotations

from pathlib import Path

import torch

REQUIRED_KEYS = ("img_emb", "task_emb", "task_id", "tasks", "state", "action", "episode_index", "frame_index", "meta")


def validate_cache(cache: dict) -> None:
    missing = [k for k in REQUIRED_KEYS if k not in cache]
    if missing:
        raise KeyError(f"cache is missing keys: {missing}")
    n = cache["img_emb"].shape[0]
    for k in ("task_id", "state", "action", "episode_index", "frame_index"):
        if cache[k].shape[0] != n:
            raise ValueError(f"cache[{k!r}] has {cache[k].shape[0]} rows, expected {n}")
    if int(cache["task_id"].max()) >= cache["task_emb"].shape[0]:
        raise ValueError("task_id out of range of task_emb")


def sort_cache(cache: dict) -> dict:
    """Ensure frames are ordered by (episode, frame); chunking relies on contiguity."""
    ep, fr = cache["episode_index"], cache["frame_index"]
    key = ep * (int(fr.max()) + 1) + fr
    order = torch.argsort(key)
    if torch.equal(order, torch.arange(len(order))):
        return cache
    out = dict(cache)
    for k in ("img_emb", "task_id", "state", "action", "episode_index", "frame_index"):
        out[k] = cache[k][order]
    return out


def load_cache(path: str | Path) -> dict:
    cache = torch.load(path, map_location="cpu", weights_only=False)
    validate_cache(cache)
    return sort_cache(cache)


def save_cache(cache: dict, path: str | Path) -> None:
    validate_cache(cache)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, path)
