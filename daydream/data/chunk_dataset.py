"""Turns per-frame feature caches into training samples for DAYDREAM.

Each sample at frame t of an episode [s, e):
    img          current image embedding (L2-normalised)
    text         instruction embedding (L2-normalised)
    state        normalised proprio state, zero-padded to max_state_dim
    state_mask   1 for real state dims, 0 for padding
    actions      normalised action chunk a[t : t+H], zero-padded to max_action_dim
    dim_mask     1 for real action dims (the embodiment's DoF), 0 for padding
    time_mask    1 for chunk steps inside the episode, 0 past its end
    future_img   image embedding at t+H (clamped to the episode end) -> world-model target
    progress     (t+H - s) / (e-1 - s): how far the episode is after the chunk -> progress target
    emb_id       embodiment id (conditions the unified model)

Normalisation stats are computed on TRAIN episodes only, per embodiment.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, Dataset, WeightedRandomSampler

from .cache_format import load_cache


@dataclass
class NormStats:
    action_mean: torch.Tensor
    action_std: torch.Tensor
    state_mean: torch.Tensor
    state_std: torch.Tensor

    def to_dict(self) -> dict:
        return {k: v.clone() for k, v in self.__dict__.items()}

    @classmethod
    def from_dict(cls, d: dict) -> "NormStats":
        return cls(**d)


def split_episodes(episode_index: torch.Tensor, val_fraction: float, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    episodes = torch.unique(episode_index)
    g = torch.Generator().manual_seed(seed)
    perm = episodes[torch.randperm(len(episodes), generator=g)]
    n_val = max(1, int(round(val_fraction * len(episodes)))) if val_fraction > 0 else 0
    return perm[n_val:], perm[:n_val]


def _episode_bounds(episode_index: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-frame [start, end) of the episode each frame belongs to (frames must be contiguous)."""
    n = len(episode_index)
    change = torch.ones(n, dtype=torch.bool)
    change[1:] = episode_index[1:] != episode_index[:-1]
    starts = change.nonzero().squeeze(1)
    ends = torch.cat([starts[1:], torch.tensor([n])])
    seg = torch.cumsum(change.long(), 0) - 1
    return starts[seg], ends[seg]


def compute_stats(cache: dict, train_episodes: torch.Tensor) -> NormStats:
    m = torch.isin(cache["episode_index"], train_episodes)
    a, s = cache["action"][m].float(), cache["state"][m].float()
    return NormStats(
        action_mean=a.mean(0), action_std=a.std(0).clamp(min=1e-3),
        state_mean=s.mean(0), state_std=s.std(0).clamp(min=1e-3),
    )


class EmbodimentChunkDataset(Dataset):
    def __init__(
        self,
        cache: dict,
        episodes: torch.Tensor,
        stats: NormStats,
        emb_id: int,
        name: str,
        chunk_size: int,
        max_action_dim: int,
        max_state_dim: int,
    ):
        self.name, self.emb_id, self.H = name, emb_id, chunk_size
        self.action_dim = cache["action"].shape[1]
        self.state_dim = cache["state"].shape[1]
        if self.action_dim > max_action_dim or self.state_dim > max_state_dim:
            raise ValueError(f"{name}: dims (a={self.action_dim}, s={self.state_dim}) exceed max dims")
        self.A, self.S = max_action_dim, max_state_dim

        self.img = F.normalize(cache["img_emb"].float(), dim=-1)
        self.task_emb = F.normalize(cache["task_emb"].float(), dim=-1)
        self.task_id = cache["task_id"]
        self.action = (cache["action"].float() - stats.action_mean) / stats.action_std
        self.state = (cache["state"].float() - stats.state_mean) / stats.state_std
        self.ep_start, self.ep_end = _episode_bounds(cache["episode_index"])
        self.indices = torch.isin(cache["episode_index"], episodes).nonzero().squeeze(1)

        self.dim_mask = torch.zeros(self.A)
        self.dim_mask[: self.action_dim] = 1
        self.state_mask = torch.zeros(self.S)
        self.state_mask[: self.state_dim] = 1

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int) -> dict:
        t = int(self.indices[i])
        s, e = int(self.ep_start[t]), int(self.ep_end[t])
        steps = t + torch.arange(self.H)
        time_mask = (steps < e).float()
        steps = steps.clamp(max=e - 1)  # past the episode end: hold the last action

        actions = torch.zeros(self.H, self.A)
        actions[:, : self.action_dim] = self.action[steps]
        state = torch.zeros(self.S)
        state[: self.state_dim] = self.state[t]

        fut = min(t + self.H, e - 1)
        denom = max(e - 1 - s, 1)
        return {
            "img": self.img[t],
            "text": self.task_emb[self.task_id[t]],
            "state": state,
            "state_mask": self.state_mask,
            "actions": actions,
            "dim_mask": self.dim_mask,
            "time_mask": time_mask,
            "future_img": self.img[fut],
            "progress": torch.tensor((fut - s) / denom, dtype=torch.float32),
            "emb_id": torch.tensor(self.emb_id, dtype=torch.long),
        }


def build_datasets(data_cfg, stats_override: dict | None = None):
    """Returns (train_concat, sampler, val_by_name, stats_by_name).

    stats_override: stats saved in a checkpoint, so evaluation normalises exactly like training.
    """
    train_parts, weights, val_by_name, stats_by_name = [], [], {}, {}
    for emb in data_cfg.embodiments:
        cache = load_cache(Path(data_cfg.cache_dir) / emb.cache_file)
        train_eps, val_eps = split_episodes(cache["episode_index"], data_cfg.val_fraction, data_cfg.split_seed)
        if stats_override and emb.name in stats_override:
            stats = NormStats.from_dict(stats_override[emb.name])
        else:
            stats = compute_stats(cache, train_eps)
        stats_by_name[emb.name] = stats.to_dict()
        common = dict(stats=stats, emb_id=emb.id, name=emb.name, chunk_size=data_cfg.chunk_size,
                      max_action_dim=data_cfg.max_action_dim, max_state_dim=data_cfg.max_state_dim)
        tr = EmbodimentChunkDataset(cache, train_eps, **common)
        train_parts.append(tr)
        # Each embodiment gets total mass `weight`, spread evenly over its frames.
        weights.append(torch.full((len(tr),), float(emb.weight) / max(len(tr), 1)))
        if len(val_eps):
            val_by_name[emb.name] = EmbodimentChunkDataset(cache, val_eps, **common)

    train = ConcatDataset(train_parts)
    w = torch.cat(weights)
    sampler = WeightedRandomSampler(w.double(), num_samples=len(train), replacement=True)
    return train, sampler, val_by_name, stats_by_name
