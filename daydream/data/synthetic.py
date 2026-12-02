"""Tiny synthetic caches with learnable structure, for CPU smoke tests and debugging.

Image embeddings evolve as a function of the actions (z_{t+1} = norm(z_t + W a_t)), and
actions depend on the task and the current latent, so the action head, world model and
scorer all have something real to learn. Use it to check the pipeline end-to-end on a
laptop before spending Kaggle GPU hours.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def make_synthetic_cache(
    action_dim: int,
    state_dim: int,
    n_episodes: int = 20,
    ep_len: int = 40,
    img_dim: int = 32,
    text_dim: int = 32,
    n_tasks: int = 3,
    seed: int = 0,
    name: str = "synthetic",
) -> dict:
    g = torch.Generator().manual_seed(seed)
    W = torch.randn(action_dim, img_dim, generator=g) * 0.3
    task_emb = torch.randn(n_tasks, text_dim, generator=g)
    task_policy = torch.randn(n_tasks, img_dim, action_dim, generator=g) * 0.5
    S = torch.randn(img_dim, state_dim, generator=g)

    img, task_id, state, action, ep_idx, fr_idx = [], [], [], [], [], []
    for ep in range(n_episodes):
        k = ep % n_tasks
        z = F.normalize(torch.randn(img_dim, generator=g), dim=0)
        for t in range(ep_len):
            a = torch.tanh(z @ task_policy[k]) + 0.05 * torch.randn(action_dim, generator=g)
            img.append(z.clone())
            state.append(z @ S)
            action.append(a)
            task_id.append(k)
            ep_idx.append(ep)
            fr_idx.append(t)
            z = F.normalize(z + a @ W, dim=0)

    return {
        "img_emb": torch.stack(img).half(),
        "task_emb": task_emb.half(),
        "task_id": torch.tensor(task_id),
        "tasks": [f"{name} task {i}" for i in range(n_tasks)],
        "state": torch.stack(state).float(),
        "action": torch.stack(action).float(),
        "episode_index": torch.tensor(ep_idx),
        "frame_index": torch.tensor(fr_idx),
        "meta": {"repo_id": f"synthetic/{name}", "encoder": "none",
                 "action_dim": action_dim, "state_dim": state_dim},
    }
