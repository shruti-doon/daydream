"""Reproducibility helpers: seeding, git provenance, run metadata."""
from __future__ import annotations

import os
import random
import subprocess
from pathlib import Path

import numpy as np
import torch


def seed_everything(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)


def git_info(repo_dir: str | Path | None = None) -> dict:
    """Commit hash + dirty flag, so every checkpoint records the exact code it came from."""
    repo_dir = str(repo_dir or Path(__file__).resolve().parents[2])

    def _run(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=repo_dir, stderr=subprocess.DEVNULL).decode().strip()

    try:
        return {"commit": _run("rev-parse", "HEAD"), "dirty": bool(_run("status", "--porcelain"))}
    except Exception:
        return {"commit": None, "dirty": None}
