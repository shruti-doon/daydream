"""Generates the Kaggle notebooks in notebooks/. Edit the cells here, then run:

    python tools/make_notebooks.py
"""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "notebooks"

SETUP = '''# ==== EDIT THIS: your GitHub repo URL (public repo, or see README for private) ====
REPO_URL = "https://github.com/YOUR_GITHUB_USERNAME/daydream.git"
BRANCH = "main"

import os, subprocess
if not os.path.exists("/kaggle/working/daydream"):
    subprocess.run(["git", "clone", "-b", BRANCH, REPO_URL, "/kaggle/working/daydream"], check=True)
else:
    subprocess.run(["git", "-C", "/kaggle/working/daydream", "pull"], check=True)
os.chdir("/kaggle/working/daydream")
print(subprocess.check_output(["git", "log", "-1", "--oneline"]).decode())'''

SECRETS = '''# Add these in the notebook editor: Add-ons -> Secrets (never paste keys into code)
from kaggle_secrets import UserSecretsClient
import os
secrets = UserSecretsClient()
for name in {names}:
    try:
        os.environ[name] = secrets.get_secret(name)
        print(f"{{name}}: loaded")
    except Exception:
        print(f"{{name}}: NOT FOUND (add it under Add-ons -> Secrets and tick 'attach to this notebook')")'''


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


def notebook(cells):
    return {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


cache_nb = notebook([
    md("""
# DAYDREAM · Step 1: cache frozen-encoder features (run once)

**Notebook settings (right panel):** Accelerator = **GPU T4 x2** (or P100), Internet = **On**, Persistence = Files.
**Secrets:** `HF_TOKEN` (HuggingFace read token).

This encodes every frame of both robot datasets with a frozen SigLIP encoder and saves small `.pt` files.
Run the quick test cell first. When it works, run the full cell with **Save Version → Save & Run All (Commit)** so it keeps running after you close the tab.
Afterwards, go to the notebook's **Output** tab → **New Dataset** and name it `daydream-features`.
"""),
    code(SETUP),
    code(SECRETS.format(names='["HF_TOKEN"]')),
    md("Install dependencies. If `lerobot` replaces the preinstalled torch, check the printed version still sees CUDA."),
    code('''!pip install -q lerobot transformers hydra-core
import torch; print(torch.__version__, "cuda:", torch.cuda.is_available())'''),
    md("Check dataset keys. If any key differs from `configs/cache.yaml`, override it on the command line below."),
    code('''!python scripts/inspect_dataset.py HuggingFaceVLA/libero
!python scripts/inspect_dataset.py lerobot/aloha_sim_transfer_cube_human'''),
    md("**Quick test** (20 episodes per dataset, a few minutes):"),
    code('!python scripts/cache_features.py out_dir=/kaggle/working/cache_test max_episodes=20'),
    md("**Full run.** Start with `max_episodes=300` to save GPU quota; use `max_episodes=null` for everything."),
    code('''!rm -rf /kaggle/working/cache_test
!python scripts/cache_features.py out_dir=/kaggle/working/cache max_episodes=300
!ls -lh /kaggle/working/cache'''),
])

train_nb = notebook([
    md("""
# DAYDREAM · Step 2: train + evaluate

**Notebook settings:** Accelerator = **GPU T4 x2** or P100, Internet = **On**.
**Input:** Add Input → your `daydream-features` dataset.
**Secrets:** `WANDB_API_KEY` (optional, for experiment tracking).

For long runs use **Save Version → Save & Run All (Commit)**. It keeps running in the background (up to ~12 h) and
everything in `/kaggle/working/runs` is kept as notebook output.
"""),
    code(SETUP),
    code(SECRETS.format(names='["WANDB_API_KEY"]')),
    code('''!pip install -q hydra-core wandb
import glob, os, torch
print(torch.__version__, "cuda:", torch.cuda.is_available())
caches = glob.glob("/kaggle/input/**/libero_franka.pt", recursive=True)
assert caches, "Attach your daydream-features dataset via Add Input"
CACHE_DIR = os.path.dirname(caches[0])
WANDB = "true" if os.environ.get("WANDB_API_KEY") else "false"
print("cache dir:", CACHE_DIR, "| wandb:", WANDB)'''),
    md("**Sanity run** (~2 min): make sure losses go down before spending hours."),
    code('''!python scripts/train.py data.cache_dir=$CACHE_DIR paths.runs=/kaggle/working/runs \\
    run_name=sanity trainer.steps=300 trainer.eval_every=300 trainer.log_every=25 wandb.enabled=false'''),
    md("**Main run:** the full DAYDREAM model."),
    code('''!python scripts/train.py data.cache_dir=$CACHE_DIR paths.runs=/kaggle/working/runs \\
    run_name=daydream_main seed=0 wandb.enabled=$WANDB'''),
    md("**Ablations.** Each is one config preset. Run with 2–3 seeds for the final table."),
    code('''ABLATIONS = ["no_world_model", "no_embodiment_token", "wm_detached", "libero_only", "aloha_only", "mix_aloha_heavy"]
for name in ABLATIONS:
    !python scripts/train.py +experiment={name} data.cache_dir=$CACHE_DIR paths.runs=/kaggle/working/runs seed=0 wandb.enabled=$WANDB'''),
    md("**K-sweep:** re-evaluate the main checkpoint with more imagined candidates (no retraining)."),
    code('''ckpt = sorted(glob.glob("/kaggle/working/runs/daydream_main/*/best.pt"))[-1]
!python scripts/evaluate.py {ckpt} --ks 1 2 4 8 16 --cache-dir $CACHE_DIR'''),
])

OUT.mkdir(exist_ok=True)
(OUT / "01_cache_features.ipynb").write_text(json.dumps(cache_nb, indent=1))
(OUT / "02_train.ipynb").write_text(json.dumps(train_nb, indent=1))
print("wrote", *sorted(p.name for p in OUT.glob("*.ipynb")))
