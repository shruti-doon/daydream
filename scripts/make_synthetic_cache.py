"""Write synthetic 7-D + 14-D caches so you can run the full pipeline on a laptop CPU.

    python scripts/make_synthetic_cache.py --out cache_synth
    python scripts/train.py data.cache_dir=cache_synth model.img_dim=32 model.text_dim=32 trainer.amp=false ...
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from daydream.data.cache_format import save_cache  # noqa: E402
from daydream.data.synthetic import make_synthetic_cache  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--out", default="cache_synth")
p.add_argument("--episodes", type=int, default=60)
args = p.parse_args()
out = Path(args.out)
save_cache(make_synthetic_cache(7, 8, n_episodes=args.episodes, seed=0, name="franka"), out / "libero_franka.pt")
save_cache(make_synthetic_cache(14, 14, n_episodes=args.episodes, seed=1, name="aloha"), out / "aloha_bimanual.pt")
print(f"wrote synthetic caches to {out}/")
