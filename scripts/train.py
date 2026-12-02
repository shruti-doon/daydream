"""Train DAYDREAM.

    python scripts/train.py data.cache_dir=/kaggle/input/daydream-features
    python scripts/train.py +experiment=no_world_model seed=1          # an ablation
    python scripts/train.py --multirun seed=0,1,2                      # seed sweep
"""
import sys
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from daydream.train import run_training  # noqa: E402


@hydra.main(config_path="../configs", config_name="train", version_base="1.3")
def main(cfg: DictConfig) -> None:
    run_training(cfg, HydraConfig.get().runtime.output_dir)


if __name__ == "__main__":
    main()
