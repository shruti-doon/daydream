"""End-to-end CPU smoke tests on synthetic two-embodiment data (7-D and 14-D actions).

    .venv/bin/python -m pytest -q
"""
import json
from pathlib import Path

import torch
from hydra import compose, initialize_config_dir

from daydream.data.cache_format import save_cache
from daydream.data.chunk_dataset import build_datasets
from daydream.data.synthetic import make_synthetic_cache
from daydream.evaluate import auroc
from daydream.models.daydream import DaydreamPolicy
from daydream.train import run_training

CONFIGS = str(Path(__file__).resolve().parents[1] / "configs")
TINY = [
    "model.img_dim=32", "model.text_dim=32", "model.d_model=32", "model.n_heads=4",
    "model.trunk_layers=1", "model.action_layers=1", "model.world_layers=1", "model.flow_steps=3",
    "data.chunk_size=4", "trainer.batch_size=16", "trainer.num_workers=0", "trainer.warmup_steps=5",
    "trainer.log_every=10", "trainer.eval_every=20", "trainer.save_every=20", "trainer.eval_batches=2",
    "trainer.amp=false", "eval.ks=[1,4]",
]


def _cfg(tmp_path, extra=()):
    save_cache(make_synthetic_cache(7, 8, seed=0, name="franka"), tmp_path / "libero_franka.pt")
    save_cache(make_synthetic_cache(14, 14, seed=1, name="aloha"), tmp_path / "aloha_bimanual.pt")
    with initialize_config_dir(config_dir=CONFIGS, version_base="1.3"):
        return compose("train", overrides=[f"data.cache_dir={tmp_path}", *TINY, *extra])


def test_dataset_padding_and_masks(tmp_path):
    cfg = _cfg(tmp_path)
    train, _, val, stats = build_datasets(cfg.data)
    s = val["libero_franka"][0]
    assert s["actions"].shape == (4, 14)
    assert s["dim_mask"].sum() == 7 and torch.all(s["actions"][:, 7:] == 0)
    assert val["aloha_bimanual"][0]["dim_mask"].sum() == 14
    assert 0.0 <= float(s["progress"]) <= 1.0
    assert set(stats) == {"libero_franka", "aloha_bimanual"}


def test_losses_and_act_shapes(tmp_path):
    cfg = _cfg(tmp_path)
    train, _, _, _ = build_datasets(cfg.data)
    batch = torch.utils.data.default_collate([train[i] for i in range(8)])
    model = DaydreamPolicy(cfg.model, cfg.data)
    losses = model.losses(batch)
    assert {"action", "world", "scorer", "progress"} <= set(losses)
    sum(losses[k] for k in ("action", "world", "scorer", "progress")).backward()
    out = model.act(batch, k=4)
    assert out["actions"].shape == (8, 4, 14) and out["candidates"].shape == (8, 4, 4, 14)
    assert torch.all(out["actions"][batch["dim_mask"][:, None, :].expand_as(out["actions"]) == 0] == 0)


def test_train_eval_and_resume(tmp_path):
    cfg = _cfg(tmp_path, ["trainer.steps=40", f"paths.runs={tmp_path}/runs"])
    ckpt = run_training(cfg, tmp_path / "run")
    res = json.loads((tmp_path / "run" / "eval.json").read_text())
    for emb in ("libero_franka", "aloha_bimanual"):
        assert {"mse_k1", "mse_k4", "oracle_mse_k4", "wm_cos", "surprise_auroc_stalled"} <= set(res[emb])
        assert res[emb]["oracle_mse_k4"] <= res[emb]["mse_k4"] + 1e-6
    cfg2 = _cfg(tmp_path, ["trainer.steps=50", f"trainer.resume={ckpt}"])
    run_training(cfg2, tmp_path / "run2")
    assert torch.load(tmp_path / "run2" / "last.pt", weights_only=False)["step"] == 50


def test_no_world_model_ablation(tmp_path):
    cfg = _cfg(tmp_path, ["+experiment=no_world_model", "trainer.steps=20"])
    run_training(cfg, tmp_path / "run")
    res = json.loads((tmp_path / "run" / "eval.json").read_text())
    assert "mse_k4" not in res["libero_franka"]  # imagination disabled -> only K=1


def test_auroc():
    assert auroc(torch.tensor([0.1, 0.2]), torch.tensor([0.8, 0.9])) == 1.0
    assert auroc(torch.tensor([0.8, 0.9]), torch.tensor([0.1, 0.2])) == 0.0
