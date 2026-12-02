"""Stage 2 (not implemented yet): replace CachedFeatureTrunk with a LoRA-tuned small VLM.

Plan, once stage 1 results exist:
  * Backbone: SmolVLM-256M/500M (fits a 16 GB T4 with LoRA + fp16 + gradient checkpointing).
  * Input: raw image(s) + instruction prompt; prepend a learned embodiment token.
  * Output: the last hidden states, projected to d_model, returned as [B, L, d] context tokens:
    the same interface as CachedFeatureTrunk, so action head / world model / scorer stay unchanged.
  * Ablation required by the JD: LoRA (rank 8/16/32) vs full fine-tuning of the top-N layers.
  * Data: this stage needs a raw-frame dataloader (LeRobotDataset), not the feature cache.
"""


class VLMTrunk:  # pragma: no cover - placeholder
    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "Stage 2 VLM trunk is not implemented yet. Train stage 1 with model.trunk=cached first."
        )
