"""Loading trained checkpoints.

A checkpoint is self-describing: Lightning stores the full run config inside it,
so the model can be rebuilt without the original config file. Two details matter
for reproducibility:

* **Config translation.** Checkpoints trained before the project was renamed
  carry the legacy ``sam:`` schedule block. It is translated on load by
  :func:`~motifrole_diff.utils.config.normalize_schedule_config`, so a role-aware
  checkpoint is never silently rebuilt as a uniform one.
* **Data path rebinding.** The stored config points at wherever the tokenized
  corpus lived during training. Passing ``tokenized_pt_path`` repoints it at the
  current machine; the tokenizer scalars are identical, so this changes nothing
  about the model.
"""
from __future__ import annotations

from typing import Optional

import torch
from omegaconf import OmegaConf

from motifrole_diff.diffusion.model import MotifRoleDiffusionModule


def load_model(
    checkpoint_path: str,
    use_ema: bool = True,
    device: str = "cpu",
    tokenized_pt_path: Optional[str] = None,
    strict: bool = False,
) -> MotifRoleDiffusionModule:
    """Rebuild a trained model from a checkpoint and put it in eval mode.

    Args:
        checkpoint_path: path to a Lightning ``.ckpt``.
        use_ema: load the EMA weights, as every number in the paper does.
        device: device to place the model on.
        tokenized_pt_path: repoint the config at this tokenized corpus (or stats
            blob) instead of the path recorded at training time.
        strict: require an exact ``state_dict`` match. Left ``False`` because
            non-persistent buffers (the token-role prior, exposure weights) are
            intentionally absent from saved state.

    Returns:
        The model, on ``device``, in eval mode.

    Raises:
        RuntimeError: if the EMA weights were requested but could not be applied,
            since silently evaluating the raw weights would not match the paper.
    """
    blob = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = blob["hyper_parameters"]["config"]

    if tokenized_pt_path:
        OmegaConf.set_struct(config, False)
        config.data.tokenized_pt_path = tokenized_pt_path

    model = MotifRoleDiffusionModule(config)
    model.load_state_dict(blob["state_dict"], strict=strict)
    model.to(device)

    if use_ema and getattr(model, "ema", None) is not None:
        if "ema" not in blob:
            raise RuntimeError(
                f"{checkpoint_path} contains no EMA weights, but use_ema=True. "
                "Pass use_ema=False to evaluate the raw weights instead."
            )
        try:
            model.ema.load_state_dict(blob["ema"])
            model.ema.copy_to(model.backbone.parameters())
        except Exception as exc:  # pragma: no cover - corrupt checkpoint
            raise RuntimeError(
                f"failed to apply EMA weights from {checkpoint_path}: {exc}"
            ) from exc

    model.eval()
    return model
