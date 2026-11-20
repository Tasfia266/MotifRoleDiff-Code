"""Train a MotifRole-Diff model, or the uniform-MDLM baseline.

The two conditions differ only in the ``schedule`` block of the config, so
everything else -- architecture, optimizer, data, seed, epoch budget -- is held
fixed by construction. That is what "matched compute" means in the paper.

Examples::

    # uniform MDLM baseline
    python -m motifrole_diff.cli.train --config-name qm9 \\
        schedule.mode=uniform callback.dirpath=checkpoints/qm9_uniform

    # MotifRole-Diff with the derived schedule from the config
    python -m motifrole_diff.cli.train --config-name qm9 \\
        schedule.mode=motif_role callback.dirpath=checkpoints/qm9_motifrole

    # a role-destruction control (same gammas, scrambled role labels)
    python -m motifrole_diff.cli.train --config-name qm9 \\
        schedule.mode=motif_role data.role_scramble=global_shuffle \\
        callback.dirpath=checkpoints/qm9_scrambled
"""
from __future__ import annotations

import os
import warnings

import hydra
import lightning as L
import omegaconf
import torch

from motifrole_diff.data.token_datasets import get_dataloader
from motifrole_diff.diffusion.model import MotifRoleDiffusionModule

warnings.filterwarnings("ignore")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
omegaconf.OmegaConf.register_new_resolver("eval", eval, replace=True)

CONFIG_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "configs")


@hydra.main(version_base=None, config_path=CONFIG_DIR, config_name="qm9")
def main(config) -> None:
    seed = int(getattr(config, "seed", 42))
    L.seed_everything(seed, workers=True)  # deterministic init, shuffling and masking

    model = MotifRoleDiffusionModule(config)
    summary = model.describe()
    print(f"seed={seed} | " + " | ".join(f"{k}={v}" for k, v in summary.items()))

    logger = None
    if getattr(config.wandb, "name", None):
        logger = L.pytorch.loggers.WandbLogger(
            project=getattr(config.wandb, "project", "motifrole-diff"),
            name=config.wandb.name,
            group=getattr(config.wandb, "group", None),
            config={
                "seed": seed,
                "dataset": getattr(config.data, "name", "unknown"),
                "max_epochs": config.trainer.max_epochs,
                "num_hidden_layers": config.model.num_hidden_layers,
                **summary,
            },
        )

    trainer = L.Trainer(
        default_root_dir=os.getcwd(),
        max_epochs=config.trainer.max_epochs,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        precision=config.trainer.precision,
        accumulate_grad_batches=config.trainer.accumulate_grad_batches,
        gradient_clip_val=config.trainer.gradient_clip_val,
        log_every_n_steps=config.trainer.log_every_n_steps,
        callbacks=[hydra.utils.instantiate(config.callback)],
        logger=logger,
        enable_progress_bar=True,
        num_sanity_val_steps=0,
    )
    # Roles are mandatory for a role-aware schedule and harmless otherwise.
    dataloader = get_dataloader(config, require_roles=not model.schedule.is_uniform)
    trainer.fit(model, dataloader)


if __name__ == "__main__":
    main()
