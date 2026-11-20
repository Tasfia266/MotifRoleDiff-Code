"""The MotifRole-Diff training module.

Composition over inheritance: this Lightning module wires together a masked-LM
backbone, a bionemo MDLM interpolant, the role-aware corruption process, a
masking schedule and the token-role prior. The schedule selects the condition:

``schedule.mode == "uniform"``     standard MDLM, every role at ``gamma = 1``.
``schedule.mode == "motif_role"``  MotifRole-Diff with the derived exponents.

Both conditions run the *same* code path, so "uniform MDLM" in the paper is
literally this module with a flat schedule -- there is no separate baseline
implementation that could differ in some incidental way. Architecture, optimizer
and training budget are properties of the config, not of the schedule, which is
what makes the comparison matched-compute.

The schedule is fixed before training and is never learned: its exponents come
from :mod:`motifrole_diff.diffusion.risk_allocation`, solved once from measured
role criticalities.
"""
from __future__ import annotations

import itertools

import lightning as L
import torch
from bionemo.moco.distributions.prior import DiscreteMaskedPrior
from bionemo.moco.distributions.time import UniformTimeDistribution
from bionemo.moco.interpolants import MDLM
from bionemo.moco.schedules.noise.continuous_noise_transforms import (
    LogLinearExpNoiseTransform,
)
from transformers import BertForMaskedLM
from transformers.models.bert.configuration_bert import BertConfig

from motifrole_diff.data.token_datasets import get_tokenizer, load_tokenized_stats
from motifrole_diff.diffusion.corruption import INVERSE_EXPOSURE_EPS, RoleAwareCorruption
from motifrole_diff.diffusion.schedules import build_schedule
from motifrole_diff.utils.config import normalize_schedule_config
from motifrole_diff.utils.ema import ExponentialMovingAverage
from motifrole_diff.utils.time_distributions import AntitheticUniformTimeDistribution


class MotifRoleDiffusionModule(L.LightningModule):
    """Masked discrete diffusion with a role-aware corruption schedule."""

    def __init__(self, config) -> None:
        """
        Args:
            config: the full run config. See ``motifrole_diff/configs/*.yaml``.
                Configs using the legacy ``sam:`` block are translated by
                :func:`~motifrole_diff.utils.config.normalize_schedule_config`, so
                checkpoints trained before the rename still load.
        """
        super().__init__()
        self.save_hyperparameters()
        self.config = config

        # --- tokenizer and vocabulary -------------------------------------
        self.tokenizer = get_tokenizer(config)
        self.mask_index = self.tokenizer.mask_token_id
        self.pad_index = self.tokenizer.pad_token_id

        stats = load_tokenized_stats(self.config.data.tokenized_pt_path)
        self.config.model.vocab_size = self.tokenizer.vocab_size
        self.config.model.pad_token_id = self.pad_index
        if stats["max_sequence_length"] is not None:
            self.config.model.max_position_embeddings = max(
                int(self.config.model.max_position_embeddings),
                stats["max_sequence_length"],
            )

        # --- backbone and interpolant -------------------------------------
        self.backbone = BertForMaskedLM(BertConfig.from_dict(dict(self.config.model)))
        self.mdlm = self._build_mdlm()

        # --- the method ----------------------------------------------------
        schedule_cfg = normalize_schedule_config(config)
        self.schedule_mode = schedule_cfg.mode
        self.schedule = build_schedule(schedule_cfg.mode, schedule_cfg.gamma)
        self.corruption = RoleAwareCorruption(self.mdlm, self.mask_index)

        # Eq. 4: protected roles are masked less and would otherwise be
        # under-trained, so the per-token loss is divided by that token's
        # instantaneous masking probability. The weight depends on role *and*
        # time, so it is computed inside the loss rather than cached.
        #
        # It is switched off under a uniform schedule even when the config asks
        # for it. At gamma == 1 every role shares one alpha_t, so the weight
        # carries no role information and only rescales each timestep; leaving it
        # off keeps the baseline exactly standard MDLM, which is what Table S6
        # row 2 ("Uniform, reweighting Off") reports.
        self.inverse_exposure_weighting = (
            schedule_cfg.inverse_exposure_weighting and not self.schedule.is_uniform
        )
        self.inverse_exposure_eps = INVERSE_EXPOSURE_EPS

        # P(role | token id), needed only by the role-aware sampler. Stored
        # non-persistently: it is a property of the corpus, not of the weights,
        # so it is re-read from the tokenized file on every load and checkpoints
        # stay byte-compatible with those written by the original code.
        prior = stats.get("token_role_prior")
        if prior is not None:
            self.register_buffer("token_role_prior", prior, persistent=False)
        else:
            self.token_role_prior = None

        self.ema = (
            ExponentialMovingAverage(
                self.backbone.parameters(), decay=self.config.training.ema
            )
            if self.config.training.ema > 0
            else None
        )

    # ------------------------------------------------------------------ setup
    def _build_mdlm(self) -> MDLM:
        """Construct the MDLM interpolant: masked prior + log-linear noise."""
        if self.config.training.antithetic_sampling:
            time_distribution = AntitheticUniformTimeDistribution(
                sampling_eps=self.config.training.sampling_eps,
            )
        else:
            time_distribution = UniformTimeDistribution()
        prior = DiscreteMaskedPrior(
            num_classes=self.tokenizer.vocab_size, mask_dim=self.mask_index
        )
        return MDLM(
            time_distribution=time_distribution,
            prior_distribution=prior,
            noise_schedule=LogLinearExpNoiseTransform(),
        )

    def configure_optimizers(self):
        """AdamW over the backbone parameters.

        Note that the supplement describes the optimizer as "Adam"; this is AdamW
        with the config's ``optim.weight_decay`` (0.01 in every shipped config),
        which is decoupled weight decay rather than plain Adam. Set
        ``optim.weight_decay=0.0`` to make the two coincide. The choice is held
        fixed across conditions, so it does not affect the matched-compute
        comparison.
        """
        return torch.optim.AdamW(
            self.backbone.parameters(),
            lr=self.config.optim.lr,
            betas=(self.config.optim.beta1, self.config.optim.beta2),
            eps=self.config.optim.eps,
            weight_decay=self.config.optim.weight_decay,
        )

    def on_train_start(self) -> None:
        self.backbone.train()
        if self.ema:
            self.ema.move_shadow_params_to_device(self.device)

    def optimizer_step(self, *args, **kwargs):
        super().optimizer_step(*args, **kwargs)
        if self.ema:
            self.ema.update(itertools.chain(self.backbone.parameters()))

    def forward(self, x, attention_mask=None):
        return self.backbone(x, attention_mask=attention_mask)["logits"]

    # --------------------------------------------------------------- training
    def compute_loss(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        role_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Scalar training loss for one batch.

        Args:
            input_ids: ``[B, L]`` clean token ids.
            attention_mask: ``[B, L]``, 1 for real tokens.
            role_ids: ``[B, L]`` structural roles. Required when the schedule is
                role-aware; ignored (and may be ``None``) under a uniform schedule,
                where every role shares one rate.

        Raises:
            ValueError: if a role-aware schedule is active but no roles were given.
        """
        if role_ids is None:
            if not self.schedule.is_uniform:
                raise ValueError(
                    "a role-aware schedule needs per-token roles, but the batch "
                    "carried none. Train on a corpus tokenized with roles "
                    "(scripts/tokenize_dataset.py)."
                )
            # Uniform schedule: gamma is 1 everywhere, so the role ids are
            # irrelevant and zeros select gamma = 1 for every token.
            role_ids = torch.zeros_like(input_ids)

        t = self.mdlm.sample_time(input_ids.shape[0]).to(input_ids.device)
        xt = self.corruption.forward_process(input_ids, t, role_ids, self.schedule)
        logits = self.backbone(xt, attention_mask=attention_mask)["logits"]
        per_token = self.corruption.per_token_loss(
            logits,
            input_ids,
            xt,
            t,
            role_ids,
            self.schedule,
            inverse_exposure_eps=(
                self.inverse_exposure_eps if self.inverse_exposure_weighting else None
            ),
        )
        return self.corruption.reduce(per_token, attention_mask)

    def training_step(self, batch, batch_idx):
        loss = self.compute_loss(
            batch["input_ids"], batch["attention_mask"], batch.get("role_ids")
        )
        self.log("train_loss", loss.item(), on_step=True, on_epoch=False, prog_bar=True)
        return loss

    # ------------------------------------------------------------- provenance
    def describe(self) -> dict:
        """One-line summary of the condition, for logging and run metadata."""
        return {
            "schedule_mode": self.schedule_mode,
            "gamma": self.schedule.describe(),
            "inverse_exposure_weighting": self.inverse_exposure_weighting,
            "has_token_role_prior": self.token_role_prior is not None,
            "params": sum(p.numel() for p in self.backbone.parameters()),
        }


#: Name used by the original research code and by older checkpoints.
ScaffoldFirstModule = MotifRoleDiffusionModule
