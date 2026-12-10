"""The role-aware forward process and its reweighted loss (paper Eqs. 3-5).

MotifRole-Diff changes exactly one thing about masked discrete diffusion: the
rate at which a token is replaced by ``[MASK]`` becomes a function of the token's
structural role. Everything else -- the clean sequence space, the grammar, the
SUBS parameterization, the prior, and the lossless decoder -- is inherited from
the underlying MDLM interpolant and left untouched. That is what makes Lemma 1
hold: the generated clean sequences live in the same space, so the same decoder
reconstructs the same graphs.

Concretely, a token of role ``r`` carries its own noise level
``sigma_r(t) = gamma_r * sigma(t)`` and is masked with probability
``1 - exp(-sigma_r(t))``. With a :class:`~motifrole_diff.diffusion.schedules.UniformSchedule`
every quantity in this module reduces algebraically to standard MDLM.
"""
from __future__ import annotations

import torch

from motifrole_diff.diffusion.schedules import MaskingSchedule

#: Stabilizer ``epsilon`` in the denominator of Eq. 4. It bounds the weight at
#: ``1 / INVERSE_EXPOSURE_EPS = 1000``, which is what keeps the reweighted loss
#: finite as ``t -> 0``, where the masking probability goes to zero.
INVERSE_EXPOSURE_EPS: float = 1e-3


class RoleAwareCorruption:
    """Per-token absorbing corruption layered on a bionemo MDLM interpolant.

    Args:
        mdlm: a constructed ``bionemo.moco.interpolants.MDLM``, supplying the base
            noise schedule, the SUBS parameterization and the masked prior.
        mask_index: vocabulary id of the absorbing ``[MASK]`` token.
    """

    def __init__(self, mdlm, mask_index: int) -> None:
        self.mdlm = mdlm
        self.mask_index = int(mask_index)

    # ------------------------------------------------------------------ helpers
    def _per_token_sigma(
        self,
        t: torch.Tensor,
        role_ids: torch.Tensor,
        schedule: MaskingSchedule,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(sigma_i, gamma_i)``, both ``[B, L]``, for a batch at time ``t``."""
        sigma = self.mdlm.noise_schedule.calculate_sigma(t, role_ids.device)  # [B]
        gamma = schedule.per_token_gamma(role_ids)                            # [B, L]
        return gamma * sigma[:, None], gamma

    # ------------------------------------------------------------ forward process
    def forward_process(
        self,
        x0: torch.Tensor,
        t: torch.Tensor,
        role_ids: torch.Tensor,
        schedule: MaskingSchedule,
    ) -> torch.Tensor:
        """Corrupt a clean batch ``x0`` into ``x_t`` (paper Eq. 3).

        Each token is masked independently with probability
        ``alpha_t^(r) = 1 - exp(-gamma_r * sigma(t))``.

        Args:
            x0: ``[B, L]`` clean token ids.
            t: ``[B]`` diffusion times in ``(0, 1)``.
            role_ids: ``[B, L]`` structural role of each token.
            schedule: supplies ``gamma_r``.

        Returns:
            ``[B, L]`` corrupted token ids.
        """
        sigma_i, _ = self._per_token_sigma(t, role_ids, schedule)
        mask_prob = 1.0 - torch.exp(-sigma_i)
        masked = torch.rand_like(mask_prob) < mask_prob
        return torch.where(masked, torch.full_like(x0, self.mask_index), x0)

    # -------------------------------------------------------------------- loss
    def per_token_loss(
        self,
        logits: torch.Tensor,
        x0: torch.Tensor,
        xt: torch.Tensor,
        t: torch.Tensor,
        role_ids: torch.Tensor,
        schedule: MaskingSchedule,
        inverse_exposure_eps: float | None = None,
    ) -> torch.Tensor:
        """Per-token absorbing-state NELBO term, ``[B, L]`` (paper Eqs. 1 and 4).

        This is the SUBS-parameterized MDLM objective with the per-token noise
        level substituted in. The ``gamma`` factor in the weight is the chain-rule
        term from ``d sigma_i / dt = gamma_r * d sigma / dt``; under a uniform
        schedule it is 1 and this reduces exactly to the per-token form of
        ``bionemo.MDLM.loss`` before reduction.

        Args:
            logits: ``[B, L, V]`` denoiser output.
            x0: ``[B, L]`` clean token ids.
            xt: ``[B, L]`` corrupted token ids.
            t: ``[B]`` diffusion times.
            role_ids: ``[B, L]`` structural roles.
            schedule: supplies ``gamma_r``.
            inverse_exposure_eps: when given, also apply the inverse-exposure
                weight of Eq. 4 with this stabilizer; ``None`` leaves the loss
                unweighted. Pass :data:`INVERSE_EXPOSURE_EPS` for the paper's
                setting.

        Returns:
            ``[B, L]`` per-token loss.
        """
        sigma_i, gamma = self._per_token_sigma(t, role_ids, schedule)
        logprobs = self.mdlm._subs_parameterization(logits, xt)
        log_p_theta = torch.gather(logprobs, -1, x0[..., None]).squeeze(-1)
        dsigma = self.mdlm.noise_schedule.d_dt_sigma(t, role_ids.device)  # [B]
        weight = gamma * dsigma[:, None] / torch.expm1(sigma_i)
        if inverse_exposure_eps is not None:
            weight = weight * self.inverse_exposure_weight(
                sigma_i, eps=inverse_exposure_eps
            )
        return -log_p_theta * weight

    @staticmethod
    def inverse_exposure_weight(
        sigma_i: torch.Tensor, eps: float = INVERSE_EXPOSURE_EPS
    ) -> torch.Tensor:
        """Per-token inverse-exposure loss weight ``w(t, r_i)`` (paper Eq. 4).

        .. math::
            w(t, r_i) = \\frac{1}{\\Pr(i \\in M_t \\mid r_i) + \\epsilon},
            \\qquad
            \\Pr(i \\in M_t \\mid r_i) = \\alpha_t^{(r)}
                                       = 1 - \\exp(-\\gamma_r \\Lambda(t)).

        A protected role is masked less often, so it receives fewer training
        signals and would drift to a larger residual error ``eps_r`` -- exactly
        the dependence that Eq. 5 assumes away. Dividing by the *instantaneous*
        masking probability restores the per-token gradient magnitude a protected
        role loses, holding ``eps_r`` near its uniform-schedule value.

        The weight depends on time as well as role, and it is largest at small
        ``t`` where almost nothing is masked. ``eps`` bounds it at ``1 / eps``;
        with the default that is 1000.

        Under a uniform schedule every role has the same ``alpha_t``, so this
        becomes a role-*independent* function of ``t``. It induces no relative
        reweighting across roles or positions, but it is not inert: it still
        reweights diffusion times against one another, up-weighting the small-``t``
        steps where little is masked. Corruption and weighting are therefore
        independent degrees of freedom, and the paper isolates the second one at
        ``gamma_r == 1`` as the "Uniform + Weighting" row of Table 6. Whether the
        weight is applied is decided solely by
        ``schedule.inverse_exposure_weighting`` in the config; it is never
        inferred from the schedule.

        Args:
            sigma_i: ``[B, L]`` per-token noise level ``gamma_r * sigma(t)``.
            eps: stabilizer in the denominator.

        Returns:
            ``[B, L]`` weights in ``(0, 1 / eps]``.
        """
        alpha_i = 1.0 - torch.exp(-sigma_i)
        return 1.0 / (alpha_i + eps)

    # ----------------------------------------------------------------- reduction
    @staticmethod
    def reduce(per_token: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Reduce to a scalar exactly as ``MDLM.loss(...).mean()`` does.

        Per-sample mean over non-padding tokens, then mean over the batch. Doing it
        in this order keeps every molecule equally weighted regardless of length.
        """
        denom = attention_mask.sum(dim=-1).clamp_min(1)
        return ((per_token * attention_mask).sum(dim=-1) / denom).mean()

