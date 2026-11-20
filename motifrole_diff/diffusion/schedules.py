"""Per-role corruption schedules (paper Eq. 3).

A schedule maps each structural role to an exponent ``gamma_r > 0`` that bends the
absorbing process for tokens of that role:

.. math::
    \\alpha_t^{(r)} = 1 - \\exp(-\\gamma_r \\Lambda(t)),

equivalently a per-token noise level ``sigma_r(t) = gamma_r * sigma(t)``.

* ``gamma_r == 1`` for every role recovers uniform MDLM exactly (Lemma 1).
* ``gamma_r < 1`` masks the role *less*: it stays visible longer and is revealed
  earlier in the reverse process. This is how a high-criticality role is protected.
* ``gamma_r > 1`` masks the role more.

The exponents are not hand-set. They are derived from measured role criticality by
the constrained allocation of :mod:`motifrole_diff.diffusion.risk_allocation`.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Mapping

import torch

from motifrole_diff.tokenizer.roles import NUM_ROLES, ROLE_NAMES, MotifRole, role_id


class MaskingSchedule(ABC):
    """Maps the global noise level to a per-token noise level via role exponents."""

    @abstractmethod
    def gamma_vector(self) -> torch.Tensor:
        """Return a ``[NUM_ROLES]`` tensor of ``gamma`` indexed by role id."""

    def per_token_gamma(self, role_ids: torch.Tensor) -> torch.Tensor:
        """Gather ``gamma`` for each token's role; returns ``role_ids``' shape."""
        return self.gamma_vector().to(role_ids.device)[role_ids]

    def describe(self) -> dict:
        """``{role_name: gamma}``, for logging and checkpoint provenance."""
        vec = self.gamma_vector()
        return {name: float(vec[i]) for i, name in enumerate(ROLE_NAMES)}

    @property
    def is_uniform(self) -> bool:
        """True when this schedule is indistinguishable from uniform MDLM."""
        return bool(torch.allclose(self.gamma_vector(), torch.ones(NUM_ROLES)))


class UniformSchedule(MaskingSchedule):
    """Uniform MDLM: one token-agnostic rate, i.e. ``gamma_r == 1`` for all ``r``.

    This is the flat-criticality special case of MotifRole-Diff (Corollary 1), not
    a separate model: it shares the code path below with every other schedule.
    """

    def gamma_vector(self) -> torch.Tensor:
        return torch.ones(NUM_ROLES)


class MotifRoleSchedule(MaskingSchedule):
    """Per-role exponents over the four motif roles of Table 1.

    Args:
        gamma: ``{role_name_or_id: gamma}``. Roles left unspecified stay at 1.0.
            ``special`` is a control role and is normally held at 1.0.

    Raises:
        ValueError: if any exponent is non-positive, which would invert or freeze
            the absorbing process rather than reweight it.
    """

    def __init__(self, gamma: Mapping[str | int | MotifRole, float]) -> None:
        vec = torch.ones(NUM_ROLES)
        for key, value in (gamma or {}).items():
            value = float(value)
            if value <= 0.0:
                raise ValueError(
                    f"gamma for role {key!r} must be > 0 (got {value}); "
                    "gamma = 0 would never corrupt the role at all."
                )
            vec[role_id(key)] = value
        self._gamma = vec

    def gamma_vector(self) -> torch.Tensor:
        return self._gamma


def build_schedule(
    mode: str, gamma: Mapping[str | int | MotifRole, float] | None = None
) -> MaskingSchedule:
    """Factory for the two schedules the paper compares.

    Args:
        mode: ``"uniform"`` for uniform MDLM, ``"motif_role"`` for MotifRole-Diff.
            The legacy spellings ``"off"`` and ``"sfd"`` are accepted so that
            checkpoints trained before the rename still load.
        gamma: per-role exponents, used only in ``"motif_role"`` mode.

    Returns:
        The configured :class:`MaskingSchedule`.
    """
    mode = (mode or "uniform").lower()
    if mode in ("uniform", "off"):
        return UniformSchedule()
    if mode in ("motif_role", "sfd", "motif"):
        return MotifRoleSchedule(dict(gamma or {}))
    raise ValueError(
        f"unknown schedule mode {mode!r}; expected 'uniform' or 'motif_role'"
    )


def effective_mask_prob(
    schedule: MaskingSchedule, sigma_t: torch.Tensor
) -> torch.Tensor:
    """Per-role mask probability ``1 - exp(-gamma_r * sigma(t))`` over a time grid.

    Args:
        schedule: the masking schedule.
        sigma_t: ``[T]`` base noise levels ``sigma(t)``.

    Returns:
        A ``[T, NUM_ROLES]`` tensor of mask probabilities, for plots and diagnostics.
    """
    gamma = schedule.gamma_vector().to(sigma_t.device)
    return 1.0 - torch.exp(-gamma[None, :] * sigma_t[:, None])


def role_exposure(schedule: MaskingSchedule, sigma_t: torch.Tensor) -> torch.Tensor:
    """Average corruption exposure ``rho_r = E_t[alpha_t^(r)]`` per role.

    This is the quantity the budget constraint of Eq. 7 is written in, and the
    quantity the inverse-exposure loss weight of Eq. 4 divides by.

    Args:
        schedule: the masking schedule.
        sigma_t: ``[T]`` noise levels sampled on a uniform grid over ``t``.

    Returns:
        A ``[NUM_ROLES]`` tensor of exposures in ``(0, 1)``.
    """
    return effective_mask_prob(schedule, sigma_t).mean(dim=0)
