"""Role-aware corruption, the schedule that drives it, and the model around it.

This package holds the method itself:

* :mod:`.schedules` -- the per-role exponents ``gamma_r`` of Eq. 3.
* :mod:`.risk_allocation` -- how those exponents are *derived* from measured role
  criticality (Theorem 1, Proposition 1). Pure arithmetic, no torch required.
* :mod:`.corruption` -- the forward process and the reweighted per-token loss.
* :mod:`.model` -- the Lightning module wiring it to an MDLM backbone.
* :mod:`.sampling` -- the reverse process, including the role-aware sampler of
  Algorithm S1.
* :mod:`.role_controls` -- the role-scrambling controls of Table S3, which test
  whether the gain comes from meaningful roles or from mere non-uniformity.
* :mod:`.allocation_controls` -- the rate-level controls of Table S3, plus the
  budget accounting that makes "same masking budget" a measured claim.

Names are resolved lazily (PEP 562): ``risk_allocation`` can be imported and
exercised without torch installed.
"""
from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, str] = {
    "MaskingSchedule": "motifrole_diff.diffusion.schedules",
    "UniformSchedule": "motifrole_diff.diffusion.schedules",
    "MotifRoleSchedule": "motifrole_diff.diffusion.schedules",
    "build_schedule": "motifrole_diff.diffusion.schedules",
    "effective_mask_prob": "motifrole_diff.diffusion.schedules",
    "role_exposure": "motifrole_diff.diffusion.schedules",
    "criticality": "motifrole_diff.diffusion.risk_allocation",
    "derive_gammas": "motifrole_diff.diffusion.risk_allocation",
    "derive_schedule_from_measurements": "motifrole_diff.diffusion.risk_allocation",
    "solve_smooth_allocation": "motifrole_diff.diffusion.risk_allocation",
    "solve_waterfilling": "motifrole_diff.diffusion.risk_allocation",
    "eta_sweep": "motifrole_diff.diffusion.risk_allocation",
    "RoleAwareCorruption": "motifrole_diff.diffusion.corruption",
    "MotifRoleDiffusionModule": "motifrole_diff.diffusion.model",
    "AncestralSampler": "motifrole_diff.diffusion.sampling",
    "ConfidenceSampler": "motifrole_diff.diffusion.sampling",
    "RoleAwareConfidenceSampler": "motifrole_diff.diffusion.sampling",
    "scramble_roles": "motifrole_diff.diffusion.role_controls",
    "role_histogram": "motifrole_diff.diffusion.role_controls",
    "build_allocation": "motifrole_diff.diffusion.allocation_controls",
    "random_allocation": "motifrole_diff.diffusion.allocation_controls",
    "reversed_criticality": "motifrole_diff.diffusion.allocation_controls",
    "realized_budget": "motifrole_diff.diffusion.allocation_controls",
    "budget_report": "motifrole_diff.diffusion.allocation_controls",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(_EXPORTS[name]), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS))
