"""MotifRole-Diff: risk-optimal role-aware corruption for masked molecular graph diffusion.

Masked diffusion models corrupt every token of a serialized molecular graph at the
same rate. MotifRole-Diff does not: it measures how hard each structural token
role is to reconstruct and how much damage an error on it does to the decoded
molecule, then reallocates a *fixed* masking budget across roles so that the
high-criticality roles are corrupted less.

Layout:

* :mod:`motifrole_diff.tokenizer` -- mSENT serialization and the four token roles.
* :mod:`motifrole_diff.diffusion` -- the corruption schedule, its derivation, the
  model and the samplers.
* :mod:`motifrole_diff.data` -- molecular datasets and tokenized-corpus loading.
* :mod:`motifrole_diff.evaluation` -- generation metrics, role diagnostics and
  motif-locality metrics.
* :mod:`motifrole_diff.utils` -- EMA, time distributions, seeding, checkpoints.
* :mod:`motifrole_diff.cli` -- ``train`` / ``sample`` / ``evaluate`` entry points.

Setting every role's exponent to 1 recovers uniform MDLM exactly, so the baseline
and the method share one code path.
"""
from __future__ import annotations

import importlib
from typing import Any

__version__ = "1.0.0"

_EXPORTS: dict[str, str] = {
    "MSENTAdapter": "motifrole_diff.tokenizer.adapter",
    "MotifRole": "motifrole_diff.tokenizer.roles",
    "build_schedule": "motifrole_diff.diffusion.schedules",
    "MotifRoleSchedule": "motifrole_diff.diffusion.schedules",
    "UniformSchedule": "motifrole_diff.diffusion.schedules",
    "derive_schedule_from_measurements": "motifrole_diff.diffusion.risk_allocation",
    "RoleAwareCorruption": "motifrole_diff.diffusion.corruption",
    "MotifRoleDiffusionModule": "motifrole_diff.diffusion.model",
}

__all__ = sorted(_EXPORTS) + ["__version__"]


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(_EXPORTS[name]), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS))
