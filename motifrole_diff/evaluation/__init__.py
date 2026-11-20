"""Evaluation: generation quality, role diagnostics, and motif locality.

* :mod:`.metrics` -- validity, uniqueness, novelty, stability, QED, FCD (RQ3).
* :mod:`.role_diagnostics` -- role difficulty ``D_r`` and impact ``I_r``, the two
  measurements the schedule is derived from (RQ1).
* :mod:`.motif_locality` -- the eight serialization metrics of Table S9 (RQ4).
"""
from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, str] = {
    "evaluate_rows": "motifrole_diff.evaluation.metrics",
    "graph_to_smiles": "motifrole_diff.evaluation.metrics",
    "canonical_smiles": "motifrole_diff.evaluation.metrics",
    "decode_rows": "motifrole_diff.evaluation.metrics",
    "mean_qed": "motifrole_diff.evaluation.metrics",
    "frechet_chemnet_distance": "motifrole_diff.evaluation.metrics",
    "measure_role_difficulty": "motifrole_diff.evaluation.role_diagnostics",
    "measure_role_impact": "motifrole_diff.evaluation.role_diagnostics",
    "role_frequencies": "motifrole_diff.evaluation.role_diagnostics",
    "content_token_ids": "motifrole_diff.evaluation.role_diagnostics",
    "molecule_locality_metrics": "motifrole_diff.evaluation.motif_locality",
    "aggregate_locality_metrics": "motifrole_diff.evaluation.motif_locality",
    "comparison_table": "motifrole_diff.evaluation.motif_locality",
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
