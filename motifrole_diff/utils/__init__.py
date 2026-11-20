"""Shared infrastructure: config translation, EMA, seeding, checkpoint loading.

Nothing here is specific to the method; it is the plumbing that keeps runs
reproducible and keeps checkpoints loadable across the project's rename.
"""
from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, str] = {
    "ScheduleConfig": "motifrole_diff.utils.config",
    "normalize_schedule_config": "motifrole_diff.utils.config",
    "ExponentialMovingAverage": "motifrole_diff.utils.ema",
    "AntitheticUniformTimeDistribution": "motifrole_diff.utils.time_distributions",
    "seed_everything": "motifrole_diff.utils.seeding",
    "load_model": "motifrole_diff.utils.checkpoints",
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
