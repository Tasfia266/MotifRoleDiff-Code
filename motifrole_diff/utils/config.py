"""Configuration helpers, including backwards compatibility with old checkpoints.

The research code called this project "Scaffold-First Diffusion" and used a
``sam:`` config block with ``mode: off | sfd``. The released code uses the paper's
vocabulary -- a ``schedule:`` block with ``mode: uniform | motif_role``.

Checkpoints are self-describing: Lightning stores the whole config inside
``hyper_parameters``. A checkpoint trained before the rename therefore carries the
*old* schema, and rebuilding the model from it must still produce the same
schedule, or the released code would silently evaluate a uniform baseline where a
role-aware model was intended. :func:`normalize_schedule_config` performs that
translation, and it is applied on every load.
"""
from __future__ import annotations

from typing import Any

#: Legacy ``sam.mode`` -> released ``schedule.mode``.
_LEGACY_MODES = {"off": "uniform", "sfd": "motif_role"}


def _get(cfg: Any, key: str, default: Any = None) -> Any:
    """Read ``key`` from an OmegaConf node, a dataclass-like object, or a dict."""
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


class ScheduleConfig:
    """Normalized view of the corruption-schedule settings.

    Attributes:
        mode: ``"uniform"`` or ``"motif_role"``.
        gamma: ``{role_name: gamma}``; empty in uniform mode.
        inverse_exposure_weighting: whether Eq. 4 reweighting is active.
    """

    __slots__ = ("mode", "gamma", "inverse_exposure_weighting")

    def __init__(
        self,
        mode: str = "uniform",
        gamma: dict | None = None,
        inverse_exposure_weighting: bool = False,
    ) -> None:
        self.mode = mode
        self.gamma = dict(gamma or {})
        self.inverse_exposure_weighting = bool(inverse_exposure_weighting)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"ScheduleConfig(mode={self.mode!r}, gamma={self.gamma!r}, "
            f"inverse_exposure_weighting={self.inverse_exposure_weighting})"
        )


def normalize_schedule_config(config: Any) -> ScheduleConfig:
    """Extract the schedule settings from either the new or the legacy schema.

    The released schema is preferred when both are present::

        schedule:
          mode: motif_role
          gamma: {special: 1.0, interior: 1.065, interface: 0.438, syntax: 2.367}
          inverse_exposure_weighting: true

    The legacy schema is accepted for checkpoints trained before the rename::

        sam:
          mode: sfd
          role_source: motif
          gamma_motif: {...}
          exposure_correction: true

    Args:
        config: the full run config (OmegaConf node, dict, or object).

    Returns:
        A :class:`ScheduleConfig`.

    Raises:
        ValueError: if a legacy config selects the token-type role taxonomy
            (``role_source: token``), which the released code does not implement
            because it is not the method described in the paper.
    """
    schedule_cfg = _get(config, "schedule")
    if schedule_cfg is not None:
        mode = str(_get(schedule_cfg, "mode", "uniform")).lower()
        return ScheduleConfig(
            mode=_LEGACY_MODES.get(mode, mode),
            gamma=dict(_get(schedule_cfg, "gamma", {}) or {}),
            inverse_exposure_weighting=bool(
                _get(schedule_cfg, "inverse_exposure_weighting", False)
            ),
        )

    sam_cfg = _get(config, "sam")
    if sam_cfg is None:
        return ScheduleConfig()  # nothing configured -> uniform MDLM

    mode = _LEGACY_MODES.get(str(_get(sam_cfg, "mode", "off")).lower(), "uniform")
    role_source = str(_get(sam_cfg, "role_source", "motif")).lower()
    if mode == "motif_role" and role_source == "token":
        raise ValueError(
            "This checkpoint was trained with the legacy token-type role taxonomy "
            "(sam.role_source='token'), which assigns roles by token id "
            "(special / node_index / node_type / edge_type). That is an earlier "
            "prototype, not the method in the paper: MotifRole-Diff uses the four "
            "motif roles (special / interior / interface / syntax), which are not "
            "recoverable from a token id. The released code implements only the "
            "latter. Retrain with schedule.mode='motif_role' to use it."
        )
    return ScheduleConfig(
        mode=mode,
        gamma=dict(_get(sam_cfg, "gamma_motif", {}) or {}),
        inverse_exposure_weighting=bool(_get(sam_cfg, "exposure_correction", False)),
    )
