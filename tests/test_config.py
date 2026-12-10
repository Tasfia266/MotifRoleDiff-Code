"""Tests for config translation.

The important property: a checkpoint trained with the legacy ``sam:`` schema must
rebuild as the *same* schedule. If this silently degraded to uniform, the released
code would evaluate a baseline while reporting a role-aware model.
"""
from __future__ import annotations

import pytest

from motifrole_diff.utils.config import normalize_schedule_config

GAMMA = {"special": 1.0, "interior": 1.065, "interface": 0.438, "syntax": 2.367}


def test_released_schema_is_read_directly():
    config = {
        "schedule": {
            "mode": "motif_role",
            "gamma": GAMMA,
            "inverse_exposure_weighting": True,
        }
    }
    parsed = normalize_schedule_config(config)
    assert parsed.mode == "motif_role"
    assert parsed.gamma == GAMMA
    assert parsed.inverse_exposure_weighting is True


def test_legacy_sfd_schema_is_translated():
    """A legacy role-aware checkpoint must not come back as uniform."""
    config = {
        "sam": {
            "mode": "sfd",
            "role_source": "motif",
            "gamma_motif": GAMMA,
            "exposure_correction": True,
        }
    }
    parsed = normalize_schedule_config(config)
    assert parsed.mode == "motif_role"
    assert parsed.gamma == GAMMA
    assert parsed.inverse_exposure_weighting is True


def test_legacy_off_means_uniform():
    parsed = normalize_schedule_config({"sam": {"mode": "off", "role_source": "motif"}})
    assert parsed.mode == "uniform"
    assert parsed.gamma == {}


def test_missing_schedule_block_defaults_to_uniform():
    assert normalize_schedule_config({}).mode == "uniform"


def test_legacy_token_role_source_is_rejected_loudly():
    """The token-type taxonomy is a prototype, not the paper's method.

    Loading such a checkpoint must fail with an explanation rather than quietly
    applying motif-role exponents to a different role taxonomy.
    """
    config = {"sam": {"mode": "sfd", "role_source": "token", "gamma": {"node_index": 0.5}}}
    with pytest.raises(ValueError, match="token-type role taxonomy"):
        normalize_schedule_config(config)


def test_released_schema_wins_over_legacy():
    config = {
        "schedule": {"mode": "uniform"},
        "sam": {"mode": "sfd", "role_source": "motif", "gamma_motif": GAMMA},
    }
    assert normalize_schedule_config(config).mode == "uniform"

# --------------------------------------------------------------------------- #
# Configuration independence across the seven ablations of Table 6.
# --------------------------------------------------------------------------- #
#: (label, schedule mode, weighting flag) for each row of Table 6. The sampler is
#: an evaluation-time choice and is set in ``eval_configs/``, not here.
TABLE_6_ROWS = [
    ("SENT+Uniform", "uniform", False),
    ("mSENT+Uniform", "uniform", False),
    ("Uniform + Weighting", "uniform", True),
    ("Role-Aware Corrup.", "motif_role", False),
    ("Role-Aware +Sampler", "motif_role", False),
    ("Role-Aware +Weighting", "motif_role", True),
    ("MotifRole-Diff", "motif_role", True),
]


@pytest.mark.parametrize("label,mode,weighting", TABLE_6_ROWS, ids=[r[0] for r in TABLE_6_ROWS])
def test_each_table_6_row_configures_only_its_own_components(label, mode, weighting):
    """``schedule.mode`` and the weighting flag are read independently."""
    config = {
        "schedule": {
            "mode": mode,
            "gamma": {"interface": 0.438, "interior": 1.065, "syntax": 2.367},
            "inverse_exposure_weighting": weighting,
        }
    }
    cfg = normalize_schedule_config(config)
    assert cfg.mode == mode
    assert cfg.inverse_exposure_weighting is weighting

    pytest.importorskip("torch")
    from motifrole_diff.diffusion.schedules import build_schedule

    assert build_schedule(cfg.mode, cfg.gamma).is_uniform == (mode == "uniform")


def test_uniform_mode_does_not_suppress_the_weighting_flag():
    """The flag survives normalization untouched under a flat schedule."""
    cfg = normalize_schedule_config(
        {"schedule": {"mode": "uniform", "inverse_exposure_weighting": True}}
    )
    assert cfg.inverse_exposure_weighting is True


def test_legacy_exposure_correction_flag_survives_a_uniform_schedule():
    """Old ``sam:`` checkpoints reach the same condition through translation."""
    cfg = normalize_schedule_config(
        {"sam": {"mode": "off", "exposure_correction": True}}
    )
    assert cfg.mode == "uniform"
    assert cfg.inverse_exposure_weighting is True
