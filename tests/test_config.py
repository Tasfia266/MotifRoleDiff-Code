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
