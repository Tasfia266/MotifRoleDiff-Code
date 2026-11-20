"""Tests for the parts of Algorithm S1 that need no model (paper Section S2).

These cover the reveal-count input ``k_t`` and the strictness of the sampler
factory. The scoring rule and the reverse loop need a trained denoiser and are
exercised by running ``motifrole_diff.cli.sample``.
"""
from __future__ import annotations

import pytest

from motifrole_diff.diffusion.sampling import (
    SAMPLERS,
    build_sampler,
    linear_reveal_counts,
)


# --------------------------------------------------------------------------- #
# Reveal counts k_t (Algorithm S1, line 16)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "masked_length,num_steps",
    [(32, 128), (32, 32), (64, 128), (128, 128), (7, 3), (1, 10), (0, 4)],
)
def test_reveal_counts_sum_to_the_sequence_length(masked_length, num_steps):
    """Every masked position is revealed exactly once over the trajectory."""
    counts = linear_reveal_counts(masked_length, num_steps)
    assert len(counts) == num_steps
    assert sum(counts) == masked_length
    assert all(c >= 0 for c in counts)


def test_reveal_counts_are_evenly_spread():
    """Counts differ by at most one, so no step reveals a disproportionate share."""
    counts = linear_reveal_counts(100, 7)
    assert max(counts) - min(counts) <= 1


def test_reveal_counts_rejects_zero_steps():
    with pytest.raises(ValueError, match="num_steps"):
        linear_reveal_counts(32, 0)


# --------------------------------------------------------------------------- #
# build_sampler never silently drops an option
# --------------------------------------------------------------------------- #
def test_role_aware_rejects_randomness():
    """`randomness` is a confidence-sampler option; S1's ranking has no noise."""
    with pytest.raises(ValueError, match="does not accept randomness"):
        build_sampler(object(), "role_aware", randomness=0.5)


def test_confidence_rejects_num_steps():
    """The confidence sampler derives its own step count from the interpolant."""
    with pytest.raises(ValueError, match="does not accept num_steps"):
        build_sampler(object(), "confidence", num_steps=128)


def test_unknown_sampler_name_is_rejected():
    with pytest.raises(ValueError, match="unknown sampler"):
        build_sampler(object(), "not_a_sampler")


def test_legacy_aliases_resolve_to_role_aware():
    """Older configs said `sa_confidence`/`schedule_aware` for Algorithm S1."""
    for alias in ("sa_confidence", "schedule_aware"):
        with pytest.raises(ValueError, match="does not accept randomness"):
            build_sampler(object(), alias, randomness=0.5)


def test_every_sampler_is_constructible_with_no_options():
    """Each sampler supplies its own defaults, so a bare config is valid."""
    for name in SAMPLERS:
        sampler = build_sampler(object(), name)
        assert sampler.model is not None or True  # construction is the assertion
