"""Tests for the schedule and the role prior. Skipped when torch is absent.

The central invariant checked here is the one Lemma 1 and Corollary 1 rest on:
setting every exponent to 1 must reduce the role-aware machinery *exactly* to
uniform MDLM, not approximately.
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from motifrole_diff.diffusion.schedules import (  # noqa: E402
    MotifRoleSchedule,
    UniformSchedule,
    build_schedule,
    effective_mask_prob,
    role_exposure,
)
from motifrole_diff.tokenizer.role_prior import (  # noqa: E402
    build_token_role_prior,
    gamma_per_token_id,
    one_hot_role_prior,
)
from motifrole_diff.tokenizer.roles import NUM_ROLES, MotifRole  # noqa: E402

GAMMA = {"special": 1.0, "interior": 1.065, "interface": 0.438, "syntax": 2.367}


# --------------------------------------------------------------------------- #
# Schedules
# --------------------------------------------------------------------------- #
def test_uniform_schedule_is_all_ones():
    schedule = UniformSchedule()
    assert torch.allclose(schedule.gamma_vector(), torch.ones(NUM_ROLES))
    assert schedule.is_uniform


def test_motif_schedule_places_gamma_by_role_id():
    schedule = MotifRoleSchedule(GAMMA)
    vector = schedule.gamma_vector()
    assert vector[int(MotifRole.INTERFACE)] == pytest.approx(0.438)
    assert vector[int(MotifRole.SYNTAX)] == pytest.approx(2.367)
    assert not schedule.is_uniform


def test_all_ones_motif_schedule_is_detected_as_uniform():
    """Corollary 1: flat criticality collapses to the baseline."""
    schedule = MotifRoleSchedule({r: 1.0 for r in ("special", "interior", "interface", "syntax")})
    assert schedule.is_uniform


def test_unspecified_roles_default_to_one():
    schedule = MotifRoleSchedule({"interface": 0.5})
    assert schedule.gamma_vector()[int(MotifRole.INTERIOR)] == pytest.approx(1.0)


def test_non_positive_gamma_is_rejected():
    with pytest.raises(ValueError, match="must be > 0"):
        MotifRoleSchedule({"interface": 0.0})


def test_legacy_mode_names_still_build():
    assert build_schedule("off").is_uniform
    assert not build_schedule("sfd", GAMMA).is_uniform


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError, match="unknown schedule mode"):
        build_schedule("nonsense")


def test_per_token_gamma_gathers_by_role():
    schedule = MotifRoleSchedule(GAMMA)
    roles = torch.tensor([[0, 1, 2, 3]])
    gathered = schedule.per_token_gamma(roles)
    assert gathered[0].tolist() == pytest.approx([1.0, 1.065, 0.438, 2.367], abs=1e-6)


def test_protected_role_is_masked_less_at_every_time():
    """gamma < 1 must lower the mask probability for all t, not just on average."""
    schedule = MotifRoleSchedule(GAMMA)
    sigma = torch.linspace(0.01, 5.0, 50)
    probs = effective_mask_prob(schedule, sigma)
    interface = probs[:, int(MotifRole.INTERFACE)]
    special = probs[:, int(MotifRole.SPECIAL)]  # gamma = 1, the uniform reference
    assert torch.all(interface < special)


def test_exposure_ordering_mirrors_gamma_ordering():
    schedule = MotifRoleSchedule(GAMMA)
    sigma = torch.linspace(1e-3, 5.0, 256)
    exposure = role_exposure(schedule, sigma)
    assert exposure[int(MotifRole.INTERFACE)] < exposure[int(MotifRole.INTERIOR)]
    assert exposure[int(MotifRole.INTERIOR)] < exposure[int(MotifRole.SYNTAX)]


# --------------------------------------------------------------------------- #
# Token-role prior
# --------------------------------------------------------------------------- #
def _corpus():
    """A tiny corpus where token 7 is genuinely role-ambiguous."""
    tokens = torch.tensor([[1, 7, 7, 9], [1, 7, 8, 9]])
    roles = torch.tensor(
        [
            [int(MotifRole.SYNTAX), int(MotifRole.INTERIOR), int(MotifRole.INTERFACE), 1],
            [int(MotifRole.SYNTAX), int(MotifRole.INTERFACE), int(MotifRole.INTERIOR), 1],
        ]
    )
    attention = torch.ones_like(tokens)
    return tokens, roles, attention


def test_prior_rows_are_distributions():
    tokens, roles, attention = _corpus()
    prior = build_token_role_prior(tokens, roles, attention, vocab_size=12)
    assert torch.allclose(prior.sum(dim=1), torch.ones(12))


def test_prior_captures_role_ambiguity():
    """Token 7 occurs three times: INTERIOR once, INTERFACE twice -> 1/3, 2/3.

    This is exactly why the prior cannot be read off a token id: the same id
    carries different roles depending on where the traversal is.
    """
    tokens, roles, attention = _corpus()
    prior = build_token_role_prior(tokens, roles, attention, vocab_size=12)
    assert prior[7, int(MotifRole.INTERIOR)] == pytest.approx(1 / 3)
    assert prior[7, int(MotifRole.INTERFACE)] == pytest.approx(2 / 3)


def test_unseen_tokens_fall_back_to_special():
    tokens, roles, attention = _corpus()
    prior = build_token_role_prior(tokens, roles, attention, vocab_size=12)
    assert prior[11, int(MotifRole.SPECIAL)] == pytest.approx(1.0)


def test_padding_is_excluded_from_the_prior():
    tokens = torch.tensor([[1, 7, 5, 5]])
    roles = torch.tensor([[3, 1, 0, 0]])
    attention = torch.tensor([[1, 1, 0, 0]])
    prior = build_token_role_prior(tokens, roles, attention, vocab_size=8)
    # Token 5 occurred only as padding, so it must look unseen.
    assert prior[5, int(MotifRole.SPECIAL)] == pytest.approx(1.0)


def test_prior_rejects_out_of_range_ids():
    tokens, roles, attention = _corpus()
    with pytest.raises(ValueError, match="exceeds vocab_size"):
        build_token_role_prior(tokens, roles, attention, vocab_size=5)


def test_gamma_lookup_matches_manual_marginalization():
    """gamma_i = sum_r P(r|v) gamma_r, the collapse used by the sampler."""
    tokens, roles, attention = _corpus()
    prior = build_token_role_prior(tokens, roles, attention, vocab_size=12)
    gamma_vector = MotifRoleSchedule(GAMMA).gamma_vector()
    lookup = gamma_per_token_id(prior, gamma_vector)
    expected = (1 / 3) * GAMMA["interior"] + (2 / 3) * GAMMA["interface"]
    assert lookup[7].item() == pytest.approx(expected, abs=1e-6)


def test_uniform_schedule_makes_the_lookup_constant():
    """With gamma == 1 everywhere, the prior cannot influence sampling."""
    tokens, roles, attention = _corpus()
    prior = build_token_role_prior(tokens, roles, attention, vocab_size=12)
    lookup = gamma_per_token_id(prior, UniformSchedule().gamma_vector())
    assert torch.allclose(lookup, torch.ones(12))


def test_one_hot_prior_is_a_valid_distribution():
    role_by_id = torch.tensor([0, 1, 2, 3, 1])
    prior = one_hot_role_prior(role_by_id)
    assert torch.allclose(prior.sum(dim=1), torch.ones(5))
    assert prior[2, int(MotifRole.INTERFACE)] == pytest.approx(1.0)
