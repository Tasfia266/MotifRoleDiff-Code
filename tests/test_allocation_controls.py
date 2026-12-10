"""Rate-level allocation controls and budget accounting (paper Table S3).

Table S3 compares the derived schedule against alternative allocations "under
matched experimental conditions", sharing a masking budget. These tests check
the two properties that claim rests on: each control is a real, independently
derivable schedule, and each lands on the same frequency-weighted exposure as
the condition it is compared against.
"""
from __future__ import annotations

import pytest

from motifrole_diff.diffusion.allocation_controls import (
    ALLOCATION_CONTROLS,
    budget_of_config_gamma,
    budget_report,
    build_allocation,
    permute_criticalities,
    random_allocation,
    realized_budget,
    reverse_criticalities,
    reversed_criticality,
)
from motifrole_diff.diffusion.risk_allocation import (
    derive_gammas,
    rho_of_gamma_loglinear,
)
from motifrole_diff.tokenizer.roles import MotifRole

INTERIOR = int(MotifRole.INTERIOR)
INTERFACE = int(MotifRole.INTERFACE)
SYNTAX = int(MotifRole.SYNTAX)

#: Illustrative content-role shares. Any positive shares exercise the same code;
#: these are deliberately unequal so that a budget error cannot cancel out.
PI = {INTERIOR: 0.45, INTERFACE: 0.20, SYNTAX: 0.35}

#: A criticality vector with the paper's QM9 ordering: interface > interior > syntax.
CRIT = {INTERIOR: 0.96, INTERFACE: 1.78, SYNTAX: 0.42}

BUDGET = 0.5


# --------------------------------------------------------------------------- #
# Criticality transforms
# --------------------------------------------------------------------------- #
def test_reversal_flips_the_ranking_and_keeps_the_multiset():
    reversed_crit = reverse_criticalities(CRIT)
    assert sorted(reversed_crit.values()) == sorted(CRIT.values())
    assert reversed_crit[INTERFACE] == min(CRIT.values())
    assert reversed_crit[SYNTAX] == max(CRIT.values())
    assert reversed_crit[INTERIOR] == CRIT[INTERIOR]  # the median is its own opposite


def test_reversal_is_an_involution():
    assert reverse_criticalities(reverse_criticalities(CRIT)) == dict(CRIT)


def test_random_permutation_keeps_the_multiset():
    permuted = permute_criticalities(CRIT, seed=3)
    assert sorted(permuted.values()) == sorted(CRIT.values())


def test_random_permutation_is_deterministic_given_its_seed():
    assert permute_criticalities(CRIT, seed=7) == permute_criticalities(CRIT, seed=7)


def test_random_permutation_depends_on_the_seed():
    seen = {tuple(sorted(permute_criticalities(CRIT, seed=s).items())) for s in range(25)}
    assert len(seen) > 1


# --------------------------------------------------------------------------- #
# The control schedules
# --------------------------------------------------------------------------- #
def test_reversed_criticality_protects_the_least_critical_role():
    """The direction of the allocation flips: interface is now corrupted most."""
    derived = derive_gammas(PI, CRIT, rho_bar=BUDGET)
    control = reversed_criticality(PI, CRIT, rho_bar=BUDGET)

    assert derived[INTERFACE] < 1.0 < derived[SYNTAX]
    assert control[SYNTAX] < 1.0 < control[INTERFACE]


def test_reversed_criticality_differs_from_the_derived_schedule():
    assert reversed_criticality(PI, CRIT, rho_bar=BUDGET) != derive_gammas(
        PI, CRIT, rho_bar=BUDGET
    )


def test_random_allocation_is_deterministic_given_its_seed():
    assert random_allocation(PI, CRIT, seed=11, rho_bar=BUDGET) == random_allocation(
        PI, CRIT, seed=11, rho_bar=BUDGET
    )


def test_random_allocation_reaches_assignments_other_than_the_derived_one():
    derived = derive_gammas(PI, CRIT, rho_bar=BUDGET)
    assert any(
        random_allocation(PI, CRIT, seed=s, rho_bar=BUDGET) != derived
        for s in range(25)
    )


@pytest.mark.parametrize("control", ALLOCATION_CONTROLS)
def test_every_named_control_is_independently_derivable(control):
    gammas = build_allocation(control, PI, CRIT, seed=1, rho_bar=BUDGET)
    assert set(gammas) == set(PI)
    assert all(g > 0 for g in gammas.values())


def test_unknown_control_is_rejected():
    with pytest.raises(ValueError, match="unknown allocation control"):
        build_allocation("shuffle_everything", PI, CRIT)


# --------------------------------------------------------------------------- #
# Budget preservation -- the "matched masking budget" claim of Table S3
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("control", ALLOCATION_CONTROLS)
def test_each_control_hits_the_target_budget(control):
    """Permuting criticalities and re-solving keeps the budget constraint binding."""
    report = budget_report(PI, CRIT, control=control, seed=5, rho_bar=BUDGET)
    assert report["budget"]["raw"] == pytest.approx(BUDGET, abs=1e-6)


@pytest.mark.parametrize("control", ALLOCATION_CONTROLS)
def test_controls_share_the_budget_with_the_derived_schedule(control):
    """Every condition solves the same constraint, so all land on one budget.

    Compared on the solved exponents, i.e. before the clip box is applied. A clip
    is the one step that can move a schedule off its target, and
    :func:`test_budget_is_reported_before_and_after_clipping` covers that case;
    a schedule left unclipped reaches the target exactly, as
    :func:`test_an_unclipped_schedule_stays_on_budget_through_the_whole_pipeline`
    shows for the paper's own exponents.
    """
    reference = budget_report(PI, CRIT, control="none", rho_bar=BUDGET)
    control_report = budget_report(PI, CRIT, control=control, seed=5, rho_bar=BUDGET)
    assert control_report["budget"]["raw"] == pytest.approx(
        reference["budget"]["raw"], abs=1e-6
    )


def test_budget_is_reported_before_and_after_clipping():
    """A clip moves the realized budget away from its target, and that is visible."""
    tight = budget_report(PI, CRIT, rho_bar=BUDGET, gamma_min=0.9, gamma_max=1.1)
    assert tight["clipped_roles"]
    assert tight["budget"]["raw"] == pytest.approx(BUDGET, abs=1e-6)
    assert tight["budget"]["clipped"] != pytest.approx(BUDGET, abs=1e-6)


def test_no_clipping_leaves_the_budget_untouched():
    report = budget_report(PI, CRIT, rho_bar=BUDGET, gamma_min=0.01, gamma_max=100.0)
    assert report["clipped_roles"] == []
    assert report["budget"]["clipped"] == pytest.approx(BUDGET, abs=1e-6)


def test_rounding_to_config_precision_barely_moves_the_budget():
    report = budget_report(PI, CRIT, rho_bar=BUDGET, decimals=3)
    assert report["budget"]["rounded"] == pytest.approx(
        report["budget"]["clipped"], abs=1e-3
    )


def test_permuting_exponents_between_unequal_roles_moves_the_budget():
    """Why the controls permute criticalities rather than the exponents themselves.

    A fixed permutation of role identities keeps the multiset of rates but not the
    budget, because the rates land on roles of different frequency.
    """
    derived = derive_gammas(PI, CRIT, rho_bar=BUDGET)
    swapped = {INTERIOR: derived[INTERFACE], INTERFACE: derived[INTERIOR],
               SYNTAX: derived[SYNTAX]}
    assert sorted(swapped.values()) == sorted(derived.values())
    assert realized_budget(PI, swapped) != pytest.approx(
        realized_budget(PI, derived), abs=1e-6
    )


def test_uniform_schedule_realizes_the_uniform_budget():
    assert realized_budget(PI, {r: 1.0 for r in PI}) == pytest.approx(0.5)


def test_realized_budget_renormalizes_the_frequencies():
    unnormalized = {r: 10.0 * v for r, v in PI.items()}
    gammas = derive_gammas(PI, CRIT, rho_bar=BUDGET)
    assert realized_budget(unnormalized, gammas) == pytest.approx(
        realized_budget(PI, gammas)
    )


def test_realized_budget_requires_matching_roles():
    with pytest.raises(ValueError, match="same roles"):
        realized_budget(PI, {INTERIOR: 1.0})


def test_budget_of_a_config_gamma_block_matches_the_derivation():
    gammas = derive_gammas(PI, CRIT, rho_bar=BUDGET)
    block = {MotifRole(r).name.lower(): g for r, g in gammas.items()}
    assert budget_of_config_gamma(PI, block) == pytest.approx(
        realized_budget(PI, gammas)
    )


def test_budget_of_a_config_gamma_block_ignores_unmeasured_special():
    """Configs list ``special``; it is not part of the content-role budget."""
    gammas = derive_gammas(PI, CRIT, rho_bar=BUDGET)
    block = {"special": 1.0, **{MotifRole(r).name.lower(): g for r, g in gammas.items()}}
    assert budget_of_config_gamma(PI, block) == pytest.approx(
        realized_budget(PI, gammas)
    )


def test_an_unclipped_schedule_stays_on_budget_through_the_whole_pipeline():
    """The paper's shipped exponents sit strictly inside the clip box.

    Every trained condition uses ``eta = 2``, where no role reaches ``0.25`` or
    ``4.0`` on any of the three datasets, so solving, clipping and rounding to
    config precision all leave the schedule on its target budget.
    """
    report = budget_report(PI, CRIT, rho_bar=BUDGET, eta=0.5)
    assert report["clipped_roles"] == []
    for stage in ("raw", "clipped", "rounded"):
        assert report["budget"][stage] == pytest.approx(BUDGET, abs=1e-3)


def test_exposure_curve_is_the_one_the_budget_is_defined_with():
    assert rho_of_gamma_loglinear(1.0) == pytest.approx(0.5)
