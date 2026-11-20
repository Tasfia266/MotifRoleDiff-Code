"""Tests for the schedule derivation (paper Theorem 1, Proposition 1, Eq. 9).

These are the paper's own claims, written as assertions. They need no torch, no
GPU and no data, so the theoretical core stays checkable anywhere.
"""
from __future__ import annotations

import math

import pytest

from motifrole_diff.diffusion.risk_allocation import (
    criticality,
    derive_gammas,
    derive_schedule_from_measurements,
    eta_sweep,
    gamma_of_rho_loglinear,
    invert_exposure_numerically,
    normalize_mean,
    rho_of_gamma_loglinear,
    solve_smooth_allocation,
    solve_waterfilling,
)
from motifrole_diff.tokenizer.roles import MotifRole

INTERIOR, INTERFACE, SYNTAX = (
    int(MotifRole.INTERIOR),
    int(MotifRole.INTERFACE),
    int(MotifRole.SYNTAX),
)

# Measured values reported in the paper: Table 2 (QM9 difficulty) and Table S2
# (single-token perturbation impact).
DIFFICULTY = {INTERIOR: 0.261, INTERFACE: 0.497, SYNTAX: 0.120}
IMPACT = {INTERIOR: 0.620, INTERFACE: 0.759, SYNTAX: 0.566}
FREQUENCIES = {INTERIOR: 0.45, INTERFACE: 0.20, SYNTAX: 0.35}


# --------------------------------------------------------------------------- #
# Exposure curve
# --------------------------------------------------------------------------- #
def test_uniform_budget_is_one_half():
    """rho(1) = 1/2 for the log-linear schedule, so the budget is 0.5."""
    assert rho_of_gamma_loglinear(1.0) == pytest.approx(0.5)


def test_exposure_is_strictly_increasing_in_gamma():
    """Theorem 1 (iii) relies on rho(gamma) being strictly increasing."""
    values = [rho_of_gamma_loglinear(g) for g in (0.25, 0.5, 1.0, 2.0, 4.0)]
    assert all(a < b for a, b in zip(values, values[1:]))


def test_exposure_inverse_round_trips():
    for gamma in (0.25, 0.5, 1.0, 2.37, 4.0):
        assert gamma_of_rho_loglinear(rho_of_gamma_loglinear(gamma)) == pytest.approx(gamma)


def test_numeric_inversion_matches_closed_form():
    """The bisection fallback agrees with the analytic inverse."""
    for gamma in (0.3, 1.0, 3.5):
        rho = rho_of_gamma_loglinear(gamma)
        numeric = invert_exposure_numerically(rho, rho_of_gamma_loglinear)
        assert numeric == pytest.approx(gamma, abs=1e-3)


def test_rejects_non_positive_gamma():
    with pytest.raises(ValueError):
        rho_of_gamma_loglinear(0.0)


# --------------------------------------------------------------------------- #
# Criticality (Eq. 6)
# --------------------------------------------------------------------------- #
def test_mean_normalization_preserves_ranking_and_positivity():
    normalized = normalize_mean(DIFFICULTY)
    assert all(v > 0 for v in normalized.values())
    assert sorted(normalized, key=normalized.get) == sorted(DIFFICULTY, key=DIFFICULTY.get)
    assert sum(normalized.values()) == pytest.approx(len(normalized))


def test_interface_is_the_most_critical_role():
    """RQ1: both axes agree that interface is the most critical role."""
    crit = criticality(DIFFICULTY, IMPACT)
    assert max(crit, key=crit.get) == INTERFACE


def test_criticality_requires_matching_roles():
    with pytest.raises(ValueError):
        criticality(DIFFICULTY, {INTERIOR: 0.5})


# --------------------------------------------------------------------------- #
# Allocation (Theorem 1, Proposition 1)
# --------------------------------------------------------------------------- #
def test_eta_zero_recovers_uniform_mdlm():
    """Corollary 1 / Eq. 9 limit: eta -> 0 is exactly uniform MDLM."""
    gammas = derive_gammas(FREQUENCIES, criticality(DIFFICULTY, IMPACT), eta=0.0)
    for gamma in gammas.values():
        assert gamma == pytest.approx(1.0)


def test_flat_criticality_gives_uniform_schedule():
    """Corollary 1: if criticalities are equal, uniform is optimal."""
    flat = {INTERIOR: 1.0, INTERFACE: 1.0, SYNTAX: 1.0}
    gammas = derive_gammas(FREQUENCIES, flat, eta=2.0)
    for gamma in gammas.values():
        assert gamma == pytest.approx(1.0, abs=1e-6)


def test_allocation_protects_the_most_critical_role():
    """Proposition 1: exposure is strictly decreasing in criticality."""
    crit = criticality(DIFFICULTY, IMPACT)
    gammas = derive_gammas(FREQUENCIES, crit, eta=2.0)
    assert gammas[INTERFACE] < 1.0 < gammas[SYNTAX]
    # Ordering of gamma is the reverse of the ordering of criticality.
    by_criticality = sorted(crit, key=crit.get)
    by_gamma = sorted(gammas, key=gammas.get, reverse=True)
    assert by_criticality == by_gamma


def test_budget_constraint_is_satisfied():
    """Eq. 7: the frequency-weighted mean exposure equals the budget."""
    crit = criticality(DIFFICULTY, IMPACT)
    _, rho = solve_smooth_allocation(FREQUENCIES, crit, rho_bar=0.5, eta=2.0)
    weighted = sum(FREQUENCIES[r] * rho[r] for r in rho) / sum(FREQUENCIES.values())
    assert weighted == pytest.approx(0.5, abs=1e-6)


def test_eta_sets_magnitude_not_direction():
    """Table S5: every eta > 0 preserves the role ordering."""
    crit = criticality(DIFFICULTY, IMPACT)
    rows = eta_sweep(FREQUENCIES, crit, [0.5, 1.0, 2.0, 4.0, 8.0])
    for row in rows:
        assert row["interface"] < 1.0, f"interface not protected at eta={row['eta']}"
        assert row["syntax"] > 1.0, f"syntax not corrupted more at eta={row['eta']}"
    # Protection deepens monotonically as eta grows.
    interface = [row["interface"] for row in rows]
    assert all(a >= b for a, b in zip(interface, interface[1:]))


def test_gammas_respect_the_clip_box():
    crit = criticality(DIFFICULTY, IMPACT)
    gammas = derive_gammas(FREQUENCIES, crit, eta=50.0, gamma_min=0.25, gamma_max=4.0)
    assert all(0.25 <= g <= 4.0 for g in gammas.values())


def test_waterfilling_is_a_vertex_solution():
    """Theorem 1: the linear objective's optimum sits on the box boundary."""
    crit = criticality(DIFFICULTY, IMPACT)
    rho = solve_waterfilling(FREQUENCIES, crit, rho_bar=0.5, rho_min=0.2, rho_max=0.8)
    # The most critical role is pushed to the floor.
    assert rho[INTERFACE] == pytest.approx(0.2)
    weighted = sum(FREQUENCIES[r] * rho[r] for r in rho) / sum(FREQUENCIES.values())
    assert weighted == pytest.approx(0.5, abs=1e-6)


def test_waterfilling_rejects_infeasible_budget():
    crit = criticality(DIFFICULTY, IMPACT)
    with pytest.raises(ValueError):
        solve_waterfilling(FREQUENCIES, crit, rho_bar=0.95, rho_min=0.2, rho_max=0.8)


# --------------------------------------------------------------------------- #
# End-to-end derivation
# --------------------------------------------------------------------------- #
def test_full_derivation_shape_and_control_role():
    result = derive_schedule_from_measurements(FREQUENCIES, DIFFICULTY, IMPACT, eta=2.0)
    assert result["gamma"]["special"] == 1.0, "the control role must stay at gamma = 1"
    assert set(result["gamma"]) == {"special", "interior", "interface", "syntax"}
    assert result["gamma"]["interface"] < 1.0
    for key in ("pi", "criticality", "rho_star", "lambda", "eta"):
        assert key in result


def test_derivation_reports_missing_measurements():
    with pytest.raises(ValueError, match="syntax"):
        derive_schedule_from_measurements(
            FREQUENCIES,
            {INTERIOR: 0.2, INTERFACE: 0.5},
            {INTERIOR: 0.6, INTERFACE: 0.7},
        )


def test_no_generation_metric_enters_the_derivation():
    """RQ2: the schedule depends only on difficulty, impact and frequency.

    Perturbing nothing but those inputs must change the schedule, and identical
    inputs must reproduce it exactly -- the derivation is deterministic.
    """
    first = derive_schedule_from_measurements(FREQUENCIES, DIFFICULTY, IMPACT, eta=2.0)
    second = derive_schedule_from_measurements(FREQUENCIES, DIFFICULTY, IMPACT, eta=2.0)
    assert first["gamma"] == second["gamma"]

    # Making interface harder must protect it further. Compare the solved
    # exposures rather than the exponents, since at eta = 2 interface is already
    # at the clip floor and the clip would mask the change.
    harder_interface = dict(DIFFICULTY)
    harder_interface[INTERFACE] *= 2
    changed = derive_schedule_from_measurements(FREQUENCIES, harder_interface, IMPACT, eta=2.0)
    assert changed["rho_star"]["interface"] < first["rho_star"]["interface"]
    assert changed["criticality"]["interface"] > first["criticality"]["interface"]


def test_stability_to_noisy_criticality_estimates():
    """Theorem S1: a delta perturbation moves the solution by O(eta * delta)."""
    crit = criticality(DIFFICULTY, IMPACT)
    delta, eta = 0.01, 2.0
    _, base = solve_smooth_allocation(FREQUENCIES, crit, rho_bar=0.5, eta=eta)
    perturbed_crit = {r: c + delta for r, c in crit.items()}
    _, perturbed = solve_smooth_allocation(FREQUENCIES, perturbed_crit, rho_bar=0.5, eta=eta)
    worst = max(abs(perturbed[r] - base[r]) for r in base)
    # sigma' <= 1/4, so the bound is eta * delta / 4 up to the multiplier shift.
    assert worst <= eta * delta, f"perturbation {worst} exceeded the O(eta*delta) bound"
