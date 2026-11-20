"""Risk-optimal allocation of a fixed masking budget (paper Theorem 1, Prop. 1).

This module turns two measurements -- per-role denoising difficulty ``D_r`` and
per-role graph-level perturbation impact ``I_r`` -- into the per-role corruption
exponents ``gamma_r`` that define MotifRole-Diff. It is the executable form of the
paper's Theoretical Analysis, and it is deliberately free of any dependency on
the model, the data or a GPU: it takes numbers in and returns numbers out, so the
derivation can be re-run and audited on a laptop.

The chain, following the paper:

1. **Criticality** (Eq. 6). ``c_r = I_r * eps_r``, estimated by the plug-in
   ``C_r = Norm(D_r) * Norm(I_r)``. A product, not a sum, so a role that is
   extreme on only one axis does not dominate the allocation.
2. **Constrained allocation** (Eq. 7). Minimize the criticality-weighted exposure
   ``sum_r pi_r c_r rho_r`` subject to a fixed budget ``sum_r pi_r rho_r = rho_bar``
   and a box ``rho_min <= rho_r <= rho_max``. The objective is linear, so the
   optimum is the water-filling vertex of :func:`solve_waterfilling`.
3. **Smooth allocation** (Eq. 8-9). The threshold rule is too sharp to train with,
   so a KL penalty against uniform is added. The unique minimizer is
   ``rho_r = sigmoid(logit(rho_bar) + eta (lambda - c_r))``
   (:func:`solve_smooth_allocation`), with ``eta`` interpolating from uniform MDLM
   (``eta -> 0``) to the threshold rule (``eta -> inf``).
4. **Back to exponents**. ``rho(gamma)`` is strictly increasing, so
   ``gamma_r = rho^{-1}(rho_r)`` inherits the ordering (Theorem 1 (iii)).

Only ``eta`` is a free hyperparameter; everything else is measured. The paper uses
``eta = 2`` for all three datasets.

Which solver is actually used
-----------------------------
Step 3 is the production path. :func:`derive_gammas` -- the entry point used by
``scripts/derive_schedule.py`` and ``scripts/eta_sensitivity.py``, and so the
origin of every ``gamma`` shipped in ``motifrole_diff/configs/`` -- calls
:func:`solve_smooth_allocation` and never :func:`solve_waterfilling`.

:func:`solve_waterfilling` is reference code. Outside its tests nothing calls it.
It is the exact optimum of step 2 and the ``eta -> inf`` limit of step 3, i.e. the
threshold rule that Eq. 8-9 deliberately regularizes *away from*: too sharp to
train with, since it pins every role to a box corner. It is implemented so
Theorem 1 is executable and so the smooth schedule can be compared against the
rule it softens -- not because any reported result depends on it.

Note that the two solvers are not parameterized in the same units. ``rho_min`` /
``rho_max`` bound :func:`solve_waterfilling` in **exposure**, whereas
:func:`derive_gammas` clips in **gamma** after inverting, via ``gamma_min`` /
``gamma_max``. Under the log-linear curve the defaults correspond:
``gamma in [0.25, 4]`` maps to ``rho in [0.2, 0.8]``. To compare the two
directly, convert the box with :func:`rho_of_gamma_loglinear` at the call site
rather than passing gamma bounds to the water-filling solver.
"""
from __future__ import annotations

import math
from typing import Callable, Mapping, Sequence

from motifrole_diff.tokenizer.roles import CONTENT_ROLES, MotifRole, role_id

#: Default regularization strength of Eq. 9, as used throughout the paper.
DEFAULT_ETA: float = 2.0

#: Default box on the exponents. Keeps the derived schedule in a range where the
#: first-order assumption behind Eq. 5 is reasonable and training stays stable.
DEFAULT_GAMMA_MIN: float = 0.25
DEFAULT_GAMMA_MAX: float = 4.0


# --------------------------------------------------------------------------- #
# Exposure curve rho(gamma)
# --------------------------------------------------------------------------- #
def rho_of_gamma_loglinear(gamma: float) -> float:
    """Exposure ``rho(gamma) = E_t[1 - exp(-gamma * sigma(t))]``, in closed form.

    For the log-linear noise schedule used throughout (``alpha_t = 1 - t``, i.e.
    ``sigma(t) = -log(1 - t)``) the expectation over ``t ~ U(0, 1)`` is exact::

        E_t[1 - (1 - t)^gamma] = 1 - 1/(gamma + 1) = gamma / (gamma + 1)

    In particular ``rho(1) = 1/2``, so the uniform-MDLM budget is ``rho_bar = 0.5``.
    """
    if gamma <= 0:
        raise ValueError(f"gamma must be > 0, got {gamma}")
    return gamma / (gamma + 1.0)


def gamma_of_rho_loglinear(rho: float) -> float:
    """Inverse of :func:`rho_of_gamma_loglinear`: ``gamma = rho / (1 - rho)``."""
    if not 0.0 < rho < 1.0:
        raise ValueError(f"rho must lie in (0, 1), got {rho}")
    return rho / (1.0 - rho)


def invert_exposure_numerically(
    rho_target: float,
    rho_of_gamma: Callable[[float], float],
    lo: float = 1e-3,
    hi: float = 50.0,
    iterations: int = 60,
) -> float:
    """Invert an arbitrary monotone ``rho(gamma)`` by bisection.

    Use this when the noise schedule is not the log-linear one and no closed form
    is available. ``rho`` is strictly increasing in ``gamma`` (Theorem 1 (iii)), so
    bisection is guaranteed to converge.
    """
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        if rho_of_gamma(mid) < rho_target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# --------------------------------------------------------------------------- #
# Criticality
# --------------------------------------------------------------------------- #
def normalize_mean(values: Mapping[int, float]) -> dict[int, float]:
    """Scale-free normalization: divide by the mean over the given roles.

    Mean-normalization rather than min-max, because min-max sends the smallest
    role to exactly zero, which would wipe out the product in Eq. 6 and make one
    role's criticality identically zero regardless of its other axis.
    """
    items = list(values.items())
    mu = sum(v for _, v in items) / len(items)
    if mu <= 0:
        return {k: 1.0 for k, _ in items}
    return {k: v / mu for k, v in items}


def criticality(
    difficulty: Mapping[int, float],
    impact: Mapping[int, float],
) -> dict[int, float]:
    """Plug-in role criticality ``C_r = Norm(D_r) * Norm(I_r)`` (Eq. 6).

    Args:
        difficulty: measured denoising difficulty ``D_r`` per role id (probe NLL).
        impact: measured graph-level impact ``I_r`` per role id, i.e.
            ``P(decoded graph invalid or disconnected | one role-r token corrupted)``.

    Returns:
        Normalized criticality per role id.
    """
    if set(difficulty) != set(impact):
        raise ValueError("difficulty and impact must cover the same roles")
    d_norm, i_norm = normalize_mean(difficulty), normalize_mean(impact)
    return {r: d_norm[r] * i_norm[r] for r in difficulty}


# --------------------------------------------------------------------------- #
# Allocation
# --------------------------------------------------------------------------- #
def solve_smooth_allocation(
    frequencies: Mapping[int, float],
    criticalities: Mapping[int, float],
    rho_bar: float,
    eta: float = DEFAULT_ETA,
    iterations: int = 200,
) -> tuple[float, dict[int, float]]:
    """Smooth risk-optimal exposures (Proposition 1, Eq. 9).

    Solves ``rho_r = sigmoid(logit(rho_bar) + eta (lambda - c_r))`` for the budget
    multiplier ``lambda`` such that the frequency-weighted mean exposure equals
    ``rho_bar``. The left-hand side is smooth and strictly monotone in ``lambda``,
    so bisection converges to the unique root.

    Args:
        frequencies: role frequency ``pi_r`` per role id (need not sum to 1; they
            are renormalized over the roles present).
        criticalities: ``c_r`` per role id.
        rho_bar: the fixed masking budget, i.e. the uniform-MDLM exposure.
        eta: regularization strength. ``eta = 0`` returns uniform exposures.
        iterations: bisection steps.

    Returns:
        ``(lambda, {role_id: rho_r})``.
    """
    roles = sorted(criticalities)
    if eta == 0.0:
        return 0.0, {r: rho_bar for r in roles}
    if not 0.0 < rho_bar < 1.0:
        raise ValueError(f"rho_bar must lie in (0, 1), got {rho_bar}")

    z0 = math.log(rho_bar / (1.0 - rho_bar))
    sigmoid = lambda x: 1.0 / (1.0 + math.exp(-x))  # noqa: E731
    weight_sum = sum(frequencies[r] for r in roles)

    def exposures(lam: float) -> dict[int, float]:
        return {r: sigmoid(z0 + eta * (lam - criticalities[r])) for r in roles}

    def weighted_budget(lam: float) -> float:
        rho = exposures(lam)
        return sum(frequencies[r] * rho[r] for r in roles) / weight_sum

    lo, hi = -50.0, 50.0
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        if weighted_budget(mid) < rho_bar:
            lo = mid
        else:
            hi = mid
    lam = 0.5 * (lo + hi)
    return lam, exposures(lam)


def solve_waterfilling(
    frequencies: Mapping[int, float],
    criticalities: Mapping[int, float],
    rho_bar: float,
    rho_min: float,
    rho_max: float,
) -> dict[int, float]:
    """Exact minimizer of the linear objective (Theorem 1), for reference.

    The objective of Eq. 7 is linear on a budget box, so the optimum is a vertex:
    roles with ``c_r`` above the budget multiplier are pushed to ``rho_min``
    (protected) and the rest to ``rho_max``, with at most one role left partially
    allocated to make the budget bind exactly.

    This is the ``eta -> inf`` limit of :func:`solve_smooth_allocation` and is too
    sharp to train with; it is provided so the smooth schedule can be compared
    against the rule it regularizes. **It is not part of the derivation**:
    :func:`derive_gammas` uses the smooth solver, so no schedule shipped with this
    package and no number in the paper comes from here.

    Args:
        frequencies: role frequency ``pi_r`` per role id.
        criticalities: ``c_r`` per role id.
        rho_bar: the fixed masking budget.
        rho_min: lower bound on exposure -- *not* on gamma. Convert a gamma box
            with :func:`rho_of_gamma_loglinear` before passing it here.
        rho_max: upper bound on exposure, same units.

    Returns:
        ``{role_id: rho_r}``, exposures rather than exponents. Pass them through
        :func:`gamma_of_rho_loglinear` to get comparable exponents.

    Raises:
        ValueError: if ``rho_bar`` lies outside the feasible box.
    """
    roles = sorted(criticalities, key=lambda r: -criticalities[r])  # most critical first
    weight_sum = sum(frequencies[r] for r in roles)
    budget = rho_bar * weight_sum  # total pi-weighted exposure to distribute

    # Start everything at the floor, then raise the least critical roles.
    rho = {r: rho_min for r in roles}
    remaining = budget - sum(frequencies[r] * rho_min for r in roles)
    if remaining < -1e-9:
        raise ValueError("budget is below the feasible box minimum")

    for r in reversed(roles):  # least critical first
        headroom = frequencies[r] * (rho_max - rho_min)
        take = min(headroom, max(remaining, 0.0))
        rho[r] = rho_min + (take / frequencies[r] if frequencies[r] > 0 else 0.0)
        remaining -= take
    if remaining > 1e-9:
        raise ValueError("budget exceeds the feasible box maximum")
    return rho


def derive_gammas(
    frequencies: Mapping[int, float],
    criticalities: Mapping[int, float],
    rho_bar: float = 0.5,
    eta: float = DEFAULT_ETA,
    gamma_min: float = DEFAULT_GAMMA_MIN,
    gamma_max: float = DEFAULT_GAMMA_MAX,
    rho_of_gamma: Callable[[float], float] | None = None,
) -> dict[int, float]:
    """Full derivation: criticalities -> exposures -> clipped exponents.

    Args:
        frequencies: ``pi_r`` per role id.
        criticalities: ``c_r`` per role id.
        rho_bar: masking budget; 0.5 for the log-linear schedule.
        eta: regularization strength of Eq. 9.
        gamma_min: lower clip on the exponents.
        gamma_max: upper clip on the exponents.
        rho_of_gamma: exposure curve. Defaults to the closed-form log-linear one;
            pass a callable to use a different noise schedule, in which case the
            inversion falls back to bisection.

    Returns:
        ``{role_id: gamma_r}`` for the roles supplied.
    """
    _, rho_star = solve_smooth_allocation(
        frequencies, criticalities, rho_bar=rho_bar, eta=eta
    )
    if rho_of_gamma is None:
        invert = gamma_of_rho_loglinear
    else:
        invert = lambda rho: invert_exposure_numerically(rho, rho_of_gamma)  # noqa: E731
    return {r: min(max(invert(rho), gamma_min), gamma_max) for r, rho in rho_star.items()}


def derive_schedule_from_measurements(
    frequencies: Mapping[int, float],
    difficulty: Mapping[int, float],
    impact: Mapping[int, float],
    rho_bar: float = 0.5,
    eta: float = DEFAULT_ETA,
    gamma_min: float = DEFAULT_GAMMA_MIN,
    gamma_max: float = DEFAULT_GAMMA_MAX,
    rho_of_gamma: Callable[[float], float] | None = None,
) -> dict:
    """End-to-end derivation, returning everything needed to reproduce it.

    The ``special`` control role is excluded from the allocation and pinned at
    ``gamma = 1``: it carries no molecular content, so corrupting it differently
    would not trade off against anything in Eq. 7.

    Returns:
        A dict with the normalized criticalities, the solved exposures, and a
        ``gamma`` mapping keyed by role *name* (ready to drop into a config file).
    """
    content = [int(r) for r in CONTENT_ROLES]
    missing = [r for r in content if r not in difficulty or r not in impact]
    if missing:
        names = ", ".join(MotifRole(r).name.lower() for r in missing)
        raise ValueError(f"missing measurements for content role(s): {names}")

    crit = criticality(
        {r: difficulty[r] for r in content}, {r: impact[r] for r in content}
    )
    lam, rho_star = solve_smooth_allocation(
        {r: frequencies[r] for r in content}, crit, rho_bar=rho_bar, eta=eta
    )
    gammas = derive_gammas(
        {r: frequencies[r] for r in content},
        crit,
        rho_bar=rho_bar,
        eta=eta,
        gamma_min=gamma_min,
        gamma_max=gamma_max,
        rho_of_gamma=rho_of_gamma,
    )
    name = lambda r: MotifRole(r).name.lower()  # noqa: E731
    return {
        "eta": eta,
        "rho_bar": rho_bar,
        "lambda": lam,
        "pi": {name(r): frequencies[r] for r in content},
        "difficulty": {name(r): difficulty[r] for r in content},
        "impact": {name(r): impact[r] for r in content},
        "criticality": {name(r): crit[r] for r in content},
        "rho_star": {name(r): rho_star[r] for r in content},
        # 'special' is a control role, held at the uniform rate by construction.
        "gamma": {"special": 1.0, **{name(r): round(gammas[r], 3) for r in content}},
    }


def gamma_dict_to_role_ids(gamma: Mapping[str, float]) -> dict[int, float]:
    """Convert a ``{role_name: gamma}`` config mapping to ``{role_id: gamma}``."""
    return {role_id(k): float(v) for k, v in gamma.items()}


def eta_sweep(
    frequencies: Mapping[int, float],
    criticalities: Mapping[int, float],
    etas: Sequence[float],
    rho_bar: float = 0.5,
    gamma_min: float = DEFAULT_GAMMA_MIN,
    gamma_max: float = DEFAULT_GAMMA_MAX,
) -> list[dict]:
    """Re-derive the schedule across ``eta`` without re-measuring anything.

    Reproduces Supplementary Table S5: ``eta`` sets the *magnitude* of the
    reallocation, never its direction, and ``eta = 0`` returns uniform MDLM.
    """
    rows = []
    for eta in etas:
        gammas = derive_gammas(
            frequencies, criticalities, rho_bar=rho_bar, eta=eta,
            gamma_min=gamma_min, gamma_max=gamma_max,
        )
        rows.append(
            {"eta": eta, **{MotifRole(r).name.lower(): round(g, 3) for r, g in gammas.items()}}
        )
    return rows
