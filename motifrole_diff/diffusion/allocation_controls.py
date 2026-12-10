"""Alternative corruption allocations, and the budget accounting that matches them.

Paper Table S3 asks whether MotifRole-Diff's gain comes from *structural
criticality* or merely from corrupting some roles more than others. It answers
that with four alternatives to the risk-optimal schedule, all trained and
evaluated under matched conditions. Two of them change which *rates* the roles
receive and live here; the other two scramble which *tokens* carry which role
label and live in :mod:`motifrole_diff.diffusion.role_controls`:

======================= ================================================= ==================
Table S3 row            What is destroyed                                 Implemented by
======================= ================================================= ==================
Random allocation       criticality -> rate assignment, kept arbitrary    :func:`random_allocation`
Per-molecule shuffle    token -> role alignment, within each molecule     ``role_controls``
Global role shuffle     token -> role alignment, across the corpus        ``role_controls``
Reversed criticality    the *direction* of the allocation                 :func:`reversed_criticality`
Role-Aware Corruption   nothing; the derived schedule itself              :func:`motifrole_diff.diffusion.risk_allocation.derive_gammas`
======================= ================================================= ==================

Budget preservation
-------------------
Table S3's conditions share a masking budget. That is a constraint on exposure,
not on exponents: the budget is the frequency-weighted mean exposure

.. math::
    \\bar\\rho = \\sum_r \\pi_r \\rho(\\gamma_r),
    \\qquad \\rho(\\gamma) = \\gamma / (\\gamma + 1),

so permuting a set of exponents between roles of *different* frequency moves the
budget even though the multiset of rates is unchanged. Both controls here
therefore permute **criticalities** and re-solve Eq. 9 rather than permuting the
exponents directly: the solver finds the budget multiplier ``lambda`` that makes
the constraint bind, so each control lands on the target budget by construction
and the comparison stays matched. :func:`budget_report` measures what was
actually achieved, including the effect of clipping.
"""
from __future__ import annotations

import random
from typing import Callable, Mapping, Sequence

from motifrole_diff.diffusion.risk_allocation import (
    DEFAULT_ETA,
    DEFAULT_GAMMA_MAX,
    DEFAULT_GAMMA_MIN,
    gamma_of_rho_loglinear,
    invert_exposure_numerically,
    rho_of_gamma_loglinear,
    solve_smooth_allocation,
)
from motifrole_diff.tokenizer.roles import ROLE_NAMES, MotifRole

#: Allocation controls selectable by name, i.e. the rate-level rows of Table S3.
ALLOCATION_CONTROLS = ("none", "random", "reversed")


# --------------------------------------------------------------------------- #
# Criticality transforms
# --------------------------------------------------------------------------- #
def reverse_criticalities(criticalities: Mapping[int, float]) -> dict[int, float]:
    """Give each role the criticality of its opposite in the criticality ranking.

    The most critical role takes the least critical role's value and vice versa,
    so the *ordering* flips while the multiset of criticalities is untouched. On
    QM9 this hands interface the syntax criticality, which turns the protected
    role into the most heavily corrupted one.

    Reversing the criticalities and re-solving is not the same as reversing the
    derived exponents or the derived exposures: those bypass the budget solve, so
    the resulting schedule generally misses the target budget. Reversing before
    the solve keeps the control on budget, which is what makes it a clean test of
    allocation *direction* rather than of allocation magnitude.

    Args:
        criticalities: ``c_r`` per role id.

    Returns:
        ``{role_id: c_r}`` with the ranking reversed.
    """
    order = sorted(criticalities, key=lambda r: criticalities[r])
    values = [criticalities[r] for r in reversed(order)]
    return dict(zip(order, values))


def permute_criticalities(
    criticalities: Mapping[int, float], seed: int = 0
) -> dict[int, float]:
    """Reassign the measured criticalities to roles at random.

    The multiset of criticalities, and hence the spread of the resulting
    schedule, is preserved exactly; only which role receives which value is
    randomized. That isolates the *assignment* from the *shape* of the
    allocation, so a gain that survives this control was never about structure.

    Args:
        criticalities: ``c_r`` per role id.
        seed: seed for the permutation; the result is fully determined by it.

    Returns:
        ``{role_id: c_r}`` with values permuted between roles.
    """
    roles = sorted(criticalities)
    values = [criticalities[r] for r in roles]
    random.Random(int(seed)).shuffle(values)
    return dict(zip(roles, values))


# --------------------------------------------------------------------------- #
# Control schedules
# --------------------------------------------------------------------------- #
def _solve_and_invert(
    frequencies: Mapping[int, float],
    criticalities: Mapping[int, float],
    rho_bar: float,
    eta: float,
    gamma_min: float,
    gamma_max: float,
    rho_of_gamma: Callable[[float], float] | None,
) -> tuple[dict[int, float], dict[int, float]]:
    """Run Eq. 9 and invert, returning ``(unclipped_gamma, clipped_gamma)``."""
    _, rho_star = solve_smooth_allocation(
        frequencies, criticalities, rho_bar=rho_bar, eta=eta
    )
    if rho_of_gamma is None:
        invert = gamma_of_rho_loglinear
    else:
        invert = lambda rho: invert_exposure_numerically(rho, rho_of_gamma)  # noqa: E731
    raw = {r: invert(rho) for r, rho in rho_star.items()}
    clipped = {r: min(max(g, gamma_min), gamma_max) for r, g in raw.items()}
    return raw, clipped


def reversed_criticality(
    frequencies: Mapping[int, float],
    criticalities: Mapping[int, float],
    rho_bar: float = 0.5,
    eta: float = DEFAULT_ETA,
    gamma_min: float = DEFAULT_GAMMA_MIN,
    gamma_max: float = DEFAULT_GAMMA_MAX,
    rho_of_gamma: Callable[[float], float] | None = None,
) -> dict[int, float]:
    """The ``Reversed criticality`` schedule of Table S3.

    Reverses the criticality ranking (:func:`reverse_criticalities`) and then
    derives the schedule exactly as MotifRole-Diff does, so this control differs
    from the method in the direction of the allocation and in nothing else.

    Args:
        frequencies: ``pi_r`` per role id.
        criticalities: measured ``c_r`` per role id.
        rho_bar: the masking budget to hold fixed.
        eta: regularization strength of Eq. 9.
        gamma_min: lower clip on the exponents.
        gamma_max: upper clip on the exponents.
        rho_of_gamma: exposure curve; defaults to the log-linear closed form.

    Returns:
        ``{role_id: gamma_r}``.
    """
    _, clipped = _solve_and_invert(
        frequencies, reverse_criticalities(criticalities),
        rho_bar, eta, gamma_min, gamma_max, rho_of_gamma,
    )
    return clipped


def random_allocation(
    frequencies: Mapping[int, float],
    criticalities: Mapping[int, float],
    seed: int = 0,
    rho_bar: float = 0.5,
    eta: float = DEFAULT_ETA,
    gamma_min: float = DEFAULT_GAMMA_MIN,
    gamma_max: float = DEFAULT_GAMMA_MAX,
    rho_of_gamma: Callable[[float], float] | None = None,
) -> dict[int, float]:
    """The ``Random allocation`` schedule of Table S3.

    Permutes the measured criticalities between roles
    (:func:`permute_criticalities`) and derives the schedule from the permuted
    values, so the rates are the right size but land on arbitrary roles.

    Args:
        frequencies: ``pi_r`` per role id.
        criticalities: measured ``c_r`` per role id.
        seed: seed for the permutation; record it with the run.
        rho_bar: the masking budget to hold fixed.
        eta: regularization strength of Eq. 9.
        gamma_min: lower clip on the exponents.
        gamma_max: upper clip on the exponents.
        rho_of_gamma: exposure curve; defaults to the log-linear closed form.

    Returns:
        ``{role_id: gamma_r}``.
    """
    _, clipped = _solve_and_invert(
        frequencies, permute_criticalities(criticalities, seed=seed),
        rho_bar, eta, gamma_min, gamma_max, rho_of_gamma,
    )
    return clipped


def build_allocation(
    control: str,
    frequencies: Mapping[int, float],
    criticalities: Mapping[int, float],
    seed: int = 0,
    **kwargs,
) -> dict[int, float]:
    """Derive the schedule for a named allocation control.

    Args:
        control: ``"none"`` for the derived schedule itself, or one of
            :data:`ALLOCATION_CONTROLS`.
        frequencies: ``pi_r`` per role id.
        criticalities: measured ``c_r`` per role id.
        seed: seed, used by ``"random"`` only.
        **kwargs: forwarded to the underlying solver (``rho_bar``, ``eta``,
            ``gamma_min``, ``gamma_max``, ``rho_of_gamma``).

    Returns:
        ``{role_id: gamma_r}``.

    Raises:
        ValueError: on an unknown control name.
    """
    control = (control or "none").lower()
    if control == "none":
        _, clipped = _solve_and_invert(
            frequencies, criticalities,
            kwargs.get("rho_bar", 0.5), kwargs.get("eta", DEFAULT_ETA),
            kwargs.get("gamma_min", DEFAULT_GAMMA_MIN),
            kwargs.get("gamma_max", DEFAULT_GAMMA_MAX),
            kwargs.get("rho_of_gamma"),
        )
        return clipped
    if control == "reversed":
        return reversed_criticality(frequencies, criticalities, **kwargs)
    if control == "random":
        return random_allocation(frequencies, criticalities, seed=seed, **kwargs)
    raise ValueError(
        f"unknown allocation control {control!r}; expected one of {ALLOCATION_CONTROLS}"
    )


# --------------------------------------------------------------------------- #
# Budget accounting
# --------------------------------------------------------------------------- #
def realized_budget(
    frequencies: Mapping[int, float],
    gammas: Mapping[int, float],
    rho_of_gamma: Callable[[float], float] = rho_of_gamma_loglinear,
) -> float:
    """Frequency-weighted mean exposure ``sum_r pi_r rho(gamma_r)``.

    This is the quantity Table S3's "same masking budget" claim is about. It is
    evaluated at the frequencies actually in force, which for a role-scrambling
    control means the frequencies *after* the transform.

    Args:
        frequencies: ``pi_r`` per role id; renormalized over the roles present.
        gammas: ``gamma_r`` per role id, over the same roles.
        rho_of_gamma: exposure curve; defaults to the log-linear closed form.

    Returns:
        The realized budget in ``(0, 1)``.

    Raises:
        ValueError: if the two mappings do not cover the same roles.
    """
    if set(frequencies) != set(gammas):
        raise ValueError("frequencies and gammas must cover the same roles")
    total = sum(frequencies.values())
    if total <= 0:
        raise ValueError("role frequencies must sum to a positive number")
    return sum(frequencies[r] * rho_of_gamma(gammas[r]) for r in gammas) / total


def budget_report(
    frequencies: Mapping[int, float],
    criticalities: Mapping[int, float],
    control: str = "none",
    seed: int = 0,
    rho_bar: float = 0.5,
    eta: float = DEFAULT_ETA,
    gamma_min: float = DEFAULT_GAMMA_MIN,
    gamma_max: float = DEFAULT_GAMMA_MAX,
    decimals: int = 3,
    rho_of_gamma: Callable[[float], float] | None = None,
) -> dict:
    """Derive one condition and report the budget at every stage of the pipeline.

    The solver meets the budget exactly, but two later steps can move it: the
    exponents are clipped to ``[gamma_min, gamma_max]``, and the value written
    into a config file is rounded. Both are reported so a condition's actual
    masking exposure can be compared against its target rather than assumed.

    Args:
        frequencies: ``pi_r`` per role id.
        criticalities: measured ``c_r`` per role id.
        control: ``"none"`` or one of :data:`ALLOCATION_CONTROLS`.
        seed: seed for the ``"random"`` control.
        rho_bar: the target budget.
        eta: regularization strength of Eq. 9.
        gamma_min: lower clip on the exponents.
        gamma_max: upper clip on the exponents.
        decimals: rounding applied when writing gamma into a config.
        rho_of_gamma: exposure curve; defaults to the log-linear closed form.

    Returns:
        A dict with ``gamma`` at each stage (``raw``, ``clipped``, ``rounded``),
        the matching budgets, the ``target`` budget, and ``clipped_roles``.
    """
    transform = {
        "none": lambda c: dict(c),
        "reversed": reverse_criticalities,
        "random": lambda c: permute_criticalities(c, seed=seed),
    }
    control = (control or "none").lower()
    if control not in transform:
        raise ValueError(
            f"unknown allocation control {control!r}; "
            f"expected one of {ALLOCATION_CONTROLS}"
        )

    raw, clipped = _solve_and_invert(
        frequencies, transform[control](criticalities),
        rho_bar, eta, gamma_min, gamma_max, rho_of_gamma,
    )
    rounded = {r: round(g, decimals) for r, g in clipped.items()}
    curve = rho_of_gamma or rho_of_gamma_loglinear
    name = lambda r: ROLE_NAMES[int(r)]  # noqa: E731
    return {
        "control": control,
        "eta": eta,
        "target": rho_bar,
        "clipped_roles": [name(r) for r in sorted(raw) if raw[r] != clipped[r]],
        "gamma": {
            "raw": {name(r): raw[r] for r in sorted(raw)},
            "clipped": {name(r): clipped[r] for r in sorted(clipped)},
            "rounded": {name(r): rounded[r] for r in sorted(rounded)},
        },
        "budget": {
            "raw": realized_budget(frequencies, raw, curve),
            "clipped": realized_budget(frequencies, clipped, curve),
            "rounded": realized_budget(frequencies, rounded, curve),
        },
    }


def budget_of_config_gamma(
    frequencies: Mapping[int, float],
    gamma: Mapping[str, float],
    rho_of_gamma: Callable[[float], float] = rho_of_gamma_loglinear,
    roles: Sequence[MotifRole] | None = None,
) -> float:
    """Budget of a ``schedule.gamma`` block as it appears in a config file.

    Args:
        frequencies: ``pi_r`` per role id, covering ``roles``.
        gamma: ``{role_name: gamma}``, as written in a config.
        rho_of_gamma: exposure curve; defaults to the log-linear closed form.
        roles: roles to include. Defaults to every role named in ``gamma`` that
            also has a frequency, so a config listing ``special`` is handled
            whether or not the caller measured its share.

    Returns:
        The realized budget in ``(0, 1)``.
    """
    by_id = {int(MotifRole[k.upper()]): float(v) for k, v in gamma.items()}
    keep = [int(r) for r in roles] if roles is not None else [
        r for r in sorted(by_id) if r in frequencies
    ]
    return realized_budget(
        {r: frequencies[r] for r in keep}, {r: by_id[r] for r in keep}, rho_of_gamma
    )
