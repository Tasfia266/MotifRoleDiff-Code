"""Role-scrambling controls: is the gain from *meaningful* roles, or just non-uniformity?

A non-uniform masking schedule could help for a trivial reason -- some tokens
simply benefit from being masked more or less, regardless of what the roles mean.
These controls separate the two explanations. Each one retrains with the **same**
risk-optimal ``gamma`` vector, but scrambles which tokens carry which role label:

``none``             correct roles; standard MotifRole-Diff.
``per_mol_shuffle``  permute role labels within each molecule. Preserves every
                     molecule's role counts, destroys token-to-role alignment.
                     This is the ``Per-molecule shuffle`` row of Table S3.
``global_shuffle``   shuffle all real-token labels across the whole corpus.
                     Preserves the exact global role histogram, and hence the
                     masking budget, while assigning labels at random. This is
                     the ``Global role shuffle`` row of Table S3.
``global_permute``   one fixed permutation of the content-role *identities*,
                     applied everywhere. A diagnostic rather than a Table S3 row;
                     see the warning below.

If the improvement survives scrambling, it was never about roles. If it collapses,
the alignment between structural function and corruption rate is what mattered.

All transforms are deterministic given ``seed`` and touch only real tokens;
padding keeps the ``SPECIAL`` role so it never enters the role histogram.

Budget preservation
-------------------
``per_mol_shuffle`` and ``global_shuffle`` relabel tokens without creating or
destroying any, so the global role histogram -- and therefore the
frequency-weighted masking budget -- is preserved exactly. That is what makes
them matched controls, and :func:`role_histogram` is the check.

``global_permute`` is different. It renames role *identities*, so role ``a``'s
frequency now pairs with role ``b``'s exponent. The multiset of exponents
survives but the budget ``sum_r pi_r rho(gamma_r)`` moves whenever the permuted
roles differ in frequency. Measure it with
:func:`motifrole_diff.diffusion.allocation_controls.realized_budget` on the
post-transform histogram before comparing such a run against anything. For a
rate-level control that *is* budget-preserving, use
:func:`motifrole_diff.diffusion.allocation_controls.random_allocation`, which
permutes criticalities and re-solves Eq. 9 so the budget constraint binds again.

The rate-level rows of Table S3 -- ``Random allocation`` and
``Reversed criticality`` -- do not relabel tokens at all and live in
:mod:`motifrole_diff.diffusion.allocation_controls`.
"""
from __future__ import annotations

import torch

from motifrole_diff.tokenizer.roles import CONTENT_ROLES, NUM_ROLES

#: Valid values for the ``data.role_scramble`` config option.
MODES = ("none", "global_permute", "per_mol_shuffle", "global_shuffle")


def scramble_roles(
    roles: torch.Tensor,
    attention_mask: torch.Tensor,
    mode: str = "none",
    seed: int = 0,
) -> torch.Tensor:
    """Apply a role-destruction control to a corpus of role labels.

    Args:
        roles: ``[N, L]`` per-token role ids.
        attention_mask: ``[N, L]``, 1 for real tokens and 0 for padding.
        mode: one of :data:`MODES`.
        seed: RNG seed; the transform is fully determined by it.

    Returns:
        A new ``[N, L]`` role tensor. The input is not modified.

    Raises:
        ValueError: on an unknown mode.
    """
    mode = (mode or "none").lower()
    if mode in ("none", ""):
        return roles
    if mode not in MODES:
        raise ValueError(f"unknown role_scramble mode {mode!r}; expected one of {MODES}")

    generator = torch.Generator().manual_seed(int(seed))
    roles = roles.clone().long()
    real = attention_mask.bool()

    if mode == "global_permute":
        content = torch.tensor([int(r) for r in CONTENT_ROLES])
        permuted = content[torch.randperm(len(content), generator=generator)]
        mapping = torch.arange(max(NUM_ROLES, int(roles.max()) + 1))
        for src, dst in zip(content.tolist(), permuted.tolist()):
            mapping[src] = dst
        return torch.where(real, mapping[roles], roles)

    if mode == "per_mol_shuffle":
        # Permute the real labels of each row among themselves. Rather than
        # gathering into positions 0..n-1 -- which is only correct when padding
        # is a right-hand suffix -- read real positions in a random order and
        # write them back to the real positions in index order. Padding maps to
        # padding under both orderings, so it keeps its SPECIAL label in place
        # whatever the layout.
        is_pad = (~real).to(torch.float32)
        src = (is_pad * 2.0 + torch.rand(roles.shape, generator=generator)).argsort(dim=1)
        dst = is_pad.argsort(dim=1, stable=True)
        return roles.scatter(1, dst, roles.gather(1, src))

    if mode == "global_shuffle":
        values = roles[real]
        roles[real] = values[torch.randperm(values.numel(), generator=generator)]
        return roles

    raise AssertionError("unreachable")


def role_histogram(
    roles: torch.Tensor, attention_mask: torch.Tensor, num_roles: int = NUM_ROLES
) -> dict[int, int]:
    """Count real tokens per role, to verify a control preserved the budget."""
    values = roles[attention_mask.bool()]
    return {r: int((values == r).sum()) for r in range(num_roles)}
