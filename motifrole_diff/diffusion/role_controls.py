"""Role-destruction controls: is the gain from *meaningful* roles, or just non-uniformity?

A non-uniform masking schedule could help for a trivial reason -- some tokens
simply benefit from being masked more or less, regardless of what the roles mean.
These controls separate the two explanations. Each one retrains with the **same**
risk-optimal ``gamma`` vector and the **same** global masking budget, but scrambles
which tokens carry which role label:

``none``             correct roles; standard MotifRole-Diff.
``global_permute``   one fixed permutation of the content roles, applied
                     everywhere. The rate multiset is unchanged; only the
                     role-to-rate assignment is wrong.
``per_mol_shuffle``  permute role labels within each molecule. Preserves every
                     molecule's role counts, destroys token-to-role alignment.
``global_shuffle``   shuffle all real-token labels across the whole corpus.
                     Preserves the exact global role histogram, and hence the
                     masking budget, while assigning labels at random.

If the improvement survives scrambling, it was never about roles. If it collapses,
the alignment between structural function and corruption rate is what mattered.

All transforms are deterministic given ``seed`` and touch only real tokens;
padding keeps the ``SPECIAL`` role so the budget accounting stays exact.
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
        # Sort real positions by a random key; padding keys are forced to the end
        # so padded positions keep their SPECIAL label and stay in place.
        key = torch.rand(roles.shape, generator=generator).masked_fill(~real, 2.0)
        return torch.gather(roles, 1, key.argsort(dim=1))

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
