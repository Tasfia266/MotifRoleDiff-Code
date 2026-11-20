"""The token-role prior ``P(r | v)`` used by role-aware sampling.

At generation time the role of a masked position is unknown: a position's role
depends on the motif partition of the molecule being generated, which does not
exist yet. The paper resolves this (``Role-aware sampling``, Algorithm S1) by
marginalizing over the denoiser's own prediction,

.. math::
    q_i(r) = \\sum_v p_\\theta(x_i = v \\mid z_t)\\, P(r \\mid v),
    \\qquad
    \\gamma_i = \\sum_r q_i(r)\\, \\gamma_r,

where ``P(r | v)`` is a prior over roles given a token id, supplied by the
tokenizer.

**Why this has to be estimated from the corpus.** A token id does not determine
its role. The very same atom-index token is ``INTERIOR`` when the traversal stays
inside a motif and ``INTERFACE`` when it crosses a motif boundary; only the
grammar tokens (reset, ``[``, ``]``) and the control tokens have a role fixed by
their id. ``P(r | v)`` is therefore a genuine conditional distribution, and we
estimate it by counting role occurrences per token id over the tokenized training
corpus.

Collapsing the chain above gives the form the samplers actually use::

    gamma_per_token_id = P @ gamma_vector        # [V]
    gamma_i            = probs_i @ gamma_per_token_id

which costs one ``[V]`` gather per position and keeps sampling at the ``O(L)``
per-step overhead claimed in the paper.
"""
from __future__ import annotations

import torch

from motifrole_diff.tokenizer.roles import NUM_ROLES, MotifRole


def build_token_role_prior(
    token_ids: torch.Tensor,
    roles: torch.Tensor,
    attention_mask: torch.Tensor,
    vocab_size: int,
    num_roles: int = NUM_ROLES,
) -> torch.Tensor:
    """Estimate ``P(r | v)`` by counting roles per token id over a corpus.

    Token ids never observed as a real (non-padding) token -- ``[MASK]`` in
    particular -- are assigned the ``SPECIAL`` role, which is the role they carry
    by construction and which the schedule holds at ``gamma = 1``.

    Args:
        token_ids: ``[N, L]`` tokenized corpus.
        roles: ``[N, L]`` aligned per-token role ids.
        attention_mask: ``[N, L]``, 1 for real tokens and 0 for padding.
        vocab_size: size of the model vocabulary, including ``[MASK]``.
        num_roles: number of roles (4).

    Returns:
        A ``[vocab_size, num_roles]`` float tensor whose rows sum to 1.
    """
    real = attention_mask.bool()
    flat_ids = token_ids[real].reshape(-1).long()
    flat_roles = roles[real].reshape(-1).long()
    if flat_ids.numel() == 0:
        raise ValueError("empty corpus: cannot estimate the token-role prior")
    if int(flat_ids.max()) >= vocab_size:
        raise ValueError(
            f"token id {int(flat_ids.max())} exceeds vocab_size={vocab_size}"
        )

    counts = torch.zeros(vocab_size, num_roles, dtype=torch.float)
    flat_index = flat_ids * num_roles + flat_roles
    counts.view(-1).scatter_add_(
        0, flat_index, torch.ones_like(flat_index, dtype=torch.float)
    )

    totals = counts.sum(dim=1, keepdim=True)
    prior = torch.where(totals > 0, counts / totals.clamp_min(1.0), torch.zeros_like(counts))
    # Unseen ids (e.g. [MASK]) fall back to the control role.
    unseen = (totals.squeeze(1) == 0)
    prior[unseen, int(MotifRole.SPECIAL)] = 1.0
    return prior


def one_hot_role_prior(role_by_id: torch.Tensor, num_roles: int = NUM_ROLES) -> torch.Tensor:
    """Build a degenerate ``P(r | v)`` from a hard token-id -> role map.

    Used when roles *are* determined by the token id, which is the case for the
    token-type taxonomy of :mod:`motifrole_diff.diffusion.schedules`. Keeping both
    cases in the same ``[V, R]`` form lets the samplers share one code path.
    """
    role_by_id = role_by_id.long()
    prior = torch.zeros(role_by_id.numel(), num_roles, dtype=torch.float)
    prior.scatter_(1, role_by_id.unsqueeze(1), 1.0)
    return prior


def gamma_per_token_id(
    role_prior: torch.Tensor, gamma_vector: torch.Tensor
) -> torch.Tensor:
    """Collapse ``P(r | v)`` and the per-role exponents into a ``[V]`` lookup.

    Returns ``E_{r ~ P(. | v)}[gamma_r]`` for every token id, so a sampler can get
    a position's expected exponent with a single matrix-vector product against the
    denoiser's predicted distribution.
    """
    return role_prior.to(gamma_vector.dtype) @ gamma_vector


def summarize_prior(role_prior: torch.Tensor, top_k: int = 10) -> str:
    """Human-readable summary of the prior, for logging and sanity checks."""
    lines = ["token id -> P(role | id)   [special, interior, interface, syntax]"]
    entropy = -(role_prior.clamp_min(1e-12).log() * role_prior).sum(dim=1)
    order = torch.argsort(entropy, descending=True)[:top_k]
    for v in order.tolist():
        probs = ", ".join(f"{p:.3f}" for p in role_prior[v].tolist())
        lines.append(f"  {v:>4}: [{probs}]  H={entropy[v]:.3f}")
    ambiguous = int((entropy > 1e-6).sum())
    lines.append(
        f"{ambiguous}/{role_prior.size(0)} token ids have a role that is not "
        f"determined by the id alone."
    )
    return "\n".join(lines)
