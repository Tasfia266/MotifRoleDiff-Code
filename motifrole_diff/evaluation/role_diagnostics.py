"""Measuring role heterogeneity: difficulty ``D_r`` and impact ``I_r`` (RQ1).

These are the two measurements the whole method rests on. They are taken **once**,
on a uniform-MDLM checkpoint, and they are what makes the schedule *derived*
rather than tuned: no generation metric enters either one, so the effect on
validity or FCD is a prediction, not a fitted quantity.

difficulty ``D_r``
    the denoising NLL of role-``r`` tokens under uniform evaluation masking,
    with top-1 reconstruction error alongside it. Produces Table 2, which covers
    QM9, MOSES and GuacaMol.
impact ``I_r``
    ``P(decoded molecule becomes invalid or disconnected | one role-r token is
    corrupted)``. Reported in RQ1 of the main paper, measured there over 2430
    QM9 trials per role.

Impact is measured by **single-token** perturbation. Corrupting every token of a
role saturates -- almost anything breaks the molecule -- and so cannot
discriminate between roles; corrupting one token at a time is what separates them.

Two conventions to be aware of when comparing against the paper
----------------------------------------------------------------
``D_r`` is a plain softmax NLL, not the training objective. It is
``-log softmax(logits)[x0]`` on the masked positions, whereas training uses the
SUBS parameterization and the per-timestep NELBO weight (see
:meth:`~motifrole_diff.diffusion.corruption.RoleAwareCorruption.per_token_loss`).
The diagnostic deliberately drops both so that the number is a comparable
per-token reconstruction cost rather than an ELBO term, and so that it is
identical for a uniform and a role-aware checkpoint. It is therefore not on the
same scale as ``train_loss``.

``pi_r`` covers the three content roles only. :func:`role_frequencies`
normalizes over interior/interface/syntax and omits ``special``, because
``special`` is pinned at ``gamma = 1`` and never enters the allocation. The paper
defines ``pi_r`` over all four roles of Table 1; the allocation is unaffected,
since renormalizing the roles that are actually allocated only rescales the
budget constraint, but the printed ``pi`` column is a content-role share and will
not match a four-role fraction.
"""
from __future__ import annotations

import random
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from motifrole_diff.evaluation.metrics import graph_to_smiles
from motifrole_diff.tokenizer.roles import CONTENT_ROLES, ROLE_NAMES


def _is_broken(smiles: Optional[str]) -> bool:
    """A sample is broken if it does not parse or decodes to several fragments."""
    return smiles is None or "." in smiles


def _decode(model, token_row, atom_decoder) -> Optional[str]:
    try:
        return graph_to_smiles(model.tokenizer.decode(token_row), atom_decoder)
    except Exception:
        return None


@torch.no_grad()
def measure_role_difficulty(
    model,
    sequences: torch.Tensor,
    roles: torch.Tensor,
    attention_mask: torch.Tensor,
    num_graphs: int = 1000,
    batch_size: int = 128,
    roles_to_score: Sequence[int] | None = None,
    t_low: float = 0.05,
    t_high: float = 0.95,
    device: str | torch.device = "cpu",
) -> dict:
    """Per-role reconstruction difficulty under **uniform** evaluation masking.

    Masking here is deliberately uniform regardless of how the model was trained:
    the point is to compare models on an identical task, so a role-aware model
    gets no easier test than the uniform one.

    Args:
        model: a trained module in eval mode.
        sequences: ``[N, L]`` tokenized corpus.
        roles: ``[N, L]`` aligned role ids.
        attention_mask: ``[N, L]`` real-token mask.
        num_graphs: how many molecules to score.
        batch_size: molecules per forward pass.
        roles_to_score: role ids to report; defaults to the three content roles.
        t_low: lower end of the diffusion-time range sampled.
        t_high: upper end of that range.
        device: device to run on.

    Returns:
        ``{"nll": {...}, "top1_error": {...}, "num_tokens": {...}}``, each keyed by
        role id, over the tokens that were actually masked.
    """
    scored = [int(r) for r in (roles_to_score or CONTENT_ROLES)]
    noise = model.mdlm.noise_schedule
    nll_sum = {r: 0.0 for r in scored}
    wrong = {r: 0 for r in scored}
    counts = {r: 0 for r in scored}

    index = torch.randperm(sequences.size(0))[:num_graphs]
    for start in range(0, len(index), batch_size):
        batch = index[start : start + batch_size]
        x0 = sequences[batch].to(device)
        role_ids = roles[batch].to(device)
        mask_real = attention_mask[batch].to(device).bool()

        t = torch.empty(x0.size(0), device=device).uniform_(t_low, t_high)
        sigma = noise.calculate_sigma(t, device)
        mask_prob = (1.0 - torch.exp(-sigma))[:, None].expand_as(x0)
        masked = (torch.rand_like(mask_prob) < mask_prob) & mask_real
        xt = torch.where(masked, torch.full_like(x0, model.mask_index), x0)

        logits = model(xt, attention_mask=mask_real.long())
        token_nll = -F.log_softmax(logits, dim=-1).gather(-1, x0[..., None]).squeeze(-1)
        incorrect = logits.argmax(dim=-1) != x0

        for r in scored:
            selected = masked & (role_ids == r)
            nll_sum[r] += float(token_nll[selected].sum())
            wrong[r] += int(incorrect[selected].sum())
            counts[r] += int(selected.sum())

    nan = float("nan")
    return {
        "nll": {r: (nll_sum[r] / counts[r] if counts[r] else nan) for r in scored},
        "top1_error": {r: (wrong[r] / counts[r] if counts[r] else nan) for r in scored},
        "num_tokens": counts,
    }


def measure_role_impact(
    model,
    sequences: torch.Tensor,
    roles: torch.Tensor,
    attention_mask: torch.Tensor,
    atom_decoder: Sequence[str],
    content_token_ids: Sequence[int],
    num_molecules: int = 1000,
    repeats: int = 5,
    with_statistics: bool = True,
) -> list[dict]:
    """Graph-level impact of corrupting a **single** role-``r`` token (RQ1).

    The defaults here are not the paper's sample size. ``num_molecules=1000`` and
    ``repeats=5`` give up to 5000 trials per role, minus the molecules skipped
    for not decoding cleanly; the paper reports 2430 trials per role. Expect the
    impact estimates to agree with the paper to within their confidence intervals
    rather than exactly, and report the ``trials`` field alongside any number
    taken from here.

    One trial: take a molecule whose original serialization decodes cleanly,
    replace one randomly chosen role-``r`` token with a random content token,
    decode, and record whether the result is invalid or disconnected. Molecules
    whose *original* does not decode cleanly are skipped, so the measurement is a
    difference caused by the perturbation rather than by a pre-existing failure.

    Args:
        model: a trained module (used only for its tokenizer/decoder).
        sequences: ``[N, L]`` tokenized corpus.
        roles: ``[N, L]`` aligned role ids.
        attention_mask: ``[N, L]`` real-token mask.
        atom_decoder: atom-type index -> element symbol.
        content_token_ids: the token ids a corruption may substitute in, i.e.
            everything except the special tokens.
        num_molecules: how many molecules to attempt.
        repeats: perturbation trials per role per molecule.
        with_statistics: also report standard error, a 95% confidence interval
            and the breakdown into invalid vs disconnected outcomes.

    Returns:
        One row per content role, with ``impact`` = ``P(invalid or disconnected)``.
    """
    content = [int(r) for r in CONTENT_ROLES]
    outcomes: dict[int, dict[str, list[int]]] = {
        r: {"impact": [], "invalid": [], "disconnected": []} for r in content
    }

    index = torch.randperm(sequences.size(0))[:num_molecules].tolist()
    for j in index:
        row, role_row = sequences[j], roles[j]
        real = attention_mask[j].bool()
        if _is_broken(_decode(model, row, atom_decoder)):
            continue  # need a clean baseline molecule

        for r in content:
            positions = torch.nonzero((role_row == r) & real, as_tuple=False)
            positions = positions.squeeze(-1).tolist()
            if not positions:
                continue
            for _ in range(repeats):
                corrupted = row.clone()
                p = random.choice(positions)
                alternatives = [c for c in content_token_ids if c != int(row[p])]
                corrupted[p] = random.choice(alternatives or list(content_token_ids))
                smiles = _decode(model, corrupted, atom_decoder)
                invalid = smiles is None
                disconnected = (not invalid) and ("." in smiles)
                outcomes[r]["impact"].append(int(invalid or disconnected))
                outcomes[r]["invalid"].append(int(invalid))
                outcomes[r]["disconnected"].append(int(disconnected))

    rows = []
    for r in content:
        trials = np.array(outcomes[r]["impact"], dtype=float)
        n = len(trials)
        mean = float(trials.mean()) if n else float("nan")
        row = {"role": ROLE_NAMES[r], "role_id": r, "impact": round(mean, 4), "trials": n}
        if with_statistics and n > 1:
            std = float(trials.std(ddof=1))
            stderr = std / np.sqrt(n)
            row.update(
                std=round(std, 4),
                stderr=round(stderr, 4),
                ci95_low=round(mean - 1.96 * stderr, 4),
                ci95_high=round(mean + 1.96 * stderr, 4),
                invalid_rate=round(float(np.mean(outcomes[r]["invalid"])), 4),
                disconnected_rate=round(float(np.mean(outcomes[r]["disconnected"])), 4),
            )
        rows.append(row)
    return rows


def role_frequencies(
    roles: torch.Tensor, attention_mask: torch.Tensor
) -> dict[int, float]:
    """Role frequencies ``pi_r`` over the content roles, normalized to sum to 1."""
    real = attention_mask.bool()
    counts = {int(r): int(((roles == int(r)) & real).sum()) for r in CONTENT_ROLES}
    total = sum(counts.values())
    if total == 0:
        raise ValueError("no content-role tokens found; is this corpus tokenized with roles?")
    return {r: c / total for r, c in counts.items()}


def content_token_ids(tokenizer) -> list[int]:
    """Token ids that encode molecular content, i.e. every non-special id."""
    special = {
        tokenizer.bos_token_id,
        tokenizer.eos_token_id,
        tokenizer.pad_token_id,
        tokenizer.mask_token_id,
    }
    return [i for i in range(tokenizer.vocab_size) if i not in special]


def format_role_table(difficulty: dict, label: str = "") -> str:
    """Render a difficulty measurement as the role table of the paper."""
    lines = [f"{label}" if label else "", f"{'role':<12}{'NLL':>10}{'top-1 err':>12}{'tokens':>10}"]
    for r, name in enumerate(ROLE_NAMES):
        if r not in difficulty["nll"]:
            continue
        lines.append(
            f"{name:<12}{difficulty['nll'][r]:>10.3f}"
            f"{difficulty['top1_error'][r]:>12.3f}{difficulty['num_tokens'][r]:>10}"
        )
    return "\n".join(line for line in lines if line)
