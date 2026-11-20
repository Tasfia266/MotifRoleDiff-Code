"""Reverse processes for sampling molecules from a trained checkpoint.

Three samplers are provided. They differ only in how they choose which masked
positions to reveal at each reverse step:

:class:`RoleAwareConfidenceSampler`
    Algorithm S1: combine denoiser confidence with the schedule's own unmasking
    probability, so protected (low-``gamma``) roles are revealed earlier. This
    carries the derived schedule into the reverse process as well as training.
    **This is the sampler that produced the numbers reported in the paper**: the
    derived schedule is used end-to-end.

    The comparison stays matched because this sampler reads only the schedule the
    checkpoint was trained with. Under a uniform checkpoint every role shares one
    exponent, the schedule term is constant across positions, and the ranking
    reduces to pure confidence -- so the baseline is sampled schedule-neutrally
    by this same code path, rather than by a separate implementation.

:class:`ConfidenceSampler`
    The standard MDLM confidence sampler: reveal the most-confident positions,
    using the global schedule. It is *schedule-agnostic* -- it never reads
    ``gamma`` -- so it applies identically to uniform MDLM and MotifRole-Diff
    checkpoints. Use it to isolate what training-time corruption contributed on
    its own, with the reverse process held fixed; it will not reproduce the
    paper's tables.

:class:`AncestralSampler`
    The exact ancestral sampler for the per-token absorbing process, useful as a
    reference point. Also role-aware. Unlike the two samplers above it has no
    reveal count: each masked position is unmasked independently with its own
    probability, so the number revealed per step is random.

Role-aware sampling and the token-role prior
--------------------------------------------
A masked position's role is unknown at generation time -- it depends on the motif
partition of a molecule that does not exist yet. Following the paper, the role is
marginalized out using the denoiser's own prediction and a token-role prior::

    q_i(r) = sum_v p(x_i = v | z_t) P(r | v)
    gamma_i = sum_r q_i(r) gamma_r

which collapses to one ``[V]`` lookup, ``gamma_per_token_id = P @ gamma_vector``,
so the per-step overhead stays ``O(L)`` as the paper claims.

``P(r | v)`` must be *estimated from the corpus*, not read off the token id: the
same atom-index token is INTERIOR when the traversal stays inside a motif and
INTERFACE when it crosses a boundary. It is built by
:func:`motifrole_diff.tokenizer.role_prior.build_token_role_prior` at tokenization
time and stored with the tokenized corpus.
"""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F

from motifrole_diff.tokenizer.role_prior import gamma_per_token_id


def linear_reveal_counts(masked_length: int, num_steps: int) -> list[int]:
    """The reveal counts ``k_t`` of Algorithm S1, as an even partition.

    S1 takes ``{k_t}`` as a given input. This supplies the simplest choice that
    reveals every position in exactly ``num_steps`` steps: partition
    ``masked_length`` positions as evenly as possible, so each count is either
    ``floor(L / K)`` or ``ceil(L / K)`` and the counts sum to ``L`` exactly.

    Args:
        masked_length: number of positions to reveal over the trajectory.
        num_steps: number of reverse steps.

    Returns:
        A list of ``num_steps`` non-negative counts summing to ``masked_length``.

    Raises:
        ValueError: if ``num_steps`` is not positive.
    """
    if num_steps <= 0:
        raise ValueError(f"num_steps must be > 0, got {num_steps}")
    edges = [(j * masked_length) // num_steps for j in range(num_steps + 1)]
    return [edges[j + 1] - edges[j] for j in range(num_steps)]


def _resolve_gamma_lookup(model, device) -> torch.Tensor:
    """Per-token-id expected exponent ``E[gamma | v]``, as a ``[V]`` tensor.

    Raises:
        ValueError: if the schedule is role-aware but the checkpoint's corpus
            carries no token-role prior, which would otherwise silently sample
            with the wrong exponents.
    """
    gamma_vector = model.schedule.gamma_vector().to(device)
    prior = getattr(model, "token_role_prior", None)
    if prior is None:
        if model.schedule.is_uniform:
            # Every role shares one exponent, so the prior cannot change anything.
            return torch.full(
                (model.tokenizer.vocab_size,), float(gamma_vector[0]), device=device
            )
        raise ValueError(
            "role-aware sampling needs P(role | token id), but the tokenized "
            "corpus for this checkpoint does not carry a 'token_role_prior'. "
            "Re-run scripts/tokenize_dataset.py to add it. (Sampling with the "
            "schedule-agnostic ConfidenceSampler avoids the requirement, but "
            "will not reproduce the paper's reported numbers.)"
        )
    return gamma_per_token_id(prior.to(device), gamma_vector)


class _SamplerBase:
    """Shared scaffolding: sequence layout, special-token blocking, chunking."""

    def __init__(self, model) -> None:
        self.model = model

    def _blocked_logits(self, x, eos_pos, specials):
        """Denoiser logits with special tokens forbidden at interior positions.

        The sequence frame (``[BOS] ... [EOS]`` then padding) is fixed by the
        caller, so the model must never emit a boundary token inside it.
        """
        attn = x != self.model.pad_index
        logits = self.model(x, attention_mask=attn)
        for sp in specials:
            logits[:, 1:eos_pos, sp] = -1e9
        return logits

    def _init_batch(self, n, masked_length, device):
        """Fully-masked starting state plus the editable-position mask."""
        model = self.model
        bos, eos = model.tokenizer.bos_token_id, model.tokenizer.eos_token_id
        pad, mask = model.pad_index, model.mask_index
        max_len = int(model.config.model.max_position_embeddings)
        if masked_length + 2 > max_len:
            raise ValueError(
                f"masked_length={masked_length} needs {masked_length + 2} positions "
                f"but the model supports {max_len}"
            )
        eos_pos = 1 + masked_length
        x = torch.full((n, max_len), pad, dtype=torch.long, device=device)
        x[:, 0] = bos
        x[:, 1:eos_pos] = mask
        x[:, eos_pos] = eos
        interior = torch.zeros_like(x, dtype=torch.bool)
        interior[:, 1:eos_pos] = True
        return x, interior, eos_pos, (bos, eos, pad, mask)

    @torch.no_grad()
    def sample(self, num_samples: int, masked_length: int, chunk_size: int = 32) -> list:
        """Generate ``num_samples`` token rows as a list of CPU ``LongTensor``s."""
        model = self.model
        model.eval()
        device = next(model.parameters()).device
        rows = []
        for start in range(0, num_samples, chunk_size):
            n = min(chunk_size, num_samples - start)
            rows.extend(self._sample_chunk(n, masked_length, device))
        return rows

    def _sample_chunk(self, n, masked_length, device):  # pragma: no cover - interface
        raise NotImplementedError


class ConfidenceSampler(_SamplerBase):
    """Standard MDLM confidence sampler; ignores the corruption schedule.

    Reveals the most-confident masked positions at each step, with annealed noise,
    exactly as a uniform-MDLM model would be sampled. Applied unchanged to both
    conditions, any difference between them comes from the trained weights alone
    -- which makes this the right sampler for attributing the gain to
    training-time corruption, and the wrong one for reproducing the paper, whose
    protocol is role-aware generation (:class:`RoleAwareConfidenceSampler`).

    Args:
        model: a trained :class:`~motifrole_diff.diffusion.model.MotifRoleDiffusionModule`.
        temperature: softmax temperature on the denoiser logits.
        randomness: scale of the annealed Gumbel noise added to the ranking.
    """

    def __init__(self, model, temperature: float = 0.8, randomness: float = 0.5) -> None:
        super().__init__(model)
        self.temperature = temperature
        self.randomness = randomness

    def _sample_chunk(self, n, masked_length, device):
        model = self.model
        x, editable, eos_pos, specials = self._init_batch(n, masked_length, device)
        bos, eos, pad, mask = specials

        num_steps = max(model.mdlm.get_num_steps_confidence(x), 2)
        for i in range(num_steps):
            logits = self._blocked_logits(x, eos_pos, specials)
            x_new = model.mdlm.step_confidence(
                logits, x, i, num_steps, self.temperature, self.randomness
            )
            # Keep the sequence frame intact; only interior positions may change.
            x_new[:, 0] = bos
            x_new[:, eos_pos] = eos
            x_new[:, eos_pos + 1:] = pad
            x = torch.where(editable, x_new, x)
        return list(x.detach().cpu())


class RoleAwareConfidenceSampler(_SamplerBase):
    """Role-aware reverse process (paper Algorithm S1).

    Generalizes the confidence sampler by adding the schedule's own log-unmasking
    probability to each position's score::

        score_i = log max_v p(x_i = v | z_t) + log p_unmask_i
        p_unmask_i = (a_s - a_t) / (1 - a_t),   a_t = exp(-gamma_i * sigma(t))

    A protected (low-``gamma``) position has a larger ``p_unmask`` early on, so
    interface tokens are revealed sooner and provide context for the rest. When
    every ``gamma_r`` equals 1 the schedule term is identical across positions and
    the ranking is pure confidence, so this reduces to :class:`ConfidenceSampler`.

    The ranking is exactly S1 line 14, ``score_i = log conf_i + log p_unmask_i``,
    with no noise term added. Stochasticity across seeds comes from the reveal
    step instead: with ``greedy=False`` the revealed token is drawn from the
    denoiser's predicted distribution, which S1 line 18 permits.

    The reveal counts ``k_t`` are an input to S1, not something it computes, so
    they are supplied here by :func:`linear_reveal_counts`: the masked positions
    are partitioned as evenly as possible over the reverse steps, which reveals
    every position in exactly ``num_steps`` steps. Pass ``reveal_counts`` to use
    a different curve.

    Args:
        model: a trained module whose corpus carries a token-role prior.
        num_steps: number of reverse steps.
        temperature: softmax temperature on the denoiser logits.
        greedy: take the argmax token when revealing (``True``) or sample from the
            predicted distribution (``False``). Algorithm S1 permits either.
        reveal_counts: the ``k_t`` of S1, one count per reverse step. ``None``
            uses :func:`linear_reveal_counts`.
        t_max: starting diffusion time.
        t_min: final diffusion time.
    """

    def __init__(
        self,
        model,
        num_steps: int = 128,
        temperature: float = 0.8,
        greedy: bool = False,
        reveal_counts: Sequence[int] | None = None,
        t_max: float = 0.999,
        t_min: float = 1e-3,
    ) -> None:
        super().__init__(model)
        self.num_steps = num_steps
        self.temperature = temperature
        self.greedy = greedy
        self.reveal_counts = list(reveal_counts) if reveal_counts is not None else None
        self.t_max = t_max
        self.t_min = t_min

    def _sample_chunk(self, n, masked_length, device):
        model = self.model
        noise = model.mdlm.noise_schedule
        gamma_lookup = _resolve_gamma_lookup(model, device)          # [V]
        ts = torch.linspace(self.t_max, self.t_min, self.num_steps + 1, device=device)
        reveal_counts = self.reveal_counts or linear_reveal_counts(
            masked_length, self.num_steps
        )

        x, interior, eos_pos, specials = self._init_batch(n, masked_length, device)
        mask = model.mask_index

        for k in range(self.num_steps):
            still_masked = (x == mask) & interior
            if not still_masked.any():
                break
            k_t = reveal_counts[k] if k < len(reveal_counts) else 0
            if k_t <= 0:
                continue

            sig_t = noise.calculate_sigma(ts[k].expand(n), device)[:, None]
            sig_s = noise.calculate_sigma(ts[k + 1].expand(n), device)[:, None]

            logits = self._blocked_logits(x, eos_pos, specials)
            probs = F.softmax(logits / max(self.temperature, 1e-6), dim=-1)

            # gamma_i = sum_r q_i(r) gamma_r, marginalized via P(role | token id).
            expected_gamma = probs @ gamma_lookup                     # [n, L]
            a_t = torch.exp(-expected_gamma * sig_t)
            a_s = torch.exp(-expected_gamma * sig_s)
            p_unmask = ((a_s - a_t) / (1 - a_t).clamp_min(1e-8)).clamp(1e-9, 1.0)

            confidence = probs.max(dim=-1).values                     # S1 line 13
            score = (                                                 # S1 line 14
                torch.log(confidence.clamp_min(1e-9)) + torch.log(p_unmask)
            ).masked_fill(~still_masked, float("-inf"))

            # S1 line 16: reveal the top-k_t masked positions by score. Never
            # reveal more than are still masked in that row.
            budget = still_masked.sum(-1).clamp(max=k_t)              # [n]
            ranks = score.argsort(dim=-1, descending=True).argsort(dim=-1)
            chosen = (ranks < budget[:, None]) & still_masked

            revealed = (
                probs.argmax(dim=-1)
                if self.greedy
                else torch.distributions.Categorical(probs=probs).sample()
            )
            x = torch.where(chosen, revealed, x)

        # Any position still masked is filled with the denoiser's best guess.
        logits = self._blocked_logits(x, eos_pos, specials)
        x = torch.where((x == mask) & interior, logits.argmax(dim=-1), x)
        return list(x.detach().cpu())


class AncestralSampler(_SamplerBase):
    """Exact ancestral sampler for the per-token absorbing process.

    Discretizing reverse time ``t -> s``, each masked position is unmasked
    independently with probability ``(a_s - a_t) / (1 - a_t)`` and, if unmasked,
    takes a draw from the denoiser's predicted clean-token distribution. Already
    unmasked tokens are carried over (SUBS). With ``gamma == 1`` everywhere this
    is standard MDLM ancestral sampling.

    Args:
        model: a trained module.
        num_steps: number of reverse steps.
        temperature: softmax temperature on the denoiser logits.
        t_max: starting diffusion time.
        t_min: final diffusion time.
    """

    def __init__(
        self,
        model,
        num_steps: int = 128,
        temperature: float = 0.9,
        t_max: float = 0.999,
        t_min: float = 1e-3,
    ) -> None:
        super().__init__(model)
        self.num_steps = num_steps
        self.temperature = temperature
        self.t_max = t_max
        self.t_min = t_min

    def _sample_chunk(self, n, masked_length, device):
        model = self.model
        noise = model.mdlm.noise_schedule
        gamma_lookup = _resolve_gamma_lookup(model, device)
        ts = torch.linspace(self.t_max, self.t_min, self.num_steps + 1, device=device)

        x, interior, eos_pos, specials = self._init_batch(n, masked_length, device)
        mask = model.mask_index

        for k in range(self.num_steps):
            if not ((x == mask) & interior).any():
                break
            sig_t = noise.calculate_sigma(ts[k].expand(n), device)[:, None]
            sig_s = noise.calculate_sigma(ts[k + 1].expand(n), device)[:, None]

            logits = self._blocked_logits(x, eos_pos, specials)
            probs = F.softmax(logits / max(self.temperature, 1e-6), dim=-1)
            expected_gamma = probs @ gamma_lookup
            a_t = torch.exp(-expected_gamma * sig_t)
            a_s = torch.exp(-expected_gamma * sig_s)
            p_unmask = ((a_s - a_t) / (1 - a_t).clamp_min(1e-8)).clamp(0.0, 1.0)

            do_unmask = (
                (x == mask) & interior & (torch.rand_like(p_unmask) < p_unmask)
            )
            sampled = torch.distributions.Categorical(probs=probs).sample()
            x = torch.where(do_unmask, sampled, x)

        logits = self._blocked_logits(x, eos_pos, specials)
        x = torch.where((x == mask) & interior, logits.argmax(dim=-1), x)
        return list(x.detach().cpu())


#: Sampler name -> class, for CLI and config lookup.
SAMPLERS = {
    "confidence": ConfidenceSampler,
    "role_aware": RoleAwareConfidenceSampler,
    "ancestral": AncestralSampler,
}

#: Legacy alias for the role-aware sampler.
ScheduleAwareConfidenceSampler = RoleAwareConfidenceSampler


def build_sampler(model, name: str = "role_aware", **kwargs):
    """Construct a sampler by name.

    Every keyword must be one the chosen sampler accepts. Options are not
    silently dropped: a setting that the selected sampler cannot use is an error,
    so a config can never appear to control something it does not. For example
    ``randomness`` belongs to :class:`ConfidenceSampler` alone, and passing it
    alongside ``sampler: role_aware`` is rejected rather than ignored.

    Args:
        model: a trained module.
        name: a key of :data:`SAMPLERS`, or a legacy alias for ``role_aware``.
        **kwargs: forwarded to the sampler's constructor.

    Returns:
        The constructed sampler.

    Raises:
        ValueError: if ``name`` is unknown, or if a keyword is not accepted by
            the chosen sampler.
    """
    aliases = {"sa_confidence": "role_aware", "schedule_aware": "role_aware"}
    name = aliases.get(name.lower(), name.lower())
    if name not in SAMPLERS:
        raise ValueError(f"unknown sampler {name!r}; expected one of {sorted(SAMPLERS)}")
    cls = SAMPLERS[name]
    code = cls.__init__.__code__
    # Skip `self` and `model`: both are positional, neither is a config option.
    accepted = set(code.co_varnames[2 : code.co_argcount])
    unknown = sorted(set(kwargs) - accepted)
    if unknown:
        raise ValueError(
            f"sampler {name!r} does not accept {', '.join(unknown)}; "
            f"it accepts {', '.join(sorted(accepted))}. Remove the setting, or "
            f"choose a sampler that uses it."
        )
    return cls(model, **kwargs)
