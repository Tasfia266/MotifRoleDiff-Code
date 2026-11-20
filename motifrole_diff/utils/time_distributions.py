"""Diffusion-time samplers.

The absorbing-state ELBO is an expectation over ``t``, estimated by sampling one
time per batch element. Antithetic (stratified) sampling spreads those draws
evenly over ``[0, 1]`` instead of leaving them independent, which lowers the
variance of the loss estimate at no cost.

.. note::
   The paper's runs use plain uniform time sampling
   (``training.antithetic_sampling: false``), so this class is off by default and
   is not part of reproducing the reported numbers.
"""
from __future__ import annotations

from typing import Optional, Tuple, Union

import torch
from bionemo.moco.distributions.time import UniformTimeDistribution


class AntitheticUniformTimeDistribution(UniformTimeDistribution):
    """Stratified uniform time sampling.

    Draws one time per stratum of an ``n``-way partition of ``[0, 1]`` instead of
    ``n`` independent uniforms, then optionally rescales away from ``t = 0``.

    Args:
        min_t: lower end of the time range.
        max_t: upper end of the time range.
        discrete_time: emit integer step indices instead of continuous times.
        nsteps: number of discrete steps; required when ``discrete_time``.
        rng_generator: optional torch generator for reproducibility.
        sampling_eps: pulls samples away from ``t = 0``, where ``sigma(t)`` is
            singular, by mapping ``t -> (1 - eps) t + eps``.
    """

    def __init__(
        self,
        min_t: float = 0.0,
        max_t: float = 1.0,
        discrete_time: bool = False,
        nsteps: Optional[int] = None,
        rng_generator: Optional[torch.Generator] = None,
        sampling_eps: float = 0.0,
    ) -> None:
        super().__init__(discrete_time, nsteps, min_t, max_t, rng_generator)
        self.sampling_eps = sampling_eps

    def sample(
        self,
        n_samples: Union[int, Tuple[int, ...], torch.Size],
        device: Union[str, torch.device] = "cpu",
        rng_generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Draw ``n_samples`` stratified times.

        Returns:
            A ``[n_samples]`` tensor of times (or integer step indices when
            ``discrete_time`` is set).
        """
        if rng_generator is None:
            rng_generator = self.rng_generator
        if self.discrete_time and self.nsteps is None:
            raise ValueError("nsteps is required for discrete-time sampling")

        n = n_samples if isinstance(n_samples, int) else int(torch.tensor(n_samples).prod())
        # One uniform draw per stratum i/n, kept inside its own stratum.
        base = torch.rand(n_samples, device=device, generator=rng_generator)
        offset = torch.arange(n, device=device) / n
        time_step = (base / n + offset) % 1

        if self.discrete_time:
            return (time_step * self.nsteps).long()

        time_step = (1 - self.sampling_eps) * time_step + self.sampling_eps
        if self.min_t and self.max_t and self.min_t > 0:
            time_step = time_step * (self.max_t - self.min_t) + self.min_t
        return time_step
