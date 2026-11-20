"""Exponential moving average of model parameters.

Evaluation uses the EMA copy of the weights rather than the raw ones, which is
standard for diffusion models and is applied identically to every condition in
the paper, so it cannot favour one schedule over another.
"""
from __future__ import annotations

from typing import Iterable

import torch


class ExponentialMovingAverage:
    """Shadow copy of a parameter set, updated as ``s <- s - (1 - d)(s - p)``.

    Args:
        parameters: the parameters to track. Only those with ``requires_grad``
            are shadowed.
        decay: EMA decay in ``[0, 1]``. The paper uses 0.999.
        use_num_updates: if ``True``, warm up the decay as
            ``min(decay, (1 + n) / (10 + n))`` so early averages are not dominated
            by the random initialization.
    """

    def __init__(
        self,
        parameters: Iterable[torch.nn.Parameter],
        decay: float,
        use_num_updates: bool = True,
    ) -> None:
        if not 0.0 <= decay <= 1.0:
            raise ValueError(f"decay must lie in [0, 1], got {decay}")
        self.decay = decay
        self.num_updates = 0 if use_num_updates else None
        self.shadow_params = [p.clone().detach() for p in parameters if p.requires_grad]
        self.collected_params: list[torch.Tensor] = []

    def move_shadow_params_to_device(self, device) -> None:
        """Move the shadow copy to ``device`` (call once, at train start)."""
        self.shadow_params = [p.to(device) for p in self.shadow_params]

    def update(self, parameters: Iterable[torch.nn.Parameter]) -> None:
        """Fold one optimizer step's parameters into the average."""
        decay = self.decay
        if self.num_updates is not None:
            self.num_updates += 1
            decay = min(decay, (1 + self.num_updates) / (10 + self.num_updates))
        one_minus_decay = 1.0 - decay
        with torch.no_grad():
            params = [p for p in parameters if p.requires_grad]
            for shadow, param in zip(self.shadow_params, params):
                shadow.sub_(one_minus_decay * (shadow - param))

    def copy_to(self, parameters: Iterable[torch.nn.Parameter]) -> None:
        """Overwrite ``parameters`` with the averaged weights (used for eval)."""
        for shadow, param in zip(self.shadow_params, [p for p in parameters if p.requires_grad]):
            param.data.copy_(shadow.data)

    def store(self, parameters: Iterable[torch.nn.Parameter]) -> None:
        """Stash the current weights so :meth:`restore` can bring them back."""
        self.collected_params = [p.clone() for p in parameters]

    def restore(self, parameters: Iterable[torch.nn.Parameter]) -> None:
        """Undo a :meth:`copy_to`, restoring the weights saved by :meth:`store`."""
        for collected, param in zip(self.collected_params, parameters):
            param.data.copy_(collected.data)

    def state_dict(self) -> dict:
        return dict(
            decay=self.decay,
            num_updates=self.num_updates,
            shadow_params=self.shadow_params,
        )

    def load_state_dict(self, state_dict: dict) -> None:
        self.decay = state_dict["decay"]
        self.num_updates = state_dict["num_updates"]
        self.shadow_params = state_dict["shadow_params"]
