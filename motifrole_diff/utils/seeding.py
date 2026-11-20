"""Seeding, so that every reported number is reproducible from its seed.

Each generation run is seeded once at start-up, and the multi-seed results of the
paper average over five fixed seeds held constant across both methods, so
MotifRole-Diff and uniform MDLM are always compared on matched seeds.
"""
from __future__ import annotations

import os
import random

import numpy as np
import torch


def seed_everything(seed: int, deterministic_torch: bool = False) -> int:
    """Seed Python, NumPy and torch (CPU and all CUDA devices).

    Args:
        seed: the seed to use.
        deterministic_torch: additionally force deterministic cuDNN kernels. This
            is slower and is not needed to reproduce the paper, whose runs are
            reproducible from the seed alone on fixed hardware.

    Returns:
        The seed, so callers can log it.
    """
    seed = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic_torch:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    return seed
