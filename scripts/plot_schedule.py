"""Visualize a corruption schedule: mask probability per role over diffusion time.

Plots ``1 - exp(-gamma_r * sigma(t))`` for each role, which is the quantity the
budget constraint averages over. A protected role's curve sits below the uniform
one for every ``t``, and the frequency-weighted mean across roles equals the
uniform budget -- that is the constraint in Eq. 7 made visible.

Example::

    python -m scripts.plot_schedule --gamma interior=1.065,interface=0.438,syntax=2.367 \\
        --out results/schedule_qm9
"""
from __future__ import annotations

import argparse
import csv
import os

import torch

from motifrole_diff.diffusion.schedules import (
    build_schedule,
    effective_mask_prob,
    role_exposure,
)
from motifrole_diff.tokenizer.roles import ROLE_NAMES


def parse_gamma(text: str) -> dict:
    """``"interior=1.065,interface=0.438"`` -> ``{"interior": 1.065, ...}``."""
    if not text:
        return {}
    out = {}
    for pair in text.split(","):
        key, value = pair.split("=")
        out[key.strip()] = float(value)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--gamma",
        default="interior=1.065,interface=0.438,syntax=2.367",
        help="per-role exponents; empty string plots uniform MDLM",
    )
    ap.add_argument("--steps", type=int, default=101)
    ap.add_argument("--out", default="results/schedule")
    args = ap.parse_args()

    gamma = parse_gamma(args.gamma)
    schedule = build_schedule("motif_role" if gamma else "uniform", gamma)

    # Import lazily: bionemo pulls in a heavy dependency tree.
    import bionemo.moco.interpolants  # noqa: F401  (avoids a circular import)
    from bionemo.moco.schedules.noise.continuous_noise_transforms import (
        LogLinearExpNoiseTransform,
    )

    noise = LogLinearExpNoiseTransform()
    t = torch.linspace(0.001, 0.999, args.steps)  # avoid the singular endpoints
    sigma = noise.calculate_sigma(t, t.device)
    probs = effective_mask_prob(schedule, sigma)
    exposure = role_exposure(schedule, sigma)

    print(f"gamma = {schedule.describe()}")
    print(f"{'role':<12}{'gamma':>9}{'exposure rho_r':>17}")
    for i, name in enumerate(ROLE_NAMES):
        print(f"{name:<12}{schedule.gamma_vector()[i]:>9.3f}{exposure[i]:>17.3f}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    csv_path = f"{args.out}.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["t", *ROLE_NAMES])
        for i in range(len(t)):
            writer.writerow([f"{t[i]:.4f}", *[f"{probs[i, r]:.6f}" for r in range(len(ROLE_NAMES))]])
    print(f"\nsaved {csv_path}")

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        for r, name in enumerate(ROLE_NAMES):
            plt.plot(t.numpy(), probs[:, r].numpy(), label=f"{name} (γ={schedule.gamma_vector()[r]:.2f})")
        plt.xlabel("diffusion time $t$")
        plt.ylabel(r"mask probability $1-\exp(-\gamma_r\,\sigma(t))$")
        plt.title("Role-aware corruption schedule")
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"{args.out}.png", dpi=150)
        print(f"saved {args.out}.png")
    except ImportError:
        print("(matplotlib not installed; plot skipped)")


if __name__ == "__main__":
    main()
