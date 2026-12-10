"""Measure the masking budget a schedule actually realizes.

The paper's comparisons are "matched budget": every condition corrupts the same
expected fraction of tokens, so what differs between them is where that
corruption lands, not how much of it there is. The budget is the
frequency-weighted mean exposure

    rho_bar = sum_r pi_r rho(gamma_r),    rho(gamma) = gamma / (gamma + 1),

which depends on the role shares ``pi_r`` as well as the exponents. This script
computes it for a config's ``schedule.gamma`` block so the claim can be checked
rather than assumed -- including after a role-scrambling control, where the
shares are the ones the transform leaves behind.

Role shares come from a tokenized corpus when one is given, and otherwise from
``--pi``, which lets the arithmetic be checked with no data at all::

    # a shipped schedule against its own corpus
    python -m scripts.verify_masking_budget --config motifrole_diff/configs/qm9.yaml \\
        --tokenized data/qm9_tokens.pt

    # the same schedule under a role-scrambling control
    python -m scripts.verify_masking_budget --config motifrole_diff/configs/qm9.yaml \\
        --tokenized data/qm9_tokens.pt --scramble global_shuffle

    # no corpus: supply the shares directly
    python -m scripts.verify_masking_budget --config motifrole_diff/configs/qm9.yaml \\
        --pi interior=0.45,interface=0.20,syntax=0.35

Every condition in Table 6 and Table S3 should print the same realized budget as
the uniform baseline, which is ``0.5`` for the log-linear schedule.
"""
from __future__ import annotations

import argparse
import sys

import yaml

from motifrole_diff.diffusion.allocation_controls import (
    budget_of_config_gamma,
    realized_budget,
)
from motifrole_diff.diffusion.risk_allocation import rho_of_gamma_loglinear
from motifrole_diff.tokenizer.roles import CONTENT_ROLES, ROLE_NAMES, role_id

#: Budget of uniform MDLM under the log-linear schedule: rho(1) = 1/2.
UNIFORM_BUDGET = rho_of_gamma_loglinear(1.0)


def parse_pi(text: str) -> dict[int, float]:
    """Parse ``interior=0.45,interface=0.20,syntax=0.35`` into role shares."""
    shares: dict[int, float] = {}
    for item in text.split(","):
        name, _, value = item.partition("=")
        if not value:
            raise ValueError(f"expected name=value in --pi, got {item!r}")
        shares[role_id(name.strip())] = float(value)
    missing = [
        ROLE_NAMES[int(r)] for r in CONTENT_ROLES if int(r) not in shares
    ]
    if missing:
        raise ValueError(f"--pi is missing a share for: {', '.join(missing)}")
    return shares


def frequencies_from_corpus(path: str, scramble: str, seed: int) -> dict[int, float]:
    """Content-role shares of a tokenized corpus, after an optional control."""
    import torch

    from motifrole_diff.diffusion.role_controls import scramble_roles
    from motifrole_diff.evaluation.role_diagnostics import role_frequencies

    blob = torch.load(path, map_location="cpu", weights_only=False)
    roles, attention = blob["roles"].long(), blob["attention_masks"].long()
    if scramble != "none":
        roles = scramble_roles(roles, attention, mode=scramble, seed=seed)
    return role_frequencies(roles, attention)


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--config", required=True, help="a training config with schedule.gamma")
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--tokenized", help="tokenized corpus, for measured role shares")
    source.add_argument("--pi", help="role shares as name=value,... instead of a corpus")
    ap.add_argument(
        "--scramble", default="none",
        choices=("none", "global_permute", "per_mol_shuffle", "global_shuffle"),
        help="apply a role-scrambling control before measuring the shares",
    )
    ap.add_argument("--seed", type=int, default=0, help="seed for --scramble")
    ap.add_argument(
        "--tolerance", type=float, default=1e-3,
        help="how far from the uniform budget still counts as matched",
    )
    args = ap.parse_args()

    config = yaml.safe_load(open(args.config))
    schedule = config.get("schedule") or {}
    gamma = {str(k): float(v) for k, v in (schedule.get("gamma") or {}).items()}
    if str(schedule.get("mode", "uniform")).lower() in ("uniform", "off"):
        gamma = {name: 1.0 for name in gamma} or {
            ROLE_NAMES[int(r)]: 1.0 for r in CONTENT_ROLES
        }

    if args.pi:
        frequencies = parse_pi(args.pi)
        origin = "--pi"
    else:
        frequencies = frequencies_from_corpus(args.tokenized, args.scramble, args.seed)
        origin = args.tokenized
        if args.scramble != "none":
            origin += f"  (after {args.scramble}, seed {args.seed})"

    content = [int(r) for r in CONTENT_ROLES]
    budget = budget_of_config_gamma(frequencies, gamma, roles=CONTENT_ROLES)
    uniform = realized_budget(frequencies, {r: 1.0 for r in content})

    print(f"config      {args.config}")
    print(f"role shares {origin}\n")
    print(f"{'role':<12}{'pi':>9}{'gamma':>9}{'rho(gamma)':>13}{'contribution':>14}")
    for r in content:
        name = ROLE_NAMES[r]
        g = gamma.get(name, 1.0)
        rho = rho_of_gamma_loglinear(g)
        print(f"{name:<12}{frequencies[r]:>9.4f}{g:>9.3f}{rho:>13.4f}{frequencies[r] * rho:>14.4f}")
    if "special" in gamma:
        print(f"{'special':<12}{'-':>9}{gamma['special']:>9.3f}{'-':>13}{'(control role)':>14}")

    drift = budget - uniform
    print(f"\nrealized budget   {budget:.6f}")
    print(f"uniform baseline  {uniform:.6f}")
    print(f"difference        {drift:+.6f}")

    matched = abs(drift) <= args.tolerance
    if args.pi:
        # The budget constraint ties the exponents to the shares they were solved
        # against, so hypothetical shares are not expected to make it bind. This
        # mode is for checking the arithmetic, not for auditing a trained run.
        print(
            f"\nshares supplied with --pi, not measured: a schedule solved for "
            f"different shares will not bind at {UNIFORM_BUDGET:g} here. "
            "Pass --tokenized to audit a real condition."
        )
        return 0
    print("\nbudget matched to the uniform baseline" if matched else
          f"\nbudget differs from the uniform baseline by more than {args.tolerance}")
    return 0 if matched else 1


if __name__ == "__main__":
    sys.exit(main())
