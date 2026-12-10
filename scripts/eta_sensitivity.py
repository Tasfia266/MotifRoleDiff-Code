"""Sensitivity of the derived schedule to the regularization strength eta (Table S4).

``eta`` is the single free hyperparameter of the derivation. This script re-solves
Eq. 9 across a range of it from criticalities that were **already measured**, so
it does no re-measurement, loads no checkpoint and needs no GPU -- only the
closed-form exposure curve.

The point it establishes: for every ``eta > 0`` the ordering of the exponents is
the same, so ``eta`` sets the *magnitude* of the reallocation and not its
direction; ``eta = 0`` returns uniform MDLM exactly.

Example::

    python -m scripts.eta_sensitivity --schedule results/qm9_schedule.json \\
        --out results/eta_sensitivity.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import os

from motifrole_diff.diffusion.risk_allocation import (
    DEFAULT_GAMMA_MAX,
    DEFAULT_GAMMA_MIN,
    eta_sweep,
)
from motifrole_diff.tokenizer.roles import ROLE_NAMES, role_id

#: The values tabulated in the paper.
DEFAULT_ETAS = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0]


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--schedule",
        required=True,
        nargs="+",
        help="one or more JSON files written by scripts/derive_schedule.py",
    )
    ap.add_argument("--etas", type=float, nargs="+", default=DEFAULT_ETAS)
    ap.add_argument("--out", default="results/eta_sensitivity.csv")
    ap.add_argument("--gamma-min", type=float, default=DEFAULT_GAMMA_MIN)
    ap.add_argument("--gamma-max", type=float, default=DEFAULT_GAMMA_MAX)
    args = ap.parse_args()

    rows = []
    for path in args.schedule:
        with open(path) as f:
            derivation = json.load(f)
        dataset = derivation.get("dataset", os.path.basename(path))
        frequencies = {role_id(k): v for k, v in derivation["pi"].items()}
        criticalities = {role_id(k): v for k, v in derivation["criticality"].items()}

        print(f"\n=== {dataset} ===")
        content = sorted(criticalities)
        print(f"{'eta':>6}" + "".join(f"{ROLE_NAMES[r]:>12}" for r in content))
        for row in eta_sweep(
            frequencies, criticalities, args.etas,
            rho_bar=derivation.get("rho_bar", 0.5),
            gamma_min=args.gamma_min, gamma_max=args.gamma_max,
        ):
            print(
                f"{row['eta']:>6.1f}"
                + "".join(f"{row[ROLE_NAMES[r]]:>12.3f}" for r in content)
            )
            rows.append({"dataset": dataset, **row})

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nsaved {args.out}")

    uniform = [r for r in rows if r["eta"] == 0.0]
    if uniform and all(
        abs(v - 1.0) < 1e-9 for r in uniform for k, v in r.items()
        if k not in ("dataset", "eta")
    ):
        print("check: eta = 0 reproduces uniform MDLM exactly (all gamma = 1)")


if __name__ == "__main__":
    main()
