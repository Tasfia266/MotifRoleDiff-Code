"""Derive the corruption schedule from measured role criticalities (RQ2).

This is the step that makes the schedule *derived* rather than tuned. On a
**uniform-MDLM** checkpoint it measures, once:

1. role difficulty ``D_r`` -- denoising NLL per role under uniform masking;
2. role impact ``I_r`` -- ``P(molecule breaks | one role-r token corrupted)``;

forms the criticality ``C_r = Norm(D_r) * Norm(I_r)``, solves the fixed-budget
allocation of Eq. 9, and inverts the exposure curve to obtain the exponents
``gamma_r``. No generation metric enters anywhere, so the effect on validity or
FCD is a prediction of the framework, not something it was fitted to.

The cost is one probe pass and one perturbation sweep -- not a sweep over
``gamma`` with retraining at each setting.

Example::

    python -m scripts.derive_schedule \\
        --ckpt checkpoints/qm9_uniform/last.ckpt \\
        --tokenized data/qm9_tokens.pt \\
        --dataset qm9 --out results/qm9_schedule.json

The printed ``gamma`` block can be pasted straight into a config's ``schedule.gamma``.
"""
from __future__ import annotations

import argparse
import json
import os

import torch

from motifrole_diff.cli.sample import ATOM_DECODERS
from motifrole_diff.diffusion.risk_allocation import (
    DEFAULT_ETA,
    DEFAULT_GAMMA_MAX,
    DEFAULT_GAMMA_MIN,
    derive_schedule_from_measurements,
    rho_of_gamma_loglinear,
)
from motifrole_diff.evaluation.role_diagnostics import (
    content_token_ids,
    measure_role_difficulty,
    measure_role_impact,
    role_frequencies,
)
from motifrole_diff.tokenizer.roles import CONTENT_ROLES, ROLE_NAMES
from motifrole_diff.utils.checkpoints import load_model
from motifrole_diff.utils.seeding import seed_everything


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--ckpt", required=True, help="a UNIFORM-MDLM checkpoint")
    ap.add_argument("--tokenized", required=True, help="tokenized corpus with roles")
    ap.add_argument("--dataset", required=True, choices=sorted(ATOM_DECODERS))
    ap.add_argument("--out", default=None, help="write the derivation here as JSON")
    ap.add_argument("--difficulty-graphs", type=int, default=1000)
    ap.add_argument("--impact-molecules", type=int, default=1000)
    ap.add_argument("--impact-repeats", type=int, default=5)
    ap.add_argument("--eta", type=float, default=DEFAULT_ETA)
    ap.add_argument("--gamma-min", type=float, default=DEFAULT_GAMMA_MIN)
    ap.add_argument("--gamma-max", type=float, default=DEFAULT_GAMMA_MAX)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    seed_everything(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    blob = torch.load(args.tokenized, map_location="cpu", weights_only=False)
    sequences = blob["padded_sequences"].long()
    roles = blob["roles"].long()
    attention = blob["attention_masks"].long()

    model = load_model(args.ckpt, use_ema=True, device=device, tokenized_pt_path=args.tokenized)
    if not model.schedule.is_uniform:
        print(
            "WARNING: criticalities should be measured on a uniform-MDLM checkpoint. "
            f"This one has gamma = {model.schedule.describe()}, so the measured "
            "difficulties already reflect a role-aware schedule."
        )

    print(f"measuring role difficulty on {args.difficulty_graphs} graphs ...", flush=True)
    difficulty = measure_role_difficulty(
        model, sequences, roles, attention,
        num_graphs=args.difficulty_graphs, device=device,
    )

    print(f"measuring role impact on {args.impact_molecules} molecules ...", flush=True)
    impact_rows = measure_role_impact(
        model, sequences, roles, attention,
        atom_decoder=ATOM_DECODERS[args.dataset],
        content_token_ids=content_token_ids(model.tokenizer),
        num_molecules=args.impact_molecules,
        repeats=args.impact_repeats,
    )
    impact = {row["role_id"]: row["impact"] for row in impact_rows}
    frequencies = role_frequencies(roles, attention)

    result = derive_schedule_from_measurements(
        frequencies=frequencies,
        difficulty=difficulty["nll"],
        impact=impact,
        rho_bar=rho_of_gamma_loglinear(1.0),
        eta=args.eta,
        gamma_min=args.gamma_min,
        gamma_max=args.gamma_max,
    )
    result["dataset"] = args.dataset
    result["checkpoint"] = args.ckpt
    result["top1_error"] = {ROLE_NAMES[r]: difficulty["top1_error"][r] for r in difficulty["top1_error"]}
    result["impact_detail"] = impact_rows

    # ---------------------------------------------------------------- report
    print(
        f"\n=== {args.dataset}  (eta={args.eta}, budget rho_bar={result['rho_bar']:.3f}) ==="
    )
    header = f"{'role':<11}{'pi':>8}{'D_r':>9}{'I_r':>8}{'C_r':>8}{'rho*':>8}{'gamma':>8}"
    print(header)
    print(f"{'special':<11}{'-':>8}{'-':>9}{'-':>8}{'-':>8}{'-':>8}{1.0:>8.3f}  (control)")
    for r in CONTENT_ROLES:
        name = ROLE_NAMES[int(r)]
        print(
            f"{name:<11}{result['pi'][name]:>8.3f}{result['difficulty'][name]:>9.3f}"
            f"{result['impact'][name]:>8.3f}{result['criticality'][name]:>8.3f}"
            f"{result['rho_star'][name]:>8.3f}{result['gamma'][name]:>8.3f}"
        )

    protected = [n for n, g in result["gamma"].items() if g < 1.0 and n != "special"]
    print(
        f"\nprotected (gamma < 1): {', '.join(protected) or 'none'}"
        "\npaste into a config as:\n"
        "schedule:\n  gamma:"
    )
    for name, gamma in result["gamma"].items():
        print(f"    {name}: {gamma}")

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2)
        print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
