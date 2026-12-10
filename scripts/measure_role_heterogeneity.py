"""Role-wise reconstruction and perturbation impact (RQ1; Table 2).

Two reports, both read-only -- no training, no sampling:

``--difficulty``
    per-role denoising NLL and top-1 error under **uniform** evaluation masking,
    for one or more checkpoints. Uniform masking regardless of how each model was
    trained, so every condition faces the same task. This is Table 2, which
    covers QM9, MOSES and GuacaMol.

``--impact``
    per-role graph-level damage from corrupting a single token, with 95%
    confidence intervals and a breakdown into invalid vs disconnected outcomes.
    These are the impact figures reported in RQ1 of the main paper.

Examples::

    python -m scripts.measure_role_heterogeneity --difficulty \\
        --tokenized data/qm9_tokens.pt --dataset qm9 \\
        --ckpt uniform=checkpoints/qm9_uniform/last.ckpt \\
        --ckpt motifrole=checkpoints/qm9_motifrole/last.ckpt \\
        --out results/qm9_role_difficulty.csv

    python -m scripts.measure_role_heterogeneity --impact \\
        --tokenized data/qm9_tokens.pt --dataset qm9 \\
        --ckpt uniform=checkpoints/qm9_uniform/last.ckpt \\
        --out results/qm9_role_impact.csv
"""
from __future__ import annotations

import argparse
import csv
import os

import torch

from motifrole_diff.cli.sample import ATOM_DECODERS
from motifrole_diff.evaluation.role_diagnostics import (
    content_token_ids,
    measure_role_difficulty,
    measure_role_impact,
)
from motifrole_diff.tokenizer.roles import ROLE_NAMES
from motifrole_diff.utils.checkpoints import load_model
from motifrole_diff.utils.seeding import seed_everything


def parse_checkpoint(spec: str) -> tuple[str, str]:
    """``label=path``, or just ``path`` (labelled by its parent directory)."""
    if "=" in spec:
        label, path = spec.split("=", 1)
        return label, path
    return os.path.basename(os.path.dirname(spec)) or spec, spec


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--difficulty", action="store_true", help="role NLL / top-1 error")
    ap.add_argument("--impact", action="store_true", help="single-token perturbation impact")
    ap.add_argument("--ckpt", action="append", required=True, metavar="LABEL=PATH")
    ap.add_argument("--tokenized", required=True)
    ap.add_argument("--dataset", required=True, choices=sorted(ATOM_DECODERS))
    ap.add_argument("--num-graphs", type=int, default=1000)
    ap.add_argument("--num-molecules", type=int, default=1000)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--all-roles", action="store_true", help="include the special role")
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if not (args.difficulty or args.impact):
        ap.error("pass --difficulty and/or --impact")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    blob = torch.load(args.tokenized, map_location="cpu", weights_only=False)
    sequences = blob["padded_sequences"].long()
    roles = blob["roles"].long()
    attention = blob["attention_masks"].long()
    atom_decoder = ATOM_DECODERS[args.dataset]
    roles_to_score = list(range(len(ROLE_NAMES))) if args.all_roles else None

    rows = []
    for spec in args.ckpt:
        label, path = parse_checkpoint(spec)
        seed_everything(args.seed)
        model = load_model(path, use_ema=True, device=device, tokenized_pt_path=args.tokenized)
        print(f"\n=== {label} ===\n  {model.describe()}", flush=True)

        if args.difficulty:
            result = measure_role_difficulty(
                model, sequences, roles, attention,
                num_graphs=args.num_graphs,
                roles_to_score=roles_to_score,
                device=device,
            )
            print(f"  {'role':<12}{'NLL':>10}{'top-1 err':>12}{'tokens':>10}")
            for r in sorted(result["nll"]):
                print(
                    f"  {ROLE_NAMES[r]:<12}{result['nll'][r]:>10.3f}"
                    f"{result['top1_error'][r]:>12.3f}{result['num_tokens'][r]:>10}"
                )
                rows.append({
                    "report": "difficulty", "condition": label, "checkpoint": path,
                    "role": ROLE_NAMES[r], "nll": round(result["nll"][r], 4),
                    "top1_error": round(result["top1_error"][r], 4),
                    "n": result["num_tokens"][r],
                })

        if args.impact:
            seed_everything(args.seed)
            impact_rows = measure_role_impact(
                model, sequences, roles, attention,
                atom_decoder=atom_decoder,
                content_token_ids=content_token_ids(model.tokenizer),
                num_molecules=args.num_molecules,
                repeats=args.repeats,
            )
            print(f"  {'role':<12}{'impact':>9}{'95% CI':>20}{'trials':>9}")
            for row in impact_rows:
                ci = (
                    f"[{row.get('ci95_low', float('nan')):.3f}, "
                    f"{row.get('ci95_high', float('nan')):.3f}]"
                )
                print(f"  {row['role']:<12}{row['impact']:>9.3f}{ci:>20}{row['trials']:>9}")
                rows.append({"report": "impact", "condition": label, "checkpoint": path, **row})

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if args.out and rows:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        fieldnames = sorted({k for row in rows for k in row})
        with open(args.out, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
