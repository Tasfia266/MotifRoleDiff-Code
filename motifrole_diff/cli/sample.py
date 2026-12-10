"""Generate molecules from a trained checkpoint.

Example::

    python -m motifrole_diff.cli.sample --ckpt checkpoints/qm9_motifrole/last.ckpt \\
        --tokenized data/qm9_tokens.pt --dataset qm9 --n 1000 --out smiles.txt

Sampler choice matters for interpretation:

``role_aware``  Algorithm S1, carrying the derived schedule into the reverse
                process. The default, and the protocol behind the paper's
                headline results. Needs a corpus with a token-role prior.
``confidence``  the schedule-agnostic MDLM sampler. Ignores ``gamma``, so it
                isolates what training-time corruption alone contributed.
``ancestral``   the exact ancestral sampler, as a reference.
"""
from __future__ import annotations

import argparse
import os
import sys

from motifrole_diff.diffusion.sampling import build_sampler
from motifrole_diff.evaluation.metrics import decode_rows
from motifrole_diff.utils.seeding import seed_everything

#: Element vocabulary per dataset, needed to turn a decoded graph into a molecule.
ATOM_DECODERS = {
    "qm9": ["H", "C", "N", "O", "F"],
    "moses": ["C", "N", "S", "O", "F", "Cl", "Br", "H"],
    "guacamol": ["C", "N", "O", "F", "B", "Br", "Cl", "I", "P", "S", "Se", "Si"],
}

#: Default generation length per dataset, matching the paper's protocol.
DEFAULT_MASKED_LENGTH = {"qm9": 32, "moses": 64, "guacamol": 128}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--ckpt", required=True, help="path to a trained .ckpt")
    ap.add_argument("--tokenized", help="tokenized .pt matching --ckpt")

    ap.add_argument("--dataset", choices=sorted(ATOM_DECODERS), default="qm9")
    ap.add_argument("--n", type=int, default=100, help="molecules to generate")
    ap.add_argument("--masked-length", type=int, default=None)
    ap.add_argument(
        "--sampler", default="role_aware", choices=["role_aware", "confidence", "ancestral"]
    )
    ap.add_argument(
        "--num-steps", type=int, default=128, help="reverse steps; role_aware and ancestral"
    )
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument(
        "--randomness",
        type=float,
        default=0.5,
        help="Gumbel noise in the ranking; the confidence sampler only",
    )
    ap.add_argument("--chunk-size", type=int, default=32)
    ap.add_argument("--no-ema", action="store_true", help="use raw instead of EMA weights")
    ap.add_argument("--device", default=None, help="cuda | cpu (default: auto)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="write SMILES here (default: stdout)")
    return ap


def main() -> None:
    args = build_parser().parse_args()

    import torch

    from motifrole_diff.utils.checkpoints import load_model

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    dataset = args.dataset
    model = load_model(
        args.ckpt,
        use_ema=not args.no_ema,
        device=device,
        tokenized_pt_path=args.tokenized,
    )

    atom_decoder = ATOM_DECODERS[dataset]
    masked_length = args.masked_length or DEFAULT_MASKED_LENGTH[dataset]

    seed_everything(args.seed)
    # Forward only the options the user actually typed. Each sampler supplies its
    # own defaults for the rest, and a flag the chosen sampler cannot use raises
    # in build_sampler rather than being silently ignored -- so, for instance,
    # `--sampler role_aware --randomness 0.5` is an error, not a no-op.
    typed = {
        arg.split("=", 1)[0].lstrip("-").replace("-", "_")
        for arg in sys.argv[1:]
        if arg.startswith("--")
    }
    sampler_kwargs = {
        key: getattr(args, key)
        for key in ("num_steps", "temperature", "randomness")
        if key in typed
    }
    sampler = build_sampler(model, args.sampler, **sampler_kwargs)
    print(
        f"sampling {args.n} molecules "
        f"(dataset={dataset}, masked_length={masked_length}, sampler={args.sampler})",
        flush=True,
    )
    rows = sampler.sample(args.n, masked_length, chunk_size=args.chunk_size)

    smiles = [s for s in decode_rows(rows, model.tokenizer, atom_decoder) if s]
    unique = sorted(set(smiles))
    print(
        f"\nvalid: {len(smiles)}/{args.n} "
        f"({100 * len(smiles) / max(args.n, 1):.1f}%)  |  unique: {len(unique)}"
    )

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            f.write("\n".join(smiles) + ("\n" if smiles else ""))
        print(f"wrote {len(smiles)} SMILES -> {args.out}")
    else:
        print("\n".join(smiles))


if __name__ == "__main__":
    main()
