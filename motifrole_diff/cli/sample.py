"""Generate molecules from a trained checkpoint.

The checkpoint may be a local file or a model name in a Hugging Face repo, in
which case it and its tokenizer stats are downloaded and cached.

Examples::

    # local checkpoint
    python -m motifrole_diff.cli.sample --ckpt checkpoints/qm9_motifrole/last.ckpt \\
        --tokenized data/qm9_tokens.pt --dataset qm9 --n 1000 --out smiles.txt

    # from a Hugging Face repo
    export MOTIFROLE_HF_REPO=your-user/motifrole-diff
    python -m motifrole_diff.cli.sample --model qm9_motifrole --n 100

Sampler choice matters for interpretation:

``role_aware``  Algorithm S1, carrying the derived schedule into the reverse
                process. The default, and the sampler used for every number in
                the paper. Needs a corpus with a token-role prior.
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
    source = ap.add_argument_group("checkpoint source (give --ckpt or --model)")
    source.add_argument("--ckpt", help="path to a local .ckpt")
    source.add_argument("--tokenized", help="tokenized .pt matching --ckpt")
    source.add_argument("--model", help="model name in the Hugging Face repo")
    source.add_argument("--repo", help="HF repo id (default: $MOTIFROLE_HF_REPO)")
    source.add_argument("--list", action="store_true", help="list HF models and exit")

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

    if args.list:
        from motifrole_diff.hub import list_pretrained

        print("\n".join(list_pretrained(args.repo)))
        return

    if args.model:
        from motifrole_diff.hub import dataset_family, from_pretrained

        dataset = args.dataset if args.dataset else dataset_family(args.model)
        model = from_pretrained(
            args.model, repo_id=args.repo, use_ema=not args.no_ema, device=args.device
        )
    elif args.ckpt:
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
    else:
        sys.exit("give either --ckpt (with --tokenized) or --model; see --help")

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
