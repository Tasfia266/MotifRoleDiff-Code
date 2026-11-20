"""Evaluate checkpoints from an evaluation config: sample, score, and summarize.

Reads a YAML file listing the conditions to compare and the protocol to compare
them under, generates samples for each (condition, seed), and writes one CSV row
per run plus a mean and 95% confidence interval per condition -- the form the
paper's tables and Figure 2 use.

Keeping the protocol in one file above the condition list is what makes the
comparison matched: every checkpoint is scored with the same sampler, the same
sample count and the same seeds, and anyone can read the file and check that.

Evaluation config::

    dataset: qm9
    tokenized_pt_path: data/qm9_tokens.pt
    data_root: data/raw            # optional; needed for novelty and FCD
    num_samples: 5000
    masked_length: 32
    sampler: role_aware            # the paper's protocol (Algorithm S1)
    num_steps: 128
    temperature: 0.8
    seeds: [0, 1, 2, 3, 4]
    use_ema: true
    conditions:
      - label: uniform
        ckpt: checkpoints/qm9_uniform/last.ckpt
      - label: motifrole
        ckpt: checkpoints/qm9_motifrole/last.ckpt

Run::

    python -m motifrole_diff.cli.evaluate --config eval_configs/qm9.yaml \\
        --out results/qm9.csv
"""
from __future__ import annotations

import argparse
import os
import time
import warnings

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from motifrole_diff.cli.sample import ATOM_DECODERS
from motifrole_diff.diffusion.sampling import build_sampler
from motifrole_diff.evaluation.metrics import canonical_smiles, decode_rows, evaluate_rows
from motifrole_diff.utils.checkpoints import load_model
from motifrole_diff.utils.seeding import seed_everything

warnings.filterwarnings("ignore")

#: Metrics summarized with a mean and a 95% confidence interval.
SUMMARY_METRICS = (
    "validity",
    "uniqueness",
    "novelty",
    "atom_stability",
    "qed",
    "fcd",
)


def confidence_interval(values: np.ndarray, confidence: float = 0.95) -> float:
    """Half-width of the normal-approximation CI for a mean.

    With five seeds this is the interval the paper reports; where two conditions'
    intervals overlap, the paper calls the comparison directional rather than
    significant.
    """
    values = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if values.size < 2:
        return float("nan")
    z = 1.96 if confidence == 0.95 else 1.96
    return float(z * values.std(ddof=1) / np.sqrt(values.size))


def load_reference(cfg, dataset: str):
    """Load the held-out FCD reference and the canonical training set.

    Returns ``(fcd_model, reference_stats, train_smiles)``; any element may be
    ``None`` when the corresponding data is unavailable, in which case the
    dependent metrics come back as ``nan`` rather than silently wrong.
    """
    data_root = cfg.get("data_root")
    if data_root is None:
        print("no data_root in the evaluation config: novelty and FCD will be nan")
        return None, None, None

    from motifrole_diff.data.molecular_datasets import (
        GuacamolDataset,
        MOSESDataset,
        QM9Dataset,
    )

    dataset_classes = {
        "qm9": QM9Dataset,
        "moses": MOSESDataset,
        "guacamol": GuacamolDataset,
    }
    cls = dataset_classes[dataset]
    try:
        test = [str(s) for s in cls(root=str(data_root), split="test").smiles]
        train = [str(s) for s in cls(root=str(data_root), split="train").smiles]
    except Exception as exc:
        print(f"reference data unavailable ({exc}); novelty and FCD will be nan")
        return None, None, None

    train_smiles = {c for s in train if (c := canonical_smiles(s))}

    fcd_model = reference_stats = None
    try:
        from fcd_torch import FCD

        # n_jobs=1 avoids a CUDA + fork deadlock when looping over checkpoints.
        fcd_model = FCD(device="cuda" if torch.cuda.is_available() else "cpu", n_jobs=1)
        rng = np.random.default_rng(0)
        reference = list(test)
        rng.shuffle(reference)
        reference_stats = fcd_model.precalc(reference[: int(cfg.get("fcd_reference_n", 10000))])
    except ImportError:
        print("fcd_torch not installed: FCD will be nan")

    return fcd_model, reference_stats, train_smiles


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--config",
        required=True,
        help="evaluation config YAML, e.g. eval_configs/qm9.yaml",
    )
    ap.add_argument("--out", default="results/evaluation.csv")
    args = ap.parse_args()

    cfg = OmegaConf.load(args.config)

    # Create the output directory now, not after sampling. A full evaluation is
    # hours of GPU time, and failing to write at the end would throw all of it
    # away; the default --out is under results/, which is gitignored and so is
    # absent from a fresh clone.
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dataset = str(cfg.get("dataset", "qm9")).lower()
    atom_decoder = ATOM_DECODERS[dataset]
    tokenized = cfg.get("tokenized_pt_path")
    tokenized = str(tokenized) if tokenized is not None else None

    num_samples = int(cfg.get("num_samples", 5000))
    masked_length = int(cfg.get("masked_length", 32))
    chunk = int(cfg.get("chunk_size", 500))
    seeds = [int(s) for s in cfg.get("seeds", [0])]
    use_ema = bool(cfg.get("use_ema", True))
    sampler_name = str(cfg.get("sampler", "role_aware"))
    # Forward only the sampler options the config actually sets, so that an
    # option the chosen sampler cannot use raises in build_sampler instead of
    # being silently dropped.
    sampler_kwargs = {
        key: cfg[key]
        for key in ("num_steps", "temperature", "randomness", "greedy")
        if key in cfg
    }

    fcd_model, reference_stats, train_smiles = load_reference(cfg, dataset)

    records = []
    for condition in cfg.conditions:
        label, ckpt = str(condition.label), str(condition.ckpt)
        model = load_model(ckpt, use_ema, device, tokenized_pt_path=tokenized)
        print(f"\n[{label}] {ckpt}\n  {model.describe()}", flush=True)

        for seed in seeds:
            seed_everything(seed)
            sampler = build_sampler(model, sampler_name, **sampler_kwargs)
            started = time.time()
            rows = sampler.sample(num_samples, masked_length, chunk_size=chunk)
            runtime = time.time() - started

            metrics = evaluate_rows(rows, model.tokenizer, atom_decoder, train_smiles)
            metrics["fcd"] = float("nan")
            if fcd_model is not None and reference_stats is not None:
                valid = [s for s in decode_rows(rows, model.tokenizer, atom_decoder) if s]
                if valid:
                    metrics["fcd"] = float(
                        fcd_model(pgen=fcd_model.precalc(valid), pref=reference_stats)
                    )

            metrics.update(
                dataset=dataset, condition=label, seed=seed, ckpt=ckpt,
                sampler=sampler_name, schedule_mode=model.schedule_mode,
                runtime_s=round(runtime, 2),
            )
            records.append(metrics)
            print(
                f"  seed={seed} valid={metrics['validity']:.4f} "
                f"uniq={metrics['uniqueness']:.4f} nov={metrics['novelty']:.4f} "
                f"fcd={metrics['fcd']:.3f} ({runtime:.0f}s)",
                flush=True,
            )

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    df = pd.DataFrame.from_records(records)
    df.to_csv(args.out, index=False)
    print(f"\nsaved per-run rows -> {args.out}")

    print(f"\n=== mean +/- 95% CI over {len(seeds)} seeds ===")
    present = [m for m in SUMMARY_METRICS if m in df.columns]
    header = f"{'condition':<14}" + "".join(f"{m:>22}" for m in present)
    print(header)
    summary = []
    for label, group in df.groupby("condition", sort=False):
        cells = ""
        row = {"condition": label}
        for metric in present:
            mean = group[metric].mean()
            half = confidence_interval(group[metric].values)
            row[f"{metric}_mean"], row[f"{metric}_ci95"] = mean, half
            cells += f"{f'{mean:.4f}+/-{half:.4f}':>22}"
        summary.append(row)
        print(f"{label:<14}{cells}")

    summary_path = args.out.replace(".csv", "_summary.csv")
    pd.DataFrame(summary).to_csv(summary_path, index=False)
    print(f"\nsaved summary -> {summary_path}")


if __name__ == "__main__":
    main()
