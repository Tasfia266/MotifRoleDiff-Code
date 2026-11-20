"""Publish trained checkpoints to a Hugging Face model repo (optional).

Uploads each checkpoint together with a small per-dataset stats blob (tokenizer
scalars plus the token-role prior) and a manifest, so that
``motifrole_diff.hub.from_pretrained(name)`` can rebuild and sample from any of
them without the training data being present.

Authentication (needed only for a real upload)::

    export HF_TOKEN=hf_...        # or: huggingface-cli login

Examples::

    python -m scripts.upload_to_hf --repo your-user/motifrole-diff \\
        --checkpoint qm9_motifrole=checkpoints/qm9_motifrole/last.ckpt \\
        --tokenized qm9=data/qm9_tokens.pt --private --dry-run
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile

from motifrole_diff.hub import MANIFEST_PATH, dataset_family, extract_stats, save_stats_blob


def parse_pair(spec: str, flag: str) -> tuple[str, str]:
    if "=" not in spec:
        raise SystemExit(f"{flag} expects NAME=PATH, got {spec!r}")
    name, path = spec.split("=", 1)
    if not os.path.exists(path):
        raise SystemExit(f"{flag}: no such file: {path}")
    return name, path


def model_card(repo: str, models: list[tuple[str, str]], families: set[str]) -> str:
    rows = "\n".join(
        f"| `{name}` | {dataset_family(name)} | {os.path.getsize(path) // (1024 * 1024)} MB |"
        for name, path in models
    )
    return f"""---
license: other
tags:
  - motifrole-diff
  - molecular-generation
  - discrete-diffusion
library_name: pytorch
pipeline_tag: graph-ml
---

# MotifRole-Diff -- checkpoint registry

Checkpoints for **MotifRole-Diff: Risk-Optimal Role-Aware Corruption for Masked
Molecular Graph Diffusion**. Dataset families: {', '.join(sorted(families))}.

Each checkpoint is self-contained; a per-family `stats/<family>.stats.pt` blob
supplies the tokenizer scalars and the token-role prior.

## Load and sample

```python
from motifrole_diff.hub import from_pretrained
from motifrole_diff.diffusion.sampling import ConfidenceSampler

model = from_pretrained("{models[0][0]}", repo_id="{repo}")
rows = ConfidenceSampler(model, temperature=0.8).sample(100, 32)
```

Or from the command line:

```bash
export MOTIFROLE_HF_REPO={repo}
python -m motifrole_diff.cli.sample --model {models[0][0]} --n 100
```

## Models

| model | dataset | size |
|-------|---------|------|
{rows}
"""


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--repo", required=True, help="target repo id")
    ap.add_argument(
        "--checkpoint", action="append", required=True, metavar="NAME=PATH",
        help="a checkpoint to publish; repeatable",
    )
    ap.add_argument(
        "--tokenized", action="append", required=True, metavar="FAMILY=PATH",
        help="tokenized corpus per dataset family; repeatable",
    )
    ap.add_argument("--private", action="store_true", help="create the repo private")
    ap.add_argument("--dry-run", action="store_true", help="stage and report, upload nothing")
    args = ap.parse_args()

    models = [parse_pair(s, "--checkpoint") for s in args.checkpoint]
    corpora = dict(parse_pair(s, "--tokenized") for s in args.tokenized)
    families = {dataset_family(name) for name, _ in models}

    missing = families - set(corpora)
    if missing:
        raise SystemExit(f"no --tokenized given for dataset family: {', '.join(sorted(missing))}")

    stage = tempfile.mkdtemp(prefix="motifrole_hf_")
    family_stats = {}
    for family in sorted(families):
        stats = extract_stats(corpora[family])
        out = os.path.join(stage, f"{family}.stats.pt")
        save_stats_blob(stats, out)
        family_stats[family] = out
        has_prior = "token_role_prior" in stats
        print(
            f"  stats[{family}] <- {corpora[family]} "
            f"(max_num_nodes={stats['max_num_nodes']}, role_prior={'yes' if has_prior else 'NO'})"
        )
        if not has_prior:
            print(
                f"    warning: {corpora[family]} has no token-role prior, so "
                "role-aware sampling will be unavailable for this family."
            )

    manifest = {
        "format": 2,
        "models": {
            name: {
                "ckpt": f"models/{name}/last.ckpt",
                "stats": f"stats/{dataset_family(name)}.stats.pt",
                "dataset": dataset_family(name),
            }
            for name, _ in models
        },
    }
    manifest_path = os.path.join(stage, MANIFEST_PATH)
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    card_path = os.path.join(stage, "README.md")
    with open(card_path, "w") as f:
        f.write(model_card(args.repo, models, families))

    files = [(f"models/{name}/last.ckpt", path) for name, path in models]
    files += [(f"stats/{fam}.stats.pt", path) for fam, path in family_stats.items()]
    files += [(MANIFEST_PATH, manifest_path), ("README.md", card_path)]

    total_mb = sum(os.path.getsize(p) for _, p in files) / (1024 * 1024)
    print(
        f"\nPlan: upload {len(files)} files (~{total_mb:.0f} MB) to "
        f"'{args.repo}' (private={args.private}):"
    )
    for repo_path, _ in files:
        print(f"  - {repo_path}")

    if args.dry_run:
        print(f"\n[dry-run] staged under {stage}; nothing uploaded.")
        return

    from huggingface_hub import CommitOperationAdd, HfApi
    from huggingface_hub.utils import HfHubHTTPError

    api = HfApi()
    try:
        whoami = api.whoami()
    except Exception:
        sys.exit(
            "Not authenticated with Hugging Face. Create a WRITE token at "
            "https://huggingface.co/settings/tokens then:\n"
            "    export HF_TOKEN=hf_...    # or: huggingface-cli login"
        )
    print(f"\nAuthenticated as: {whoami.get('name')}")

    api.create_repo(args.repo, repo_type="model", private=args.private, exist_ok=True)
    try:
        api.create_commit(
            repo_id=args.repo,
            repo_type="model",
            operations=[
                CommitOperationAdd(path_in_repo=rp, path_or_fileobj=lp) for rp, lp in files
            ],
            commit_message=f"Upload {len(models)} MotifRole-Diff checkpoints",
        )
    except HfHubHTTPError as exc:
        sys.exit(f"upload failed: {exc}")

    print(f"\nDone: https://huggingface.co/{args.repo}")


if __name__ == "__main__":
    main()
