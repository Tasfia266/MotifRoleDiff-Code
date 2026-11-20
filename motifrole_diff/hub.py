"""Optional Hugging Face Hub integration for trained checkpoints.

Publishing checkpoints is cheap here because a checkpoint is self-contained: its
Lightning ``hyper_parameters.config`` already carries the full architecture. The
only extra artifact needed to rebuild the tokenizer is a handful of dataset
scalars plus the token-role prior, shipped as a small ``stats/<family>.stats.pt``
blob instead of the multi-hundred-megabyte tokenized corpus.

Repo resolution order: the explicit ``repo_id`` argument, then the
``MOTIFROLE_HF_REPO`` environment variable.

This module is entirely optional -- the code trains, samples and evaluates from
local paths without it.
"""
from __future__ import annotations

import json
import os
from typing import Optional

import torch

ENV_REPO = "MOTIFROLE_HF_REPO"
LEGACY_ENV_REPO = "SFD_HF_REPO"
MANIFEST_PATH = "manifest.json"


def dataset_family(model_name: str) -> str:
    """Infer which dataset a checkpoint belongs to from its name."""
    name = model_name.lower()
    for family in ("moses", "guacamol"):
        if name.startswith(family):
            return family
    return "qm9"


def resolve_repo(repo_id: Optional[str]) -> str:
    """Resolve the target repo, or explain how to set one."""
    repo_id = repo_id or os.getenv(ENV_REPO) or os.getenv(LEGACY_ENV_REPO)
    if not repo_id:
        raise ValueError(
            "No Hugging Face repo id. Pass repo_id=... or set "
            f"{ENV_REPO} (e.g. 'your-user/motifrole-diff')."
        )
    return repo_id


def extract_stats(tokenized_pt_path: str) -> dict:
    """Read the tokenizer scalars (and role prior) from a tokenized corpus."""
    from motifrole_diff.data.token_datasets import load_tokenized_stats

    return load_tokenized_stats(tokenized_pt_path)


def save_stats_blob(stats: dict, out_path: str) -> None:
    """Write the small stand-in that reproduces ``load_tokenized_stats`` exactly.

    A length-encoding dummy ``padded_sequences`` recovers ``max_sequence_length``
    with no special-casing on the reading side, and the token-role prior is
    carried along so role-aware sampling still works away from the corpus.
    """
    sequence_length = stats.get("max_sequence_length") or 1
    blob = {
        "max_num_nodes": int(stats["max_num_nodes"]),
        "num_node_types": int(stats["num_node_types"]),
        "num_edge_types": int(stats["num_edge_types"]),
        "pad_id": int(stats["pad_id"]),
        "vocab_size": int(stats["stored_vocab_size"]),
        "padded_sequences": torch.zeros(1, int(sequence_length), dtype=torch.long),
    }
    if "token_role_prior" in stats:
        blob["token_role_prior"] = stats["token_role_prior"]
    torch.save(blob, out_path)


def _download(repo_id: str, filename: str, token: Optional[str] = None) -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo_id=repo_id, filename=filename, token=token)


def load_manifest(repo_id: Optional[str] = None, token: Optional[str] = None) -> dict:
    """Download and parse the repo's ``manifest.json`` model registry."""
    path = _download(resolve_repo(repo_id), MANIFEST_PATH, token=token)
    with open(path) as f:
        return json.load(f)


def list_pretrained(repo_id: Optional[str] = None, token: Optional[str] = None) -> list:
    """Names of the models available in the repo."""
    return sorted(load_manifest(repo_id, token).get("models", {}).keys())


def from_pretrained(
    model_name: str,
    repo_id: Optional[str] = None,
    use_ema: bool = True,
    device: Optional[str] = None,
    token: Optional[str] = None,
):
    """Download a checkpoint plus its tokenizer stats and return a ready model.

    Everything is cached by ``huggingface_hub``, so repeat calls are offline-fast.

    Args:
        model_name: a key of the repo's manifest.
        repo_id: the repo; defaults to ``$MOTIFROLE_HF_REPO``.
        use_ema: load the EMA weights, as the paper's evaluation does.
        device: where to place the model; auto-detected when ``None``.
        token: Hugging Face token, for private repos.

    Returns:
        A model in eval mode.

    Raises:
        KeyError: if ``model_name`` is not in the repo's manifest.
    """
    repo_id = resolve_repo(repo_id)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    models = load_manifest(repo_id, token).get("models", {})
    if model_name not in models:
        raise KeyError(f"'{model_name}' not found in {repo_id}. Available: {sorted(models)}")

    entry = models[model_name]
    checkpoint_path = _download(repo_id, entry["ckpt"], token=token)
    stats_path = _download(repo_id, entry["stats"], token=token)

    from motifrole_diff.utils.checkpoints import load_model

    return load_model(
        checkpoint_path, use_ema=use_ema, device=device, tokenized_pt_path=stats_path
    )
