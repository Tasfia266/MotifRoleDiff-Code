"""Molecular datasets and tokenized corpora.

* :mod:`.molecular_datasets` -- QM9, MOSES and GuacaMol as PyG datasets, each
  attaching a motif partition to every molecule at processing time.
* :mod:`.token_datasets` -- loading a tokenized corpus and rebuilding the exact
  tokenizer that produced it.
* :mod:`.chem_utils` -- RDKit helpers shared by the dataset and metric code.
"""
from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, str] = {
    "QM9Dataset": "motifrole_diff.data.molecular_datasets",
    "MOSESDataset": "motifrole_diff.data.molecular_datasets",
    "GuacamolDataset": "motifrole_diff.data.molecular_datasets",
    "TokenizedCorpus": "motifrole_diff.data.token_datasets",
    "get_dataloader": "motifrole_diff.data.token_datasets",
    "get_tokenizer": "motifrole_diff.data.token_datasets",
    "load_tokenized_stats": "motifrole_diff.data.token_datasets",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(_EXPORTS[name]), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS))
