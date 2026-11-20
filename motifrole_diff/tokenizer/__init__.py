"""mSENT: motif-aware lossless serialization of molecular graphs.

This package is the paper's answer to RQ4. It extends the lossless SENT
serialization with a motif-aware traversal and, crucially, tags every emitted
token with one of four structural roles (:mod:`.roles`). The decoder is
unchanged, so decoding a serialization still returns a graph isomorphic to the
original -- the roles are extra annotation, not a change of representation.

Typical use::

    from motifrole_diff.tokenizer import MSENTAdapter, MotifRole

    tokenizer = MSENTAdapter(max_num_nodes=9, num_node_types=5, num_edge_types=4,
                             return_roles=True)
    token_ids, roles = tokenizer(graph)

Names are resolved lazily (PEP 562) so that importing a light submodule such as
:mod:`motifrole_diff.tokenizer.roles` does not drag in torch, RDKit or the
compiled SENT kernels.
"""
from __future__ import annotations

import importlib
from typing import Any

#: Public name -> submodule that defines it.
_EXPORTS: dict[str, str] = {
    "Graph2TrailAdapter": "motifrole_diff.tokenizer.adapter",
    "MSENTAdapter": "motifrole_diff.tokenizer.adapter",
    "Graph2TrailTokenizer": "motifrole_diff.tokenizer.msent_tokenizer",
    "compute_motif_ids": "motifrole_diff.tokenizer.motifs",
    "build_token_role_prior": "motifrole_diff.tokenizer.role_prior",
    "one_hot_role_prior": "motifrole_diff.tokenizer.role_prior",
    "gamma_per_token_id": "motifrole_diff.tokenizer.role_prior",
    "MotifRole": "motifrole_diff.tokenizer.roles",
    "CONTENT_ROLES": "motifrole_diff.tokenizer.roles",
    "NUM_ROLES": "motifrole_diff.tokenizer.roles",
    "ROLE_NAMES": "motifrole_diff.tokenizer.roles",
    "role_id": "motifrole_diff.tokenizer.roles",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(_EXPORTS[name]), name)
    globals()[name] = value  # cache so later lookups skip this hook
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS))
