"""Loading tokenized corpora and rebuilding the tokenizer that produced them.

A tokenized corpus is a single ``.pt`` file written by ``scripts/tokenize_dataset.py``.
Besides the padded token ids it carries everything needed to interpret them:

``padded_sequences``   ``[N, L]`` token ids, right-padded.
``attention_masks``    ``[N, L]``, 1 for real tokens and 0 for padding.
``roles``              ``[N, L]`` per-token structural role ids (Table 1).
``token_role_prior``   ``[V, 4]`` estimate of ``P(role | token id)``, used by the
                       role-aware sampler (Algorithm S1).
``max_num_nodes`` / ``num_node_types`` / ``num_edge_types`` / ``pad_id`` / ``vocab_size``
                       the scalars that reconstruct the tokenizer exactly.

Keeping the scalars with the corpus is what lets a trained checkpoint be loaded
and sampled from without the original molecule set being present: only a handful
of integers are needed, not the dataset.
"""
from __future__ import annotations

from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset

from motifrole_diff.tokenizer.adapter import MSENTAdapter


def load_tokenized_stats(pt_path: str) -> dict:
    """Read the tokenizer-defining scalars out of a tokenized ``.pt``.

    Args:
        pt_path: path to a tokenized corpus, or to a small stats blob that
            carries the same scalars without the token tensors.

    Returns:
        A dict with ``max_num_nodes``, ``num_node_types``, ``num_edge_types``,
        ``pad_id``, ``stored_vocab_size``, ``max_sequence_length`` and, when the
        file carries it, ``token_role_prior``.

    Raises:
        KeyError: if the file is missing a scalar the tokenizer needs.
    """
    blob = torch.load(pt_path, map_location="cpu", weights_only=False)
    required = ("max_num_nodes", "num_node_types", "num_edge_types")
    missing = [k for k in required if k not in blob]
    if missing:
        raise KeyError(
            f"{pt_path} is missing tokenizer scalars {missing}. Re-create it with "
            "scripts/tokenize_dataset.py."
        )

    sequences = blob.get("padded_sequences")
    stats = {
        "max_num_nodes": int(blob["max_num_nodes"]),
        "num_node_types": int(blob["num_node_types"]),
        "num_edge_types": int(blob["num_edge_types"]),
        "pad_id": int(blob.get("pad_id", 5)),
        "stored_vocab_size": int(blob.get("vocab_size", 0)),
        "max_sequence_length": int(sequences.shape[1]) if sequences is not None else None,
    }
    if "token_role_prior" in blob:
        stats["token_role_prior"] = blob["token_role_prior"].float()
    return stats


def get_tokenizer(config: Any) -> MSENTAdapter:
    """Rebuild the tokenizer described by a run config.

    The scalars come from the tokenized corpus named in ``config.data.tokenized_pt_path``,
    so the tokenizer is always exactly the one that produced the training data.
    """
    stats = load_tokenized_stats(config.data.tokenized_pt_path)
    return MSENTAdapter.from_stats(
        stats,
        labeled_graph=getattr(config.data, "labeled_graph", True),
        undirected=getattr(config.data, "undirected", True),
        append_eos=True,
        rng=getattr(config.data, "rng", 0),
        motif_aware=getattr(config.data, "motif_aware", True),
        alpha=getattr(config.data, "alpha", 2.0),
        hard_same_motif_first=getattr(config.data, "hard_same_motif_first", False),
        motif_attr_name=getattr(config.data, "motif_attr_name", "motif_ids"),
    )


class TokenizedCorpus(Dataset):
    """A tokenized corpus, optionally carrying per-token role labels.

    Roles are required to train MotifRole-Diff and ignored by uniform MDLM, so a
    single dataset class serves both conditions and the two are guaranteed to see
    byte-identical token streams.

    Args:
        pt_path: path to the tokenized ``.pt``.
        pad_id: padding token id, used only if the file stores no attention mask.
        require_roles: raise if the file has no ``roles`` tensor.
        role_scramble: role-destruction control to apply; see
            :mod:`motifrole_diff.diffusion.role_controls`.
        role_scramble_seed: seed for that control.
    """

    def __init__(
        self,
        pt_path: str,
        pad_id: int,
        require_roles: bool = False,
        role_scramble: str = "none",
        role_scramble_seed: int = 0,
    ) -> None:
        blob = torch.load(pt_path, map_location="cpu", weights_only=False)
        if "padded_sequences" not in blob:
            raise KeyError(
                f"{pt_path} has no 'padded_sequences'; found {sorted(blob)}. "
                "Re-create it with scripts/tokenize_dataset.py."
            )
        self.input_ids = blob["padded_sequences"].long()
        self.attention_mask = (
            blob["attention_masks"].long()
            if "attention_masks" in blob
            else (self.input_ids != pad_id).long()
        )

        self.roles: torch.Tensor | None = None
        if "roles" in blob:
            self.roles = blob["roles"].long()
        elif require_roles:
            raise KeyError(
                f"{pt_path} has no 'roles' tensor, which MotifRole-Diff needs. "
                "Re-tokenize with scripts/tokenize_dataset.py (roles are stored "
                "by default)."
            )

        if self.roles is not None and role_scramble and role_scramble != "none":
            from motifrole_diff.diffusion.role_controls import scramble_roles

            self.roles = scramble_roles(
                self.roles, self.attention_mask, role_scramble, role_scramble_seed
            )

    def __len__(self) -> int:
        return self.input_ids.size(0)

    def __getitem__(self, idx: int) -> dict:
        item = {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
        }
        if self.roles is not None:
            item["role_ids"] = self.roles[idx]
        return item


def get_dataloader(config: Any, require_roles: bool = False) -> DataLoader:
    """Build the training dataloader described by a run config."""
    tokenizer = get_tokenizer(config)
    dataset = TokenizedCorpus(
        config.data.tokenized_pt_path,
        pad_id=tokenizer.pad_token_id,
        require_roles=require_roles,
        role_scramble=getattr(config.data, "role_scramble", "none"),
        role_scramble_seed=int(getattr(config.data, "role_scramble_seed", 0)),
    )
    return DataLoader(
        dataset,
        batch_size=config.loader.batch_size,
        shuffle=getattr(config.loader, "shuffle", True),
        num_workers=getattr(config.loader, "num_workers", 0),
        pin_memory=getattr(config.loader, "pin_memory", torch.cuda.is_available()),
    )
