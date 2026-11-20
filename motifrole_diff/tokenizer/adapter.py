"""Adapter exposing the mSENT tokenizer under a masked-LM interface.

:class:`~motifrole_diff.tokenizer.msent_tokenizer.Graph2TrailTokenizer` emits a
graph serialization but has no ``[MASK]`` token, because masking is a property of
the diffusion process rather than of the serialization. The adapter wraps it and
reserves exactly one extra vocabulary id for ``[MASK]`` *outside* the tokenizer's
native vocabulary, so the serialization, its grammar and its lossless decoder are
left untouched -- the condition Lemma 1 of the paper relies on.

The adapter is built from four dataset scalars (``max_num_nodes``,
``num_node_types``, ``num_edge_types`` and the resulting vocabulary size) rather
than from the raw molecule set. Those scalars are stored with every tokenized
dataset, so a checkpoint can be rebuilt and sampled from without the original
data ever being present -- see :func:`motifrole_diff.data.token_datasets.load_tokenized_stats`.
"""
from __future__ import annotations

import torch

from motifrole_diff.tokenizer.msent_tokenizer import Graph2TrailTokenizer


class MSENTAdapter:
    """Masked-LM view of the mSENT tokenizer.

    Exposes the ``bos/eos/pad/mask_token_id`` and ``vocab_size`` attributes the
    diffusion model expects, plus ``decode`` back to a graph.

    Attributes:
        base: the underlying :class:`Graph2TrailTokenizer`, configured and ready.
    """

    def __init__(
        self,
        max_num_nodes: int,
        num_node_types: int,
        num_edge_types: int,
        labeled_graph: bool = True,
        undirected: bool = True,
        append_eos: bool = True,
        rng: int | None = 0,
        motif_aware: bool = True,
        alpha: float = 2.0,
        hard_same_motif_first: bool = False,
        motif_attr_name: str = "motif_ids",
        return_roles: bool = False,
    ) -> None:
        """
        Args:
            max_num_nodes: largest atom count in the corpus; sets the span of
                atom-index tokens and therefore the vocabulary size.
            num_node_types: number of atom types (labeled graphs).
            num_edge_types: number of bond types (labeled graphs).
            labeled_graph: emit atom/bond label tokens (always ``True`` for molecules).
            undirected: treat the molecular graph as undirected.
            append_eos: terminate each sequence with ``[EOS]``.
            rng: seed for the traversal sampler; ``0`` makes serialization deterministic.
            motif_aware: use the mSENT (motif-aware) traversal rather than plain SENT.
                Setting this to ``False`` reproduces the SENT reference configuration.
            alpha: mSENT soft preference for continuing inside the current motif.
            hard_same_motif_first: if ``True``, never leave a motif while it has
                unvisited atoms (hard constraint instead of the soft ``alpha``).
            motif_attr_name: attribute holding motif ids on each input graph.
            return_roles: also emit the per-token role labels (needed for training
                MotifRole-Diff; not needed for sampling).
        """
        self.base = Graph2TrailTokenizer(
            dataset_names=[],
            max_length=-1,
            truncation_length=None,
            labeled_graph=labeled_graph,
            undirected=undirected,
            append_eos=append_eos,
            rng=rng,
            motif_aware=motif_aware,
            alpha=alpha,
            hard_same_motif_first=hard_same_motif_first,
            motif_attr_name=motif_attr_name,
            return_roles=return_roles,
        )
        self.base.set_num_nodes(int(max_num_nodes))
        self.base.set_num_node_and_edge_types(
            num_node_types=int(num_node_types),
            num_edge_types=int(num_edge_types),
        )

        self._bos = self.base.sos
        self._eos = self.base.eos
        self._pad = self.base.pad
        # One id past the serialization's vocabulary, so no native token is shadowed.
        self._mask = len(self.base)
        self._vocab_size = len(self.base) + 1

    # ------------------------------------------------------------- constructors
    @classmethod
    def from_stats(cls, stats: dict, **kwargs) -> "MSENTAdapter":
        """Build from the scalar dict returned by ``load_tokenized_stats``."""
        return cls(
            max_num_nodes=stats["max_num_nodes"],
            num_node_types=stats["num_node_types"],
            num_edge_types=stats["num_edge_types"],
            **kwargs,
        )

    @classmethod
    def from_dataset(cls, dataset, **kwargs) -> "MSENTAdapter":
        """Build from a molecular dataset, reading the scalars off it directly."""
        return cls(
            max_num_nodes=max(d.num_nodes for d in dataset),
            num_node_types=dataset.num_node_types,
            num_edge_types=dataset.num_edge_types,
            **kwargs,
        )

    # ---------------------------------------------------------------- interface
    @property
    def bos_token_id(self) -> int:
        return self._bos

    @property
    def eos_token_id(self) -> int:
        return self._eos

    @property
    def pad_token_id(self) -> int:
        return self._pad

    @property
    def mask_token_id(self) -> int:
        """The absorbing state; one id beyond the serialization's own vocabulary."""
        return self._mask

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    @property
    def unk_token_id(self) -> None:
        """The serialization has no unknown token: every id is a grammar symbol."""
        return None

    def __len__(self) -> int:
        return self._vocab_size

    def __call__(self, data):
        """Serialize one graph; returns ``ids`` or ``(ids, roles)`` if configured."""
        return self.base(data)

    def decode(self, ids):
        """Decode token ids back to a graph, dropping any residual ``[MASK]``."""
        ids = torch.as_tensor(ids)
        ids = ids[ids != self._mask]
        return self.base.decode(ids)

    def batch_decode(self, batch_ids, skip_special_tokens: bool = True) -> list:
        """Strip special ids from each row; for inspection and debugging."""
        special = {self._bos, self._eos, self._pad, self._mask}
        out = []
        for row in batch_ids:
            row = torch.as_tensor(row).detach().cpu().tolist()
            if skip_special_tokens:
                row = [x for x in row if x not in special]
            out.append(row)
        return out


#: Name used in the original research code and in older checkpoints.
Graph2TrailAdapter = MSENTAdapter
