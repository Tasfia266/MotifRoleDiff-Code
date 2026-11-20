import numpy as np
import torch
import pyximport
import importlib
import os
import sys
from torch_geometric import utils

pyximport.install(
    setup_args={"include_dirs": np.get_include()},
    language_level=3,
    inplace=True,
)

try:
    sent_utils = importlib.import_module(__package__ + ".sent_utils")
except (ImportError, TypeError):
    sys.path.insert(0, os.path.dirname(__file__))
    sent_utils = importlib.import_module("sent_utils")


def _normalize_rng(rng=None):
    if rng is None:
        return np.random.mtrand._rand
    if isinstance(rng, int):
        return np.random.RandomState(rng)
    return rng


def _to_csr(edge_index, num_nodes=None):
    return utils.to_scipy_sparse_matrix(edge_index, num_nodes=num_nodes).astype(np.int32).tocsr()


def _to_numpy_1d(x):
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    x = np.asarray(x)
    return x.reshape(-1).astype(np.int64, copy=False)


def sample_sent_from_graph(
    edge_index,
    num_nodes=None,
    max_length=-1,
    idx_offset=0,
    reset=-1,
    ladj=-2,
    radj=-3,
    undirected=True,
    rng=None,
):
    rng = _normalize_rng(rng)
    csr_matrix = _to_csr(edge_index, num_nodes=num_nodes)
    return sent_utils.sample_sent(csr_matrix, max_length, idx_offset, reset, ladj, radj, undirected, rng)


def sample_msent_from_graph(
    edge_index,
    motif_ids,
    num_nodes=None,
    max_length=-1,
    idx_offset=0,
    reset=-1,
    ladj=-2,
    radj=-3,
    undirected=True,
    rng=None,
    alpha=2.0,
    hard_same_motif_first=False,
):
    rng = _normalize_rng(rng)
    csr_matrix = _to_csr(edge_index, num_nodes=num_nodes)
    motif_ids = _to_numpy_1d(motif_ids)
    return sent_utils.sample_msent(
        csr_matrix,
        motif_ids,
        max_length,
        idx_offset,
        reset,
        ladj,
        radj,
        undirected,
        rng,
        float(alpha),
        bool(hard_same_motif_first),
    )


def get_graph_from_sent(walk_index, idx_offset, reset, ladj, radj, undirected=True):
    walk_index = walk_index.detach().cpu().numpy()
    edge_index = sent_utils.reconstruct_graph_from_sent(walk_index, reset, ladj, radj)
    edge_index = torch.from_numpy(edge_index)
    if undirected:
        edge_index_sym = torch.cat([edge_index[[1]], edge_index[[0]]])
        edge_index = torch.cat([edge_index, edge_index_sym], dim=1)
    edge_index, _ = utils.remove_self_loops(edge_index)
    edge_index, _, _ = utils.remove_isolated_nodes(edge_index)
    edge_index = utils.coalesce(edge_index)
    return edge_index


def sample_labeled_sent_from_graph(
    edge_index,
    node_labels,
    edge_labels,
    node_idx_offset=0,
    edge_idx_offset=0,
    num_nodes=None,
    max_length=-1,
    idx_offset=0,
    reset=-1,
    ladj=-2,
    radj=-3,
    undirected=True,
    rng=None,
):
    rng = _normalize_rng(rng)
    csr_matrix = _to_csr(edge_index, num_nodes=num_nodes)
    node_labels = _to_numpy_1d(node_labels)
    edge_labels = _to_numpy_1d(edge_labels)
    return sent_utils.sample_labeled_sent(
        csr_matrix,
        node_labels,
        edge_labels,
        node_idx_offset,
        edge_idx_offset,
        max_length,
        idx_offset,
        reset,
        ladj,
        radj,
        undirected,
        rng,
    )


def sample_labeled_msent_from_graph(
    edge_index,
    node_labels,
    edge_labels,
    motif_ids,
    node_idx_offset=0,
    edge_idx_offset=0,
    num_nodes=None,
    max_length=-1,
    idx_offset=0,
    reset=-1,
    ladj=-2,
    radj=-3,
    undirected=True,
    rng=None,
    alpha=2.0,
    hard_same_motif_first=False,
):
    rng = _normalize_rng(rng)
    csr_matrix = _to_csr(edge_index, num_nodes=num_nodes)
    node_labels = _to_numpy_1d(node_labels)
    edge_labels = _to_numpy_1d(edge_labels)
    motif_ids = _to_numpy_1d(motif_ids)
    return sent_utils.sample_labeled_msent(
        csr_matrix,
        node_labels,
        edge_labels,
        motif_ids,
        node_idx_offset,
        edge_idx_offset,
        max_length,
        idx_offset,
        reset,
        ladj,
        radj,
        undirected,
        rng,
        float(alpha),
        bool(hard_same_motif_first),
    )


def get_graph_from_labeled_sent(
    walk_index,
    idx_offset,
    node_idx_offset,
    edge_idx_offset,
    num_node_types,
    num_edge_types,
    reset,
    ladj,
    radj,
    undirected=True,
):
    walk_index = walk_index.detach().cpu().numpy()
    edge_index, node_labels, edge_labels = sent_utils.reconstruct_graph_from_labeled_sent(
        walk_index, reset, ladj, radj, idx_offset
    )
    max_node_idx = edge_index.flatten().max() + 1 if edge_index.size > 0 else 0
    node_labels = node_labels[idx_offset:max_node_idx]
    edge_index = torch.from_numpy(edge_index)
    node_labels = torch.from_numpy(node_labels)
    edge_labels = torch.from_numpy(edge_labels)
    edge_index -= idx_offset
    node_labels -= node_idx_offset
    edge_labels -= edge_idx_offset
    node_labels[(node_labels < 0) | (node_labels >= num_node_types)] = 0
    edge_labels[(edge_labels < 0) | (edge_labels >= num_edge_types)] = 0
    if undirected:
        edge_index_sym = torch.cat([edge_index[[1]], edge_index[[0]]])
        edge_index = torch.cat([edge_index, edge_index_sym], dim=1)
        edge_labels = torch.cat([edge_labels, edge_labels], dim=0)
    edge_index, edge_labels = utils.remove_self_loops(edge_index, edge_labels)
    edge_index, edge_labels = utils.coalesce(edge_index, edge_labels)
    return edge_index, node_labels, edge_labels
