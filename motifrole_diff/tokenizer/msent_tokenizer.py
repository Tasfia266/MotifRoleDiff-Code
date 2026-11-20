import torch
from torch_geometric.data import Data

from motifrole_diff.tokenizer.batch_converter import BatchConverter
from motifrole_diff.tokenizer.sent_kernels import (
    get_graph_from_labeled_sent,
    get_graph_from_sent,
    sample_labeled_msent_from_graph,
    sample_labeled_sent_from_graph,
    sample_msent_from_graph,
    sample_sent_from_graph,
)


class Graph2TrailTokenizer(object):
    sos: int = 0
    reset: int = 1
    ladj: int = 2
    radj: int = 3
    eos: int = 4
    pad: int = 5
    special_toks = ['sos', 'reset', 'ladj', 'radj', 'eos', 'pad']
    role_special: int = 0
    role_interior: int = 1
    role_interface: int = 2
    role_syntax: int = 3
    token_roles = ['special', 'interior', 'interface', 'syntax']
    role_to_idx = {
        'special': role_special,
        'interior': role_interior,
        'interiori': role_interior,
        'interface': role_interface,
        'syntax': role_syntax,
        'syntex': role_syntax,
    }

    def __init__(
        self,
        dataset_names=None,
        max_length=-1,
        truncation_length=None,
        labeled_graph=False,
        undirected=True,
        append_eos=True,
        rng=None,
        motif_aware=False,
        alpha=2.0,
        hard_same_motif_first=False,
        motif_attr_name='motif_ids',
        return_roles=False,
        **kwargs,
    ):
        self.dataset_names = dataset_names or []
        self.max_length = max_length
        self.undirected = undirected
        self.append_eos = append_eos
        self.truncation_length = truncation_length
        self.rng = rng
        self.motif_aware = motif_aware
        self.alpha = float(alpha)
        self.hard_same_motif_first = bool(hard_same_motif_first)
        self.motif_attr_name = motif_attr_name
        self.return_roles = bool(return_roles)
        if len(self.dataset_names) > 0:
            self.dataset_to_idx = {
                dataset_name: i + len(self.special_toks)
                for i, dataset_name in enumerate(self.dataset_names)
            }
        else:
            self.dataset_to_idx = {}
        self.idx_offset = len(self.special_toks) + len(self.dataset_names)
        self.max_num_nodes = None
        self.labeled_graph = labeled_graph
        self.num_node_types = 0
        self.num_edge_types = 0

    def set_num_nodes(self, max_num_nodes):
        if (self.max_num_nodes is None) or (self.max_num_nodes < max_num_nodes):
            self.max_num_nodes = max_num_nodes

    def set_num_node_and_edge_types(self, num_node_types=0, num_edge_types=0):
        if self.labeled_graph:
            self.num_node_types = num_node_types
            self.num_edge_types = num_edge_types
            self.node_idx_offset = self.idx_offset + self.max_num_nodes
            self.edge_idx_offset = self.node_idx_offset + self.num_node_types

    def __len__(self):
        assert self.max_num_nodes is not None, 'run self.set_num_nodes() first'
        if self.labeled_graph:
            return self.idx_offset + self.max_num_nodes + self.num_node_types + self.num_edge_types
        return self.idx_offset + self.max_num_nodes

    def __call__(self, data):
        return self.tokenize(data)

    def get_dataset_idx(self, dataset_name):
        return self.dataset_to_idx.get(dataset_name, None)

    def _get_motif_ids(self, data):
        motif_ids = getattr(data, self.motif_attr_name, None)
        if motif_ids is None:
            raise AttributeError(
                f"motif_aware=True but '{self.motif_attr_name}' was not found on the input Data object."
            )
        return motif_ids

    def _node_motifs_by_walk_index(self, motif_ids, node_index_map):
        if isinstance(motif_ids, torch.Tensor):
            motif_ids = motif_ids.detach().cpu().long().flatten()
        else:
            motif_ids = torch.as_tensor(motif_ids, dtype=torch.long).flatten()
        if isinstance(node_index_map, torch.Tensor):
            node_index_map = node_index_map.detach().cpu().long().flatten()
        else:
            node_index_map = torch.as_tensor(node_index_map, dtype=torch.long).flatten()
        if node_index_map.numel() == 0:
            return torch.empty((0,), dtype=torch.long)

        valid = node_index_map >= 0
        if not bool(valid.any()):
            return torch.empty((0,), dtype=torch.long)

        walk_motifs = torch.full(
            (int(node_index_map[valid].max().item()) + 1,),
            -1,
            dtype=torch.long,
        )
        walk_motifs[node_index_map[valid]] = motif_ids[valid]
        return walk_motifs

    def _build_unlabeled_roles(self, walk_index, node_index_map, motif_ids=None):
        roles = torch.full((walk_index.shape[0],), self.role_interior, dtype=torch.long)
        roles[(walk_index == self.reset) | (walk_index == self.ladj) | (walk_index == self.radj)] = self.role_syntax

        if motif_ids is None or node_index_map is None:
            return roles

        walk_motifs = self._node_motifs_by_walk_index(motif_ids, node_index_map)
        if walk_motifs.numel() == 0:
            return roles

        # prev_main_motif: motif of the last atom visited on the main trail (the
        #   source of the next tree transition). Reset to None on [RESET].
        # anchor_motif: motif of the current main atom, used to classify the
        #   back-edges emitted inside a [ladj ... radj] neighbourhood block.
        prev_main_motif = None
        anchor_motif = None
        in_adjacency = False
        for i, token in enumerate(walk_index.tolist()):
            if token == self.reset:
                prev_main_motif = None
                anchor_motif = None
                in_adjacency = False
                continue
            if token == self.ladj:
                in_adjacency = True
                continue
            if token == self.radj:
                in_adjacency = False
                continue
            if token < self.idx_offset:
                continue

            walk_node = token - self.idx_offset
            if walk_node < 0 or walk_node >= walk_motifs.numel():
                continue
            motif = int(walk_motifs[walk_node].item())
            if motif < 0:
                continue

            if in_adjacency:
                # Back-reference to a previously visited atom; the implicit edge
                # joins the current main atom (anchor) and this atom.
                same = anchor_motif is not None and motif == anchor_motif
                roles[i] = self.role_interior if same else self.role_interface
            else:
                # First atom of a segment (prev_main_motif is None) starts a new
                # motif run -> interior. Otherwise the transition into this atom
                # is interior iff it stays in the same motif.
                same = prev_main_motif is None or motif == prev_main_motif
                roles[i] = self.role_interior if same else self.role_interface
                prev_main_motif = motif
                anchor_motif = motif

        return roles

    def _build_labeled_roles(self, walk_index, node_index_map, motif_ids=None):
        roles = torch.full((walk_index.shape[0],), self.role_interior, dtype=torch.long)
        roles[(walk_index == self.reset) | (walk_index == self.ladj) | (walk_index == self.radj)] = self.role_syntax

        if motif_ids is None or node_index_map is None:
            return roles

        walk_motifs = self._node_motifs_by_walk_index(motif_ids, node_index_map)
        if walk_motifs.numel() == 0:
            return roles

        # An edge-label token is emitted *before* its destination atom, so its
        # role (which depends on both endpoints' motifs) is only resolvable once
        # the next atom is seen. We therefore defer the edge token and back-fill
        # it with the same role assigned to that atom.
        prev_main_motif = None
        anchor_motif = None
        in_adjacency = False
        pending_edge_idx = -1
        last_content_role = self.role_interior
        for i, token in enumerate(walk_index.tolist()):
            if token == self.reset:
                prev_main_motif = None
                anchor_motif = None
                in_adjacency = False
                pending_edge_idx = -1
                continue
            if token == self.ladj:
                in_adjacency = True
                continue
            if token == self.radj:
                in_adjacency = False
                continue

            if token >= self.edge_idx_offset:
                # Edge label: defer until the destination atom resolves the role.
                pending_edge_idx = i
                continue
            if token >= self.node_idx_offset:
                # Node label mirrors the role of the atom it annotates.
                roles[i] = last_content_role
                continue
            if token < self.idx_offset:
                continue

            walk_node = token - self.idx_offset
            if walk_node < 0 or walk_node >= walk_motifs.numel():
                pending_edge_idx = -1
                continue
            motif = int(walk_motifs[walk_node].item())
            if motif < 0:
                pending_edge_idx = -1
                continue

            if in_adjacency:
                same = anchor_motif is not None and motif == anchor_motif
                role = self.role_interior if same else self.role_interface
            else:
                same = prev_main_motif is None or motif == prev_main_motif
                role = self.role_interior if same else self.role_interface
                prev_main_motif = motif
                anchor_motif = motif

            roles[i] = role
            last_content_role = role
            if pending_edge_idx >= 0:
                roles[pending_edge_idx] = role
                pending_edge_idx = -1

        return roles

    def _build_roles(self, walk_index, node_index_map, data):
        motif_ids = getattr(data, self.motif_attr_name, None) if self.motif_aware else None
        if self.labeled_graph:
            return self._build_labeled_roles(walk_index, node_index_map, motif_ids)
        return self._build_unlabeled_roles(walk_index, node_index_map, motif_ids)

    def _sample_walk(self, data):
        common_kwargs = dict(
            edge_index=data.edge_index,
            num_nodes=data.num_nodes,
            max_length=self.max_length,
            idx_offset=self.idx_offset,
            reset=self.reset,
            ladj=self.ladj,
            radj=self.radj,
            undirected=self.undirected,
            rng=self.rng,
        )

        if self.labeled_graph:
            labeled_kwargs = dict(
                node_labels=data.x.flatten(),
                edge_labels=data.edge_attr,
                node_idx_offset=self.node_idx_offset,
                edge_idx_offset=self.edge_idx_offset,
            )
            if self.motif_aware:
                motif_ids = self._get_motif_ids(data)
                return sample_labeled_msent_from_graph(
                    motif_ids=motif_ids,
                    alpha=self.alpha,
                    hard_same_motif_first=self.hard_same_motif_first,
                    **common_kwargs,
                    **labeled_kwargs,
                )
            return sample_labeled_sent_from_graph(**common_kwargs, **labeled_kwargs)

        if self.motif_aware:
            motif_ids = self._get_motif_ids(data)
            return sample_msent_from_graph(
                motif_ids=motif_ids,
                alpha=self.alpha,
                hard_same_motif_first=self.hard_same_motif_first,
                **common_kwargs,
            )
        return sample_sent_from_graph(**common_kwargs)

    def tokenize_with_motifs(self, data):
        """Serialize a graph and report which motif each token belongs to.

        This exposes the alignment between the token stream and the motif
        partition, which the motif-locality metrics of the paper (Table S9) are
        defined over. It does not change the serialization: the returned tokens
        are exactly what ``tokenize`` produces for the same input and RNG state.

        Args:
            data: a graph carrying motif ids under ``self.motif_attr_name``.

        Works for both serializations. ``motif_aware`` controls whether the
        *traversal* uses the partition; the partition itself comes from the graph,
        so a plain-SENT tokenizer can still report which motif each token lands
        in. That is what makes the SENT-vs-mSENT locality comparison symmetric:
        the same partition scores both orderings.

        Returns:
            A tuple ``(tokens, roles, token_motif, token_atom, node_index_map)`` where

            * ``tokens`` ``[L]`` are the serialized token ids,
            * ``roles`` ``[L]`` are the per-token structural roles,
            * ``token_motif`` ``[L]`` is the motif id of each token, or ``-1`` for
              tokens that do not correspond to an atom (syntax, labels, control),
            * ``token_atom`` ``[L]`` is the atom index each token refers to in
              *traversal* numbering, or ``-1``,
            * ``node_index_map`` maps each original atom index to its traversal
              index, so a graph's own ``edge_index`` can be mapped into the
              numbering ``token_atom`` uses.

        Raises:
            ValueError: if the graph carries no motif ids under
                ``self.motif_attr_name``.
        """
        if getattr(data, self.motif_attr_name, None) is None:
            raise ValueError(
                f"tokenize_with_motifs needs motif ids on the graph under "
                f"{self.motif_attr_name!r}; attach them with "
                "motifrole_diff.tokenizer.motifs.compute_motif_ids."
            )
        if not data.is_coalesced():
            data = data.coalesce()

        walk_index, node_index_map = self._sample_walk(data)
        walk_index = torch.from_numpy(walk_index)
        motif_ids = getattr(data, self.motif_attr_name)
        walk_motifs = self._node_motifs_by_walk_index(motif_ids, node_index_map)
        roles = self._build_roles(walk_index, node_index_map, data)

        # Atom-index tokens occupy [idx_offset, idx_offset + max_num_nodes).
        atom_token_end = self.idx_offset + self.max_num_nodes
        token_motif = torch.full_like(walk_index, -1)
        token_atom = torch.full_like(walk_index, -1)
        is_atom = (walk_index >= self.idx_offset) & (walk_index < atom_token_end)
        atom_idx = walk_index[is_atom] - self.idx_offset
        in_range = atom_idx < walk_motifs.numel()
        positions = torch.nonzero(is_atom, as_tuple=False).squeeze(-1)[in_range]
        token_atom[positions] = atom_idx[in_range]
        token_motif[positions] = walk_motifs[atom_idx[in_range]]

        # Re-apply the [BOS]/[EOS] frame that `tokenize` adds, so the returned
        # arrays line up position-for-position with a tokenized sequence.
        start_offset, end_offset = 1, (1 if self.append_eos else 0)
        total = walk_index.shape[0] + start_offset + end_offset

        def framed(values, fill):
            out = torch.full((total,), fill, dtype=torch.long)
            stop = -end_offset if end_offset else total
            out[start_offset:stop] = values
            return out

        tokens = framed(walk_index, self.pad)
        tokens[0] = self.sos
        if self.append_eos:
            tokens[-1] = self.eos
        return (
            tokens,
            framed(roles, self.role_special),
            framed(token_motif, -1),
            framed(token_atom, -1),
            torch.as_tensor(node_index_map, dtype=torch.long),
        )

    def tokenize(self, data, return_roles=None):
        if return_roles is None:
            return_roles = self.return_roles
        if not data.is_coalesced():
            data = data.coalesce()
        walk_index, node_index_map = self._sample_walk(data)

        start_offset = 1
        end_offset = 1 if self.append_eos else 0
        dataset_name_idx = None
        if hasattr(data, 'dataset_name') and len(self.dataset_names) > 0:
            dataset_name_idx = self.get_dataset_idx(data.dataset_name)
            if dataset_name_idx is not None:
                start_offset += 1

        walk_index = torch.from_numpy(walk_index)
        roles = self._build_roles(walk_index, node_index_map, data) if return_roles else None
        walk_index_new = torch.zeros((walk_index.shape[0] + start_offset + end_offset,), dtype=walk_index.dtype)
        walk_index_new[0] = self.sos
        if dataset_name_idx is not None:
            walk_index_new[1] = dataset_name_idx
        if self.append_eos:
            walk_index_new[-1] = self.eos
            walk_index_new[start_offset:-1] = walk_index
        else:
            walk_index_new[start_offset:] = walk_index
        if return_roles:
            roles_new = torch.full(
                (walk_index_new.shape[0],),
                self.role_special,
                dtype=torch.long,
            )
            if self.append_eos:
                roles_new[start_offset:-1] = roles
            else:
                roles_new[start_offset:] = roles
            return walk_index_new, roles_new
        return walk_index_new

    def decode(self, walk_index):
        walk_index = walk_index[(walk_index != self.pad) & (walk_index != self.sos) & (walk_index != self.eos)]
        dataset_name = None
        if len(self.dataset_names) > 0 and len(walk_index) > 0 and (walk_index[0] - len(self.special_toks) < len(self.dataset_names)):
            dataset_name = self.dataset_names[walk_index[0] - len(self.special_toks)]
            walk_index = walk_index[1:]

        if self.labeled_graph:
            edge_index, node_labels, edge_labels = get_graph_from_labeled_sent(
                walk_index=walk_index,
                idx_offset=self.idx_offset,
                node_idx_offset=self.node_idx_offset,
                edge_idx_offset=self.edge_idx_offset,
                num_node_types=self.num_node_types,
                num_edge_types=self.num_edge_types,
                reset=self.reset,
                ladj=self.ladj,
                radj=self.radj,
                undirected=self.undirected,
            )
            num_nodes = int(max(edge_index.flatten().max() + 1, len(node_labels))) if edge_index.numel() > 0 else len(node_labels)
            return Data(
                x=node_labels,
                edge_index=edge_index,
                edge_attr=edge_labels,
                num_nodes=num_nodes,
                dataset_name=dataset_name,
            )

        edge_index = get_graph_from_sent(
            walk_index=walk_index,
            idx_offset=self.idx_offset,
            reset=self.reset,
            ladj=self.ladj,
            radj=self.radj,
            undirected=self.undirected,
        )
        num_nodes = int(edge_index.flatten().max() + 1) if edge_index.numel() > 0 else 0
        return Data(edge_index=edge_index, dataset_name=dataset_name, num_nodes=num_nodes)

    def batch_converter(self):
        return BatchConverter(self, self.truncation_length)
