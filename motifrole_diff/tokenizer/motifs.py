"""Motif partition of a molecule.

The role labels of :mod:`motifrole_diff.tokenizer.roles` are defined relative to a
partition of the atoms into motifs. A token is ``INTERFACE`` exactly when it
crosses a boundary of this partition, so the partition is what makes the role
taxonomy well defined.

We use the CAMT5-style partition: atoms joined by a ring bond or by any
non-single bond are grouped into one motif, and every remaining atom forms its
own singleton motif. This keeps rings and multiple-bond systems intact (the
chemically rigid parts) and leaves single acyclic bonds as the cut points.
"""
from __future__ import annotations

import torch
from rdkit import Chem


def compute_motif_ids(mol: Chem.Mol) -> torch.Tensor:
    """Partition a molecule's atoms into motifs (CAMT5-style).

    Atoms connected through ring bonds or non-single bonds form shared motifs;
    all other atoms become singletons.

    Args:
        mol: an RDKit molecule.

    Returns:
        A ``[num_atoms]`` long tensor of motif ids, numbered from 0 with no gaps.
    """
    num_atoms = mol.GetNumAtoms()

    # Adjacency restricted to bonds that must stay inside a motif.
    selected_adj: list[list[int]] = [[] for _ in range(num_atoms)]
    for bond in mol.GetBonds():
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        keeps_motif_together = (
            bond.IsInRing() or bond.GetBondType() != Chem.rdchem.BondType.SINGLE
        )
        if keeps_motif_together:
            selected_adj[a].append(b)
            selected_adj[b].append(a)

    motif_ids = [-1] * num_atoms
    current_motif = 0

    # Connected components over the selected bonds.
    for atom_idx in range(num_atoms):
        if motif_ids[atom_idx] != -1 or not selected_adj[atom_idx]:
            continue
        stack = [atom_idx]
        motif_ids[atom_idx] = current_motif
        while stack:
            u = stack.pop()
            for v in selected_adj[u]:
                if motif_ids[v] == -1:
                    motif_ids[v] = current_motif
                    stack.append(v)
        current_motif += 1

    # Every atom not in a ring/multi-bond system is its own motif.
    for atom_idx in range(num_atoms):
        if motif_ids[atom_idx] == -1:
            motif_ids[atom_idx] = current_motif
            current_motif += 1

    return torch.tensor(motif_ids, dtype=torch.long)


#: Backwards-compatible alias for the name used in the original research code.
compute_camt5_style_motif_ids = compute_motif_ids
