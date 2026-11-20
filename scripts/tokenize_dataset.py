"""Tokenize a molecular dataset into mSENT sequences with per-token roles.

One script for all three datasets. It writes a single ``.pt`` holding the padded
token ids, the attention mask, the per-token structural roles, the token-role
prior ``P(r | v)`` needed by role-aware sampling, and the scalars that rebuild the
tokenizer exactly.

Pass ``--plain-sent`` to serialize with the motif-unaware traversal instead. That
produces the SENT reference configuration of the ablation: same pipeline, same
budget, only the serialization differs.

Examples::

    python -m scripts.tokenize_dataset --dataset qm9   --data-root data/raw
    python -m scripts.tokenize_dataset --dataset moses --limit 50000
    python -m scripts.tokenize_dataset --dataset guacamol --limit 100000
    python -m scripts.tokenize_dataset --dataset qm9 --plain-sent --out data/qm9_sent.pt
"""
from __future__ import annotations

import argparse
import os

import torch
from rdkit import Chem, RDLogger
from torch_geometric.data import Data

from motifrole_diff.tokenizer.adapter import MSENTAdapter
from motifrole_diff.tokenizer.motifs import compute_motif_ids
from motifrole_diff.tokenizer.role_prior import build_token_role_prior, summarize_prior
from motifrole_diff.tokenizer.roles import ROLE_NAMES
from motifrole_diff.utils.seeding import seed_everything

RDLogger.DisableLog("rdApp.*")


def load_graphs(dataset: str, data_root: str, limit: int | None, smiles_file: str | None):
    """Load molecules as PyG graphs carrying motif ids.

    QM9 and MOSES come from their dataset classes, which attach motif ids during
    processing. GuacaMol is read from its plain ``.smiles`` file, because
    processing the full corpus is unnecessary just to tokenize a subset.
    """
    from motifrole_diff.data.molecular_datasets import (
        GuacamolDataset,
        MOSESDataset,
        QM9Dataset,
    )

    if dataset == "qm9":
        ds = QM9Dataset(root=os.path.abspath(data_root), split="train")
        graphs = [ds[i] for i in range(min(limit or len(ds), len(ds)))]
        return graphs, ds.num_node_types, ds.num_edge_types, list(QM9Dataset.atom_decoder)

    if dataset == "moses":
        types = {a: i for i, a in enumerate(MOSESDataset.atom_decoder)}
        bonds = MOSESDataset.bonds
        import pandas as pd

        csv = smiles_file or os.path.join(
            data_root, "mol", "MOSES", "raw", "train_moses.csv"
        )
        smiles = pd.read_csv(csv)["SMILES"].values
        graphs = _graphs_from_smiles(smiles, types, bonds, limit)
        return (
            graphs,
            len(MOSESDataset.atom_decoder),
            len(MOSESDataset.bonds),
            list(MOSESDataset.atom_decoder),
        )

    if dataset == "guacamol":
        types = dict(GuacamolDataset.types)
        bonds = GuacamolDataset.bonds
        path = smiles_file or os.path.join(
            data_root, "mol", "Guacamol", "raw", "guacamol_v1_train.smiles"
        )
        if not os.path.exists(path):
            raise SystemExit(
                f"GuacaMol SMILES file not found: {path}\n"
                "Download guacamol_v1_train.smiles into that directory first."
            )
        with open(path) as f:
            smiles = [line.split()[0] for line in f if line.strip()]
        graphs = _graphs_from_smiles(smiles, types, bonds, limit)
        return (
            graphs,
            len(GuacamolDataset.atom_decoder),
            len(GuacamolDataset.bonds),
            list(GuacamolDataset.atom_decoder),
        )

    raise ValueError(f"unknown dataset {dataset!r}")


def _graphs_from_smiles(smiles_list, types: dict, bonds: dict, limit: int | None) -> list:
    """Convert SMILES to PyG graphs, skipping anything outside the element set."""
    graphs = []
    for smiles in smiles_list:
        graph = _mol_to_data(str(smiles), types, bonds)
        if graph is not None and graph.num_nodes >= 2:
            graphs.append(graph)
        if limit and len(graphs) >= limit:
            break
    return graphs


def _mol_to_data(smiles: str, types: dict, bonds: dict):
    """One SMILES -> a graph with node types, edge types and a motif partition."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        type_idx = [types[a.GetSymbol()] for a in mol.GetAtoms()]
    except KeyError:
        return None  # element outside this dataset's vocabulary

    rows, cols, edge_types = [], [], []
    for bond in mol.GetBonds():
        start, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        rows += [start, end]
        cols += [end, start]
        edge_types += 2 * [bonds[bond.GetBondType()]]
    if not rows:
        return None

    num_atoms = mol.GetNumAtoms()
    edge_index = torch.tensor([rows, cols], dtype=torch.long)
    edge_type = torch.tensor(edge_types, dtype=torch.long)
    order = (edge_index[0] * num_atoms + edge_index[1]).argsort()
    return Data(
        x=torch.tensor(type_idx, dtype=torch.long),
        edge_index=edge_index[:, order],
        edge_attr=edge_type[order],
        motif_ids=compute_motif_ids(mol),
        num_nodes=num_atoms,
    )


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--dataset", required=True, choices=["qm9", "moses", "guacamol"])
    ap.add_argument("--data-root", default="data/raw", help="dataset root directory")
    ap.add_argument("--smiles-file", default=None, help="override the source SMILES file")
    ap.add_argument("--out", default=None, help="output .pt (default: data/<dataset>_tokens.pt)")
    ap.add_argument("--limit", type=int, default=None, help="max molecules (default: all)")
    ap.add_argument("--alpha", type=float, default=2.0, help="mSENT motif preference")
    ap.add_argument(
        "--plain-sent",
        action="store_true",
        help="serialize with motif-unaware SENT (the ablation's reference row)",
    )
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    seed_everything(args.seed)
    out_path = args.out or f"data/{args.dataset}_tokens.pt"
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    graphs, num_node_types, num_edge_types, atom_decoder = load_graphs(
        args.dataset, args.data_root, args.limit, args.smiles_file
    )
    if not graphs:
        raise SystemExit("no molecules loaded; check --data-root / --smiles-file")
    max_num_nodes = max(g.num_nodes for g in graphs)
    print(
        f"{args.dataset}: {len(graphs)} molecules | max_num_nodes={max_num_nodes} "
        f"| node_types={num_node_types} edge_types={num_edge_types}"
    )

    motif_aware = not args.plain_sent
    tokenizer = MSENTAdapter(
        max_num_nodes=max_num_nodes,
        num_node_types=num_node_types,
        num_edge_types=num_edge_types,
        motif_aware=motif_aware,
        alpha=args.alpha,
        return_roles=True,
    )
    print(f"serialization: {'mSENT (motif-aware)' if motif_aware else 'SENT (plain)'}")

    sequences, role_rows = [], []
    for i, graph in enumerate(graphs):
        tokens, roles = tokenizer(graph)
        sequences.append(tokens.cpu().long())
        role_rows.append(roles.cpu().long())
        if (i + 1) % 10000 == 0:
            print(f"  tokenized {i + 1}/{len(graphs)}", flush=True)

    max_len = max(len(s) for s in sequences)
    padded = torch.full((len(sequences), max_len), tokenizer.pad_token_id, dtype=torch.long)
    roles = torch.zeros((len(sequences), max_len), dtype=torch.long)  # 0 == SPECIAL
    attention = torch.zeros((len(sequences), max_len), dtype=torch.long)
    for i, (seq, role_row) in enumerate(zip(sequences, role_rows)):
        padded[i, : len(seq)] = seq
        roles[i, : len(role_row)] = role_row
        attention[i, : len(seq)] = 1

    real = attention.bool()
    composition = {
        name: int(((roles == idx) & real).sum()) for idx, name in enumerate(ROLE_NAMES)
    }
    total = sum(composition.values())
    print("role composition (real tokens):")
    for name, count in composition.items():
        print(f"  {name:<10} {count:>10}  ({100 * count / total:.1f}%)")

    # P(role | token id): required by role-aware sampling, since a token id does
    # not determine its role (see motifrole_diff/tokenizer/role_prior.py).
    role_prior = build_token_role_prior(
        padded, roles, attention, vocab_size=tokenizer.vocab_size
    )
    print("\n" + summarize_prior(role_prior))

    torch.save(
        {
            "padded_sequences": padded,
            "attention_masks": attention,
            "roles": roles,
            "token_role_prior": role_prior,
            "vocab_size": tokenizer.vocab_size,
            "pad_id": tokenizer.pad_token_id,
            "sos_id": tokenizer.bos_token_id,
            "eos_id": tokenizer.eos_token_id,
            "mask_id": tokenizer.mask_token_id,
            "max_num_nodes": max_num_nodes,
            "num_node_types": num_node_types,
            "num_edge_types": num_edge_types,
            "atom_decoder": atom_decoder,
            "motif_aware": motif_aware,
            "alpha": args.alpha,
            "hard_same_motif_first": False,
            "motif_attr_name": "motif_ids",
            "dataset_name": args.dataset,
        },
        out_path,
    )
    print(f"\nsaved {out_path}  shape={tuple(padded.shape)}  vocab={tokenizer.vocab_size}")


if __name__ == "__main__":
    main()
