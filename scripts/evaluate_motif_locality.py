"""Compare mSENT against plain SENT on motif locality (RQ4, Table S6, Figure 3).

For each molecule the atoms are partitioned into motifs once, then the *same*
graph is serialized twice -- once with the motif-aware traversal and once with the
plain one -- and the eight locality metrics of Eqs. S2-S9 are computed on both.
Nothing is trained and no model is loaded: this measures the serialization alone.

Because both tokenizers score against the same partition, the comparison isolates
the traversal order, which is the only thing mSENT changes.

Example::

    python -m scripts.evaluate_motif_locality --dataset qm9 --data-root data/raw \\
        --num-molecules 5000 --out results/motif_locality.csv
"""
from __future__ import annotations

import argparse
import csv
import os

import torch
from rdkit import RDLogger

from motifrole_diff.evaluation.motif_locality import (
    aggregate_locality_metrics,
    comparison_table,
    molecule_locality_metrics,
)
from motifrole_diff.tokenizer.adapter import MSENTAdapter
from motifrole_diff.utils.seeding import seed_everything

RDLogger.DisableLog("rdApp.*")


def bonds_in_traversal_numbering(graph, node_index_map: torch.Tensor) -> set:
    """Map the graph's bonds into the serializer's traversal numbering.

    The serializer renumbers atoms by visit order, so a bond ``(u, v)`` in the
    graph's own numbering becomes ``(map[u], map[v])``. Without this the locality
    metrics would ask "are these two adjacent tokens bonded?" against the wrong
    indices and boundary alignment would be meaningless.
    """
    edge_index = graph.edge_index
    if edge_index.numel() == 0:
        return set()
    mapping = node_index_map.flatten()
    bonds = set()
    for u, v in edge_index.t().tolist():
        if u < mapping.numel() and v < mapping.numel():
            bonds.add((int(mapping[u]), int(mapping[v])))
    return bonds


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--dataset", default="qm9", choices=["qm9", "moses", "guacamol"])
    ap.add_argument("--data-root", default="data/raw")
    ap.add_argument("--smiles-file", default=None)
    ap.add_argument("--num-molecules", type=int, default=5000)
    ap.add_argument("--alpha", type=float, default=2.0)
    ap.add_argument("--out", default="results/motif_locality.csv")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    seed_everything(args.seed)

    from scripts.tokenize_dataset import load_graphs

    graphs, num_node_types, num_edge_types, _ = load_graphs(
        args.dataset, args.data_root, args.num_molecules, args.smiles_file
    )
    if not graphs:
        raise SystemExit("no molecules loaded; check --data-root")
    max_num_nodes = max(g.num_nodes for g in graphs)
    print(f"{args.dataset}: {len(graphs)} molecules, max_num_nodes={max_num_nodes}")

    common = dict(
        max_num_nodes=max_num_nodes,
        num_node_types=num_node_types,
        num_edge_types=num_edge_types,
        alpha=args.alpha,
        return_roles=True,
    )
    # Identical in every respect but the traversal: `motif_aware` is the variable
    # under test, and both score against the same motif partition.
    tokenizers = {
        "sent": MSENTAdapter(motif_aware=False, **common),
        "msent": MSENTAdapter(motif_aware=True, **common),
    }

    per_molecule: dict[str, list] = {"sent": [], "msent": []}
    skipped = 0
    for graph in graphs:
        try:
            scored = {}
            for name, tokenizer in tokenizers.items():
                _, _, token_motif, token_atom, node_index_map = (
                    tokenizer.base.tokenize_with_motifs(graph)
                )
                scored[name] = molecule_locality_metrics(
                    token_motif.tolist(),
                    token_atom.tolist(),
                    bonds_in_traversal_numbering(graph, node_index_map),
                )
        except Exception:
            skipped += 1
            continue
        # Only keep molecules both serializations scored, so the two columns are
        # averaged over exactly the same set.
        if scored["sent"] and scored["msent"]:
            per_molecule["sent"].append(scored["sent"])
            per_molecule["msent"].append(scored["msent"])

    counted = len(per_molecule["msent"])
    print(f"scored {counted} molecules" + (f", skipped {skipped}" if skipped else ""))
    if not counted:
        raise SystemExit("no molecules could be scored")

    aggregates = {
        name: aggregate_locality_metrics(rows) for name, rows in per_molecule.items()
    }
    rows = comparison_table(aggregates["sent"], aggregates["msent"])

    print(f"\n{'metric':<26}{'better':>8}{'SENT':>12}{'mSENT':>12}{'gain %':>10}")
    for row in rows:
        print(
            f"{row['metric']:<26}{row['direction']:>8}{row['sent']:>12.3f}"
            f"{row['msent']:>12.3f}{row['relative_gain_pct']:>10.2f}"
        )
    improved = sum(1 for r in rows if r["relative_gain_pct"] > 0)
    print(f"\nmSENT improves {improved}/{len(rows)} metrics (molecules: {counted})")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
