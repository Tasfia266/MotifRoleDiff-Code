"""Motif-locality metrics for a serialization (paper Eqs. S2-S9, Table S6).

These answer RQ4: does the motif-aware traversal keep motif-coherent
substructures contiguous in the token stream? They are properties of the
*serialization*, not of any model, so they compare mSENT against plain SENT on
the same molecules with no training involved.

Notation, following the supplement: ``pi(v)`` is the first sequence position at
which atom ``v`` appears, and ``c(v)`` is the motif id of ``v``.

======================= ======== ================================================
Metric                  Better   Definition
======================= ======== ================================================
Mean motif span         lower    ``max pi(v) - min pi(v) + 1`` over a motif (S2)
Compactness             higher   ``|V_m| / Span(m)`` (S3)
Same-motif adjacency    higher   fraction of adjacent atom pairs in one motif (S4)
Motif transitions       lower    count of motif changes along the stream (S5)
Switch rate             lower    transitions normalized by length (S6)
Boundary alignment      higher   fraction of transitions that are real bonds (S7)
Intra-edge distortion   lower    mean sequence distance of intra-motif edges (S8)
Fragmentation           lower    contiguous blocks per motif (S9)
======================= ======== ================================================

**One point the supplement leaves implicit.** Equations S4-S7 sum over sequence
positions ``z_i``, but ``c(z_i)`` is only defined for tokens that denote an atom;
syntax, label and control tokens have no motif. We therefore evaluate them over
the subsequence of atom tokens, in token order, which is the only reading under
which ``c`` is everywhere defined. Span, compactness, intra-edge distortion and
fragmentation use positions in the *full* token sequence, as written.
"""
from __future__ import annotations

from collections import Counter
from typing import Mapping, Sequence

#: Metric name -> True when a larger value is better. Mirrors Table S6's arrows.
HIGHER_IS_BETTER: dict[str, bool] = {
    "mean_motif_span": False,
    "compactness": True,
    "same_motif_adjacency": True,
    "motif_transitions": False,
    "switch_rate": False,
    "boundary_alignment": True,
    "intra_edge_distortion": False,
    "fragmentation": False,
}

#: Metric name -> the label used in Table S6.
TABLE_S9_LABELS: dict[str, str] = {
    "mean_motif_span": "Mean motif span",
    "compactness": "Compactness",
    "same_motif_adjacency": "Same-motif adjacency",
    "motif_transitions": "Motif transitions",
    "switch_rate": "Switch rate",
    "boundary_alignment": "Boundary alignment",
    "intra_edge_distortion": "Intra-edge distortion",
    "fragmentation": "Fragmentation",
}


def molecule_locality_metrics(
    token_motif: Sequence[int],
    token_atom: Sequence[int],
    edges: set[tuple[int, int]],
) -> dict[str, float]:
    """Motif-locality metrics for one serialized molecule.

    Args:
        token_motif: per-token motif id, ``-1`` where the token is not an atom.
            Index into this sequence *is* the sequence position used by ``pi``.
        token_atom: per-token atom index, ``-1`` where the token is not an atom.
        edges: undirected bonds as atom-index pairs, in the same numbering as
            ``token_atom``. Order within a pair does not matter.

    Returns:
        A dict of the eight metrics. Metrics that are undefined for this molecule
        (for example boundary alignment when the molecule is a single motif) are
        omitted rather than reported as zero, so that averaging over a corpus
        never mixes "no transitions" with "no aligned transitions".
    """
    # pi(v): first sequence position of each atom; c(v): its motif.
    first_position: dict[int, int] = {}
    motif_of_atom: dict[int, int] = {}
    atom_order: list[int] = []  # atoms in token order, for the adjacency metrics
    for position, (motif, atom) in enumerate(zip(token_motif, token_atom)):
        if atom < 0 or motif < 0:
            continue
        atom = int(atom)
        atom_order.append(atom)
        if atom not in first_position:
            first_position[atom] = position
            motif_of_atom[atom] = int(motif)

    if not first_position:
        return {}

    metrics: dict[str, float] = {}

    # --- per-motif metrics: span (S2), compactness (S3), fragmentation (S9) ---
    atoms_by_motif: dict[int, list[int]] = {}
    for atom, motif in motif_of_atom.items():
        atoms_by_motif.setdefault(motif, []).append(atom)

    spans, compactness = [], []
    for motif, atoms in atoms_by_motif.items():
        positions = [first_position[a] for a in atoms]
        span = max(positions) - min(positions) + 1
        spans.append(span)
        compactness.append(len(atoms) / span)
    metrics["mean_motif_span"] = sum(spans) / len(spans)
    metrics["compactness"] = sum(compactness) / len(compactness)

    # Fragmentation: contiguous runs of each motif along the atom subsequence.
    motif_sequence = [motif_of_atom[a] for a in atom_order]
    blocks: Counter = Counter()
    for i, motif in enumerate(motif_sequence):
        if i == 0 or motif_sequence[i - 1] != motif:
            blocks[motif] += 1
    metrics["fragmentation"] = sum(blocks.values()) / len(atoms_by_motif)

    # --- adjacency metrics over the atom subsequence: S4, S5, S6, S7 ---
    num_pairs = len(motif_sequence) - 1
    if num_pairs > 0:
        same = sum(
            1 for i in range(num_pairs) if motif_sequence[i] == motif_sequence[i + 1]
        )
        transitions = num_pairs - same
        metrics["same_motif_adjacency"] = same / num_pairs
        metrics["motif_transitions"] = float(transitions)
        metrics["switch_rate"] = transitions / num_pairs

        # Boundary alignment: of the motif changes, how many are real bonds?
        if transitions > 0:
            aligned = sum(
                1
                for i in range(num_pairs)
                if motif_sequence[i] != motif_sequence[i + 1]
                and _is_edge(edges, atom_order[i], atom_order[i + 1])
            )
            metrics["boundary_alignment"] = aligned / transitions

    # --- intra-motif edge distortion (S8) ---
    intra_distances = [
        abs(first_position[u] - first_position[v])
        for u, v in edges
        if u in motif_of_atom
        and v in motif_of_atom
        and motif_of_atom[u] == motif_of_atom[v]
    ]
    if intra_distances:
        metrics["intra_edge_distortion"] = sum(intra_distances) / len(intra_distances)

    return metrics


def _is_edge(edges: set[tuple[int, int]], u: int, v: int) -> bool:
    """Undirected membership test."""
    return (u, v) in edges or (v, u) in edges


def aggregate_locality_metrics(
    per_molecule: Sequence[Mapping[str, float]]
) -> dict[str, float]:
    """Average per-molecule metrics, skipping molecules where one is undefined.

    Args:
        per_molecule: the dicts returned by :func:`molecule_locality_metrics`.

    Returns:
        Metric name -> mean over the molecules for which it was defined.
    """
    totals: dict[str, float] = {}
    counts: dict[str, int] = {}
    for metrics in per_molecule:
        for name, value in metrics.items():
            totals[name] = totals.get(name, 0.0) + value
            counts[name] = counts.get(name, 0) + 1
    return {name: totals[name] / counts[name] for name in sorted(totals)}


def relative_improvement(baseline: float, candidate: float, higher_is_better: bool) -> float:
    """Percentage improvement of ``candidate`` over ``baseline``, sign-corrected.

    Positive always means better, whichever direction the metric runs, which is
    the orientation Figure 3 of the paper uses.
    """
    if baseline == 0:
        return float("nan")
    delta = (candidate - baseline) / abs(baseline)
    return 100.0 * (delta if higher_is_better else -delta)


def comparison_table(
    sent_metrics: Mapping[str, float], msent_metrics: Mapping[str, float]
) -> list[dict]:
    """Build the rows of Table S6: SENT vs mSENT with relative gains.

    Returns:
        One row per metric, ordered as in the paper, each with the label, both
        values, the preferred direction and the sign-corrected relative gain.
    """
    rows = []
    for name, label in TABLE_S9_LABELS.items():
        if name not in sent_metrics or name not in msent_metrics:
            continue
        higher = HIGHER_IS_BETTER[name]
        rows.append(
            {
                "metric": label,
                "direction": "higher" if higher else "lower",
                "sent": sent_metrics[name],
                "msent": msent_metrics[name],
                "relative_gain_pct": relative_improvement(
                    sent_metrics[name], msent_metrics[name], higher
                ),
            }
        )
    return rows
