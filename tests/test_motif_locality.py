"""Tests for the motif-locality metrics (Eqs. S2-S9).

Each metric is checked against a hand-built sequence whose correct value can be
read off by eye, so the implementation is pinned to the definitions rather than
to whatever it happened to produce first.
"""
from __future__ import annotations

import pytest

from motifrole_diff.evaluation.motif_locality import (
    HIGHER_IS_BETTER,
    aggregate_locality_metrics,
    comparison_table,
    molecule_locality_metrics,
    relative_improvement,
)

# Four atoms, two motifs, perfectly grouped: A A | B B
# Token positions 0..3, atoms 0..3, motifs 0,0,1,1.
GROUPED = dict(
    token_motif=[0, 0, 1, 1],
    token_atom=[0, 1, 2, 3],
    edges={(0, 1), (1, 2), (2, 3)},
)

# The same graph serialized so the motifs interleave: A B A B.
INTERLEAVED = dict(
    token_motif=[0, 1, 0, 1],
    token_atom=[0, 2, 1, 3],
    edges={(0, 1), (1, 2), (2, 3)},
)


def test_grouped_serialization_has_perfect_compactness():
    m = molecule_locality_metrics(**GROUPED)
    assert m["mean_motif_span"] == pytest.approx(2.0)
    assert m["compactness"] == pytest.approx(1.0)
    assert m["fragmentation"] == pytest.approx(1.0)


def test_adjacency_counts_are_exact():
    m = molecule_locality_metrics(**GROUPED)
    # Pairs: (0,0) same, (0,1) transition, (1,1) same -> 2/3 same, 1 transition.
    assert m["same_motif_adjacency"] == pytest.approx(2 / 3)
    assert m["motif_transitions"] == pytest.approx(1.0)
    assert m["switch_rate"] == pytest.approx(1 / 3)


def test_boundary_alignment_detects_a_real_bond():
    """The single motif transition is atoms 1->2, which is a genuine bond."""
    m = molecule_locality_metrics(**GROUPED)
    assert m["boundary_alignment"] == pytest.approx(1.0)


def test_interleaving_is_worse_on_every_locality_metric():
    """The whole point of mSENT: grouping motifs should score better."""
    grouped = molecule_locality_metrics(**GROUPED)
    interleaved = molecule_locality_metrics(**INTERLEAVED)
    assert interleaved["same_motif_adjacency"] < grouped["same_motif_adjacency"]
    assert interleaved["switch_rate"] > grouped["switch_rate"]
    assert interleaved["compactness"] < grouped["compactness"]
    assert interleaved["fragmentation"] > grouped["fragmentation"]
    assert interleaved["intra_edge_distortion"] > grouped["intra_edge_distortion"]


def test_non_atom_tokens_are_ignored():
    """Syntax and label tokens carry -1 and must not enter the metrics."""
    with_syntax = molecule_locality_metrics(
        token_motif=[-1, 0, -1, 0, 1, -1, 1, -1],
        token_atom=[-1, 0, -1, 1, 2, -1, 3, -1],
        edges=GROUPED["edges"],
    )
    assert with_syntax["same_motif_adjacency"] == pytest.approx(2 / 3)
    assert with_syntax["fragmentation"] == pytest.approx(1.0)


def test_undefined_metrics_are_omitted_not_zeroed():
    """A single-motif molecule has no transitions, so alignment is undefined."""
    m = molecule_locality_metrics(
        token_motif=[0, 0, 0], token_atom=[0, 1, 2], edges={(0, 1), (1, 2)}
    )
    assert "boundary_alignment" not in m
    assert m["same_motif_adjacency"] == pytest.approx(1.0)


def test_empty_input_returns_nothing():
    assert molecule_locality_metrics([-1, -1], [-1, -1], set()) == {}


def test_aggregate_skips_molecules_missing_a_metric():
    rows = [{"compactness": 1.0, "boundary_alignment": 0.5}, {"compactness": 0.5}]
    aggregate = aggregate_locality_metrics(rows)
    assert aggregate["compactness"] == pytest.approx(0.75)
    assert aggregate["boundary_alignment"] == pytest.approx(0.5)  # averaged over 1


def test_relative_improvement_is_sign_corrected():
    # Lower is better: a decrease is a positive gain.
    assert relative_improvement(22.27, 20.59, higher_is_better=False) > 0
    # Higher is better: an increase is a positive gain.
    assert relative_improvement(0.124, 0.133, higher_is_better=True) > 0


def test_comparison_table_orders_and_labels_all_metrics():
    sent = {k: 1.0 for k in HIGHER_IS_BETTER}
    msent = {k: 1.1 for k in HIGHER_IS_BETTER}
    rows = comparison_table(sent, msent)
    assert len(rows) == len(HIGHER_IS_BETTER)
    assert rows[0]["metric"] == "Mean motif span"
    # For a 'lower is better' metric, an increase must read as a negative gain.
    assert rows[0]["relative_gain_pct"] < 0
