"""Role-scrambling controls (paper Table S3, shuffle rows).

``Per-molecule shuffle`` and ``Global role shuffle`` must destroy the alignment
between a token and its structural role while leaving everything else alone:
the role histogram, and therefore the masking budget, has to survive, padding
must keep its ``SPECIAL`` label, and the transform must be reproducible from its
seed. These tests pin all four properties.
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from motifrole_diff.diffusion.allocation_controls import realized_budget  # noqa: E402
from motifrole_diff.diffusion.role_controls import (  # noqa: E402
    MODES,
    role_histogram,
    scramble_roles,
)
from motifrole_diff.tokenizer.roles import CONTENT_ROLES, MotifRole  # noqa: E402

SPECIAL = int(MotifRole.SPECIAL)
SHUFFLE_MODES = ("per_mol_shuffle", "global_shuffle")


@pytest.fixture
def corpus():
    """Right-padded roles and their attention mask: rows of differing length."""
    roles = torch.tensor(
        [
            [1, 2, 3, 1, 1, 2, 0, 0],
            [3, 3, 1, 2, 0, 0, 0, 0],
            [2, 1, 1, 3, 2, 1, 1, 0],
        ]
    ).long()
    attention = torch.tensor(
        [
            [1, 1, 1, 1, 1, 1, 0, 0],
            [1, 1, 1, 1, 0, 0, 0, 0],
            [1, 1, 1, 1, 1, 1, 1, 0],
        ]
    ).long()
    return roles, attention


def _per_row_histogram(roles, attention):
    return [
        sorted(roles[i][attention[i].bool()].tolist()) for i in range(roles.shape[0])
    ]


# --------------------------------------------------------------------------- #
# Histogram preservation -- the masking budget rests on this
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("mode", SHUFFLE_MODES)
def test_global_role_histogram_is_preserved(corpus, mode):
    roles, attention = corpus
    out = scramble_roles(roles, attention, mode=mode, seed=0)
    assert role_histogram(out, attention) == role_histogram(roles, attention)


def test_per_molecule_shuffle_preserves_each_molecules_histogram(corpus):
    roles, attention = corpus
    out = scramble_roles(roles, attention, mode="per_mol_shuffle", seed=0)
    assert _per_row_histogram(out, attention) == _per_row_histogram(roles, attention)


def test_global_shuffle_may_move_labels_between_molecules(corpus):
    """Global shuffling is corpus-wide; per-row counts need not survive it."""
    roles, attention = corpus
    moved = any(
        _per_row_histogram(
            scramble_roles(roles, attention, mode="global_shuffle", seed=s), attention
        )
        != _per_row_histogram(roles, attention)
        for s in range(25)
    )
    assert moved


@pytest.mark.parametrize("mode", SHUFFLE_MODES)
def test_masking_budget_survives_the_shuffle(corpus, mode):
    """Equal histograms mean equal frequencies, hence an unchanged budget."""
    roles, attention = corpus
    gamma = {int(r): g for r, g in zip(CONTENT_ROLES, (1.065, 0.438, 2.367))}

    def budget(role_tensor):
        hist = role_histogram(role_tensor, attention)
        pi = {r: float(hist[r]) for r in gamma}
        return realized_budget(pi, gamma)

    out = scramble_roles(roles, attention, mode=mode, seed=4)
    assert budget(out) == pytest.approx(budget(roles))


# --------------------------------------------------------------------------- #
# Padding and special tokens
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("mode", MODES)
def test_padding_keeps_its_special_label(corpus, mode):
    roles, attention = corpus
    out = scramble_roles(roles, attention, mode=mode, seed=2)
    pad = ~attention.bool()
    assert (out[pad] == SPECIAL).all()


@pytest.mark.parametrize("mode", MODES)
def test_real_positions_never_receive_a_padding_label(corpus, mode):
    roles, attention = corpus
    out = scramble_roles(roles, attention, mode=mode, seed=2)
    real = attention.bool()
    assert (out[real] != SPECIAL).all()


def test_per_molecule_shuffle_handles_left_padding(corpus):
    """Labels must stay on real positions whatever the padding layout."""
    roles = torch.tensor([[0, 0, 1, 2, 3, 1]]).long()
    attention = torch.tensor([[0, 0, 1, 1, 1, 1]]).long()
    out = scramble_roles(roles, attention, mode="per_mol_shuffle", seed=1)

    assert (out[:, :2] == SPECIAL).all()
    assert sorted(out[0, 2:].tolist()) == [1, 1, 2, 3]


def test_per_molecule_shuffle_handles_interleaved_padding():
    roles = torch.tensor([[1, 0, 2, 0, 3, 1]]).long()
    attention = torch.tensor([[1, 0, 1, 0, 1, 1]]).long()
    out = scramble_roles(roles, attention, mode="per_mol_shuffle", seed=1)

    assert out[0, 1] == SPECIAL and out[0, 3] == SPECIAL
    assert sorted(out[0, [0, 2, 4, 5]].tolist()) == [1, 1, 2, 3]


# --------------------------------------------------------------------------- #
# Determinism and alignment destruction
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("mode", MODES)
def test_scrambling_is_deterministic_given_its_seed(corpus, mode):
    roles, attention = corpus
    first = scramble_roles(roles, attention, mode=mode, seed=9)
    second = scramble_roles(roles, attention, mode=mode, seed=9)
    assert torch.equal(first, second)


@pytest.mark.parametrize("mode", SHUFFLE_MODES)
def test_scrambling_depends_on_the_seed(corpus, mode):
    roles, attention = corpus
    outputs = {
        tuple(scramble_roles(roles, attention, mode=mode, seed=s).flatten().tolist())
        for s in range(25)
    }
    assert len(outputs) > 1


@pytest.mark.parametrize("mode", SHUFFLE_MODES)
def test_scrambling_actually_moves_labels(corpus, mode):
    roles, attention = corpus
    assert any(
        not torch.equal(scramble_roles(roles, attention, mode=mode, seed=s), roles)
        for s in range(25)
    )


@pytest.mark.parametrize("mode", MODES)
def test_the_input_tensor_is_never_modified(corpus, mode):
    roles, attention = corpus
    before = roles.clone()
    scramble_roles(roles, attention, mode=mode, seed=3)
    assert torch.equal(roles, before)


def test_none_is_a_no_op(corpus):
    roles, attention = corpus
    assert torch.equal(scramble_roles(roles, attention, mode="none"), roles)


def test_unknown_mode_is_rejected(corpus):
    roles, attention = corpus
    with pytest.raises(ValueError, match="unknown role_scramble mode"):
        scramble_roles(roles, attention, mode="sideways")


# --------------------------------------------------------------------------- #
# global_permute: a diagnostic, not a Table S3 row
# --------------------------------------------------------------------------- #
def test_global_permute_relabels_role_identities_consistently(corpus):
    """Every occurrence of a role moves together, unlike a token-level shuffle."""
    roles, attention = corpus
    out = scramble_roles(roles, attention, mode="global_permute", seed=1)
    real = attention.bool()

    mapping = {}
    for src, dst in zip(roles[real].tolist(), out[real].tolist()):
        mapping.setdefault(src, dst)
        assert mapping[src] == dst


def test_global_permute_need_not_preserve_the_role_histogram(corpus):
    """Which is why it is excluded from the budget-matched Table S3 comparison."""
    roles, attention = corpus
    changed = any(
        role_histogram(
            scramble_roles(roles, attention, mode="global_permute", seed=s), attention
        )
        != role_histogram(roles, attention)
        for s in range(25)
    )
    assert changed
