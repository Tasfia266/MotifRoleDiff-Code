"""Inverse-exposure loss weighting (Eq. 4) and its independence from the schedule.

Table 6 of the paper separates the corruption schedule from the loss weight: the
``Uniform + Weighting`` row applies Eq. 4 at ``gamma_r == 1``. That the two knobs
are configured independently is checked in ``test_config.py``; Under uniform
corruption the weight is role-independent but still varies with diffusion time,
it changes the objective, so the two uniform rows are genuinely different
conditions. These tests pin that behaviour at the level of the loss itself.

The tests stand in a minimal interpolant for ``bionemo.moco``'s MDLM, so the whole
module runs without BioNeMo installed. The stub implements the same log-linear
noise schedule the model uses, ``sigma(t) = -log(1 - t)``, and the same SUBS
parameterization, so the arithmetic under test is the real arithmetic.
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from motifrole_diff.diffusion.corruption import (  # noqa: E402
    INVERSE_EXPOSURE_EPS,
    RoleAwareCorruption,
)
from motifrole_diff.diffusion.schedules import build_schedule  # noqa: E402
from motifrole_diff.tokenizer.roles import MotifRole  # noqa: E402

MASK_ID = 0
VOCAB = 6


class _LogLinearNoise:
    """``sigma(t) = -log(1 - t)``, the schedule ``LogLinearExpNoiseTransform`` gives."""

    @staticmethod
    def calculate_sigma(t, device):
        return -torch.log1p(-t.to(device))

    @staticmethod
    def d_dt_sigma(t, device):
        return 1.0 / (1.0 - t.to(device))


class _StubMDLM:
    """The parts of ``bionemo.moco.interpolants.MDLM`` that the loss touches."""

    noise_schedule = _LogLinearNoise()

    @staticmethod
    def _subs_parameterization(logits, xt):
        """SUBS: never predict ``[MASK]``, and leave already-clean tokens alone."""
        logits = logits.clone()
        logits[..., MASK_ID] = -1e9
        logprobs = torch.log_softmax(logits, dim=-1)
        clean = xt != MASK_ID
        if clean.any():
            frozen = torch.full_like(logprobs, -1e9)
            frozen.scatter_(-1, xt[..., None], 0.0)
            logprobs = torch.where(clean[..., None], frozen, logprobs)
        return logprobs


@pytest.fixture
def batch():
    """One fixed batch: ids, a partly masked view, roles, and denoiser logits."""
    torch.manual_seed(0)
    x0 = torch.tensor([[1, 2, 3, 4], [5, 4, 3, 2]])
    xt = torch.tensor([[MASK_ID, 2, MASK_ID, 4], [5, MASK_ID, 3, MASK_ID]])
    roles = torch.tensor(
        [
            [MotifRole.INTERFACE, MotifRole.INTERIOR, MotifRole.SYNTAX, MotifRole.SPECIAL],
            [MotifRole.SYNTAX, MotifRole.INTERFACE, MotifRole.INTERIOR, MotifRole.SPECIAL],
        ]
    ).long()
    t = torch.tensor([0.3, 0.7])
    logits = torch.randn(2, 4, VOCAB)
    return x0, xt, roles, t, logits


@pytest.fixture
def corruption():
    return RoleAwareCorruption(_StubMDLM(), mask_index=MASK_ID)


UNIFORM = build_schedule("uniform")
ROLE_AWARE = build_schedule(
    "motif_role",
    {"special": 1.0, "interior": 1.065, "interface": 0.438, "syntax": 2.367},
)


def _loss(corruption, batch, schedule, weighted):
    x0, xt, roles, t, logits = batch
    return corruption.per_token_loss(
        logits, x0, xt, t, roles, schedule,
        inverse_exposure_eps=INVERSE_EXPOSURE_EPS if weighted else None,
    )


# --------------------------------------------------------------------------- #
# The four cells of the corruption x weighting grid are all computable.
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("schedule", [UNIFORM, ROLE_AWARE], ids=["uniform", "role_aware"])
@pytest.mark.parametrize("weighted", [False, True], ids=["unweighted", "weighted"])
def test_every_corruption_weighting_combination_produces_a_finite_loss(
    corruption, batch, schedule, weighted
):
    loss = _loss(corruption, batch, schedule, weighted)
    assert loss.shape == batch[0].shape
    assert torch.isfinite(loss).all()


def test_weighting_changes_the_loss_under_uniform_corruption(corruption, batch):
    """The ``Uniform + Weighting`` row of Table 6 is not the uniform baseline.

    This is the regression test for the bug that made the two rows identical by
    disabling Eq. 4 whenever the schedule was flat.
    """
    off = _loss(corruption, batch, UNIFORM, weighted=False)
    on = _loss(corruption, batch, UNIFORM, weighted=True)
    assert not torch.allclose(off, on)


def test_weighting_changes_the_loss_under_role_aware_corruption(corruption, batch):
    off = _loss(corruption, batch, ROLE_AWARE, weighted=False)
    on = _loss(corruption, batch, ROLE_AWARE, weighted=True)
    assert not torch.allclose(off, on)


def test_weight_multiplies_the_base_coefficient_rather_than_replacing_it(
    corruption, batch
):
    """Eq. 4 scales the MDLM coefficient; it is not a substitute for it."""
    x0, xt, roles, t, _ = batch
    off = _loss(corruption, batch, ROLE_AWARE, weighted=False)
    on = _loss(corruption, batch, ROLE_AWARE, weighted=True)

    sigma_i, _ = corruption._per_token_sigma(t, roles, ROLE_AWARE)
    expected = off * RoleAwareCorruption.inverse_exposure_weight(sigma_i)
    assert torch.allclose(on, expected, atol=1e-6)


# --------------------------------------------------------------------------- #
# What the weight does and does not depend on.
# --------------------------------------------------------------------------- #
def test_weight_is_role_independent_under_uniform_corruption():
    """At ``gamma_r == 1`` every role shares one ``alpha_t`` (paper, Eq. 4)."""
    t = torch.tensor([0.25, 0.6])
    roles = torch.tensor([[0, 1, 2, 3], [3, 2, 1, 0]]).long()
    corruption = RoleAwareCorruption(_StubMDLM(), mask_index=MASK_ID)

    sigma_i, _ = corruption._per_token_sigma(t, roles, UNIFORM)
    weight = RoleAwareCorruption.inverse_exposure_weight(sigma_i)
    for row in weight:
        assert torch.allclose(row, row[0].expand_as(row))


def test_weight_still_varies_with_diffusion_time_under_uniform_corruption():
    """...but it is not constant, which is why the condition is not a no-op."""
    roles = torch.zeros(3, 2).long()
    t = torch.tensor([0.1, 0.5, 0.9])
    corruption = RoleAwareCorruption(_StubMDLM(), mask_index=MASK_ID)

    sigma_i, _ = corruption._per_token_sigma(t, roles, UNIFORM)
    weight = RoleAwareCorruption.inverse_exposure_weight(sigma_i)[:, 0]
    assert weight[0] > weight[1] > weight[2]  # least masked at small t -> largest weight


def test_weight_separates_roles_under_role_aware_corruption():
    """A protected role is masked less, so Eq. 4 gives it the larger weight."""
    t = torch.tensor([0.5])
    roles = torch.tensor([[MotifRole.INTERFACE, MotifRole.SYNTAX]]).long()
    corruption = RoleAwareCorruption(_StubMDLM(), mask_index=MASK_ID)

    sigma_i, _ = corruption._per_token_sigma(t, roles, ROLE_AWARE)
    weight = RoleAwareCorruption.inverse_exposure_weight(sigma_i)[0]
    assert weight[0] > weight[1]


def test_epsilon_bounds_the_weight_as_masking_vanishes():
    sigma_i = torch.zeros(1, 1)
    weight = RoleAwareCorruption.inverse_exposure_weight(sigma_i)
    assert weight.item() == pytest.approx(1.0 / INVERSE_EXPOSURE_EPS)
