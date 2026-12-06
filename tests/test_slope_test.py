"""Tests of the split-sample slope test (Section 3.2.2, Appendix A.2).

The checks are the algebra of Appendix A.2 on a generated panel: under the null hypothesis the
effects cancel from the scores (A.2), the level of the training estimates does not matter, and
the p-value (3.12) has the bound (A.6).
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from employee_productivity.multi import generator, params, slope_test


SEED = 2
SHARES = [0.25, 0.5, 0.75]

Case = tuple[pd.DataFrame, slope_test.Design, slope_test.Split, slope_test.TrainingFit]


@pytest.fixture(scope="module")
def case() -> Case:
    """Generate a panel in which the assumption holds and run the design-only steps.

    Returns:
        The panel sorted by store and period, its design, the split and the training fit.
    """
    panel = generator.generate(params.GeneratorParams(), seed=SEED).sort_values(["store", "period"])
    test_params = slope_test.SlopeTestParams(seed=1, gap=2)
    design = slope_test.make_design(panel)
    split = slope_test.make_split(design, SHARES, test_params)
    return panel, design, split, slope_test.fit_training(design, split)


def test_split_uses_whole_blocks(case: Case) -> None:
    """Every block lies wholly in one part and, in the testing part, in one group."""
    _, _, split, _ = case
    blocks = pd.DataFrame({"block": split.block, "test": split.test_store, "group": split.group})
    assert (blocks.groupby("block")[["test", "group"]].nunique() == 1).all().all()


def test_one_group_per_manager(case: Case) -> None:
    """A manager's retained testing store-periods lie in one group."""
    _, design, split, _ = case
    sel = split.keep & split.test_store[design.store] & (design.manager >= 0)
    groups = pd.Series(split.group[design.store][sel]).groupby(design.manager[sel]).nunique()
    assert (groups == 1).all()


def test_training_rank(case: Case) -> None:
    """The training estimates are determined up to one constant per training set."""
    assert case[3].rank_ok


@pytest.mark.parametrize("share", SHARES)
def test_effects_cancel_under_null(case: Case, share: float) -> None:
    """Under theta_s = s the score of every group equals w_g' eps_g (A.2)."""
    panel, design, split, fit = case
    noise = panel["true_noise"].to_numpy()
    row_group = np.where(split.keep, split.group[design.store], -1)
    scores, nonzero, weights = slope_test.group_scores(design, split, fit, share, share)
    expected = np.array([w @ noise[row_group == g] for g, w in enumerate(weights)])
    assert nonzero.sum() >= 2
    np.testing.assert_allclose(scores, np.where(nonzero, expected, 0.0), atol=1e-9)


def test_level_of_estimates_does_not_matter(case: Case) -> None:
    """Shifting alpha_hat_train by a constant per training set leaves the scores unchanged."""
    _, design, split, fit = case
    shift = np.where(fit.training_set >= 0, 0.3 * (fit.training_set % 7), 0.0)
    shifted = dataclasses.replace(fit, alpha=fit.alpha + shift)
    before, _, _ = slope_test.group_scores(design, split, fit, 0.5, 0.5)
    after, _, _ = slope_test.group_scores(design, split, shifted, 0.5, 0.5)
    np.testing.assert_allclose(before, after, atol=1e-9)


def test_p_value_bounds() -> None:
    """The p-value is at least 2 ** (1 - n_w), and 1 when all scores are zero."""
    rng = np.random.default_rng(0)
    for n in range(1, 9):
        scores = rng.standard_normal(n)
        assert slope_test.sign_flip_p_value(scores) >= 2.0 ** (1 - n) - 1e-12
        assert slope_test.sign_flip_p_value(scores * 3.0) == slope_test.sign_flip_p_value(scores)
    assert slope_test.sign_flip_p_value(np.zeros(4)) == 1.0
    assert slope_test.sign_flip_p_value(np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0])) == pytest.approx(2 / 64)


def test_min_groups() -> None:
    """At the level of 5% at least six groups with w_g != 0 are needed (A.6)."""
    assert slope_test.SlopeTestParams(level=0.05).min_groups() == 6
    assert slope_test.SlopeTestParams(level=0.10).min_groups() == 5
