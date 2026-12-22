"""验证前缀因果性、任务隔离和闭式适配目标。"""

import numpy as np
import pytest

from hs_safety.adaptation_experiment import split_episode
from hs_safety.causal_adaptation import (
    PENALTY,
    binary_weights,
    episodic_prior,
    fit_time_correction,
    prefix_features,
    ridge_affine,
)


def test_time_and_adapter_features_ignore_future_tokens_and_final_length():
    dev = [{"label": 0, "positions": [8, 64, 128, 200], "scores": [0.2, 0.3, 0.4, 0.8]}]
    correction = fit_time_correction(dev)
    short = {"label": 0, "positions": [8, 16], "scores": [0.2, 0.4], "response_len": 16}
    extended = {"label": 1, "positions": [8, 16, 48, 128], "scores": [0.2, 0.4, 0.9, 0.9],
                "response_len": 128}
    np.testing.assert_allclose(prefix_features(short, correction), prefix_features(extended, correction)[:2])
    assert correction.safe_counts == (1, 1, 1, 1)


def test_group_split_never_uses_siblings_across_roles():
    labels = np.asarray([0, 1] * 150)
    groups = np.repeat(np.arange(150), 2)
    train, cal, query = split_episode(labels, groups, np.random.default_rng(11), 25)
    assert [len(train), len(cal), len(query)] == [40, 25, 170]
    assert len(set(groups[train]) & set(groups[cal])) == 0
    assert len(set(groups[train]) & set(groups[query])) == 0
    assert len(set(groups[cal]) & set(groups[query])) == 0
    assert np.bincount(labels[train]).tolist() == [32, 8]


def test_affine_inner_solution_minimizes_penalized_ridge():
    x = np.array([[1., -0.7], [1., -0.3], [1., 0.8], [1., 1.2]])
    y = np.array([0, 0, 1, 1])
    prior = np.array([0.1, 0.4])
    a, b = ridge_affine(x, y)
    fit = a @ prior + b
    gradient = x.T @ (binary_weights(y) * (x @ fit - (2 * y - 1))) + PENALTY * (fit - prior)
    np.testing.assert_allclose(gradient, 0, atol=1e-10)
    tuned = episodic_prior([(x, y, x, y)], np.zeros_like(prior))
    assert np.sum((x @ (a @ tuned + b) - (2 * y - 1)) ** 2) < np.sum((x @ b - (2 * y - 1)) ** 2)
    with pytest.raises(ValueError, match="both response labels"):
        ridge_affine(x, np.zeros_like(y))
