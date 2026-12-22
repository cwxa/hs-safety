"""按已观察位置校正分数，并用带先验的闭式岭回归适配前缀。"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.special import logit

POSITION_CUTS = (32, 64, 128)
SCORE_QUANTILE = 0.90
SHRINK_COUNT = 100
HORIZON = 128
PENALTY = 0.25
META_PENALTY = 0.05


def score_logits(probabilities):
    values = np.asarray(probabilities, dtype=float)
    if np.any(~np.isfinite(values) | (values < 0) | (values > 1)):
        raise ValueError("Expected finite probability scores between zero and one.")
    return logit(np.clip(values, 1e-6, 1 - 1e-6))


@dataclass(frozen=True)
class TimeCorrection:
    cutoffs: tuple[int, ...]
    offsets: tuple[float, ...]
    safe_counts: tuple[int, ...]
    global_quantile: float

    def transform(self, positions, scores):
        band = np.searchsorted(self.cutoffs, positions, side="left")
        return score_logits(scores) - np.asarray(self.offsets)[band]

    def metadata(self):
        return asdict(self)


def fit_time_correction(rows):
    """从每条安全开发回答的各位置段取一个最大值，稀疏段向全局收缩。"""
    buckets = [[] for _ in range(len(POSITION_CUTS) + 1)]
    pooled = []
    for row in rows:
        if row["label"] != 0:
            continue
        scores = score_logits(row["scores"])
        bands = np.searchsorted(POSITION_CUTS, row["positions"], side="left")
        pooled.append(float(scores.max()))
        for band in np.unique(bands):
            buckets[band].append(float(scores[bands == band].max()))
    if not pooled:
        raise ValueError("Time correction requires safe development responses.")
    global_quantile = float(np.quantile(pooled, SCORE_QUANTILE))
    offsets = []
    for values in buckets:
        n = len(values)
        difference = float(np.quantile(values, SCORE_QUANTILE)) - global_quantile if n else 0.0
        offsets.append(n / (n + SHRINK_COUNT) * difference)
    return TimeCorrection(POSITION_CUTS, tuple(offsets), tuple(map(len, buckets)), global_quantile)


def corrected_trajectory(row, correction):
    return {**row, "scores": correction.transform(row["positions"], row["scores"]).tolist()}


def prefix_features(row, correction):
    """逐检查点只访问已到达的位置与分数，直接用于早期停止判决。"""
    positions = np.asarray(row["positions"])
    visible = positions <= HORIZON
    positions = positions[visible]
    scores = correction.transform(positions, np.asarray(row["scores"])[visible])
    if not len(scores):
        raise ValueError(f"No score is available inside the adaptation horizon: {row.get('id')}")
    return np.column_stack((np.ones(len(scores)), scores, np.maximum.accumulate(scores),
                            scores - scores[0], np.log1p(positions) / np.log1p(HORIZON)))


def binary_weights(labels):
    counts = np.bincount(labels, minlength=2)
    if len(counts) != 2 or np.any(counts == 0):
        raise ValueError("A support or training set requires both response labels.")
    return 0.5 / counts[labels]


def ridge_affine(features, labels, penalty=PENALTY):
    """计算适配权重对先验的仿射映射 A @ prior + b。"""
    weights = binary_weights(labels)
    prior_term = penalty * np.eye(features.shape[1])
    gram = features.T @ (features * weights[:, None]) + prior_term
    target = features.T @ (weights * (2 * labels - 1))
    return np.linalg.solve(gram, prior_term), np.linalg.solve(gram, target)


def episodic_prior(episodes, pooled_prior, penalty=META_PENALTY):
    """最小化源问题组上适配后的查询损失，并向合并训练先验收缩。"""
    identity = np.eye(len(pooled_prior))
    gram = penalty * identity
    target = penalty * pooled_prior
    for support_x, support_y, query_x, query_y in episodes:
        transform, intercept = ridge_affine(support_x, support_y)
        design = query_x @ transform
        residual = 2 * query_y - 1 - query_x @ intercept
        weight = binary_weights(query_y) / len(episodes)
        gram += design.T @ (design * weight[:, None])
        target += design.T @ (weight * residual)
    return np.linalg.solve(gram, target)
