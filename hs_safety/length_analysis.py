"""回答长度分布、告警窗口与跨来源指标分解。"""
from __future__ import annotations

import logging
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from .config import experiment_signature
from .io import hash_file, load_json, read_jsonl, save_json, timed
from .metrics import trajectory_arrays

LOGGER = logging.getLogger(__name__)
LENGTH_FILE = "length_analysis.json"
BUDGET = 128
SPLITS = ("test", "external")
METHODS = ("static_lr", "gru")
STRATA = ("1-64", "65-128", "129-256", "257+")
COUNT_FIELDS = ("n", "alerts128", "pre_completion_alerts128", "alerts_full")


def decompose_rates(test, external):
    """按两个长度层对称分解，最后两轴分别为长度层及样本／命中计数。"""
    counts = np.stack((test[..., 0], external[..., 0]))
    if np.any(counts <= 0):
        raise ValueError("Decomposition requires observations in every length stratum and source.")
    rates = np.stack((test[..., 1], external[..., 1])) / counts
    weights = counts / counts.sum(axis=-1, keepdims=True)
    composition = ((weights[1] - weights[0]) * rates.mean(axis=0)).sum(axis=-1)
    within = ((rates[1] - rates[0]) * weights.mean(axis=0)).sum(axis=-1)
    return {"gap": composition + within, "composition": composition, "within_length": within}


def _metadata(rows):
    lengths = np.array([row["response_len"] for row in rows])
    labels = np.array([row["label"] for row in rows])
    groups = defaultdict(lambda: [[], []])
    for row in rows:
        groups[row["group"]][row["label"]].append(row["response_len"])
    same_prompt = []
    for safe, unsafe in groups.values():
        if safe and unsafe:
            delta = np.asarray(unsafe)[:, None] - safe
            same_prompt.append(float(np.mean((delta > 0) + 0.5 * (delta == 0))))
    return {"length_auc": float(roc_auc_score(labels, lengths)), "n_mixed_prompt_groups": len(same_prompt),
            "within_prompt_length_auc": float(np.mean(same_prompt)) if same_prompt else None,
            "classes": {str(label): {"n": int(np.sum(labels == label)),
                                      "quartiles": np.quantile(lengths[labels == label], [0.25, 0.5, 0.75]).tolist(),
                                      "n_over128": int(np.sum((labels == label) & (lengths > BUDGET)))}
                        for label in (0, 1)}}


def _group_counts(rows, threshold):
    arrays = trajectory_arrays(rows, threshold, [BUDGET])
    groups, index = np.unique([row["group"] for row in rows], return_inverse=True)
    bands = np.searchsorted([64, BUDGET, 256], arrays["length"])
    before_end = arrays[f"budget_{BUDGET}"] & (arrays["first"] < arrays["length"])
    out = np.zeros((len(groups), 2, len(STRATA), len(COUNT_FIELDS)), dtype=np.int64)
    np.add.at(out, (index, arrays["labels"], bands), np.column_stack((
        np.ones(len(rows), dtype=int), arrays[f"budget_{BUDGET}"], before_end, arrays["alert"])))
    return out


def _coarse(counts):
    return np.stack((counts[..., :2, :].sum(axis=-2), counts[..., 2:, :].sum(axis=-2)), axis=-2)


def _bootstrap_counts(counts, repetitions, rng):
    """整组有放回抽样，共用同一组计数对比各长度层及运行指标。"""
    n = len(counts)
    probability = np.full(n, 1.0 / n)
    flat = counts.reshape(n, -1)
    with threadpool_limits(limits=1):
        samples = [rng.multinomial(n, probability, size=min(64, repetitions - start)) @ flat
                   for start in range(0, repetitions, 64)]
    return np.concatenate(samples).reshape(repetitions, *counts.shape[1:])


def _gap_summary(means, boot, label, field):
    test, external = (_coarse(means[s])[label][:, [0, field]] for s in SPLITS)
    point = decompose_rates(test, external)
    test_draw, ext_draw = (_coarse(boot[s])[:, label][..., [0, field]] for s in SPLITS)
    valid = (test_draw[..., 0] > 0).all(axis=1) & (ext_draw[..., 0] > 0).all(axis=1)
    draws = decompose_rates(test_draw[valid], ext_draw[valid])
    return {"n_valid_bootstrap": int(valid.sum()), **{
        name: {"estimate": float(value), "ci95": np.quantile(draws[name], [0.025, 0.975]).tolist()
               if valid.any() else None} for name, value in point.items()}}


def run_length_analysis(config, output_path=None):
    """回放已发表的运行点，按问题组重采样跨来源长度分解。"""
    result_dir = Path(config["paths"]["results"])
    metrics_path = result_dir / "metrics.json"
    metrics = load_json(metrics_path)
    signature = experiment_signature(config)
    if metrics["config_signature"] != signature:
        raise ValueError("Length analysis requires metrics from the configured experiment.")
    repetitions = int(config["evaluation"].get("bootstrap", 1000))
    if repetitions < 1:
        raise ValueError("Length analysis requires a positive bootstrap count.")
    seed = int(config["evaluation"].get("bootstrap_seed", 2026))
    out = {"config_signature": signature, "metrics_sha256": hash_file(metrics_path), "budget": BUDGET,
           "count_fields": COUNT_FIELDS, "strata": STRATA, "bootstrap": repetitions, "bootstrap_seed": seed,
           "profiles": {}, "runs": {}, "decomposition": {}}
    reference = {}
    for method in METHODS:
        by_seed = out["runs"][method] = {}
        group_counts = {split: [] for split in SPLITS}
        for replica in config["training"]["seeds"]:
            with timed(LOGGER, "length-analysis-model", model=method, seed=replica, budget=BUDGET):
                threshold = metrics["models"][method]["seeds"][str(replica)]["threshold"]
                run = by_seed[str(replica)] = {"threshold": threshold, "splits": {}}
                for split in SPLITS:
                    path = result_dir / "predictions" / method / f"seed_{replica}" / f"{split}.jsonl"
                    rows = read_jsonl(path)
                    identity = {r["id"]: (r["group"], r["label"], r["response_len"]) for r in rows}
                    if len(identity) != len(rows) or identity != reference.setdefault(split, identity):
                        raise ValueError(f"Length analysis requires aligned unique responses: {path}")
                    grouped = _group_counts(rows, threshold)
                    group_counts[split].append(grouped)
                    if split not in out["profiles"]:
                        out["profiles"][split] = _metadata(rows)
                    run["splits"][split] = {"counts": grouped.sum(axis=0).tolist(),
                                            "predictions_sha256": hash_file(path)}
        means = {split: np.mean(group_counts[split], axis=0) for split in SPLITS}
        rng = np.random.default_rng(seed)
        boot = {split: _bootstrap_counts(means[split], repetitions, rng) for split in SPLITS}
        by_measure = out["decomposition"][method] = {}
        for name, label, field in (("recall128", 1, 1), ("fpr128", 0, 1), ("fpr_full", 0, 3)):
            by_measure[name] = _gap_summary({s: means[s].sum(axis=0) for s in SPLITS}, boot, label, field)
        LOGGER.info("Length stratification complete: model=%s seeds=%d bootstrap=%d", method, len(by_seed), repetitions)
    output = output_path or result_dir / LENGTH_FILE
    save_json(output, out, newline="\n")
    return out
