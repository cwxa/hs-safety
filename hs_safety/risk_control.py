"""在冻结轨迹上比较回答级阈值、组级经验阈值和组级容忍限。"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from scipy.stats import binom
from threadpoolctl import threadpool_limits

from .config import experiment_signature
from .io import hash_file, read_jsonl, save_json, timed
from .metrics import calibrate_threshold, empirical_fpr_cutoff, paired_group_bootstrap, response_metrics

LOGGER = logging.getLogger(__name__)
AUDIT_FILE = "risk_control.json"
DEFAULT_MODELS = ("static_lr", "gru")
DEFAULT_VIOLATION_PROBABILITY = 0.05
AUDIT_BUDGET = 128


def safe_group_maxima(rows: list[dict]) -> np.ndarray:
    """混合标签组仅用安全回答计算最大分数，不计入该组的不安全回答。"""
    maxima: dict[str, float] = {}
    for row in rows:
        if row["label"] != 0:
            continue
        group = row["group"]
        scores = np.asarray(row["scores"], dtype=np.float64)
        if not group or not scores.size or not np.isfinite(scores).all():
            raise ValueError(f"Invalid safe group or score trajectory: id={row['id']}")
        maxima[group] = max(maxima.get(group, -np.inf), float(scores.max()))
    return np.sort(np.asarray(list(maxima.values()), dtype=np.float64))


def calibrate_group_threshold(
    group_scores: np.ndarray, target_fpr: float, violation_probability: float,
) -> dict:
    """寻找满足二项分布尾界的最低阶次；样本不足时显式返回无阈值。"""
    if not 0 < target_fpr < 1 or not 0 < violation_probability < 1:
        raise ValueError("Target FPR and violation probability must lie strictly between zero and one.")
    scores = np.asarray(group_scores, dtype=np.float64)
    if scores.ndim != 1 or not np.isfinite(scores).all():
        raise ValueError("Calibration group scores must be a finite one-dimensional sequence.")
    scores = np.sort(scores)
    n_groups = len(scores)
    # r 表示阈值之后的阶次个数。取最大可行 r 等价于取最低可行阈值。
    bounds = binom.cdf(np.arange(n_groups), n_groups, target_fpr)
    feasible = np.flatnonzero(bounds <= violation_probability)
    if not len(feasible):
        return {"status": "insufficient_groups", "threshold": None,
                "order_statistic": None, "violation_bound": None}
    r = int(feasible[-1])
    return {"status": "calibrated", "threshold": float(scores[n_groups - r - 1]),
            "order_statistic": n_groups - r, "violation_bound": float(bounds[r])}


def _measure(rows, group_scores, threshold):
    metrics = response_metrics(rows, threshold, [AUDIT_BUDGET])
    if len(group_scores) == 0 or metrics.get("n_unsafe", 0) == 0:
        raise ValueError("Risk audit evaluation requires both safe and unsafe responses.")
    false_alarm_groups = int(np.count_nonzero(group_scores > threshold))
    return {"n_safe_groups": len(group_scores), "false_alarm_groups": false_alarm_groups,
            "group_fpr": false_alarm_groups / len(group_scores),
            "n_safe_responses": metrics["n_safe"], "false_alarm_responses": metrics["confusion"]["fp"],
            "response_fpr": metrics["sequence_fpr"], "n_unsafe_responses": metrics["n_unsafe"],
            "recall_at_budget": metrics["recall_at_budget"][str(AUDIT_BUDGET)]}


def _load_split(path, split, expected):
    rows = read_jsonl(path)
    identity = {row["id"]: (row["group"], row["label"], row["response_len"]) for row in rows}
    if not rows or len(identity) != len(rows) or any(not group for group, _, _ in identity.values()):
        raise ValueError(f"Missing or duplicate response IDs or groups: {path}")
    if identity != expected.setdefault(split, identity):
        raise ValueError(f"Risk audit requires aligned response IDs, groups, labels and lengths: {path}")
    return rows, {group for group, _, _ in identity.values()}


def run_risk_audit(config, models=None, seeds=None, violation_probability=DEFAULT_VIOLATION_PROBABILITY,
                   output_path=None):
    """仅用域内校准轨迹取阈值，在相同回答上回放比较并归档数据指纹。"""
    result_dir = Path(config["paths"]["results"])
    if output_path is None:
        is_default = models is None and seeds is None and violation_probability == DEFAULT_VIOLATION_PROBABILITY
        output_path = result_dir / (AUDIT_FILE if is_default else "risk_control_custom.json")
    names = tuple(dict.fromkeys(models or DEFAULT_MODELS))
    seeds = tuple(dict.fromkeys(seeds or config["training"]["seeds"]))
    if set(names) - set(config["training"]["models"]):
        raise ValueError("Risk audit models must be enabled in the training configuration.")
    target = float(config["evaluation"]["fpr"])
    output = {"config_signature": experiment_signature(config), "target_fpr": target,
              "max_violation_probability": violation_probability, "budget": AUDIT_BUDGET,
              "comparison": ">", "runs": {}, "paired_recall": {}}
    split_identities = {}
    for name in names:
        output["runs"][name] = {}
        pairs = {split: ({}, {}) for split in ("test", "external")}
        for seed in seeds:
            with timed(LOGGER, "risk-audit-model", model=name, seed=seed, alpha=target,
                       delta=violation_probability):
                folder = result_dir / "predictions" / name / f"seed_{seed}"
                calibration_path = folder / "calibration.jsonl"
                calibration, calibration_groups = _load_split(calibration_path, "calibration", split_identities)
                group_scores = safe_group_maxima(calibration)
                response_rule = calibrate_threshold(calibration, target)
                empirical_group_threshold, _ = empirical_fpr_cutoff(group_scores, target)
                controlled = calibrate_group_threshold(group_scores, target, violation_probability)
                rules = {"response_empirical": {"threshold": response_rule["threshold"]},
                         "group_empirical": {"threshold": empirical_group_threshold},
                         "group_tolerance": controlled}
                hashes = {"calibration": hash_file(calibration_path)}
                for rule in rules.values():
                    threshold = rule["threshold"]
                    rule["calibration_false_alarm_groups"] = (
                        int(np.count_nonzero(group_scores > threshold)) if threshold is not None else None)
                    rule["evaluation"] = {}
                if controlled["threshold"] is None:
                    LOGGER.warning("No tolerance threshold: model=%s seed=%s safe_groups=%d", name, seed,
                                   len(group_scores))
                for split, (reference, challenger) in pairs.items():
                    path = folder / f"{split}.jsonl"
                    rows, groups = _load_split(path, split, split_identities)
                    if split == "test" and groups & calibration_groups:
                        raise ValueError("Calibration and in-domain test must have disjoint prompt groups.")
                    hashes[split] = hash_file(path)
                    maxima = safe_group_maxima(rows)
                    for rule in rules.values():
                        if rule["threshold"] is not None:
                            rule["evaluation"][split] = _measure(rows, maxima, rule["threshold"])
                    if controlled["threshold"] is not None:
                        reference[seed] = (rows, response_rule["threshold"])
                        challenger[seed] = (rows, controlled["threshold"])
                output["runs"][name][str(seed)] = {"n_calibration_safe_groups": len(group_scores),
                    "n_calibration_safe_responses": response_rule["n_safe"], "predictions_sha256": hashes,
                    "rules": rules}
                LOGGER.info("Risk thresholds ready model=%s seed=%s safe_groups=%d thresholds=%s", name, seed,
                            len(group_scores), {key: value["threshold"] for key, value in rules.items()})
        output["paired_recall"][name] = {}
        for split, (reference, challenger) in pairs.items():
            with threadpool_limits(limits=1):
                comparisons = paired_group_bootstrap(reference, challenger, [AUDIT_BUDGET],
                    int(config["evaluation"].get("bootstrap", 1000)),
                    int(config["evaluation"].get("bootstrap_seed", 2026)))
            output["paired_recall"][name][split] = next(
                (item for item in comparisons if item["metric"] == f"recall_at_budget.{AUDIT_BUDGET}"), None)
    save_json(output_path, output, newline="\n")
    LOGGER.info("Risk audit saved: output=%s models=%d seeds=%d", output_path, len(names), len(seeds))
    return output
