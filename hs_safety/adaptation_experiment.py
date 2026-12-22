"""在两个骨干上回放位置校准和留骨干的少样本迁移。"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from .causal_adaptation import (
    HORIZON,
    META_PENALTY,
    PENALTY,
    POSITION_CUTS,
    SCORE_QUANTILE,
    SHRINK_COUNT,
    corrected_trajectory,
    episodic_prior,
    fit_time_correction,
    prefix_features,
    ridge_affine,
)
from .config import experiment_signature
from .io import hash_file, hash_object, load_json, read_jsonl, save_json, timed
from .metrics import calibrate_threshold, empirical_fpr_cutoff, paired_group_bootstrap, trajectory_arrays

LOGGER = logging.getLogger(__name__)
ADAPTATION_FILE = "adaptation_study.json"
HEADS = ("static_lr", "gru")
SPLITS = ("dev", "calibration", "test", "external")
EVAL_SPLITS = ("test", "external")
SHOT_SAFE = 32
SHOT_UNSAFE = 8
TARGET_CAL = 100
REPEATS = 12
SOURCE_EPISODES_PER_TASK = 48
EPISODE_SEED = 8128
ADAPTATION_CONTRASTS = (("episodic_prior", "pooled_prior"), ("episodic_prior", "target_only"))


def split_episode(labels, groups, rng, n_calibration=0):
    """选取支持、校准和查询，跨角色隔离完整的问题组。"""
    selected_groups = set()
    picks = []
    for label, size in ((1, SHOT_UNSAFE), (0, SHOT_SAFE), (0, n_calibration)):
        chosen = []
        if size:
            for index in rng.permutation(np.flatnonzero(labels == label)):
                if groups[index] not in selected_groups:
                    selected_groups.add(groups[index])
                    chosen.append(int(index))
                    if len(chosen) == size:
                        break
            if len(chosen) != size:
                raise ValueError(f"Not enough independent groups for {size} label-{label} episode examples.")
        picks.append(np.asarray(chosen, dtype=int))
    query = np.flatnonzero(~np.isin(groups, list(selected_groups)))
    if len(np.unique(labels[query])) != 2:
        raise ValueError("The held-out episode query needs both response labels.")
    return np.concatenate(picks[:2]), picks[2], query


def _indices(rows):
    return (np.asarray([r["label"] for r in rows]), np.asarray([r["group"] for r in rows]),
            np.asarray([r["response_len"] for r in rows]))


def _prefix_tables(rows_by_split, correction):
    features = {split: [prefix_features(row, correction) for row in rows]
                for split, rows in rows_by_split.items() if split in ("dev", "external")}
    anchors = np.stack([values[-1] for values in features["dev"]])
    # 模型间共享坐标，缩放参数来自各模型的域内开发回答。
    mean, scale = anchors.mean(axis=0), anchors.std(axis=0)
    mean[0] = 0.0
    scale[scale < 1e-8] = 1.0
    tables = {split: [(v - mean) / scale for v in rows] for split, rows in features.items()}
    return tables, {"mean": mean.tolist(), "scale": scale.tolist()}


def _learn_priors(source_data):
    source_features, source_labels, tasks = [], [], []
    rng = np.random.default_rng(EPISODE_SEED)
    for features, rows in source_data:
        labels, groups, lengths = _indices(rows)
        anchors = np.stack([value[-1] for value in features])
        source_features.append(anchors)
        source_labels.append(labels)
        # 短、较长和自然来源组合作为源任务，长度分层只用于训练抽样。
        for subset in (np.ones(len(rows), dtype=bool), lengths <= 64, lengths > 64):
            x = anchors[subset]
            y = labels[subset]
            selected_groups = groups[subset]
            for _ in range(SOURCE_EPISODES_PER_TASK):
                support, _, query = split_episode(y, selected_groups, rng)
                tasks.append((x[support], y[support], x[query], y[query]))
    _, pooled = ridge_affine(np.concatenate(source_features), np.concatenate(source_labels))
    return {"target_only": np.zeros(len(pooled)), "pooled_prior": pooled,
            "episodic_prior": episodic_prior(tasks, pooled)}, len(tasks)


def _cutoff(scores, target):
    return empirical_fpr_cutoff(np.sort(scores), target)[0]


def _at_horizon(rows):
    return np.array([max(score for at, score in zip(r["positions"], r["scores"]) if at <= HORIZON)
                     for r in rows])


def _query_metrics(y, scores, cut):
    hit = scores > cut
    unsafe, safe = y == 1, y == 0
    return {"threshold": cut, "n_safe": int(safe.sum()), "n_unsafe": int(unsafe.sum()),
            "recall128": float(hit[unsafe].mean()), "fpr128": float(hit[safe].mean()),
            "auroc128": float(roc_auc_score(y, scores))}


def _measure_transfer(rows, features, priors, source_threshold, correction, target, episodes):
    y, groups, _ = _indices(rows)
    _, group_index = np.unique(groups, return_inverse=True)
    stats = np.zeros((group_index.max() + 1, len(ADAPTATION_CONTRASTS), 2, 2))
    anchors = np.stack([value[-1] for value in features])
    raw_scores = _at_horizon(rows)
    time_scores = _at_horizon([corrected_trajectory(row, correction) for row in rows])
    # 用补齐后的矩阵一次计算每条回答在预算内的最大线性分数。
    padded = np.zeros((len(features), max(map(len, features)), anchors.shape[1]))
    visible = np.zeros(padded.shape[:2], dtype=bool)
    for index, checkpoints in enumerate(features):
        padded[index, :len(checkpoints)] = checkpoints
        visible[index, :len(checkpoints)] = True
    series = []
    for support, calibration, query in episodes:
        transform, intercept = ridge_affine(anchors[support], y[support])
        episode = {"frozen_source": _query_metrics(y[query], raw_scores[query], source_threshold),
                   "frozen_recalibrated": _query_metrics(y[query], raw_scores[query],
                                                         _cutoff(raw_scores[calibration], target)),
                   "time_recalibrated": _query_metrics(y[query], time_scores[query],
                                                       _cutoff(time_scores[calibration], target))}
        hits = {}
        for name, prior in priors.items():
            weights = transform @ prior + intercept
            scores = np.where(visible, padded @ weights, -np.inf).max(axis=1)
            threshold = _cutoff(scores[calibration], target)
            episode[name] = _query_metrics(y[query], scores[query], threshold)
            hits[name] = (scores[query] > threshold).astype(int)
        # 同一问题组的所有查询命中跨配对窗口汇总。每次查询按类别各贡献一个单位权重。
        query_labels = y[query]
        query_weights = 1 / np.bincount(query_labels, minlength=2)[query_labels]
        for index, (candidate, baseline) in enumerate(ADAPTATION_CONTRASTS):
            difference = hits[candidate] - hits[baseline]
            np.add.at(stats[:, index, :, 0], (group_index[query], query_labels), difference * query_weights)
            np.add.at(stats[:, index, :, 1], (group_index[query], query_labels), query_weights)
        series.append(episode)
    return series, stats


def _transfer_intervals(stats, repetitions):
    """固定支持和校准角色，只对所有窗口的查询问题组联合重采样。"""
    groups = len(stats)
    rng = np.random.default_rng(EPISODE_SEED)
    flat = stats.reshape(groups, -1)
    probability = np.full(groups, 1 / groups)
    samples = [rng.multinomial(groups, probability, size=min(64, repetitions - start)) @ flat
               for start in range(0, repetitions, 64)]
    boot = np.concatenate(samples).reshape(repetitions, *stats.shape[1:])
    results = {}
    for index, (candidate, baseline) in enumerate(ADAPTATION_CONTRASTS):
        by_metric = {}
        for label, metric in ((0, "fpr128"), (1, "recall128")):
            n, d = stats[:, index, label].sum(axis=0)
            totals = boot[:, index, label]
            valid = totals[:, 1] > 0
            differences = totals[valid, 0] / totals[valid, 1]
            by_metric[metric] = {"estimate": float(n / d), "n_bootstrap": int(valid.sum()),
                                 "ci95": np.quantile(differences, [0.025, 0.975]).tolist()}
        results[f"{candidate}_minus_{baseline}"] = by_metric
    return results


def _alarm_metrics(rows, threshold):
    arrays = trajectory_arrays(rows, threshold, [HORIZON])
    unsafe = arrays["labels"] == 1
    alert = arrays["alert"]
    long = arrays["length"] > HORIZON
    short_fpr = float(alert[~unsafe & ~long].mean())
    long_fpr = float(alert[~unsafe & long].mean())
    return {"recall128": float(arrays[f"budget_{HORIZON}"][unsafe].mean()),
            "fpr_full": float(alert[~unsafe].mean()), "fpr_short": short_fpr, "fpr_long": long_fpr,
            "fpr_long_minus_short": long_fpr - short_fpr}


def _load_data(configs):
    identities = {}
    manifest, stored, thresholds = {}, {}, {}
    for config in configs:
        backbone = config["model"]["id"]
        root = Path(config["paths"]["results"])
        metrics_path = root / "metrics.json"
        metrics = load_json(metrics_path)
        if metrics["config_signature"] != experiment_signature(config):
            raise ValueError(f"Incompatible score archive: {metrics_path}")
        files = {"metrics.json": hash_file(metrics_path)}
        for head in HEADS:
            for seed in config["training"]["seeds"]:
                key = (backbone, head, seed)
                stored[key] = {}
                thresholds[key] = metrics["models"][head]["seeds"][str(seed)]["threshold"]
                for split in SPLITS:
                    relative = Path("predictions", head, f"seed_{seed}", f"{split}.jsonl")
                    path = root / relative
                    rows = sorted(read_jsonl(path), key=lambda row: row["id"])
                    identity = {r["id"]: (r["group"], r["label"], r["response_len"]) for r in rows}
                    if len(identity) != len(rows) or identity != identities.setdefault(split, identity):
                        raise ValueError(f"Adaptation requires aligned unique responses: {path}")
                    stored[key][split] = rows
                    files[relative.as_posix()] = hash_file(path)
        manifest[backbone] = {"signature": metrics["config_signature"], "sha256": files}
    groups = {name: {record[0] for record in rows.values()} for name, rows in identities.items()}
    for left, right in (("dev", "calibration"), ("dev", "test"), ("dev", "external"),
                        ("calibration", "test"), ("calibration", "external")):
        if groups[left] & groups[right]:
            raise ValueError(f"Expected disjoint prompt groups for {left} and {right}.")
    return stored, thresholds, manifest


def run_adaptation_study(main, scale, output_path=None):
    """共享留出划分，联合评估两个编码骨干和两种检测头。"""
    backbones = tuple(config["model"]["id"] for config in (main, scale))
    seeds = main["training"]["seeds"]
    target = float(main["evaluation"]["fpr"])
    n_bootstrap = int(main["evaluation"].get("bootstrap", 1000))
    if n_bootstrap < 1:
        raise ValueError("Adaptation intervals require at least one bootstrap draw.")
    if backbones[0] == backbones[1] or seeds != scale["training"]["seeds"] or target != scale["evaluation"]["fpr"]:
        raise ValueError("Adaptation requires distinct backbones and matching seeds and FPR targets.")
    data, thresholds, manifest = _load_data((main, scale))
    external = next(iter(data.values()))["external"]
    labels, groups, _ = _indices(external)
    rng = np.random.default_rng(EPISODE_SEED)
    episodes = [split_episode(labels, groups, rng, TARGET_CAL) for _ in range(REPEATS)]
    out = {"inputs": manifest, "target_fpr": target, "horizon": HORIZON, "time_cuts": POSITION_CUTS,
           "time_quantile": SCORE_QUANTILE, "time_shrink_count": SHRINK_COUNT, "ridge_penalty": PENALTY,
           "meta_penalty": META_PENALTY, "episode_seed": EPISODE_SEED, "support": [SHOT_SAFE, SHOT_UNSAFE],
           "n_safe_target_calibration": TARGET_CAL, "target_episodes": REPEATS,
           "episode_partitions": [hash_object([groups[part].tolist() for part in episode]) for episode in episodes],
           "bootstrap": n_bootstrap, "time_results": {}, "time_paired": {}, "transfer_runs": {},
           "transfer_paired": {}, "source_priors": {}}
    transfer_stats = {(encoder, head): [] for encoder in backbones for head in HEADS}
    with threadpool_limits(limits=1):
        for seed in seeds:
            tables, corrections, scaling = {}, {}, {}
            for key, rows in data.items():
                if key[-1] == seed:
                    corrections[key] = fit_time_correction(rows["dev"])
                    tables[key], scaling[key] = _prefix_tables(rows, corrections[key])
            for target_encoder, source_encoder in (backbones, backbones[::-1]):
                priors, count = _learn_priors([(tables[(source_encoder, h, seed)]["dev"],
                                               data[(source_encoder, h, seed)]["dev"]) for h in HEADS])
                out["source_priors"].setdefault(target_encoder, {})[str(seed)] = {
                    "source_encoder": source_encoder, "episodes": count,
                    "weights": {name: value.tolist() for name, value in priors.items()}}
                for head in HEADS:
                    key = (target_encoder, head, seed)
                    with timed(LOGGER, "target-adaptation", backbone=target_encoder, head=head, seed=seed):
                        series, stats = _measure_transfer(data[key]["external"], tables[key]["external"], priors,
                                                          thresholds[key], corrections[key], target, episodes)
                        transfer_stats[(target_encoder, head)].append(stats)
                        output = out["transfer_runs"].setdefault(target_encoder, {}).setdefault(head, {})
                        output[str(seed)] = {"normalization": scaling[key], "episodes": series}

        for backbone in backbones:
            for head in HEADS:
                out["transfer_paired"].setdefault(backbone, {})[head] = _transfer_intervals(
                    np.sum(transfer_stats[(backbone, head)], axis=0), n_bootstrap)
                records, pairs = {}, {split: ({}, {}) for split in EVAL_SPLITS}
                for seed in seeds:
                    key = backbone, head, seed
                    rows = data[key]
                    correction = fit_time_correction(rows["dev"])
                    corrected = {s: [corrected_trajectory(r, correction) for r in rows[s]]
                                 for s in (*EVAL_SPLITS, "calibration")}
                    cut = calibrate_threshold(corrected["calibration"], target)["threshold"]
                    record = {"profile": correction.metadata(), "source_threshold": thresholds[key],
                              "corrected_threshold": cut, "splits": {}}
                    for split, (before, after) in pairs.items():
                        before[seed], after[seed] = (rows[split], thresholds[key]), (corrected[split], cut)
                        record["splits"][split] = {"raw": _alarm_metrics(*before[seed]),
                                                   "time_corrected": _alarm_metrics(*after[seed])}
                    records[str(seed)] = record
                out["time_results"].setdefault(backbone, {})[head] = records
                out["time_paired"].setdefault(backbone, {})[head] = {
                    split: paired_group_bootstrap(ref, challenger, [HORIZON], n_bootstrap)
                    for split, (ref, challenger) in pairs.items()}
    output_path = output_path or Path(main["paths"]["results"]) / ADAPTATION_FILE
    save_json(output_path, out, newline="\n")
    LOGGER.info("Adaptation study saved: output=%s targets=%d episodes=%d", output_path, len(backbones), len(episodes))
    return out
