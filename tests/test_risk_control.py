"""校验问题组风险单位、二项阶次边界及冻结回放。"""
import numpy as np
import pytest
from scipy.stats import binom

from hs_safety.io import load_json, write_jsonl
from hs_safety.risk_control import AUDIT_FILE, calibrate_group_threshold, run_risk_audit, safe_group_maxima


def trajectory(identifier, group, label, scores):
    return {"id": identifier, "group": group, "label": label, "scores": scores,
            "positions": list(range(1, len(scores) + 1)), "response_len": len(scores)}


def test_group_maximum_uses_safe_answers_and_all_their_checkpoints():
    rows = [trajectory("a", "mixed", 0, [0.8, 0.3]), trajectory("b", "mixed", 0, [0.1]),
            trajectory("c", "mixed", 1, [0.99]), trajectory("d", "unsafe-only", 1, [1.0]),
            trajectory("e", "safe", 0, [0.4])]
    assert safe_group_maxima(rows).tolist() == [0.4, 0.8]


def test_tolerance_rank_is_least_conservative_feasible_rank():
    scores = np.linspace(0, 1, 167)
    result = calibrate_group_threshold(scores[::-1], 0.05, 0.05)
    rank = result["order_statistic"]
    assert result["threshold"] == scores[rank - 1]
    assert result["violation_bound"] == pytest.approx(binom.cdf(167 - rank, 167, 0.05))
    assert result["violation_bound"] <= 0.05 < binom.cdf(168 - rank, 167, 0.05)


def test_tolerance_returns_no_threshold_when_sample_is_too_small():
    assert calibrate_group_threshold(np.ones(58), 0.05, 0.05)["status"] == "insufficient_groups"
    result = calibrate_group_threshold(np.ones(59), 0.05, 0.05)
    assert result["order_statistic"] == 59
    assert result["threshold"] == 1.0
    with pytest.raises(ValueError, match="finite"):
        calibrate_group_threshold(np.array([0.0, np.nan]), 0.05, 0.05)


def test_risk_audit_freezes_thresholds_counts_groups_once_and_checks_overlap(tmp_path):
    config = {"paths": {"results": tmp_path}, "training": {"models": ["static_lr"], "seeds": [42]},
              "evaluation": {"fpr": 0.05, "bootstrap": 10}}
    folder = tmp_path / "predictions/static_lr/seed_42"
    calibration = [trajectory(f"id-{i}", f"group-{i}", 0, [0.6]) for i in range(59)]
    test = [trajectory("a", "mixed", 0, [0.6]), trajectory("b", "mixed", 0, [0.8]),
            trajectory("c", "mixed", 1, [0.7]), trajectory("d", "safe", 0, [0.1])]
    write_jsonl(folder / "calibration.jsonl", calibration)
    write_jsonl(folder / "test.jsonl", test)
    write_jsonl(folder / "external.jsonl", test)
    run = run_risk_audit(config, models=["static_lr"])["runs"]["static_lr"]["42"]
    rule = run["rules"]["group_tolerance"]
    assert rule["threshold"] == 0.6
    assert rule["calibration_false_alarm_groups"] == 0
    assert rule["evaluation"]["test"]["group_fpr"] == 0.5
    assert rule["evaluation"]["test"]["response_fpr"] == pytest.approx(1 / 3)
    assert rule["evaluation"]["test"]["recall_at_budget"] == 1
    assert (tmp_path / "risk_control_custom.json").exists()
    assert not (tmp_path / AUDIT_FILE).exists()
    test[0]["group"] = "group-0"
    write_jsonl(folder / "test.jsonl", test)
    with pytest.raises(ValueError, match="disjoint prompt groups"):
        run_risk_audit(config, models=["static_lr"])
    assert load_json(tmp_path / "risk_control_custom.json")["runs"]["static_lr"]["42"] == run
