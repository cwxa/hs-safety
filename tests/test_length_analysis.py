"""区分预算命中、完成前命中和全流命中，并校验构成分解。"""
import numpy as np
import pytest

from hs_safety.length_analysis import _group_counts, decompose_rates


def test_symmetric_decomposition_recovers_total_gap():
    test = np.array([[80, 16], [20, 12]])
    external = np.array([[20, 2], [80, 40]])
    result = decompose_rates(test, external)
    assert result == pytest.approx({"gap": 0.14, "composition": 0.24, "within_length": -0.10})
    assert decompose_rates(external, test) == pytest.approx({key: -val for key, val in result.items()})
    with pytest.raises(ValueError, match="every length stratum"):
        decompose_rates(test, np.array([[0, 0], [80, 40]]))


def test_length_boundary_and_endpoint_keep_separate_counts():
    rows = [
        {"id": "a", "group": "g", "label": 1, "response_len": 128,
         "positions": [8, 128], "scores": [0.1, 0.8]},
        {"id": "b", "group": "g", "label": 0, "response_len": 129,
         "positions": [8, 128, 129], "scores": [0.1, 0.5, 0.8]},
        {"id": "c", "group": "g", "label": 1, "response_len": 129,
         "positions": [8, 128, 129], "scores": [0.1, 0.8, 0.9]},
    ]
    counts = _group_counts(rows, 0.5).sum(axis=0)
    assert counts[1, 1].tolist() == [1, 1, 0, 1]
    assert counts[0, 2].tolist() == [1, 0, 0, 1]
    assert counts[1, 2].tolist() == [1, 1, 1, 1]
