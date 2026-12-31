"""Metric storage and aggregation with real files and NumPy scalars."""

import json

import numpy as np
import pytest

from scitex_ml.classification.reporters.reporter_utils import (
    MetricStorage,
    aggregate_fold_metrics,
    create_summary_table,
    save_metric,
)


def test_failed_write_raises(tmp_path):
    # Arrange
    storage = MetricStorage(tmp_path)
    filename = "x" * 256 + ".json"
    # Act
    # Assert
    with pytest.raises(OSError, match=filename):
        storage.save({"value": 1}, filename)


def test_round_only_metric_floats(tmp_path):
    # Arrange
    values = dict(value=0.123456, count=23, passed=True)
    # Act
    saved = save_metric(values, tmp_path / "score.json", precision=3)
    result = json.loads(saved.read_text())
    # Assert
    assert (result["value"], type(result["count"]), result["passed"] is True) == (
        0.123, int, True
    )


def test_summary_uses_float32_in_mean():
    # Arrange
    folds = [{"score": np.float32(0.8)}, {"score": 0.6}]
    # Act
    table = create_summary_table(folds)
    # Assert
    assert table["Score"].tolist()[:3] == ["0.800", "0.600", "0.700"]


def test_aggregate_discovers_nested_numpy_scalars():
    # Arrange
    folds = [{"score": {"value": np.float32(0.75)}}, {"score": np.int64(1)}]
    # Act
    scores = aggregate_fold_metrics(folds)
    # Assert
    assert scores["score"].tolist() == [0.75, 1.0]
