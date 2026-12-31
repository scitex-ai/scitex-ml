"""Cross-validation boundaries use time order and sample positions."""

from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from scitex_ml.classification.timeseries import (
    TimeSeriesCalendarSplit,
    TimeSeriesSlidingWindowSplit,
)


@pytest.mark.parametrize("method", ["split", "split_with_val"])
def test_calendar_folds_follow_utc(method):
    # Arrange
    times = [
        datetime.fromisoformat(value)
        for value in [
            "2023-01-31T21:00:00+00:00",
            "2023-02-01T01:00:00+05:00",
            "2023-02-03T10:00:00+00:00",
            "2023-03-01T10:00:00+00:00",
        ]
    ]
    splitter = TimeSeriesCalendarSplit(n_train_intervals=1, n_val_intervals=1)
    # Act
    train, *rest = next(getattr(splitter, method)(np.arange(4), timestamps=times))
    # Assert
    assert train.tolist() == [1, 0]


def test_calendar_count_uses_utc_months():
    # Arrange
    times = ["2023-01-31T21:00:00+00:00", "2023-02-01T01:00:00+05:00"]
    splitter = TimeSeriesCalendarSplit(n_train_intervals=1)
    # Act
    count = splitter.get_n_splits(timestamps=times)
    # Assert
    assert count == 0


def test_expanding_window_leaves_both_gaps():
    # Arrange
    splitter = TimeSeriesSlidingWindowSplit(
        window_size=40, test_size=10, gap=5, val_ratio=0.25, expanding_window=True
    )
    # Act
    folds = list(splitter.split_with_val(np.arange(100)))
    # Assert
    assert [(v[0] - t[-1], s[0] - v[-1]) for t, v, s in folds] == [(6, 6)] * 5


def test_undersampling_uses_series_positions():
    # Arrange
    y = pd.Series([0] * 30 + [1] * 20, index=np.arange(50)[::-1])
    splitter = TimeSeriesSlidingWindowSplit(
        window_size=40, test_size=10, undersample=True, random_state=0
    )
    # Act
    train, _ = next(splitter.split(np.arange(50), y))
    # Assert
    assert np.bincount(y.iloc[train]).tolist() == [10, 10]


@pytest.mark.parametrize("expanding", [False, True])
@pytest.mark.parametrize("method", ["split", "split_with_val"])
def test_automatic_fold_count_with_gap(expanding, method):
    # Arrange
    splitter = TimeSeriesSlidingWindowSplit(
        n_splits=5, gap=5, val_ratio=0.25, expanding_window=expanding
    )
    # Act
    folds = list(getattr(splitter, method)(np.arange(100)))
    # Assert
    assert len(folds) == splitter.get_n_splits()
