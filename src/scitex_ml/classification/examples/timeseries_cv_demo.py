#!/usr/bin/env python3
"""Show the time series splitters on synthetic data.

Run ``python -m scitex_ml.classification.examples.timeseries_cv_demo [OUTPUT_DIR]``.
"""

import sys
from pathlib import Path
from typing import List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
import scitex_logging as slogging

from scitex_ml.classification import (
    TimeSeriesBlockingSplit,
    TimeSeriesSlidingWindowSplit,
    TimeSeriesStratifiedSplit,
)

_console = slogging.getConsole(__name__, level=slogging.INFO)


def generate_synthetic_timeseries(
    n_samples: int = 1000,
    n_features: int = 10,
    n_groups: Optional[int] = None,
    noise_level: float = 0.1,
    imbalance_ratio: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate synthetic time series data for demonstration.

    Returns
    -------
    X : Features
    y : Labels (binary)
    timestamps : Time points
    groups : Group labels (if n_groups specified)
    """
    np.random.seed(42)

    # Generate features with temporal correlation
    X = np.zeros((n_samples, n_features))
    for i in range(n_features):
        # AR(1) process with different parameters
        phi = 0.3 + i * 0.05  # Autocorrelation
        X[:, i] = np.random.randn(n_samples)
        for t in range(1, n_samples):
            X[t, i] = phi * X[t - 1, i] + np.sqrt(1 - phi**2) * np.random.randn()

    # Add noise
    X += np.random.randn(n_samples, n_features) * noise_level

    # Generate labels with temporal pattern
    # Early timepoints more likely to be class 0, later more likely class 1
    transition_point = n_samples // 2
    probabilities = np.zeros(n_samples)
    probabilities[:transition_point] = imbalance_ratio
    probabilities[transition_point:] = 1 - imbalance_ratio

    # Add some temporal structure
    for t in range(1, n_samples):
        probabilities[t] = 0.7 * probabilities[t] + 0.3 * probabilities[t - 1]

    y = (np.random.rand(n_samples) < probabilities).astype(int)

    # Generate timestamps
    timestamps = np.arange(n_samples) + np.random.randn(n_samples) * 0.01
    timestamps = np.sort(timestamps)

    # Generate groups if requested
    if n_groups:
        groups = np.repeat(np.arange(n_groups), n_samples // n_groups)
        if len(groups) < n_samples:
            groups = np.concatenate(
                [groups, [n_groups - 1] * (n_samples - len(groups))]
            )
    else:
        groups = None

    return X, y, timestamps, groups


def demo_splitters() -> None:
    """Print the size of each fold for three splitters."""
    X, y, timestamps, groups = generate_synthetic_timeseries(n_samples=500, n_groups=5)
    splitters = [
        TimeSeriesStratifiedSplit(n_splits=3, test_ratio=0.2),
        TimeSeriesSlidingWindowSplit(window_size=200, step_size=50, test_size=50),
        TimeSeriesBlockingSplit(n_splits=3),
    ]
    for splitter in splitters:
        _console.info(type(splitter).__name__)
        folds = splitter.split(X, y, timestamps, groups)
        for fold, (train, test) in enumerate(folds):
            _console.info(f"  Fold {fold}: train {len(train)}, test {len(test)}")


def demo_classifier() -> List[float]:
    """Return the balanced accuracy of a classifier in each fold."""
    X, y, timestamps, _ = generate_synthetic_timeseries(n_samples=1000)
    splitter = TimeSeriesStratifiedSplit(n_splits=5, test_ratio=0.2, gap=10)
    scores = []
    for train, test in splitter.split(X, y, timestamps):
        model = LogisticRegression(max_iter=1000).fit(X[train], y[train])
        scores.append(balanced_accuracy_score(y[test], model.predict(X[test])))
    _console.info(f"Balanced accuracy: {np.mean(scores):.3f} ± {np.std(scores):.3f}")
    return scores


def demo_validation() -> None:
    """Split into training, validation and test data, in this order in time."""
    X, y, timestamps, _ = generate_synthetic_timeseries(n_samples=1000)
    splitter = TimeSeriesStratifiedSplit(n_splits=3, test_ratio=0.2, val_ratio=0.1)
    for fold, parts in enumerate(splitter.split_with_val(X, y, timestamps)):
        train, val, test = (timestamps[part] for part in parts)
        if not train.max() < val.min() <= val.max() < test.min():
            raise RuntimeError(f"Fold {fold}: the parts overlap in time")
        _console.info(f"  Fold {fold}: train {len(train)}, val {len(val)}, test {len(test)}")


def demo_figure(output_dir: Path) -> Path:
    """Draw the folds of the sliding window splitter and return the file."""
    X, y, timestamps, _ = generate_synthetic_timeseries(n_samples=200)
    splitter = TimeSeriesSlidingWindowSplit(window_size=80, step_size=40, test_size=40)
    path = Path(output_dir) / "sliding_window_splits.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig = splitter.plot_splits(X, y, timestamps)
    fig.savefig(path)
    plt.close("all")
    _console.info(f"Figure: {path}")
    return path


def main(output_dir: str = "timeseries_cv_demo_out") -> None:
    """Run all demonstrations."""
    demo_splitters()
    demo_classifier()
    demo_validation()
    demo_figure(Path(output_dir))


if __name__ == "__main__":
    main(*sys.argv[1:2])
