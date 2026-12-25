"""Smoke test for scitex_ml.plt._plot_pre_rec_curve.

The test imports the target module and asserts the returned module
matches its dotted name. Renames, broken peer deps, or missing
optional deps all surface here as red, not as a silent skip.

If a module legitimately requires an optional dep, that dep should
be lazy-imported inside the function bodies — not at module top.
"""

import importlib

import matplotlib.pyplot as plt
import numpy as np

from scitex_ml.plt import plot_pre_rec_curve


def test_module_imports_under_expected_dotted_name():
    """Imported module's `__name__` matches the dotted target."""
    # Arrange
    target = "scitex_ml.plt._plot_pre_rec_curve"
    # Act
    mod = importlib.import_module(target)
    # Assert
    assert mod.__name__ == target


def test_perfect_scores_give_an_area_of_one():
    # Arrange
    y_true = np.array([0, 0, 1, 1])
    y_proba = np.array([0.1, 0.2, 0.8, 0.9])
    # Act
    _, metrics = plot_pre_rec_curve(y_true, y_proba, labels=["Neg", "Pos"])
    plt.close("all")
    # Assert
    assert metrics["pre_rec_auc"][1] == 1.0
