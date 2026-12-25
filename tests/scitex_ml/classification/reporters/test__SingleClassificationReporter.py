"""Smoke test for scitex_ml.classification.reporters._SingleClassificationReporter.

The test imports the target module and asserts the returned module
matches its dotted name. Renames, broken peer deps, or missing
optional deps all surface here as red, not as a silent skip.

If a module legitimately requires an optional dep, that dep should
be lazy-imported inside the function bodies — not at module top.
"""

import importlib

import pytest


def test_module_imports_under_expected_dotted_name():
    """Imported module's `__name__` matches the dotted target."""
    # Arrange
    target = "scitex_ml.classification.reporters._SingleClassificationReporter"
    # Act
    mod = importlib.import_module(target)
    # Assert
    assert mod.__name__ == target


@pytest.mark.parametrize(
    "y_true,y_pred,labels",
    [
        # text labels, the names not in alphabetical order, REM absent
        (["Wake", "Wake", "NREM"], ["Wake", "NREM", "NREM"], ["Wake", "NREM", "REM"]),
        # named codes from 1, the class 3 absent
        ([1, 1, 2], [1, 2, 2], {1: "Wake", 2: "NREM", 3: "REM"}),
        # positions
        ([0, 0, 1], [0, 1, 1], ["Wake", "NREM", "REM"]),
    ],
)
def test_saved_confusion_matrix_has_each_count_under_its_class(tmp_path, y_true, y_pred, labels):
    # Arrange
    import numpy as np
    import pandas as pd

    from scitex_ml.classification.reporters._SingleClassificationReporter import (
        SingleTaskClassificationReporter,
    )

    reporter = SingleTaskClassificationReporter(tmp_path, verbose=False)
    # Act
    reporter.calculate_metrics(np.array(y_true), np.array(y_pred), labels=labels, verbose=False)
    path = next(p for p in tmp_path.rglob("*.csv") if "confusion" in p.name)
    cm = pd.read_csv(path, index_col=0)
    # Assert
    assert cm.loc["True_Wake"].tolist() + cm.loc["True_NREM"].tolist() == [1, 1, 0, 0, 1, 0]
