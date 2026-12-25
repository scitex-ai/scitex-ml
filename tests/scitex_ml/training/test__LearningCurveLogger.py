"""Smoke test for scitex_ml.training._LearningCurveLogger.

The test imports the target module and asserts the returned module
matches its dotted name. Renames, broken peer deps, or missing
optional deps all surface here as red, not as a silent skip.

If a module legitimately requires an optional dep, that dep should
be lazy-imported inside the function bodies — not at module top.
"""

import importlib

import numpy as np

from scitex_ml.training import LearningCurveLogger


def test_module_imports_under_expected_dotted_name():
    """Imported module's `__name__` matches the dotted target."""
    # Arrange
    target = "scitex_ml.training._LearningCurveLogger"
    # Act
    mod = importlib.import_module(target)
    # Assert
    assert mod.__name__ == target


def test_print_works_with_arrays_among_the_metrics():
    # Arrange
    logger = LearningCurveLogger()
    for i_batch, loss in enumerate([1.0, 3.0]):
        logger(
            {
                "loss_plot": loss,
                "pred_proba": np.ones(4),
                "i_fold": 0,
                "i_epoch": 0,
                "i_batch": i_batch,
                "i_global": i_batch,
            },
            "Training",
        )
    # Act
    logger.print("Training")
    means = logger._to_dfs_pivot(logger.logged_dict, pivot_column="i_epoch")
    # Assert
    assert means["Training"]["loss_plot"].tolist() == [2.0]
