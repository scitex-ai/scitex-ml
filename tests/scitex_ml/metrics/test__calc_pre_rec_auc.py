"""Smoke test for scitex_ml.metrics._calc_pre_rec_auc.

The test imports the target module and asserts the returned module
matches its dotted name. Renames, broken peer deps, or missing
optional deps all surface here as red, not as a silent skip.

If a module legitimately requires an optional dep, that dep should
be lazy-imported inside the function bodies — not at module top.
"""

import importlib


def test_module_imports_under_expected_dotted_name():
    """Imported module's `__name__` matches the dotted target."""
    # Arrange
    target = "scitex_ml.metrics._calc_pre_rec_auc"
    # Act
    mod = importlib.import_module(target)
    # Assert
    assert mod.__name__ == target


def _perfect(classes):
    """Labels and probabilities of a classifier that is always right."""
    import numpy as np

    y_true = np.repeat(classes, 4)
    y_proba = np.full((len(y_true), len(classes)), 0.1 / (len(classes) - 1))
    for row, label in enumerate(y_true):
        y_proba[row, classes.index(label)] = 0.9
    return y_true, y_proba


def test_perfect_binary_classifier_with_labels_from_one_has_pr_auc_one():
    """Integer labels 1 and 2 give the same PR AUC as 0 and 1."""
    # Arrange
    from scitex_ml.metrics import calc_pre_rec_auc

    y_true, y_proba = _perfect([1, 2])
    # Act
    value = calc_pre_rec_auc(y_true, y_proba)["value"]
    # Assert
    assert value == 1.0


def test_perfect_binary_classifier_with_one_probability_column_has_pr_auc_one():
    """The single column holds the probability of the higher label."""
    # Arrange
    from scitex_ml.metrics import calc_pre_rec_auc

    y_true, y_proba = _perfect([1, 2])
    # Act
    value = calc_pre_rec_auc(y_true, y_proba[:, 1])["value"]
    # Assert
    assert value == 1.0


def test_perfect_multiclass_classifier_with_labels_from_one_has_pr_auc_one():
    """Integer labels 1, 2 and 3 give the same PR AUC as 0, 1 and 2."""
    # Arrange
    from scitex_ml.metrics import calc_pre_rec_auc

    y_true, y_proba = _perfect([1, 2, 3])
    # Act
    value = calc_pre_rec_auc(y_true, y_proba)["value"]
    # Assert
    assert value == 1.0


def test_pr_auc_is_refused_when_the_labels_cannot_be_matched_to_the_columns():
    """Labels 1 and 3 with three columns: no number, and the reason is given."""
    # Arrange
    import numpy as np

    from scitex_ml.metrics import calc_pre_rec_auc

    _, y_proba = _perfect([1, 2, 3])
    y_true = np.array([1] * 6 + [3] * 6)
    # Act
    result = calc_pre_rec_auc(y_true, y_proba)
    # Assert
    assert np.isnan(result["value"]) and "cannot be matched" in result["error"]
