"""Smoke test for scitex_ml.metrics._calc_pre_rec_auc.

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


def test_pr_auc_without_labels_is_not_a_number_when_a_class_is_absent():
    """Two classes and three columns: nothing says which column is unused."""
    # Arrange
    import numpy as np

    from scitex_ml.metrics import calc_pre_rec_auc

    _, y_proba = _perfect([1, 2, 3])
    y_true = np.array([1] * 6 + [2] * 6)
    # Act
    result = calc_pre_rec_auc(y_true, y_proba)
    # Assert
    assert np.isnan(result["value"]) and "2 classes occur" in result["error"]


NAMES = {1: "Wake", 2: "NREM", 3: "REM"}


@pytest.mark.parametrize("classes", [[1, 2, 3], [1, 2], [2, 3], [1, 3]])
def test_perfect_classifier_has_pr_auc_one_in_every_fold_when_the_codes_are_named(classes):
    """The code 1 is column 0 in every fold, whichever classes occur."""
    # Arrange
    import numpy as np

    from scitex_ml.metrics import calc_pre_rec_auc

    y_all, proba_all = _perfect([1, 2, 3])
    kept = np.isin(y_all, classes)
    # Act
    value = calc_pre_rec_auc(y_all[kept], proba_all[kept], labels=NAMES)["value"]
    # Assert
    assert value == 1.0


def test_pr_auc_of_an_imperfect_classifier_does_not_depend_on_the_codes():
    """0, 1, 2 with names and 1, 2, 3 with a mapping give the same number."""
    # Arrange
    import numpy as np

    from scitex_ml.metrics import calc_pre_rec_auc

    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 60)
    proba = rng.dirichlet([1, 1, 1], 60)
    # Act
    by_position = calc_pre_rec_auc(y, proba, labels=list(NAMES.values()))["value"]
    by_code = calc_pre_rec_auc(y + 1, proba, labels=NAMES)["value"]
    # Assert
    assert by_code == by_position
