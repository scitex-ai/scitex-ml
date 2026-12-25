"""Smoke test for scitex_ml.metrics._normalize_labels.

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
    target = "scitex_ml.metrics._normalize_labels"
    # Act
    mod = importlib.import_module(target)
    # Assert
    assert mod.__name__ == target


def test_integer_data_with_an_absent_class_keeps_each_name_on_its_class():
    """Integer codes are positions in ``labels``, also when one does not occur."""
    # Arrange
    import numpy as np

    from scitex_ml.metrics import calc_conf_mat

    y = np.array([1, 1, 2, 2, 2])
    # Act
    cm = calc_conf_mat(y, y, labels=["Wake", "NREM", "REM"])["value"]
    # Assert
    assert np.diag(cm.to_numpy()).tolist() == [0, 2, 3]


def test_integer_codes_that_cannot_be_matched_to_the_names_are_refused():
    """Codes 1 and 3 with three names: nothing says which class is missing."""
    # Arrange
    import numpy as np
    import pytest

    from scitex_ml.metrics._normalize_labels import normalize_labels

    y = np.array([1, 1, 3, 3])
    # Act / Assert
    with pytest.raises(ValueError, match="cannot be matched"):
        normalize_labels(y, y, labels=["Wake", "NREM", "REM"])


def test_integer_codes_from_one_keep_the_sorted_order_when_each_class_occurs():
    """Codes 1..3 with three names stay as before: the first code is the first name."""
    # Arrange
    import numpy as np

    from scitex_ml.metrics import calc_conf_mat

    y = np.array([1, 2, 2, 3, 3, 3])
    # Act
    cm = calc_conf_mat(y, y, labels=["Wake", "NREM", "REM"])["value"]
    # Assert
    assert np.diag(cm.to_numpy()).tolist() == [1, 2, 3]
