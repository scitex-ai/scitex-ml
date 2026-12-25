"""Smoke test for scitex_ml.metrics._normalize_labels.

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
    target = "scitex_ml.metrics._normalize_labels"
    # Act
    mod = importlib.import_module(target)
    # Assert
    assert mod.__name__ == target


NAMES = ["Wake", "NREM", "REM"]
CODED = {1: "Wake", 2: "NREM", 3: "REM"}


def _cells(y_true, y_pred, labels):
    """Return {(true name, predicted name): count} of the filled cells."""
    import numpy as np

    from scitex_ml.metrics import calc_conf_mat

    cm = calc_conf_mat(np.array(y_true), np.array(y_pred), labels=labels)["value"]
    return {(t, p): int(cm.loc[t, p]) for t in cm.index for p in cm.columns if cm.loc[t, p]}


@pytest.mark.parametrize(
    "y_true,y_pred,labels,expected",
    [
        # positions, class 0 absent
        ([1, 1, 2], [1, 2, 2], NAMES, {("NREM", "NREM"): 1, ("NREM", "REM"): 1, ("REM", "REM"): 1}),
        # the same as floats
        ([1.0, 1.0, 2.0], [1.0, 2.0, 2.0], NAMES, {("NREM", "NREM"): 1, ("NREM", "REM"): 1, ("REM", "REM"): 1}),
        # booleans
        ([True, True], [True, False], ["no", "yes"], {("yes", "yes"): 1, ("yes", "no"): 1}),
        # -1 and 1 for two classes, one of them absent
        ([-1, -1], [-1, -1], ["no", "yes"], {("no", "no"): 2}),
        # named codes, one absent; codes with gaps and below zero
        ([1, 1, 2], [1, 2, 2], CODED, {("Wake", "Wake"): 1, ("Wake", "NREM"): 1, ("NREM", "NREM"): 1}),
        ([0, 2], [2, 2], {0: "a", 2: "b", 5: "c"}, {("a", "b"): 1, ("b", "b"): 1}),
        ([0, 1], [0, 1], {-1: "low", 0: "mid", 1: "high"}, {("mid", "mid"): 1, ("high", "high"): 1}),
        # text labels in an order that is not alphabetical
        (["Wake", "REM"], ["REM", "REM"], NAMES, {("Wake", "REM"): 1, ("REM", "REM"): 1}),
    ],
)
def test_each_count_stands_under_the_name_of_its_class(y_true, y_pred, labels, expected):
    # Arrange
    arguments = (y_true, y_pred, labels)
    # Act
    cells = _cells(*arguments)
    # Assert
    assert cells == expected


def test_matrix_keeps_the_order_of_the_given_names():
    """The reporter writes the given names on the saved matrix in this order."""
    # Arrange
    import numpy as np

    from scitex_ml.metrics import calc_conf_mat

    y = np.array(["Wake", "REM"])
    # Act
    index = calc_conf_mat(y, y, labels=NAMES)["value"].index.tolist()
    # Assert
    assert index == NAMES


@pytest.mark.parametrize("codes", [[1, 2, 3], [1, 3], [-1, 0, 1], [0.5, 1.0], ["1", "2"]])
@pytest.mark.parametrize("function", ["calc_conf_mat", "calc_bacc", "calc_mcc", "calc_clf_report"])
def test_labels_that_do_not_fit_the_names_raise(function, codes):
    # Arrange
    import numpy as np

    from scitex_ml import metrics

    y = np.array(codes)
    # Act
    refusal = pytest.raises(metrics.LabelError, match="do not fit the classes")
    # Assert
    with refusal:
        getattr(metrics, function)(y, y, labels=NAMES)


def test_classification_report_lists_a_class_that_does_not_occur():
    # Arrange
    import numpy as np

    from scitex_ml.metrics import calc_clf_report

    y = np.array([1, 2])
    # Act
    support = calc_clf_report(y, y, labels=NAMES)["value"]["support"][NAMES].tolist()
    # Assert
    assert support == [0, 1, 1]
