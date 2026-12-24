"""Smoke test for scitex_ml.plt._stx_conf_mat.

The test imports the target module and asserts the returned module
matches its dotted name. Renames, broken peer deps, or missing
optional deps all surface here as red, not as a silent skip.

If a module legitimately requires an optional dep, that dep should
be lazy-imported inside the function bodies — not at module top.
"""

import importlib

import matplotlib.pyplot as plt
import pytest

from scitex_ml.plt import stx_conf_mat


def test_module_imports_under_expected_dotted_name():
    """Imported module's `__name__` matches the dotted target."""
    # Arrange
    target = "scitex_ml.plt._stx_conf_mat"
    # Act
    mod = importlib.import_module(target)
    # Assert
    assert mod.__name__ == target


@pytest.mark.parametrize(
    "y_true, y_pred, labels, expected",
    [
        # class 0 does not occur: its row and column stay, with zeros
        ([1, 1, 2, 2], [1, 2, 2, 2], [0, 1, 2], [[0, 0, 0], [0, 1, 1], [0, 0, 2]]),
        # an order that is not the sorted one
        (["b", "b", "a"], ["b", "a", "a"], ["b", "a"], [[1, 1], [0, 1]]),
        # names of the class numbers
        ([0, 1, 1], [0, 1, 0], ["Neg", "Pos"], [[1, 0], [1, 1]]),
    ],
)
def test_every_count_stands_at_its_own_class(y_true, y_pred, labels, expected):
    # Arrange
    # Act
    _, cm = stx_conf_mat(y_true=y_true, y_pred=y_pred, labels=labels)
    plt.close("all")
    # Assert
    assert cm.values.tolist() == expected


def test_labels_that_do_not_fit_the_classes_are_refused():
    # Arrange
    # Act
    # Assert
    with pytest.raises(ValueError, match="do not cover"):
        stx_conf_mat(y_true=["a", "b"], y_pred=["a", "a"], labels=["a", "c"])


def test_figure_is_saved(tmp_path):
    # Arrange
    path = tmp_path / "cm.png"
    # Act
    stx_conf_mat(y_true=[0, 1], y_pred=[0, 1], spath=path)
    plt.close("all")
    # Assert
    assert path.stat().st_size > 0
