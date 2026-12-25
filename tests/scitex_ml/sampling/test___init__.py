"""scitex_ml.sampling offers undersample() itself, not only its module."""

import numpy as np
import pytest

pytest.importorskip("imblearn")


def test_undersample_is_callable_from_the_package():
    # Arrange
    import scitex_ml

    X, y = np.arange(20.0).reshape(10, 2), np.array([0] * 7 + [1] * 3)
    # Act
    _, y_balanced = scitex_ml.sampling.undersample(X, y)
    # Assert
    assert np.bincount(y_balanced).tolist() == [3, 3]


def test_undersample_module_path_still_works():
    # Arrange
    import scitex_ml.sampling
    # Act
    from scitex_ml.sampling.undersample import undersample
    # Assert
    assert undersample is scitex_ml.sampling.undersample
