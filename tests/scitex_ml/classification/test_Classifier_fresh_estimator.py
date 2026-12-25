#!/usr/bin/env python3
"""Each call of ``Classifier()`` hands out its own estimator object."""

from scitex_ml.classification.Classifier import Classifier


def test_two_calls_give_two_estimator_objects():
    # Arrange
    server = Classifier()

    # Act
    first = server("LogisticRegression")
    second = server("LogisticRegression")

    # Assert
    assert first is not second


def test_second_fit_leaves_first_model_untouched():
    # Arrange
    import numpy as np

    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(-2, 1, (40, 2)), rng.normal(2, 1, (40, 2))])
    y = np.array([0] * 40 + [1] * 40)
    server = Classifier()
    first = server("LogisticRegression").fit(X, y)

    # Act
    server("LogisticRegression").fit(X, 1 - y)

    # Assert
    assert first.score(X, y) > 0.9


def test_pipelines_have_independent_steps():
    # Arrange
    from sklearn.preprocessing import StandardScaler

    server = Classifier()
    scaler = StandardScaler()

    # Act
    first = server("LogisticRegression", scaler)
    second = server("LogisticRegression", scaler)

    # Assert
    assert all(a is not b for a, b in zip(first, second))
