#!/usr/bin/env python3
"""PR-AUC of a perfect classifier is 1.0 whatever number the classes start at."""

import numpy as np

from scitex_ml.metrics import calc_pre_rec_auc


def _perfect_probabilities(y_true, classes):
    columns = {label: position for position, label in enumerate(classes)}
    y_proba = np.zeros((len(y_true), len(classes)))
    for row, label in enumerate(y_true):
        y_proba[row, columns[label]] = 1.0
    return y_proba


def test_two_classes_starting_at_one_give_a_perfect_pr_auc():
    # Arrange
    y_true = np.array([1, 1, 1, 2, 2, 1, 2, 1])
    y_proba = _perfect_probabilities(y_true, [1, 2])

    # Act
    result = calc_pre_rec_auc(y_true, y_proba)

    # Assert
    assert result["value"] == 1.0


def test_three_classes_starting_at_one_give_a_perfect_pr_auc():
    # Arrange
    y_true = np.array([1, 2, 3, 1, 2, 3, 1, 1, 2])
    y_proba = _perfect_probabilities(y_true, [1, 2, 3])

    # Act
    result = calc_pre_rec_auc(y_true, y_proba)

    # Assert
    assert result["value"] == 1.0


def test_integer_labels_in_another_order_follow_the_columns():
    # Arrange
    y_true = np.array([1, 0, 0, 1, 1, 0, 0])
    y_proba = _perfect_probabilities(y_true, [1, 0])

    # Act
    result = calc_pre_rec_auc(y_true, y_proba, labels=[1, 0])

    # Assert
    assert result["value"] == 1.0
