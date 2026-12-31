"""Check feature names against the original columns."""

import numpy as np
import pytest
from sklearn.tree import DecisionTreeClassifier

from scitex_ml.feature_selection import (
    extract_feature_importance,
    select_features_univariate,
)
from scitex_ml.metrics import calc_permutation_importance


def test_empty_training_column_preserves_original_feature_index():
    # Arrange
    y = np.repeat([0, 1], 4)
    noise = np.tile(np.arange(4), 2)
    X = np.column_stack([np.full(8, np.nan), noise, noise + 10 * y])
    # Act
    _, _, indices, names, _ = select_features_univariate(
        X, y, X.copy(), ["empty", "noise", "SIGNAL"], k=1
    )
    # Assert
    assert (indices, names) == ([2], ["SIGNAL"])


@pytest.mark.parametrize("names", [["a", "b"], ["a", "b", "c", "d"]])
def test_tree_importance_requires_one_name_per_column(names):
    # Arrange
    X = np.arange(30).reshape(10, 3)
    y = X[:, 2] > 12
    tree = DecisionTreeClassifier(random_state=0).fit(X, y)
    # Act
    # Assert
    with pytest.raises(ValueError, match="feature names"):
        extract_feature_importance(tree, names)


@pytest.mark.parametrize("names", [["a", "b"], ["a", "b", "c", "d"]])
def test_permutation_importance_requires_one_name_per_column(names):
    # Arrange
    X = np.arange(30).reshape(10, 3)
    y = X[:, 2] > 12
    tree = DecisionTreeClassifier(random_state=0).fit(X, y)
    # Act
    # Assert
    with pytest.raises(ValueError, match="feature names"):
        calc_permutation_importance(tree, X, y, names, n_repeats=1)
