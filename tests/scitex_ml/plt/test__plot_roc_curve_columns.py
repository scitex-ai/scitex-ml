"""Curve scores follow the supplied probability column order."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from scitex_ml.plt._plot_pre_rec_curve import plot_pre_rec_curve
from scitex_ml.plt._plot_roc_curve import plot_roc_curve


@pytest.mark.parametrize("labels", [[1, 0], [-1, 1]])
@pytest.mark.parametrize("plot, key", [
    (plot_roc_curve, "roc_auc"),
    (plot_pre_rec_curve, "pre_rec_auc"),
])
def test_perfect_curves_with_integer_labels(plot, key, labels):
    # Arrange
    y = np.array(labels * 3)
    probabilities = np.tile(np.eye(2), (3, 1))
    fig, ax = plt.subplots()
    # Act
    try:
        _, scores = plot(y, probabilities, labels, ax=ax)
    finally:
        plt.close(fig)
    # Assert
    assert scores[key]["micro"] == 1.0
