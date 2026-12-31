"""Clinical metrics require explicit class names."""

import numpy as np
import pandas as pd
import pytest

from scitex_ml.metrics import (
    LabelError,
    calc_seizure_event_prediction_metrics,
    calc_seizure_window_prediction_metrics,
)


@pytest.mark.parametrize("calculate", [
    calc_seizure_window_prediction_metrics,
    calc_seizure_event_prediction_metrics,
])
@pytest.mark.parametrize("field", ["y_true", "y_pred", "seizure_type"])
def test_rejects_numeric_seizure_labels(calculate, field):
    # Arrange
    labels = np.array(["seizure", "interictal_control"])
    inputs = dict(y_true=labels, y_pred=labels, seizure_type=labels)
    inputs[field] = np.array([1, 0])
    metadata = pd.DataFrame({
        "seizure_type": inputs.pop("seizure_type"), "seizure_id": ["s1", None]
    })
    # Act
    # Assert
    with pytest.raises(LabelError, match=field):
        calculate(**inputs, metadata=metadata)


@pytest.mark.parametrize("calculate", [
    calc_seizure_window_prediction_metrics,
    calc_seizure_event_prediction_metrics,
])
def test_valid_seizure_labels_keep_the_original_counts(calculate):
    # Arrange
    y = np.array(["seizure", "interictal_control"])
    metadata = pd.DataFrame({"seizure_type": y, "seizure_id": ["s1", None]})
    # Act
    result = calculate(y, np.array(["seizure", "seizure"]), metadata)
    # Assert
    assert (result["seizure_sensitivity"], result["n_false_positives"]) == (100, 1)
