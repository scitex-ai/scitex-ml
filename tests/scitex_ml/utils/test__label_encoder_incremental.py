"""Codes stored before an incremental fit still refer to the same labels."""

import numpy as np
import pytest

from scitex_ml.utils._label_encoder import LabelEncoder


@pytest.mark.parametrize("method", ["fit", "fit_transform"])
def test_old_codes_still_decode(method):
    # Arrange
    encoder = LabelEncoder().fit(["banana", "cherry"])
    codes = encoder.transform(["banana", "cherry"])
    # Act
    getattr(encoder, method)(["apple"])
    # Assert
    assert encoder.inverse_transform(codes).tolist() == ["banana", "cherry"]


def test_new_integer_class_is_appended():
    # Arrange
    encoder = LabelEncoder().fit([10, 20])
    # Act
    encoder.fit([5, 20])
    # Assert
    assert encoder.transform([5, 10, 20]).tolist() == [2, 0, 1]


def test_integer_labels_round_trip_as_integers():
    # Arrange
    encoder = LabelEncoder().fit([10, 20])
    # Act
    labels = encoder.inverse_transform([0, 1])
    # Assert
    assert np.issubdtype(labels.dtype, np.integer)


def test_text_batch_does_not_convert_earlier_numbers_to_text():
    # Arrange
    encoder = LabelEncoder().fit([10, 20])
    # Act
    encoder.fit(["other"])
    # Assert
    assert encoder.inverse_transform([0, 1, 2]).tolist() == [10, 20, "other"]
