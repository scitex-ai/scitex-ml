#!/usr/bin/env python3
"""Class names stay on their class when another class does not occur."""

import numpy as np

from scitex_ml.metrics import calc_conf_mat


def test_absent_first_class_leaves_the_second_name_on_its_rows():
    # Arrange
    y = np.array([1, 1, 2, 2, 2])

    # Act
    matrix = calc_conf_mat(y, y, labels=["Wake", "NREM", "REM"])["value"]

    # Assert
    assert matrix.loc["NREM", "NREM"] == 2


def test_absent_first_class_leaves_the_third_name_on_its_rows():
    # Arrange
    y = np.array([1, 1, 2, 2, 2])

    # Act
    matrix = calc_conf_mat(y, y, labels=["Wake", "NREM", "REM"])["value"]

    # Assert
    assert matrix.loc["REM", "REM"] == 3


def test_absent_first_class_has_an_empty_row():
    # Arrange
    y = np.array([1, 1, 2, 2, 2])

    # Act
    matrix = calc_conf_mat(y, y, labels=["Wake", "NREM", "REM"])["value"]

    # Assert
    assert matrix.loc["Wake"].sum() == 0
