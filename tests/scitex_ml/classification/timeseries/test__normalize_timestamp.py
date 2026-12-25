"""Smoke test for scitex_ml.classification.timeseries._normalize_timestamp.

The test imports the target module and asserts the returned module
matches its dotted name. Renames, broken peer deps, or missing
optional deps all surface here as red, not as a silent skip.

If a module legitimately requires an optional dep, that dep should
be lazy-imported inside the function bodies — not at module top.
"""

import importlib

import pytest

from scitex_ml.classification.timeseries._normalize_timestamp import (
    normalize_timestamp,
)


def test_module_imports_under_expected_dotted_name():
    """Imported module's `__name__` matches the dotted target."""
    # Arrange
    target = "scitex_ml.classification.timeseries._normalize_timestamp"
    # Act
    mod = importlib.import_module(target)
    # Assert
    assert mod.__name__ == target


@pytest.mark.parametrize(
    "text, expected",
    [
        ("2010-06-18T10:15:00.123+09:00", "2010-06-18 01:15:00.123000"),
        ("2010-06-18T10:15:00.123456789+09:00", "2010-06-18 01:15:00.123456"),
        ("2010-06-18T10:15:00+09:00", "2010-06-18 01:15:00.000000"),
        ("2010-06-18 10:15:00.5 -0500", "2010-06-18 15:15:00.500000"),
        ("2010-06-18T10:15:00.123Z", "2010-06-18 10:15:00.123000"),
        ("2010-06-18 10:15:00 UTC", "2010-06-18 10:15:00.000000"),
        ("2010-06-18 01:15:00.123456 PM", "2010-06-18 13:15:00.123456"),
        ("2010-06-18 12:15:00 AM", "2010-06-18 00:15:00.000000"),
        ("2010-06-18 10:15:03.123456789", "2010-06-18 10:15:03.123456"),
        ("10/06/2010, 07:40:34", "2010-06-10 07:40:34.000000"),
        ("18-06-2010 10:15:00", "2010-06-18 10:15:00.000000"),
        ("2010-06-18", "2010-06-18 00:00:00.000000"),
        ("2010/06/18", "2010-06-18 00:00:00.000000"),
    ],
)
def test_string_is_read_with_its_zone_and_half_of_the_day(text, expected):
    # Arrange
    # Act
    normalized = normalize_timestamp(text)
    # Assert
    assert normalized == expected


def test_text_behind_the_fraction_is_refused():
    # Arrange
    text = "2010-06-18 10:15:00.123456 somewhere"
    # Act
    # Assert
    with pytest.raises(ValueError, match="Could not parse"):
        normalize_timestamp(text)
