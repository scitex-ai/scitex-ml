#!/usr/bin/env python3

"""
Mixin classes for SingleTaskClassificationReporter.

Each mixin provides a specific set of methods for the reporter class.
"""

from ._constants import (
    FILENAME_PATTERNS,
    FOLD_DIR_PREFIX_PATTERN,
    FOLD_FILE_PREFIX_PATTERN,
)
from ._cv_summary import CVSummaryMixin
from ._feature_importance import FeatureImportanceMixin
from ._metrics import MetricsMixin
from ._plotting import PlottingMixin
from ._reports import ReportsMixin
from ._storage import StorageMixin

__all__ = [
    "FILENAME_PATTERNS",
    "FOLD_DIR_PREFIX_PATTERN",
    "FOLD_FILE_PREFIX_PATTERN",
    "MetricsMixin",
    "StorageMixin",
    "PlottingMixin",
    "FeatureImportanceMixin",
    "CVSummaryMixin",
    "ReportsMixin",
]


# EOF
