#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Timestamp: "2025-10-02 (ywatanabe)"
# File: /home/ywatanabe/proj/scitex_repo/src/scitex/ml/metrics/_normalize_labels.py

"""Label normalization utility for classification metrics."""

__FILE__ = __file__

from numbers import Integral, Real
from typing import Any, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from sklearn.preprocessing import LabelEncoder

Labels = Union[Sequence, Mapping]


class LabelError(ValueError):
    """The class labels in the data do not fit the given class names."""


def _as_integer(value: Any) -> Optional[int]:
    """Return ``value`` as an integer when it is a whole number, else None."""
    if isinstance(value, (Integral, np.bool_)):
        return int(value)
    if isinstance(value, (Real, np.floating)) and float(value).is_integer():
        return int(value)
    return None


def class_codes(observed: Sequence, labels: Labels) -> Tuple[List, List]:
    """Return the code and the name of every class, in column order.

    What a label in the data means never depends on which classes occur:

    - ``labels`` is a mapping ``{code: name}``: the codes are its keys, sorted.
    - ``labels`` are names and the data are whole numbers: the numbers are
      positions in ``labels`` (0, 1, 2, ...). For two classes, -1 is read as 0.
    - otherwise the labels in the data are elements of ``labels``.

    A label outside of this raises ``LabelError``.
    """
    observed = list(observed)
    if isinstance(labels, Mapping):
        codes = sorted(labels)
        names = [labels[code] for code in codes]
    elif isinstance(labels[0], str) and all(
        _as_integer(value) is not None for value in observed
    ):
        names = list(labels)
        codes = list(range(len(names)))
        if len(names) == 2 and -1 in observed and 0 not in observed:
            codes = [-1, 1]
    else:
        codes = names = list(labels)
    unknown = [value for value in observed if value not in codes]
    if unknown:
        raise LabelError(
            f"the labels {[str(value) for value in unknown]} do not fit the classes "
            f"{[str(code) for code in codes]}. Whole numbers are positions in "
            "`labels`, starting at 0. For other codes give the name of each code, "
            'for example labels={1: "Wake", 2: "NREM", 3: "REM"}'
        )
    return codes, names


def labels_to_columns(
    y_true: np.ndarray, y_proba: np.ndarray, labels: Optional[Labels] = None
) -> Tuple[np.ndarray, List]:
    """Return the probability column of each label, and the class names.

    Without ``labels`` the columns are the sorted labels, so every class has to
    occur; otherwise nothing says which column belongs to which label.
    """
    n_columns = y_proba.shape[1] if y_proba.ndim == 2 and y_proba.shape[1] > 1 else 2
    observed = np.unique(y_true)
    if labels is None:
        if len(observed) != n_columns:
            raise ValueError(
                f"{len(observed)} classes occur, but there are {n_columns} probability "
                "columns: give `labels` with every class"
            )
        codes = names = observed.tolist()
    else:
        codes, names = class_codes(observed, labels)
        if len(codes) != n_columns:
            raise LabelError(
                f"{len(codes)} classes in `labels`, but {n_columns} probability columns"
            )
    return np.array([codes.index(value) for value in np.asarray(y_true)]), names


def normalize_labels(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: Optional[Labels] = None,
) -> Tuple[np.ndarray, np.ndarray, List, LabelEncoder]:
    """
    Normalize labels to the integers 0, 1, 2, ...

    Parameters
    ----------
    y_true : np.ndarray
        True labels (can be str or int)
    y_pred : np.ndarray
        Predicted labels (can be str or int)
    labels : sequence or mapping, optional
        The classes, or the names of the classes 0, 1, 2, ..., or a mapping
        ``{code: name}`` for other codes. See ``class_codes``.

    Returns
    -------
    y_true_norm : np.ndarray
        Normalized true labels (integers 0, 1, 2, ...)
    y_pred_norm : np.ndarray
        Normalized predicted labels (integers 0, 1, 2, ...)
    label_names : List
        List of label names in order
    encoder : LabelEncoder
        Fitted encoder for inverse transform

    Raises
    ------
    LabelError
        If a label in the data does not belong to ``labels``.
    """
    observed = np.unique(np.concatenate([y_true, y_pred]))
    encoder = LabelEncoder()
    if labels is None:
        encoder.fit(observed)
        names = list(encoder.classes_)
        return encoder.transform(y_true), encoder.transform(y_pred), names, encoder
    codes, names = class_codes(observed, labels)
    # Keep the order of ``labels``: callers put these names on the matrix.
    encoder.classes_ = np.array(codes, dtype=object)
    y_true_norm, y_pred_norm = (
        np.array([codes.index(value) for value in np.asarray(y)], dtype=int)
        for y in (y_true, y_pred)
    )
    return y_true_norm, y_pred_norm, names, encoder


# EOF
