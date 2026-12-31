#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Calculate balanced accuracy from confusion matrix."""

__FILE__ = __file__

import numpy as np


def calc_bacc_from_conf_mat(cm: np.ndarray) -> float:
    """
    Calculate balanced accuracy from confusion matrix.

    Parameters
    ----------
    cm : np.ndarray
        Confusion matrix

    Returns
    -------
    float
        Balanced accuracy
    """
    try:
        per_class = np.diag(cm) / np.sum(cm, axis=1)
        return float(np.nanmean(per_class))
    except:
        return np.nan


# Convenience aliases
bACC_from_conf_mat = calc_bacc_from_conf_mat
balanced_accuracy_from_conf_mat = calc_bacc_from_conf_mat

# EOF
