#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Time-stamp: "2024-11-07 18:53:03 (ywatanabe)"
# File: ./scitex_repo/src/scitex/ai/loss/_L1L2Losses.py

from itertools import chain

from scitex_ml._optional import missing_optional_dependency

try:
    import torch
except ImportError as _exc:
    raise missing_optional_dependency("scitex_ml.loss", _exc) from _exc


def _sum_penalties(model, penalty):
    parameters = iter(model.parameters())
    first = next(parameters, None)
    if first is None:
        return torch.zeros(())

    total = torch.zeros((), device=first.device)
    for parameter in chain((first,), parameters):
        total += penalty(parameter)
    return total


def l1(model, lambda_l1=1.0):
    """Sum of the absolute parameter values, times ``lambda_l1``."""
    return lambda_l1 * _sum_penalties(model, lambda parameter: parameter.abs().sum())


def l2(model, lambda_l2=1.0):
    """Sum of the L2 norms (not squared) of the parameters, times ``lambda_l2``."""
    return lambda_l2 * _sum_penalties(model, torch.norm)


def elastic(model, alpha=1.0, l1_ratio=0.5):
    assert 0 <= l1_ratio <= 1

    L1 = l1(model)
    L2 = l2(model)

    return alpha * (l1_ratio * L1 + (1 - l1_ratio) * L2)


# EOF
