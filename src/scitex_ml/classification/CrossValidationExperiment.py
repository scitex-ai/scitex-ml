#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Timestamp: "2025-09-22 00:54:37 (ywatanabe)"
# File: /ssh:sp:/home/ywatanabe/proj/scitex_repo/src/scitex/ml/classification/cross_validation.py
# ----------------------------------------
from __future__ import annotations

import os

__FILE__ = __file__
__DIR__ = os.path.dirname(__FILE__)
# ----------------------------------------

"""
Cross-validation helper for streamlined machine learning experiments.

Provides a high-level interface for running cross-validation with
automatic metric tracking, validation, and report generation.
"""

import math
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

import numpy as np
import pandas as pd
import scitex_logging as slogging
from sklearn.model_selection import BaseCrossValidator, StratifiedKFold

from .reporters import ClassificationReporter

logger = slogging.getLogger(__name__)


class CrossValidationExperiment:
    """
    Streamlined cross-validation experiment runner.

    This class handles:
    - Cross-validation splitting
    - Model training and evaluation
    - Automatic metric calculation
    - Hyperparameter tracking
    - Progress monitoring
    - Report generation

    Parameters
    ----------
    name : str
        Experiment name
    model_fn : Callable
        Function that returns a model instance
    cv : BaseCrossValidator, optional
        Cross-validation splitter (default: 5-fold stratified)
    output_dir : Union[str, Path], optional
        Output directory for results
    metrics : List[str], optional
        List of metrics to calculate
    save_models : bool
        Whether to save trained models
    verbose : bool
        Whether to print progress
    """

    def __init__(
        self,
        name: str,
        model_fn: Callable,
        cv: Optional[BaseCrossValidator] = None,
        output_dir: Optional[Union[str, Path]] = None,
        metrics: Optional[List[str]] = None,
        save_models: bool = True,
        verbose: bool = True,
    ):
        self.name = name
        self.model_fn = model_fn
        self.cv = cv or StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        self.save_models = save_models
        self.verbose = verbose

        # Initialize reporter
        self.reporter = ClassificationReporter(
            output_dir=output_dir, required_metrics=metrics, verbose=verbose
        )

        # Track experiment metadata
        self.metadata = {
            "name": name,
            "start_time": None,
            "end_time": None,
            "n_folds": (
                self.cv.get_n_splits() if hasattr(self.cv, "get_n_splits") else None
            ),
            "hyperparameters": {},
            "dataset_info": {},
        }

        # Results storage
        self.fold_times = []
        self.models = []
        self.fold_metrics: List[Dict[str, Any]] = []
        self._missing_matrices = set()

    def set_hyperparameters(self, **kwargs) -> None:
        """
        Set hyperparameters for tracking.

        Parameters
        ----------
        **kwargs
            Hyperparameter key-value pairs
        """
        self.metadata["hyperparameters"] = kwargs

        # Save hyperparameters
        self.reporter.save(kwargs, "experiment/hyperparameters.json")

    def describe_dataset(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: Optional[List[str]] = None,
        class_names: Optional[List[str]] = None,
    ) -> None:
        """
        Record dataset information.

        Parameters
        ----------
        X : np.ndarray
            Features
        y : np.ndarray
            Labels
        feature_names : List[str], optional
            Feature names
        class_names : List[str], optional
            Class names
        """
        self.metadata["dataset_info"] = {
            "n_samples": X.shape[0],
            "n_features": X.shape[1],
            "n_classes": len(np.unique(y)),
            "class_distribution": pd.Series(y).value_counts().to_dict(),
            "feature_names": feature_names,
            "class_names": class_names,
        }

        # Save dataset info
        self.reporter.save(
            self.metadata["dataset_info"], "experiment/dataset_info.json"
        )

    def run(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: Optional[List[str]] = None,
        class_names: Optional[List[str]] = None,
        calculate_curves: bool = True,
    ) -> Dict[str, Any]:
        """
        Run complete cross-validation experiment.

        Parameters
        ----------
        X : np.ndarray
            Features
        y : np.ndarray
            Labels
        feature_names : List[str], optional
            Feature names
        class_names : List[str], optional
            Class names
        calculate_curves : bool
            Whether to draw the plots of each fold and of the summary.
            The AUC values are calculated either way.

        Returns
        -------
        Dict[str, Any]
            ``paths`` (``output_dir``, ``summary``), ``fold_metrics`` (one dict of
            numbers per fold), ``metadata``, ``timing`` and ``models``
        """
        # A second run starts anew instead of adding to the first one
        self.fold_times, self.models, self.fold_metrics = [], [], []
        reporter = self.reporter._single_reporter
        self._missing_matrices.clear()
        reporter.fold_metrics.clear()
        reporter.all_predictions.clear()
        reporter.plotter.enabled &= calculate_curves

        # Record start time
        self.metadata["start_time"] = datetime.now()
        start_time = time.time()

        # Describe dataset
        self.describe_dataset(X, y, feature_names, class_names)

        if self.verbose:
            logger.info("\n" + "=" * 70)
            logger.info(f"CROSS-VALIDATION EXPERIMENT: {self.name}")
            logger.info("=" * 70)
            logger.info(
                f"Dataset: {X.shape[0]} samples, {X.shape[1]} features, {len(np.unique(y))} classes"
            )
            logger.info(f"CV Strategy: {self.cv}")
            logger.info(f"Model: {self.model_fn().__class__.__name__}")
            logger.info("=" * 70 + "\n")

        # Run cross-validation
        for fold, (train_idx, test_idx) in enumerate(self.cv.split(X, y)):
            fold_start = time.time()

            if self.verbose:
                logger.info(f"\n--- Fold {fold + 1}/{self.cv.get_n_splits()} ---")

            # Split data
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            # Train model
            model = self.model_fn()

            if self.verbose:
                logger.info(f"Training {model.__class__.__name__}...")

            model.fit(X_train, y_train)

            # Get predictions
            y_pred = model.predict(X_test)

            # Get probabilities if available
            y_proba = None
            if hasattr(model, "predict_proba"):
                y_proba = model.predict_proba(X_test)
            elif hasattr(model, "decision_function"):
                # For SVM and other models with decision function
                decision = model.decision_function(X_test)
                if len(decision.shape) == 1:
                    # Binary classification
                    y_proba = np.vstack([1 - decision, decision]).T
                else:
                    # Multi-class - use softmax approximation
                    y_proba = self._softmax(decision)

            # Calculate all metrics
            calculated = self.reporter.calculate_metrics(
                y_true=y_test,
                y_pred=y_pred,
                y_proba=y_proba,
                labels=class_names,
                fold=fold,
                verbose=self.verbose,
            )
            metrics = {"fold": fold, **self._scalar_metrics(calculated)}
            if calculated.get("confusion_matrix", {}).get("value") is None:
                self._missing_matrices.add(fold)
            self.fold_metrics.append(metrics)

            # Save model if requested
            if self.save_models:
                model_path = f"models/fold_{fold:02d}_model.pkl"
                self.reporter.save(model, model_path)
                self.models.append(model)

            # Track timing
            fold_time = time.time() - fold_start
            self.fold_times.append(fold_time)

            if self.verbose:
                logger.info(f"  Fold {fold} completed in {fold_time:.2f}s")
                logger.info(
                    f"  BA: {metrics['balanced_accuracy']:.3f}, "
                    f"MCC: {metrics['mcc']:.3f}"
                )
                if "roc_auc" in metrics:
                    logger.info(
                        f"  ROC: {metrics['roc_auc']:.3f}, "
                        f"PR: {metrics['pr_auc']:.3f}"
                    )

        # Record end time
        self.metadata["end_time"] = datetime.now()
        total_time = time.time() - start_time

        # Save timing information
        timing_info = {
            "total_time": total_time,
            "mean_fold_time": np.mean(self.fold_times),
            "fold_times": self.fold_times,
        }
        self.reporter.save(timing_info, "experiment/timing.json")

        if self.verbose:
            logger.info(f"\n{'=' * 70}")
            logger.info(f"Experiment completed in {total_time:.2f}s")
            logger.info(f"Mean fold time: {np.mean(self.fold_times):.2f}s")
            logger.info(f"{'=' * 70}\n")

        # Generate final reports
        result_paths = {
            "output_dir": self.reporter.output_dir,
            "summary": self.reporter.save_summary(verbose=self.verbose),
        }

        # Return results
        return {
            "paths": result_paths,
            "metadata": self.metadata,
            "timing": timing_info,
            "fold_metrics": self.fold_metrics,
            "models": self.models if self.save_models else None,
        }

    @staticmethod
    def _scalar_metrics(calculated: Dict[str, Any]) -> Dict[str, float]:
        """Pick the single numbers out of what the reporter calculated."""
        scalars = {}
        for name in ("balanced-accuracy", "mcc", "roc-auc", "pr-auc"):
            if name in calculated:
                value = calculated[name]
                value = value["value"] if isinstance(value, dict) else value
                scalars[name.replace("-", "_")] = value
        return scalars

    def _softmax(self, x: np.ndarray) -> np.ndarray:
        """Apply softmax to decision values."""
        exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=1, keepdims=True)

    def get_summary(self) -> pd.DataFrame:
        """Get the metrics as a table with one row per fold."""
        return pd.DataFrame(self.fold_metrics).set_index("fold")

    def get_validation_report(self) -> Dict[str, Any]:
        """Say for every fold which metrics could not be calculated.

        Returns
        -------
        Dict[str, Any]
            ``complete`` (bool), ``n_folds`` and ``missing`` ({fold: [names]})
        """
        expected = ("balanced_accuracy", "mcc", "roc_auc", "pr_auc")
        missing = {}
        for metrics in self.fold_metrics:
            fold = metrics["fold"]
            names = [
                name for name in expected
                if metrics.get(name) is None or not math.isfinite(metrics[name])
            ]
            if fold in self._missing_matrices:
                names.append("confusion_matrix")
            if names:
                missing[fold] = names
        return {
            "complete": bool(self.fold_metrics) and not missing,
            "n_folds": len(self.fold_metrics),
            "missing": missing,
        }


def quick_experiment(
    X: np.ndarray,
    y: np.ndarray,
    model,
    name: str = "quick_experiment",
    n_folds: int = 5,
    **kwargs,
) -> Dict[str, Any]:
    """
    Run a quick cross-validation experiment.

    This is a convenience function for rapid experimentation.

    Parameters
    ----------
    X : np.ndarray
        Features
    y : np.ndarray
        Labels
    model : sklearn estimator or callable
        Model instance or function that returns model
    name : str
        Experiment name
    n_folds : int
        Number of CV folds
    **kwargs
        Additional arguments for CrossValidationExperiment

    Returns
    -------
    Dict[str, Any]
        Experiment results

    Examples
    --------
    >>> from sklearn.svm import SVC
    >>> results = quick_experiment(X, y, SVC(), name="svm_test")
    >>> logger.info(f"Report saved to: {results['paths']['summary']}")
    """
    # Create model function if needed
    if callable(model) and not hasattr(model, "fit"):
        model_fn = model
    else:
        model_fn = lambda: model.__class__(**model.get_params())

    # Set up cross-validation
    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)

    # Create experiment
    experiment = CrossValidationExperiment(
        name=name, model_fn=model_fn, cv=cv, **kwargs
    )

    # Track hyperparameters if available
    if hasattr(model, "get_params"):
        experiment.set_hyperparameters(**model.get_params())

    # Run experiment
    results = experiment.run(X, y)

    return results


# EOF
