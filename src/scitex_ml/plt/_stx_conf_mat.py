#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Timestamp: "2025-10-02 07:15:10 (ywatanabe)"
# File: /ssh:sp:/home/ywatanabe/proj/scitex_repo/src/scitex/ml/plt/stx_conf_mat.py
# ----------------------------------------
from __future__ import annotations

import scitex_io
import scitex_plt

import os

import scitex_str

__FILE__ = __file__
__DIR__ = os.path.dirname(__FILE__)
# ----------------------------------------

import argparse

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import ticker
from mpl_toolkits.axes_grid1 import make_axes_locatable
from sklearn.metrics import confusion_matrix as sklearn_confusion_matrix

# Import metric calculation from centralized location (SoC: metrics in scitex_ml.metrics)
from scitex_ml.metrics import calc_bacc_from_conf_mat

# Aliases for backward compatibility
calc_bACC_from_conf_mat = calc_bacc_from_conf_mat


def _classes_of(labels, y_true, y_pred):
    """The classes to count, in the order of ``labels``."""
    if labels is None:
        return None
    found = set(np.unique(y_true)) | set(np.unique(y_pred))
    if found <= set(labels):
        return labels
    if found <= set(range(len(labels))):  # labels are the names of 0, 1, ...
        return list(range(len(labels)))
    raise ValueError(f"labels {list(labels)} do not cover the classes {sorted(found)}")


def stx_conf_mat(
    cm=None,
    y_true=None,
    y_pred=None,
    y_pred_proba=None,
    labels=None,
    sorted_labels=None,
    pred_labels=None,
    sorted_pred_labels=None,
    true_labels=None,
    sorted_true_labels=None,
    label_rotation_xy=(15, 15),
    title="Confusion Matrix",
    colorbar=True,
    x_extend_ratio=1.0,
    y_extend_ratio=1.0,
    ax=None,
    spath=None,
):
    """
    Plot confusion matrix as a heatmap with inverted y-axis.

    Parameters
    ----------
    cm : array-like, optional
        Pre-computed confusion matrix
    y_true : array-like, optional
        True labels
    y_pred : array-like, optional
        Predicted labels
    y_pred_proba : array-like, optional
        Predicted probabilities
    labels : list, optional
        The classes in the order to draw them, or their names when y_true and
        y_pred hold the class numbers 0, 1, ...
    sorted_labels : list, optional
        Sorted list of labels
    pred_labels : list, optional
        Predicted label names
    sorted_pred_labels : list, optional
        Sorted predicted label names
    true_labels : list, optional
        True label names
    sorted_true_labels : list, optional
        Sorted true label names
    label_rotation_xy : tuple, optional
        Rotation angles for x and y labels
    title : str, optional
        Title of the plot
    colorbar : bool, optional
        Whether to include a colorbar
    x_extend_ratio : float, optional
        Ratio to extend x-axis
    y_extend_ratio : float, optional
        Ratio to extend y-axis
    spath : str, optional
        Path to save the figure

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure object containing the plot
    cm : pandas.DataFrame
        The confusion matrix as a DataFrame

    Example
    -------
    y_true = [0, 1, 2, 0, 1, 2]
    y_pred = [0, 2, 1, 0, 0, 1]
    labels = ['A', 'B', 'C']
    fig, cm = conf_mat(y_true=y_true, y_pred=y_pred, labels=labels)
    plt.show()
    """

    if (y_pred_proba is not None) and (y_pred is None):
        y_pred = y_pred_proba.argmax(axis=-1)

    assert (cm is not None) or ((y_true is not None) and (y_pred is not None))

    if cm is None:
        # Rows and columns come in the order of the classes, also for a class
        # that does not occur in y_true or y_pred
        cm = sklearn_confusion_matrix(
            y_true, y_pred, labels=_classes_of(labels, y_true, y_pred)
        )

    bacc = calc_bACC_from_conf_mat(cm)

    title = f"{title} (bACC = {bacc:.3f})"

    cm = pd.DataFrame(data=cm).copy()

    labels_to_latex = lambda labels: (
        [scitex_str.to_latex_style(label) for label in labels]
        if labels is not None
        else None
    )
    pred_labels = labels_to_latex(pred_labels)
    true_labels = labels_to_latex(true_labels)
    labels = labels_to_latex(labels)
    sorted_labels = labels_to_latex(sorted_labels)

    if pred_labels is not None:
        cm.columns = pred_labels
    elif labels is not None:
        cm.columns = labels

    if true_labels is not None:
        cm.index = true_labels
    elif labels is not None:
        cm.index = labels

    if sorted_labels is not None:
        assert set(sorted_labels) == set(labels)
        cm = cm.reindex(index=sorted_labels, columns=sorted_labels)

    # Use scitex_plt.subplots() for CSV export functionality
    # The AxisWrapper provides export_as_csv method for automatic data export
    import matplotlib.pyplot as mpl_plt

    if ax is None:
        fig, ax = scitex_plt.subplots()
    else:
        fig = ax.get_figure()
    res = sns.heatmap(
        cm,
        annot=True,
        annot_kws={"size": mpl_plt.rcParams["font.size"]},
        fmt=".0f",
        cmap="Blues",
        cbar=False,
        vmin=0,
    )

    for text in ax.texts:
        text.set_text("{:,d}".format(int(text.get_text())))

    res.invert_yaxis()

    for _, spine in res.spines.items():
        spine.set_visible(False)

    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(title)

    if (x_extend_ratio, y_extend_ratio) != (1.0, 1.0):
        box = ax.get_position()
        width, height = box.width * x_extend_ratio, box.height * y_extend_ratio
        ax.set_position(
            [
                box.x0 + (box.width - width) / 2,
                box.y0 + (box.height - height) / 2,
                width,
                height,
            ]
        )
    if cm.shape[0] == cm.shape[1]:
        ax.set_box_aspect(1)
        ax.set_xticklabels(
            ax.get_xticklabels(),
            rotation=label_rotation_xy[0],
            fontdict={"verticalalignment": "top"},
        )
        ax.set_yticklabels(
            ax.get_yticklabels(),
            rotation=label_rotation_xy[1],
            fontdict={"horizontalalignment": "right"},
        )

    if colorbar:
        # The plain matplotlib axes, also when `ax` is a wrapper around them
        ax_mpl = ax.xaxis.axes

        divider = make_axes_locatable(ax_mpl)
        cax = divider.append_axes("right", size="5%", pad=0.15)

        vmax = np.array(cm).max().astype(int)
        norm = matplotlib.colors.Normalize(vmin=0, vmax=vmax)
        cbar = ax_mpl.figure.colorbar(
            matplotlib.cm.ScalarMappable(norm=norm, cmap="Blues"),
            cax=cax,
        )
        cbar.locator = ticker.MaxNLocator(nbins=4)
        cbar.update_ticks()
        cbar.outline.set_edgecolor("white")

    if spath is not None:
        from pathlib import Path

        # Resolve to absolute path to prevent _out directory creation
        spath_abs = Path(spath).resolve() if isinstance(spath, (str, Path)) else spath
        scitex_io.save(fig, str(spath_abs), use_caller_path=False)

    return fig, cm


# Backward compatibility alias
conf_mat = stx_conf_mat


# Metric calculation functions have been moved to scitex_ml.metrics
# They are imported above for use in this module
# This maintains SoC: plotting in scitex_ml.plt, metrics in scitex_ml.metrics


def main(args):
    """Demo confusion matrix plotting with Iris dataset."""
    import sklearn
    from sklearn import datasets, svm
    from sklearn.model_selection import train_test_split

    iris = datasets.load_iris()
    X = iris.data
    y = iris.target
    class_names = iris.target_names

    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)

    classifier = svm.SVC(kernel="linear", C=0.01, random_state=42).fit(X_train, y_train)

    y_pred = classifier.predict(X_test)
    cm_data = sklearn.metrics.confusion_matrix(y_test, y_pred)
    cm_data **= 3

    fig, cm_result = conf_mat(
        cm=cm_data,
        pred_labels=["A", "B", "C"],
        true_labels=["a", "b", "c"],
        label_rotation_xy=(60, 60),
        x_extend_ratio=1.0,
        colorbar=True,
    )

    scitex_io.save(fig, "plot_conf_mat_demo.jpg")
    return 0


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    import argparse

    parser = argparse.ArgumentParser(description="Demo confusion matrix plotting")
    return parser.parse_args()


def run_main() -> None:
    """Initialize scitex framework, run main function, and cleanup."""
    global CONFIG, CC, sys, plt, rng

    import sys

    import matplotlib.pyplot as plt
    import scitex as stx

    args = parse_args()

    CONFIG, sys.stdout, sys.stderr, plt, CC, rng = stx.session.start(
        sys,
        plt,
        args=args,
        file=__FILE__,
        sdir_suffix=None,
        verbose=False,
        agg=True,
    )

    exit_status = main(args)

    stx.session.close(
        CONFIG,
        verbose=False,
        notify=False,
        message="",
        exit_status=exit_status,
    )


if __name__ == "__main__":
    run_main()
