"""Legends moved out of the panels into figures of their own."""

import matplotlib.pyplot as plt
import numpy as np


def detach_legends(axes):
    """Take the legend off every panel and draw it in a separate figure.

    Parameters
    ----------
    axes : one axes or an array of axes

    Returns
    -------
    list of matplotlib.figure.Figure
        One figure per panel that has something to explain.
    """
    figures = []
    for ax in np.atleast_1d(axes).flat:
        legend = ax.get_legend()
        if legend is None:
            handles, labels = ax.get_legend_handles_labels()
        else:
            handles = legend.legend_handles
            labels = [text.get_text() for text in legend.get_texts()]
            legend.remove()
        if handles:
            figure = plt.figure(figsize=(3, 2))
            figure.legend(handles=handles, labels=labels, loc="center")
            figures.append(figure)
    return figures
