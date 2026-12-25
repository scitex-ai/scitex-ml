#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Timestamp: "2025-10-02 18:46:00 (ywatanabe)"
# File: /home/ywatanabe/proj/scitex_repo/src/scitex/ml/plt/plot_optuna_study.py
# ----------------------------------------
from __future__ import annotations

import os
import pathlib
import urllib.parse

import scitex_io

from scitex_ml._optional import missing_optional_dependency


__FILE__ = __file__
__DIR__ = os.path.dirname(__FILE__)
# ----------------------------------------

"""
Functionalities:
  - Loads Optuna study and generates various visualizations
  - Creates optimization history, parameter importances, slice plots
  - Saves study history and visualization results

Dependencies:
  - packages:
    - optuna
    - pandas
    - scitex

IO:
  - input-files:
    - Optuna study database (.db file)
  - output-files:
    - study_history.csv
    - optimization_history.png/html
    - param_importances.png/html
    - slice.png/html
    - contour.png/html
    - parallel_coordinate.png/html
"""

"""Imports"""
import argparse

import scitex_logging as logging

logger = logging.getLogger(__name__)


def _to_storage_url(lpath: str) -> str:
    """Return the storage URL; the path of a database file becomes its SQLite URL.

    Optuna creates a SQLite file that does not exist, so a wrong path would leave
    an empty database behind. It is refused here.
    """
    url = lpath if "://" in lpath else f"sqlite:///{lpath}"
    fpath = _sqlite_file(url)
    if fpath is not None and not fpath.is_file():
        raise FileNotFoundError(f"no Optuna database at {fpath}")
    return url


def _sqlite_file(url: str) -> pathlib.Path | None:
    """Return the full path of the file behind a SQLite URL, None for a server."""
    scheme, _, rest = url.partition(":///")
    if scheme.split("+")[0] != "sqlite" or not rest:
        return None
    return pathlib.Path(rest.split("?")[0]).resolve()


def _output_folder(url: str) -> str:
    """Return the folder for the results, with a separator at its end.

    ``study.db`` gives ``study/`` next to it. A server gives ``./host/database/``,
    without user name, password and options.
    """
    fpath = _sqlite_file(url)
    if fpath is not None:
        folder = fpath.with_suffix("")
        # A database without a suffix cannot share its name with a folder
        return f"{folder if folder != fpath else str(fpath) + '_plots'}/"
    parts = urllib.parse.urlsplit(url)
    host = parts.netloc.rpartition("@")[2].replace(":", "_")
    return "./" + "/".join(p for p in (host, parts.path.strip("/")) if p) + "/"


def _link_best_trial(study, folder: str) -> None:
    """Link ``best_trial`` to the folder of the best trial, if the trials name one."""
    sdir = study.best_trial.user_attrs.get("SDIR")
    if sdir is None:
        return
    target = pathlib.Path(str(sdir).replace("RUNNING", "FINISHED")).resolve()
    link = pathlib.Path(folder) / "best_trial"
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.is_symlink():
        link.unlink()
    link.symlink_to(target)


def plot_optuna_study(lpath, value_str, sort=False):
    """
    Loads an Optuna study and saves its history and figures.

    For a SQLite file the results go into a folder next to it, named like the file.
    For a database server they go under the output folder of the calling script.
    PNG files need Google Chrome (kaleido); without it only the HTML files are saved.

    Parameters:
    - lpath (str): Path of the Optuna database file, or its storage URL.
    - value_str (str): The name to give to the optimized value.
    - sort (bool): Sort the history from the best trial to the worst.

    Returns:
    - None
    """
    try:
        import optuna
    except ImportError as exc:
        raise missing_optional_dependency(
            "scitex_ml.plt.plot_optuna_study", exc
        ) from exc

    url = _to_storage_url(lpath)
    study = optuna.load_study(study_name=None, storage=url)
    folder = _output_folder(url)

    best_trial = study.best_trial
    logger.info(f"Best trial number: {best_trial.number}")
    logger.info(f"Best trial value: {best_trial.value}")
    logger.info(f"Best trial parameters: {best_trial.params}")
    logger.info(f"Best trial user attributes: {best_trial.user_attrs}")

    # The attributes a trial carries become "user_attrs_<name>" columns
    history = study.trials_dataframe().rename(
        columns=lambda name: value_str
        if name == "value"
        else name.removeprefix("user_attrs_")
    )
    if sort:
        ascending = study.direction == optuna.study.StudyDirection.MINIMIZE
        history = history.sort_values(value_str, ascending=ascending)
    history = history.set_index("number")
    if "SDIR" in history.columns:
        history.insert(1, "SDIR", history.pop("SDIR"))
        history["SDIR"] = history["SDIR"].map(
            lambda x: str(x).replace("RUNNING", "FINISHED")
        )
    scitex_io.save(history, folder + "study_history.csv")
    logger.info(str(history))

    _link_best_trial(study, folder)

    vis = optuna.visualization
    figures = {
        "optimization_history": vis.plot_optimization_history,
        "param_importances": vis.plot_param_importances,
        "slice": vis.plot_slice,
        "contour": vis.plot_contour,
        "parallel_coordinate": vis.plot_parallel_coordinate,
    }
    can_save_png = True
    for name, plot in figures.items():
        fig = plot(study, target=lambda trial: trial.value, target_name=value_str)
        scitex_io.save(fig, f"{folder}{name}.html")
        if can_save_png:
            try:
                scitex_io.save(fig, f"{folder}{name}.png")
            except Exception as exc:
                can_save_png = False
                reason = " ".join(str(exc).split())
                logger.warning(f"Only HTML files are saved, no PNG files: {reason}")


# Keep backward compatibility
optuna_study = plot_optuna_study


"""Functions & Classes"""


def main(args):
    """
    Demonstrate Optuna study visualization.
    """
    # Example: Would require actual Optuna study database
    logger.info("This script requires an existing Optuna study database.")
    logger.info("Usage example:")
    logger.info('  lpath = "postgresql://localhost/optuna_study"')
    logger.info('  plot_optuna_study(lpath, "Validation bACC", sort=True)')

    return 0


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Visualize Optuna study results")
    parser.add_argument(
        "--lpath",
        type=str,
        default=None,
        help="Optuna database file or storage URL (e.g., postgresql://localhost/study)",
    )
    parser.add_argument(
        "--value_str",
        type=str,
        default="value",
        help="Target metric name (default: %(default)s)",
    )
    parser.add_argument(
        "--sort",
        action="store_true",
        default=False,
        help="Sort study history by target metric (default: %(default)s)",
    )
    args = parser.parse_args()
    return args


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

    if args.lpath:
        plot_optuna_study(args.lpath, args.value_str, args.sort)
        exit_status = 0
    else:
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

# EOF
