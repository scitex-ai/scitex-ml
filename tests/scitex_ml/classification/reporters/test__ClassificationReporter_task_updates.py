"""Explicit fold replacement and task routing in classification reports."""

from contextlib import suppress

import numpy as np
import pytest

from scitex_ml.classification.reporters import ClassificationReporter
from scitex_ml.classification.reporters._mixins._storage import _remove_previous_scores
from scitex_ml.classification.reporters._MultiClassificationReporter import (
    MultipleTasksClassificationReporter,
)


def _reporter(path):
    reporter = ClassificationReporter(path, verbose=False)
    reporter._single_reporter.plotter.enabled = False
    return reporter


def test_late_task_calculation_keeps_earlier_folds(tmp_path):
    # Arrange
    reporter = _reporter(tmp_path)
    y = np.array([0, 1])
    reporter.calculate_metrics(y, y, fold=0)
    # Act
    with suppress(ValueError):
        reporter.calculate_metrics(y, 1 - y, task="later", fold=1)
    # Assert
    assert reporter.get_summary()["total_folds"] == 1


def test_late_task_save_keeps_earlier_folds(tmp_path):
    # Arrange
    reporter = _reporter(tmp_path)
    y = np.array([0, 1])
    reporter.calculate_metrics(y, y, fold=0)
    # Act
    with suppress(ValueError):
        reporter.save({}, "custom.json", task="later")
    # Assert
    assert reporter.get_summary()["total_folds"] == 1


@pytest.mark.parametrize(
    "reporter_class", [ClassificationReporter, MultipleTasksClassificationReporter]
)
def test_missing_task_cannot_replace_first_task(tmp_path, reporter_class):
    # Arrange
    reporter = reporter_class(tmp_path, tasks=["a", "b"], verbose=False)
    y = np.array([0, 1])
    reporter.reporters["a"].plotter.enabled = False
    reporter.calculate_metrics(y, y, task="a", fold=0)
    # Act
    with suppress(ValueError):
        reporter.calculate_metrics(y, 1 - y, fold=0)
    # Assert
    assert reporter.reporters["a"].fold_metrics[0]["balanced-accuracy"]["value"] == 1


def test_repeated_implicit_fold_is_rejected(tmp_path):
    # Arrange
    reporter = _reporter(tmp_path)
    y = np.array([0, 1])
    reporter.calculate_metrics(y, y)
    # Act
    with suppress(ValueError):
        reporter.calculate_metrics(y, 1 - y)
    # Assert
    assert reporter.get_summary()["metrics_summary"]["balanced-accuracy"]["values"] == [
        1
    ]


def test_rerun_keeps_one_score_and_preserves_unrelated_files(tmp_path):
    # Arrange
    reporter = _reporter(tmp_path)
    y = np.array([0, 1])
    reporter.calculate_metrics(y, y, fold=0)
    directory = tmp_path / "fold_00"
    notes = directory / "fold-00_balanced-accuracy-notes.json"
    notes.write_text("{}")
    # Act
    reporter.calculate_metrics(y, 1 - y, fold=0)
    # Assert
    assert sorted(p.name for p in directory.glob("*balanced-accuracy*.json")) == [
        "fold-00_balanced-accuracy-0.000.json",
        notes.name,
    ]


def test_rerun_replaces_predictions_and_matrix(tmp_path):
    # Arrange
    reporter = _reporter(tmp_path)
    y = np.array([0, 1])
    reporter.calculate_metrics(y, y, np.eye(2), fold=0)
    # Act
    reporter.calculate_metrics(y, 1 - y, 1 - np.eye(2), fold=0)
    matrices = list((tmp_path / "fold_00").glob("*confusion-matrix*.csv"))
    # Assert
    assert (len(matrices), len(reporter._single_reporter.all_predictions)) == (1, 1)


def test_summary_over_another_number_of_folds_is_kept(tmp_path):
    # Arrange
    names = [
        "cv-summary_mcc_mean-0.500_std-0.100_n-5.json",
        "cv-summary_mcc_mean-0.600_std-0.100_n-10.json",
        "cv-summary_mcc_mean-0.700_std-0.100_n-10.json",
    ]
    for name in names:
        (tmp_path / name).write_text("{}")
    # Act
    _remove_previous_scores(tmp_path / names[2])
    # Assert
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([names[0], names[2]])


def test_saved_reports_do_not_read_neighboring_configuration(tmp_path):
    # Arrange
    config = tmp_path / "CONFIGS"
    config.mkdir()
    config.joinpath("CONFIG.yaml").write_text("EXAMPLE_VALUE: invented-setting\n")
    output = tmp_path / "results"
    reporter = _reporter(output)
    labels = np.array([0, 1])
    reporter.calculate_metrics(labels, labels, fold=0, verbose=False)

    # Act
    summary = reporter.save_summary(verbose=False)
    reports = [summary, *output.rglob("*.org")]

    # Assert
    assert not any("invented-setting" in report.read_text() for report in reports)
