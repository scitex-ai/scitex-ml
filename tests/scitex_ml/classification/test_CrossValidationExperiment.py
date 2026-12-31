"""Smoke test for scitex_ml.classification.CrossValidationExperiment.

The test imports the target module and asserts the returned module
matches its dotted name. Renames, broken peer deps, or missing
optional deps all surface here as red, not as a silent skip.

If a module legitimately requires an optional dep, that dep should
be lazy-imported inside the function bodies — not at module top.
"""

import importlib
import json

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC


def test_module_imports_under_expected_dotted_name():
    """Imported module's `__name__` matches the dotted target."""
    # Arrange
    target = "scitex_ml.classification.CrossValidationExperiment"
    # Act
    mod = importlib.import_module(target)
    # Assert
    assert mod.__name__ == target


@pytest.fixture(scope="module")
def data():
    return make_classification(n_samples=90, n_features=5, random_state=0)


@pytest.fixture(scope="module")
def finished(data, tmp_path_factory):
    """A finished three-fold experiment: (experiment, results, output folder)."""
    from scitex_ml.classification import CrossValidationExperiment

    out = tmp_path_factory.mktemp("cv")
    experiment = CrossValidationExperiment(
        name="logistic",
        model_fn=LogisticRegression,
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=0),
        output_dir=out,
        verbose=False,
    )
    experiment.set_hyperparameters(C=1.0)
    return experiment, experiment.run(*data, class_names=["Neg", "Pos"]), out


def test_run_returns_one_model_per_fold(finished):
    # Arrange
    # Act
    _, results, _ = finished
    # Assert
    assert len(results["models"]) == 3


def test_rerun_can_enable_plots(data, tmp_path):
    # Arrange
    from scitex_ml.classification import CrossValidationExperiment

    experiment = CrossValidationExperiment(
        name="logistic",
        model_fn=LogisticRegression,
        cv=StratifiedKFold(n_splits=2),
        output_dir=tmp_path,
        save_models=False,
        verbose=False,
    )
    experiment.run(*data, calculate_curves=False)

    # Act
    experiment.run(*data, calculate_curves=True)

    # Assert
    assert len(list(tmp_path.glob("fold_*/*_roc-curve_*.jpg"))) == 2


def test_run_scores_equal_a_loop_written_by_hand(data, finished):
    # Arrange
    X, y = data
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=0)
    by_hand = [
        balanced_accuracy_score(
            y[b], LogisticRegression().fit(X[a], y[a]).predict(X[b])
        )
        for a, b in cv.split(X, y)
    ]
    # Act
    scores = [m["balanced_accuracy"] for m in finished[1]["fold_metrics"]]
    # Assert
    assert np.allclose(scores, by_hand, atol=1e-3)


def test_run_writes_the_summary_it_names(finished):
    # Arrange
    # Act
    path = finished[1]["paths"]["summary"]
    # Assert
    assert path.is_file()


@pytest.mark.parametrize("name", ["hyperparameters", "dataset_info", "timing"])
def test_run_records_the_experiment(finished, name):
    # Arrange
    path = finished[2] / "experiment" / f"{name}.json"
    # Act
    record = json.loads(path.read_text())
    # Assert
    assert record


def test_get_summary_has_one_row_per_fold(finished):
    # Arrange
    # Act
    summary = finished[0].get_summary()
    # Assert
    assert len(summary) == 3


def test_get_validation_report_finds_no_missing_metric(finished):
    # Arrange
    # Act
    report = finished[0].get_validation_report()
    # Assert
    assert report["complete"], report


def test_model_without_probabilities_runs(data, tmp_path):
    # Arrange
    from scitex_ml.classification.CrossValidationExperiment import quick_experiment

    # Act
    results = quick_experiment(
        *data, LinearSVC(), n_folds=3, output_dir=tmp_path, verbose=True
    )
    # Assert
    assert len(results["fold_metrics"]) == 3


def test_experiment_is_offered_by_the_top_level_package():
    # Arrange
    import scitex_ml
    from scitex_ml.classification import CrossValidationExperiment

    # Act
    offered = scitex_ml.CrossValidationExperiment
    # Assert
    assert offered is CrossValidationExperiment


def test_saved_hyperparameters_retain_precision_and_types(tmp_path):
    # Arrange
    from scitex_ml.classification import CrossValidationExperiment

    experiment = CrossValidationExperiment(
        "settings", LogisticRegression, output_dir=tmp_path
    )
    settings = dict(learning_rate=1e-4, C=0.00049, early_stop=True, seed=42)
    # Act
    experiment.set_hyperparameters(**settings)
    saved = json.loads((tmp_path / "experiment/hyperparameters.json").read_text())
    # Assert
    assert json.dumps(saved, sort_keys=True) == json.dumps(settings, sort_keys=True)


def test_validation_flags_undefined_scores(tmp_path):
    # Arrange
    from scitex_ml.classification import CrossValidationExperiment

    experiment = CrossValidationExperiment(
        "validation", LogisticRegression, output_dir=tmp_path
    )
    experiment.fold_metrics.append(
        dict(fold=0, balanced_accuracy=1.0, mcc=1.0, roc_auc=np.nan, pr_auc=np.inf)
    )
    # Act
    result = experiment.get_validation_report()
    # Assert
    assert result == {
        "complete": False,
        "n_folds": 1,
        "missing": {0: ["roc_auc", "pr_auc"]},
    }


def test_text_classes_without_display_names(tmp_path):
    # Arrange
    from scitex_ml.classification import CrossValidationExperiment

    experiment = CrossValidationExperiment(
        "text",
        LogisticRegression,
        cv=StratifiedKFold(2),
        output_dir=tmp_path,
        save_models=False,
        verbose=False,
    )
    X = np.tile([[-1], [1]], (6, 1))
    y = np.array(["first", "second"] * 6)
    # Act
    result = experiment.run(X, y, calculate_curves=False)
    scores = [(m["roc_auc"], m["pr_auc"]) for m in result["fold_metrics"]]
    matrices = list(tmp_path.glob("fold_*/*confusion-matrix*.csv"))
    # Assert
    assert (scores, len(matrices)) == ([(1.0, 1.0)] * 2, 2)
