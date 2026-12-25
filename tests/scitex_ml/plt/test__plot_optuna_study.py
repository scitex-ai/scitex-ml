"""Smoke test for scitex_ml.plt._plot_optuna_study.

The test imports the target module and asserts the returned module
matches its dotted name. Renames, broken peer deps, or missing
optional deps all surface here as red, not as a silent skip.

If a module legitimately requires an optional dep, that dep should
be lazy-imported inside the function bodies — not at module top.
"""

import contextlib
import importlib

import pytest

from scitex_ml.plt._plot_optuna_study import _output_folder, plot_optuna_study


def test_module_imports_under_expected_dotted_name():
    """Imported module's `__name__` matches the dotted target."""
    # Arrange
    target = "scitex_ml.plt._plot_optuna_study"
    # Act
    mod = importlib.import_module(target)
    # Assert
    assert mod.__name__ == target


@pytest.fixture
def study_folder(tmp_path):
    """Folder in which a study was made and plotted with relative paths."""
    optuna = pytest.importorskip("optuna")
    pytest.importorskip("plotly")
    folder = tmp_path
    (folder / "trial_3").mkdir()
    with contextlib.chdir(folder):
        study = optuna.create_study(
            storage="sqlite:///./study.db", direction="maximize"
        )
        for i in range(6):
            trial = study.ask()
            x, y = trial.suggest_float("x", 0, 1), trial.suggest_float("y", 0, 1)
            trial.set_user_attr("SDIR", f"trial_{i}")
            study.tell(trial, 10.0 if i == 3 else x + y)
        plot_optuna_study("sqlite:///./study.db", "score", sort=True)
    return folder


def test_results_are_next_to_the_database_file(study_folder):
    # Arrange
    expected = {
        "study_history.csv",
        "optimization_history.html",
        "param_importances.html",
        "slice.html",
        "contour.html",
        "parallel_coordinate.html",
    }
    # Act
    found = {path.name for path in (study_folder / "study").iterdir()}
    # Assert
    assert expected <= found


def test_sorted_history_starts_with_the_best_trial(study_folder):
    # Arrange
    lines = (study_folder / "study" / "study_history.csv").read_text().splitlines()
    # Act
    first = dict(zip(lines[0].split(","), lines[1].split(",")))
    # Assert
    assert (first["score"], first["SDIR"]) == ("10.0", "trial_3")


def test_best_trial_links_to_the_folder_of_the_best_trial(study_folder):
    # Arrange
    link = study_folder / "study" / "best_trial"
    # Act
    target = link.resolve()
    # Assert
    assert target == (study_folder / "trial_3").resolve()


def test_missing_database_file_is_refused(tmp_path):
    # Arrange
    pytest.importorskip("optuna")
    fpath = tmp_path / "missing.db"
    # Act
    # Assert
    with pytest.raises(FileNotFoundError, match="missing.db"):
        plot_optuna_study(str(fpath), "score")


def test_missing_database_file_is_not_created(tmp_path):
    # Arrange
    pytest.importorskip("optuna")
    fpath = tmp_path / "missing.db"
    # Act
    with contextlib.suppress(FileNotFoundError):
        plot_optuna_study(str(fpath), "score")
    # Assert
    assert not fpath.exists()


@pytest.mark.parametrize(
    "url, expected",
    [
        ("sqlite:////data/study.db", "/data/study/"),
        ("sqlite:////data/study", "/data/study_plots/"),
        ("postgresql://localhost/optuna_study", "./localhost/optuna_study/"),
        ("mysql+pymysql://me:secret@host:3306/s?ssl=1", "./host_3306/s/"),
    ],
)
def test_output_folder_follows_the_storage(url, expected):
    # Arrange
    # Act
    folder = _output_folder(url)
    # Assert
    assert folder == expected
