"""The time series demonstration runs to its end with the current classes."""

from scitex_ml.classification.examples import timeseries_cv_demo as demo


def test_demo_runs_and_writes_its_figure(tmp_path):
    # Arrange
    figure = tmp_path / "sliding_window_splits.png"
    # Act
    demo.main(str(tmp_path))
    # Assert
    assert figure.stat().st_size > 1000


def test_classifier_demo_scores_every_fold():
    # Arrange
    n_folds = 5
    # Act
    scores = demo.demo_classifier()
    # Assert
    assert len(scores) == n_folds
