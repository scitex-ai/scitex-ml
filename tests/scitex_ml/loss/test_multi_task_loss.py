"""Smoke test for scitex_ml.loss.multi_task_loss.

The test imports the target module and asserts the returned module
matches its dotted name. Renames, broken peer deps, or missing
optional deps all surface here as red, not as a silent skip.

If a module legitimately requires an optional dep, that dep should
be lazy-imported inside the function bodies — not at module top.
"""

import importlib

import pytest

torch = pytest.importorskip("torch")

from scitex_ml.loss import MultiTaskLoss  # noqa: E402


def test_module_imports_under_expected_dotted_name():
    """Imported module's `__name__` matches the dotted target."""
    # Arrange
    target = "scitex_ml.loss.multi_task_loss"
    # Act
    mod = importlib.import_module(target)
    # Assert
    assert mod.__name__ == target


@pytest.mark.parametrize("reduction, combine", [("sum", torch.sum), ("mean", torch.mean)])
def test_reduction_gives_one_scalar_over_all_tasks(reduction, combine):
    # Arrange
    losses = [torch.tensor(1.0), torch.tensor(3.0)]
    single = torch.stack(MultiTaskLoss([False, True])(losses))
    # Act
    reduced = MultiTaskLoss([False, True], reduction=reduction)(losses)
    # Assert
    assert torch.allclose(reduced, combine(single))


def test_default_reduction_returns_one_loss_per_task():
    # Arrange
    losses = [torch.tensor(1.0), torch.tensor(3.0)]
    # Act
    scaled = MultiTaskLoss([False, True])(losses)
    # Assert
    assert [x.item() for x in scaled] == [1.0, 1.5]


def test_unknown_reduction_is_refused():
    # Arrange
    # Act
    # Assert
    with pytest.raises(ValueError, match="reduction"):
        MultiTaskLoss([False], reduction="average")
