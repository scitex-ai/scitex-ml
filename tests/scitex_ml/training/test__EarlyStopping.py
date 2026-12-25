"""Smoke test for scitex_ml.training._EarlyStopping.

The test imports the target module and asserts the returned module
matches its dotted name. Renames, broken peer deps, or missing
optional deps all surface here as red, not as a silent skip.

If a module legitimately requires an optional dep, that dep should
be lazy-imported inside the function bodies — not at module top.
"""

import importlib
from pathlib import Path

import pytest

from scitex_ml import EarlyStopping


def test_module_imports_under_expected_dotted_name():
    """Imported module's `__name__` matches the dotted target."""
    # Arrange
    target = "scitex_ml.training._EarlyStopping"
    # Act
    mod = importlib.import_module(target)
    # Assert
    assert mod.__name__ == target


def test_recorded_path_of_a_checkpoint_is_where_the_file_is(tmp_path):
    # Arrange
    torch = pytest.importorskip("torch")
    model = torch.nn.Linear(2, 1)
    stopper = EarlyStopping()
    script = tmp_path / "train.py"
    script.write_text("stopper(1.0, {model: 'models/best.pth'}, 0)\n")
    # Act
    exec(compile(script.read_text(), str(script), "exec"), {"stopper": stopper, "model": model})
    # Assert
    assert Path(stopper.models_spaths_dict[model]).is_file()
