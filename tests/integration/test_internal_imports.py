"""Every import of the package's own names exists, also inside functions."""

import ast
import importlib
from importlib.util import resolve_name
from pathlib import Path

import scitex_ml

ROOT = Path(scitex_ml.__file__).parent


def _own_imports():
    for path in sorted(ROOT.rglob("*.py")):
        parts = path.relative_to(ROOT.parent).with_suffix("").parts
        package = ".".join(parts[:-1])
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.ImportFrom):
                continue
            module = resolve_name("." * node.level + (node.module or ""), package)
            if module.split(".")[0] == "scitex_ml":
                for alias in node.names:
                    yield f"{path.relative_to(ROOT)}:{node.lineno}", module, alias.name


def _is_missing(module, name):
    try:
        found = importlib.import_module(module)
        if name == "*" or hasattr(found, name):
            return False
        importlib.import_module(f"{module}.{name}")
    except ModuleNotFoundError as error:
        # An optional third-party package may be absent; an own module may not.
        return (error.name or "").startswith("scitex_ml")
    return False


def test_own_imports_exist():
    # Arrange
    imports = list(_own_imports())
    # Act
    missing = [entry for entry in imports if _is_missing(*entry[1:])]
    # Assert
    assert missing == []
