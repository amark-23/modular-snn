"""Each top-level package may import only the packages listed for it."""

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]
PACKAGES = {
    "modsnn": ROOT / "src" / "modsnn",
    "tasks": ROOT / "tasks",
    "training": ROOT / "training",
}
ALLOWED = {
    "modsnn": set(),
    "tasks": set(),
    "training": {"modsnn", "tasks"},
}


def imported_packages(path: Path) -> set[str]:
    names = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module.split(".")[0])
    return names


@pytest.mark.parametrize("package", PACKAGES)
def test_package_imports_only_what_it_may(package):
    used = set().union(*(imported_packages(p) for p in PACKAGES[package].rglob("*.py")))

    assert (used & set(PACKAGES)) - {package} <= ALLOWED[package]
