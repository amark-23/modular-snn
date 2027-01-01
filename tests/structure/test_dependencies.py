"""Which parts of the repository may import which."""

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]
PACKAGES = {
    "modsnn": ROOT / "src" / "modsnn",
    "tasks": ROOT / "tasks",
    "training": ROOT / "training",
    "library": ROOT / "library",
    "datasets": ROOT / "datasets",
}
ALLOWED = {
    "modsnn": set(),
    "tasks": set(),
    "training": {"modsnn", "tasks"},
    "library": {"modsnn"},
    "datasets": set(),
}
BASICS = {"core", "neurons", "modules", "networks"}
# What each part of modsnn may import besides itself. The central system and the
# peripherals know only the port and never each other
PARTS = {
    "core": set(),
    "neurons": {"core"},
    "modules": {"core", "neurons"},
    "networks": {"core", "neurons", "modules"},
    "ports": {"core"},
    "central": BASICS | {"ports"},
    "peripherals": BASICS | {"ports"},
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


def imported_parts(path: Path) -> set[str]:
    nodes = ast.walk(ast.parse(path.read_text()))
    modules = [n.module for n in nodes if isinstance(n, ast.ImportFrom) and n.module]
    return {m.split(".")[1] for m in modules if m.startswith("modsnn.")}


def test_every_part_of_modsnn_is_listed():
    folders = {p.parent.name for p in PACKAGES["modsnn"].glob("*/__init__.py")}

    assert folders == set(PARTS)


@pytest.mark.parametrize("part", PARTS)
def test_part_of_modsnn_imports_only_what_it_may(part):
    files = (PACKAGES["modsnn"] / part).rglob("*.py")
    used = set().union(*(imported_parts(path) for path in files))

    assert used - {part} <= PARTS[part]
