"""Protect Globato's scientific library dependency boundaries.

These tests inspect Python imports without importing Globato components,
loading plugins, or requiring optional scientific dependencies.
"""

import ast
from importlib.util import resolve_name
from pathlib import Path

import pytest


SOURCE_ROOT = Path(__file__).resolve().parents[2] / "src"
PACKAGE_ROOT = SOURCE_ROOT / "globato"


# Dependencies that scientific libraries should not acquire.
ADAPTER_PACKAGES = (
    "globato.cli",
    "globato.gui",
    "globato.elevation.hooks",
    "globato.elevation.cli",
    "globato.dem.hooks",
    "globato.dem.cli",
    "globato.bathy.hooks",
    "globato.bathy.cli",
    "globato.coast_refine.hooks",
    "globato.qc.hooks",
    "globato.raster.hooks",
    "globato.viz.perspecto.hooks",
    "globato.viz.perspecto.cli",
)

APPLICATION_PACKAGES = (
    "globato.dem",
    "globato.bathy",
    "globato.coast_refine",
    "globato.qc",
    "globato.viz",
)

DEPENDENCY_RULES = {
    "globato.elevation.fusion": (
        *ADAPTER_PACKAGES,
        *APPLICATION_PACKAGES,
        "globato.api",
    ),
    "globato.elevation.provenance": (
        *ADAPTER_PACKAGES,
        *APPLICATION_PACKAGES,
        "globato.api",
    ),
    "globato.elevation.streams": APPLICATION_PACKAGES,
    "globato.bathy.science": ADAPTER_PACKAGES,
    "globato.qc.stack": ADAPTER_PACKAGES,
    "globato.coast_refine._science": ADAPTER_PACKAGES,
}


# Transitional dependencies retained until the Stack QC refactor.
ALLOWED_IMPORTS = {
    "globato.qc.stack.preparation": {
        "globato.elevation.hooks.fusion.side_stack",
        "globato.qc.hooks.stack_qc",
        "globato.dem.hooks.binary_cudem",
        "globato.elevation.hooks.fusion.multi_stack",
    },
    "globato.qc.stack.native": {
        "globato.elevation.hooks.fusion.side_stack",
    },
    "globato.qc.hooks.stack_review": {
        "globato.elevation.hooks.fusion.multi_stack",
    },
    "globato.qc.stack.resampling": {
        "globato.elevation.hooks.fusion.side_stack",
    },
    "globato.qc.stack.review.perspecto": {
        "globato.viz.perspecto.hooks.geohillshade",
    },
}


def matches_package(module, package):
    """Match a package or any of its descendants."""
    return module == package or module.startswith(package + ".")


def module_name(path):
    """Convert a source filename into its qualified module name."""
    parts = list(path.relative_to(SOURCE_ROOT).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()

    return ".".join(parts)


def imported_modules(path):
    """Yield absolute import targets and their source line numbers."""
    tree = ast.parse(
        path.read_text(encoding="utf-8"),
        filename=str(path),
    )

    module = module_name(path)
    package = module if path.name == "__init__.py" else module.rpartition(".")[0]

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name, node.lineno

        elif isinstance(node, ast.ImportFrom):
            target = node.module or ""

            if node.level:
                target = resolve_name(
                    "." * node.level + target,
                    package,
                )

            if target:
                yield target, node.lineno

            # Also catch imports such as:
            # from globato.elevation import hooks
            # from .. import hooks
            for alias in node.names:
                if alias.name != "*":
                    yield (
                        f"{target}.{alias.name}",
                        node.lineno,
                    )


def find_violations(package, forbidden):
    """Find direct imports crossing a declared dependency boundary."""
    directory = SOURCE_ROOT.joinpath(*package.split("."))

    assert directory.is_dir(), (
        f"Architecture rule references missing package: {package}"
    )

    violations = set()

    for path in sorted(directory.rglob("*.py")):
        allowed = ALLOWED_IMPORTS.get(module_name(path), ())

        for target, lineno in imported_modules(path):
            if any(matches_package(target, prefix) for prefix in allowed):
                continue

            if any(matches_package(target, prefix) for prefix in forbidden):
                relative = path.relative_to(SOURCE_ROOT)
                violations.add(f"{relative}:{lineno}: imports {target}")

    return sorted(violations)


@pytest.mark.parametrize(
    "package,forbidden",
    DEPENDENCY_RULES.items(),
    ids=DEPENDENCY_RULES.keys(),
)
def test_dependency_boundaries(package, forbidden):
    violations = find_violations(package, forbidden)

    assert not violations, f"{package} crosses its dependency boundary:\n" + "\n".join(
        violations
    )


RETIRED_PACKAGES = (
    "globato.hooks",
    "globato.modules",
    "globato.streams",
    "globato.recipes",
)


def test_no_retired_package_imports():
    violations = []

    for path in sorted(PACKAGE_ROOT.rglob("*.py")):
        for target, lineno in imported_modules(path):
            if any(matches_package(target, prefix) for prefix in RETIRED_PACKAGES):
                relative = path.relative_to(SOURCE_ROOT)
                violations.append(f"{relative}:{lineno}: imports {target}")

    assert not violations, "Imports from retired Globato packages:\n" + "\n".join(
        sorted(set(violations))
    )
