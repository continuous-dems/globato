"""
globato.elevation.fusion.identity
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Elevation identity semantics; Fetchez owns canonicalization and hashing.

IDs describe declared operations, not verified content equivalence.
"""

from __future__ import annotations

from fetchez.entry import dataset_id
from fetchez.utils.identity import make_id, canonicalize

from .schema import FUSION_STATE_VERSION

IDENTITY_VERSION = 1


def contribution_id(entry, *, processing, weight=None, uncertainty=None):
    """Freeze explicit processing selectors using the native dataset identity.

    No default selectors are invented. Supply the effective source weight and
    uncertainty explicitly when they are not already part of ``processing``.
    """
    selectors = dict(processing)
    for key, value in (("weight", weight), ("uncertainty", uncertainty)):
        if value is not None:
            value = float(value)
            if key in selectors and selectors[key] != value:
                raise ValueError(f"Conflicting {key} selectors")

            selectors[key] = value

    selectors = canonicalize(selectors)
    return contribution_from_processing(
        {
            "native_dataset_id": dataset_id(entry, **selectors),
            "selectors": selectors,
        }
    )


def contribution_from_processing(processing):
    """Wrap a frozen native processing identity without changing cache keys."""
    native = processing.get("native_dataset_id")
    if not isinstance(native, str) or not native:
        raise ValueError("A native processing identity is required")

    return make_id(
        "globato:contribution:v1",
        native_dataset_id=native,
        selectors=processing.get("selectors") or {},
        length=32,
    )


def fusion_id(
    grid,
    operation,
    inputs,
    settings,
    *,
    schema_version=FUSION_STATE_VERSION,
    operation_version=1,
):
    descriptor = grid.to_dict() if hasattr(grid, "to_dict") else grid
    return make_id(
        "globato:fusion:v1",
        grid=descriptor,
        operation=operation,
        inputs=inputs,
        settings=settings,
        schema=schema_version,
        operation_version=operation_version,
        length=32,
    )


def artifact_id(identity, representation, contribution=None):
    return make_id(
        "globato:artifact:v1",
        identity,
        representation,
        contribution=contribution,
        length=32,
    )
