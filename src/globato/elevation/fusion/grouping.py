"""
globato.elevation.fusion.grouping
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Shared entry source/survey grouping for FusionState collection hooks.
"""

from __future__ import annotations
from pathlib import Path


def entry_field(entry, field):
    """Read a source attribute from the entry or its metadata."""
    value = entry.get(field)
    if value is not None and value != "":
        return value

    metadata = entry.get("metadata") or {}
    if hasattr(metadata, "get"):
        value = metadata.get(field)
        if value is not None and value != "":
            return value

    return None


def source_group_key(entry, path, group_by="survey_id"):
    """Group independent acquisitions; absent IDs remain per-file groups."""
    if group_by:
        value = entry_field(entry, group_by)
        if value is not None and str(value).strip():
            return f"group:{value}"

    return f"source:{Path(path).resolve()}"


def source_label(entry, path):
    for field in ("dataset_id", "survey_id", "name", "id"):
        value = entry_field(entry, field)
        if value is not None and str(value).strip():
            return str(value)

    return Path(path).name
