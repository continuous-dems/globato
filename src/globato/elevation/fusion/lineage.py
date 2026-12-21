"""
globato.elevation.fusion.lineage
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Versioned operation lineage, distinct from spatial masks and cache receipts.

A manifest binds to compact raster tags. Input identities are declarations;
legacy file fingerprints are explicitly weak. No implicit deduplication.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from uuid import uuid4

import rasterio

from fetchez.utils.identity import canonicalize, make_id

from .grid import FusionGrid
from .schema import FUSION_STATE_VERSION
from .identity import fusion_id, artifact_id, IDENTITY_VERSION

SCHEMA = "globato.fusion.lineage/v1"
IDENTITY_TAGS = (
    "GLOBATO_IDENTITY_VERSION",
    "GLOBATO_FUSION_ID",
    "GLOBATO_ARTIFACT_ID",
    "GLOBATO_CONTRIBUTION_ID",
    "GLOBATO_LINEAGE_ID",
)


def lineage_path(path):
    return Path(str(path) + ".lineage.json")


def input_reference(path, *, role="observations"):
    path = Path(path).resolve()
    with rasterio.open(path) as src:
        tags = src.tags()

    stat = path.stat()
    ref = {
        "role": role,
        "path": str(path),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "identity_basis": "legacy_fingerprint",
    }
    # Older/external writers may copy all raster tags without copying lineage.
    # Never treat those unbound declarations as authoritative identity.
    if lineage_path(path).exists():
        record = read_lineage(path)
        ref.update(
            artifact_id=record["artifact_id"],
            lineage_id=record["lineage_id"],
            identity_basis="manifest_bound",
        )
        if record.get("contribution_id"):
            ref["contribution_id"] = record["contribution_id"]

        observations = [
            item for item in record["inputs"] if item.get("role") == "observations"
        ]
        if len(observations) == 1:
            for key in ("source_id", "dataset_id"):
                if observations[0].get(key):
                    ref[key] = observations[0][key]

    elif tags.get("GLOBATO_ARTIFACT_ID"):
        ref["identity_basis"] = "unbound_tags_fingerprint"

    for key, tag in (
        ("source_id", "GLOBATO_SOURCE_ID"),
        ("dataset_id", "GLOBATO_DATASET_ID"),
    ):
        if tags.get(tag) and key not in ref:
            ref[key] = tags[tag]

    return ref


def _semantic_reference(ref):
    # Paths are only identity components for unidentified legacy artifacts.
    if ref.get("artifact_id") and ref.get("identity_basis") in (
        "manifest_bound",
        "context_record",
    ):
        return {
            k: v
            for k, v in ref.items()
            if k not in ("path", "size", "mtime_ns", "lineage_id")
        }

    return ref


def make_lineage(
    grid,
    operation,
    inputs=(),
    *,
    settings=None,
    representation="FUSION_STATE",
    contribution=None,
    opaque=False,
    operation_version=1,
):
    if not isinstance(operation, str) or not operation.strip():
        raise ValueError("Lineage operation must be a nonempty string")

    if contribution is not None and (
        not isinstance(contribution, str) or not contribution.strip()
    ):
        raise ValueError("Contribution identity must be a nonempty string")

    if (
        not isinstance(operation_version, int)
        or isinstance(operation_version, bool)
        or operation_version < 1
    ):
        raise ValueError("Operation version must be a positive integer")

    settings = canonicalize(dict(settings or {}))
    if opaque:
        settings["run_id"] = uuid4().hex

    inputs = canonicalize(list(inputs))
    _validate_inputs(inputs)
    identity = fusion_id(
        grid,
        operation,
        [_semantic_reference(ref) for ref in inputs],
        settings,
        operation_version=operation_version,
    )
    record = dict(
        schema=SCHEMA,
        fusion_schema_version=FUSION_STATE_VERSION,
        operation_version=operation_version,
        grid=grid.to_dict(),
        operation=operation,
        inputs=inputs,
        settings=settings,
        representation=representation,
        fusion_id=identity,
        artifact_id=artifact_id(identity, representation, contribution),
        contribution_id=contribution,
        opaque=bool(opaque),
    )
    record["lineage_id"] = make_id("globato:lineage:v1", record, length=32)
    return record


def lineage_tags(record):
    return dict(
        GLOBATO_IDENTITY_VERSION=str(IDENTITY_VERSION),
        GLOBATO_FUSION_ID=record["fusion_id"],
        GLOBATO_ARTIFACT_ID=record["artifact_id"],
        GLOBATO_CONTRIBUTION_ID=record.get("contribution_id") or "",
        GLOBATO_LINEAGE_ID=record["lineage_id"],
    )


def _validate_inputs(inputs):
    if not isinstance(inputs, list) or any(
        not isinstance(ref, dict)
        or not isinstance(ref.get("role"), str)
        or not ref["role"].strip()
        for ref in inputs
    ):
        raise ValueError("Lineage inputs must be records with explicit roles")


def validate_record(record):
    """Validate a versioned manifest's internal identity, not its source bytes."""
    if not isinstance(record, dict) or record.get("schema") != SCHEMA:
        raise ValueError("Incompatible lineage schema")

    try:
        from rasterio import Affine

        _validate_inputs(record["inputs"])
        geometry = record["grid"]
        grid = FusionGrid(
            geometry["width"],
            geometry["height"],
            Affine(*geometry["transform"]),
            geometry["crs"],
        )
        expected = fusion_id(
            geometry,
            record["operation"],
            [_semantic_reference(ref) for ref in record["inputs"]],
            record["settings"],
            schema_version=record["fusion_schema_version"],
            operation_version=record["operation_version"],
        )
        payload = {k: v for k, v in record.items() if k != "lineage_id"}
        if (
            record["fusion_id"] != expected
            or record["artifact_id"]
            != artifact_id(
                expected, record["representation"], record.get("contribution_id")
            )
            or record["lineage_id"] != make_id("globato:lineage:v1", payload, length=32)
        ):
            raise ValueError("Lineage identity mismatch")

    except (KeyError, TypeError) as exc:
        raise ValueError("Malformed lineage record") from exc

    return grid


def write_record(path, record):
    """Atomically write a standalone lineage/context record."""
    validate_record(record)
    return write_json(path, record)


def write_json(path, record):
    """Atomic JSON publication; caller supplies the record schema."""
    target = Path(path)
    fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=".lineage-", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(record, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
        os.replace(tmp, target)
    finally:
        Path(tmp).unlink(missing_ok=True)

    return target


def read_record(path):
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_record(record)
    return record


def write_lineage(path, record):
    """Bind an already closed raster to a manifest; not a two-file transaction."""
    path = Path(path).resolve()
    record = canonicalize(record)
    grid = validate_record(record)
    with rasterio.open(path) as src:
        if (
            grid.compatibility_errors(FusionGrid.from_dataset(src))
            or record["representation"] != src.tags().get("GLOBATO_DATATYPE")
            or str(record["fusion_schema_version"])
            != src.tags().get("GLOBATO_FUSION_VERSION")
        ):
            raise ValueError("Lineage grid or representation does not match artifact")

    target = lineage_path(path)
    fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=".lineage-", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(record, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")

        with rasterio.open(path, "r+") as dst:
            dst.update_tags(**lineage_tags(record))

        os.replace(tmp, target)
    finally:
        Path(tmp).unlink(missing_ok=True)

    return record


def read_lineage(path):
    """Return None for legacy artifacts; fail on mismatched or incomplete bindings."""
    path = Path(path).resolve()
    with rasterio.open(path) as src:
        tags = src.tags()
        grid = FusionGrid.from_dataset(src)

    target = lineage_path(path)
    if not tags.get("GLOBATO_ARTIFACT_ID") and not target.exists():
        return None

    if not target.is_file():
        raise ValueError(f"Missing lineage manifest: {target}")

    record = read_record(target)
    if validate_record(record).compatibility_errors(grid):
        raise ValueError("Incompatible lineage grid")

    if any(tags.get(k, "") != v for k, v in lineage_tags(record).items()):
        raise ValueError("Lineage identity mismatch")

    actual = tags.get("GLOBATO_DATATYPE")
    if record["representation"] != actual or str(
        record["fusion_schema_version"]
    ) != tags.get("GLOBATO_FUSION_VERSION"):
        raise ValueError("Lineage representation or fusion schema version mismatch")

    return record


def remove_artifact(path):
    Path(path).unlink(missing_ok=True)
    lineage_path(path).unlink(missing_ok=True)


def publish_lineage(source, destination):
    """Move companion after raster publication; reject stale manifests on read."""
    old, new = lineage_path(source), lineage_path(destination)
    if old.exists():
        os.replace(old, new)
    else:
        new.unlink(missing_ok=True)
