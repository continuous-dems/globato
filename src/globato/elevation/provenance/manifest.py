"""
globato.elevation.provenance.manifest
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Versioned spatial mask bundles, independent of the original observations.

The manifest is a completion marker, not a cache or resume checkpoint.
"""

import hashlib
import json
from pathlib import Path

import rasterio

from fetchez.utils.identity import make_id

from globato.elevation.fusion import FusionGrid
from globato.elevation.fusion.lineage import write_json
from .storage import MaskSet

SCHEMA = "globato.elevation.provenance/v1"


def checksum(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def write_manifest(directory, masks, *, stage, method, inputs, target=None):
    directory = Path(directory).resolve()
    inputs = list(inputs)
    records = []
    by_key = {}
    for ref in inputs:
        for kind in ("contribution_id", "artifact_id", "legacy_registration", "path"):
            if ref.get(kind):
                by_key[ref[kind]] = (kind, ref)
                break

    for key, filename in sorted(masks.masks.items()):
        path = Path(filename).resolve()
        if not masks._validate(path, key):
            raise ValueError(f"Invalid mask: {path}")

        kind, reference = by_key.get(key, ("caller_key", {}))
        item = dict(
            mask_key=key,
            key_kind=kind,
            mask=str(path.relative_to(directory)),
            sha256=checksum(path),
        )
        for field in ("contribution_id", "artifact_id", "source_id", "dataset_id"):
            if reference.get(field):
                item[field] = reference[field]

        records.append(item)
    record = dict(
        schema=SCHEMA,
        grid=FusionGrid.from_profile(masks.profile).to_dict(),
        mask_type=masks.mask_type,
        stage=stage,
        method=method,
        inputs=inputs,
        target=target,
        masks=records,
    )
    record["manifest_id"] = make_id("globato:spatial-provenance:v1", record, length=32)
    write_json(directory / "manifest.json", record)

    return record


def read_manifest(directory):
    directory = Path(directory).resolve()
    record = json.loads((directory / "manifest.json").read_text(encoding="utf8"))
    if record.get("schema") != SCHEMA:
        raise ValueError("Unsupported provenance manifest schema")

    body = dict(record)
    identity = body.pop("manifest_id", None)
    if identity != make_id("globato:spatial-provenance:v1", body, length=32):
        raise ValueError("Provenance manifest identity mismatch")

    return record


def render_manifest(directory, *, output=None, vector_output=None, **kwargs):
    directory = Path(directory).resolve()
    record = read_manifest(directory)
    g = record["grid"]
    grid = FusionGrid(
        g["width"], g["height"], rasterio.Affine(*g["transform"]), g["crs"]
    )
    # No input observation rasters are needed to render completed masks.
    masks = MaskSet.from_grid(
        grid,
        output,
        output_dir=str(directory / "masks"),
        vector_output=vector_output,
        mask_type=record["mask_type"],
        resume=True,
        **kwargs,
    )
    seen = set()
    for item in record["masks"]:
        key = item["mask_key"]
        path = (directory / item["mask"]).resolve()
        if (
            key in seen
            or not path.is_relative_to(directory / "masks")
            or path != Path(masks._path(key)).resolve()
        ):
            raise ValueError("Invalid or repeated mask reference")

        seen.add(key)
        if (
            not path.is_file()
            or checksum(path) != item["sha256"]
            or not masks._validate(path, key)
        ):
            raise ValueError(f"Missing or modified mask: {path}")

        masks.masks[key] = str(path)
    protected = [
        directory / "manifest.json",
        *(Path(path) for path in masks.masks.values()),
    ]
    for ref in [*record["inputs"], record.get("target") or {}]:
        if ref.get("path"):
            protected.append(Path(ref["path"]))

    destinations = [Path(dest).resolve() for dest in (output, vector_output) if dest]
    if vector_output and masks.qgis_style:
        destinations.append(Path(vector_output).with_suffix(".qml").resolve())

    for i, dest in enumerate(destinations):
        if dest.is_relative_to(directory / "masks"):
            raise ValueError("Render output conflicts with persisted masks")
        for path in [*protected, *destinations[:i]]:
            if dest == path.resolve() or (
                dest.exists() and path.exists() and dest.samefile(path)
            ):
                raise ValueError(
                    "Render destination conflicts with input or another output"
                )

    if not masks._valid_masks():
        if any(dest and Path(dest).exists() for dest in (output, vector_output)):
            raise ValueError("No occupied masks; refusing to leave stale render output")
        return record

    masks.finalize()
    return record
