"""
globato.elevation.artifacts
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Elevation policies on top of Fetchez's generic artifact infrastructure.

The execution catalog indexes completed products only. Entry associations
remain authoritative for individual source selection during this migration.
"""

from pathlib import Path

import rasterio

from fetchez.artifacts import ArtifactCache, ArtifactIntegrityError, ArtifactReceipt
from fetchez.utils.identity import make_id

from .fusion.lineage import lineage_path, read_lineage


CACHE_DIRECTORY = ".fusion-cache"


def producer_owner(hook):
    return str(getattr(hook, "instance_id", None) or hook.name)


def publish_artifact(hook, name, path, *, fusion=False, metadata=None, bundle=None):
    """Register a completed file, never a pending stream or staging filename."""
    catalog = getattr(getattr(hook, "context", None), "artifacts", None)
    if catalog is None:
        return None

    path = Path(path).resolve(strict=True)
    if not path.is_file():
        raise ValueError(f"Expected completed file: {path}")

    values = dict(metadata or {})
    if fusion:
        from .fusion.recovery import checkpoint_path, require_completed_state
        from .fusion.validation import fusion_schema_errors

        checkpoint = require_completed_state(path)
        if checkpoint is not None:
            values.update(
                checkpoint=str(checkpoint_path(path)),
                checkpoint_receipt_id=checkpoint.receipt_id,
                resumable=checkpoint.metadata["resumable"],
            )

        with rasterio.open(path) as src:
            errors = fusion_schema_errors(src)

        if errors:
            raise ValueError(f"Invalid fusion artifact {path}: {'; '.join(errors)}")

        companion = lineage_path(path)
        if companion.exists():
            record = read_lineage(path)
            values.update(
                {
                    k: record[k]
                    for k in (
                        "artifact_id",
                        "fusion_id",
                        "lineage_id",
                        "contribution_id",
                    )
                }
            )
            values["lineage"] = str(companion)

    if bundle is not None:
        if bundle.path.resolve() != path:
            raise ValueError("Bundle and artifact path differ")

        return bundle.publish(
            catalog, name, owner=producer_owner(hook), metadata=values
        )

    return catalog.publish(
        name, path, owner=producer_owner(hook), metadata=values, conflict="error"
    )


def resolve_product(hook, entries, name, *, explicit=None, owner=None):
    """Resolve a unique execution product; preserve explicit/entry selection.

    The catalog is a fallback when entries no longer carry the product. Never
    choose the newest of several products implicitly.
    """
    paths = {
        Path(entry["artifacts"][name]).resolve()
        for _, entry in entries
        if (entry.get("artifacts") or {}).get(name)
    }
    if explicit:
        paths.add(Path(explicit).resolve())

    if not paths:
        catalog = getattr(getattr(hook, "context", None), "artifacts", None)
        if catalog is not None:
            paths = {Path(a.path).resolve() for a in catalog.find(name, owner=owner)}

    if len(paths) != 1:
        raise ValueError(f"Exactly one {name} artifact is required; found {len(paths)}")

    return str(paths.pop())


def side_stack_cache(legacy_path, digest, *, integrity="sha256"):
    """Preserve the legacy key and filename distinctions in the new layout."""
    path = Path(legacy_path)
    key = make_id(
        "globato:side-stack-cache:v1",
        legacy_digest=digest,
        legacy_filename=path.name,
        length=32,
    )
    return ArtifactCache(path.parent / CACHE_DIRECTORY, integrity=integrity), key


def side_stack_validator(grid, digest, validate):
    """Require the native legacy grid/key contract and bound lineage."""

    def validator(bundle):
        valid, reason = validate(bundle.path, grid, digest)
        if not valid:
            raise ArtifactIntegrityError(f"Invalid side-stack: {reason}")

        try:
            record = read_lineage(bundle.path)
        except (ValueError, OSError, rasterio.errors.RasterioError) as exc:
            raise ArtifactIntegrityError("Invalid side-stack lineage") from exc

        if (
            not record
            or record["artifact_id"] != bundle.receipt.artifact_id
            or record["settings"].get("legacy_cache_key") != digest
            or not any(
                f.path == lineage_path(bundle.path).name and f.role == "lineage"
                for f in bundle.receipt.files
            )
        ):
            raise ArtifactIntegrityError("Side-stack receipt/lineage mismatch")

        return True

    return validator


def verify_fusion_receipt(path, *, integrity="sha256"):
    """Verify a managed bundle and its primary raster/lineage binding.

    This intentionally requires a receipt; legacy flat products do not have one.
    """
    path = Path(path).resolve(strict=True)
    receipt = ArtifactReceipt.load(path.parent)
    if receipt.primary.path != path.name:
        raise ArtifactIntegrityError("Raster is not the receipt primary")

    receipt.verify(path.parent, integrity=integrity)
    record = read_lineage(path)
    if not record or record["artifact_id"] != receipt.artifact_id:
        raise ArtifactIntegrityError("Receipt and raster lineage differ")

    if not any(
        f.path == lineage_path(path).name and f.role == "lineage" for f in receipt.files
    ):
        raise ArtifactIntegrityError("Receipt does not include the raster lineage")

    return receipt


def managed_cache_root(path):
    """Return the reserved managed-cache root containing a path, if any."""
    path = Path(path).resolve()
    return next((p for p in (path, *path.parents) if p.name == CACHE_DIRECTORY), None)


def derived_output_root(path):
    """Keep derived outputs outside immutable managed generations."""
    root = managed_cache_root(path)
    return root.parent if root is not None else Path(path).resolve().parent


def require_writable_output(path):
    if managed_cache_root(path) is not None:
        raise ValueError(
            f"Derived output must be outside the managed side-stack cache: {path}"
        )
