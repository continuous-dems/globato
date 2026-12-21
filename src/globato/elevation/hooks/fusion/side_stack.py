#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
globato.hooks.sinks.side_stack
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Side-stack generation and cache management for Globato.

A side-stack stores the exact additive FusionState produced after an entry has
passed through its point-processing pipeline. Cache hits bypass raw source
reading and point processing and provide the cached FusionState directly as a
raster stream for ``multi_stack``.


Side-stacks accumulate elevation observations into per-source
FusionState rasters, which can be reused or combined downstream.

Entry metadata
--------------
Side-stack hooks use internal ``_sidestack_*`` entry fields
documented in ``SIDESTACK_ENTRY_KEYS``.

These fields describe cache lookup, artifact registration,
processing identity, completion status, and source aliases.

Fresh generation
----------------
When ``fresh=True``, the writer uses an isolated namespace and
publishes a completion receipt only after the input stream has
been fully consumed and the resulting raster finalized.

A registered side-stack is not necessarily completed. Consumers
requiring completed artifacts must validate the receipt rather
than relying on registration metadata alone.

The native Stack QC completion receipt remains entry metadata. Fresh
namespaces and managed cache generations additionally contain a Fetchez
receipt binding the raster and its lineage. Legacy flat caches remain valid.

The ``_sidestack_*`` vocabulary is internal to Globato and may
evolve as identity handling is standardized with Fetchez.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Mapping
from weakref import WeakSet

import numpy as np
import rasterio
from filelock import FileLock
from rasterio.crs import CRS

from fetchez.core import FetchCancelled
from fetchez.hooks import FetchHook
from fetchez.utils import float_or, str2bool
from fetchez.spatial import parse_increments
from fetchez.entry import source_id, dataset_id

from fetchez.artifacts import (
    file_digest,
    ArtifactIntegrityError,
    ArtifactWorkspace,
    ArtifactBuildCancelled,
    ArtifactReceipt,
    ArtifactBundle,
)
from fetchez.utils.identity import make_id
from globato.elevation.artifacts import (
    publish_artifact,
    side_stack_cache,
    side_stack_validator,
    verify_fusion_receipt,
)

from globato.elevation.fusion import (
    FUSION_BANDS,
    FUSION_STATE_DATATYPE,
    FUSION_STATE_VERSION,
)

from globato.hooks.transforms.point_pixels import Point2PixelStream
from globato.elevation.fusion.accumulator import FusionAccumulator
from globato.elevation.fusion import (
    FusionGrid,
    FusionState,
    FusionStore,
    fusion_state_schema_errors,
)
from globato.elevation.fusion.lineage import lineage_path, read_lineage

logger = logging.getLogger(__name__)

SIDESTACK_DATATYPE = FUSION_STATE_DATATYPE
SIDESTACK_HASH_TAG = "GLOBATO_SIDESTACK_HASH"
# reject caches from overwrite-only writers.
SIDESTACK_CACHE_VERSION = 3


# Internal entry metadata used by side-stack pipeline(s).
#
# These keys support side-stack caching, artifact generation, completion
# validation, and downstream consumers such as Coast Mask.

SIDESTACK_ENTRY_KEYS = {
    "_sidestack_hit": "Whether an existing side-stack cache was found.",
    "_sidestack_path": "Path to the selected or registered side-stack.",
    "_sidestack_hash": "Identity token used for side-stack caching.",
    "_sidestack_identity": "Canonical side-stack identity description.",
    "_sidestack_namespace": "Isolated directory for fresh generation.",
    "_sidestack_registered": "Whether fresh generation was registered.",
    "_sidestack_context": "Optional caller-provided receipt metadata.",
    "_sidestack_processing_identity": (
        "Source and processing identity used for artifact binding "
        "and contribution equivalence."
    ),
    "_sidestack_receipt": (
        "Completion metadata published after successful generation."
    ),
    "_sidestack_aliases": (
        "Equivalent contributions recorded during source selection."
    ),
}


SIDESTACK_RECEIPT_FIELDS = {
    "schema": "Receipt schema identifier and version.",
    "sink": "Component that generated the artifact.",
    "namespace": "Fresh-generation namespace.",
    "source_file": "Original source file reference.",
    "processing_identity": "Recorded source processing identity.",
    "context": "Caller-provided metadata frozen at registration.",
    "registered_claims": "Weight and uncertainty values at registration.",
    "path": "Published artifact path.",
    "sha256": "SHA-256 checksum of the completed artifact.",
}


def _resolve_grid(region: Any, res: Any, crs: Any) -> dict[str, Any]:
    """Resolve the exact raster grid used by Point2PixelStream."""

    inc = float_or(parse_increments(res))
    if inc is None:
        raise ValueError(f"Unable to resolve side-stack resolution {res!r}")

    xcount, ycount, gt = region.geo_transform(x_inc=inc, y_inc=inc, node="grid")
    grid = FusionGrid(
        xcount,
        ycount,
        rasterio.transform.from_origin(gt[0], gt[3], gt[1], abs(gt[5])),
        crs,
    )
    result = grid.to_dict()
    result["resolution"] = list(grid.resolution)
    return result


def sidestack_provenance(entry):
    """Descriptive source tags; intentionally excluded from the cache digest."""
    metadata = entry.get("metadata") or {}
    survey_id = entry.get("survey_id") or metadata.get("survey_id")

    tags = {}
    identifier = source_id(entry) if entry.get("url") else None
    if identifier is not None:
        tags["GLOBATO_SOURCE_ID"] = str(identifier)

    if survey_id is not None and str(survey_id).strip():
        tags["GLOBATO_SURVEY_ID"] = str(survey_id)

    return tags


def _safe_basename(entry: Mapping[str, Any]) -> str:
    original = entry.get("_sidestack_source_dst_fn") or entry.get("dst_fn") or "stream"
    base = os.path.splitext(os.path.basename(str(original)))[0] or "stream"
    return re.sub(r"[^A-Za-z0-9._-]+", "_", base)


def sidestack_path(
    entry: Mapping[str, Any],
    cache_dir: str | os.PathLike[str] | None,
    digest: str,
) -> str:
    base_dir = Path(cache_dir or os.path.dirname(str(entry.get("dst_fn", "."))) or ".")
    base_dir.mkdir(parents=True, exist_ok=True)
    return str(base_dir / f"{_safe_basename(entry)}_{digest[:16]}_sidestack.tif")


def validate_sidestack(path, grid, digest):
    """Validate a cached FusionState against its expected grid and identity."""

    if not os.path.isfile(path):
        return False, "missing"

    try:
        with rasterio.open(path) as src:
            tags = src.tags()

            errors = fusion_state_schema_errors(src)
            if errors:
                return False, "; ".join(errors)

            if tags.get(SIDESTACK_HASH_TAG) != digest:
                return False, "cache identity mismatch"

            if (src.width, src.height) != (
                grid["width"],
                grid["height"],
            ):
                return False, "grid dimensions mismatch"

            expected_transform = rasterio.Affine(*grid["transform"])
            if src.transform != expected_transform:
                return False, "grid transform mismatch"

            expected_crs = CRS.from_wkt(grid["crs"]) if grid["crs"] else None

            if src.crs != expected_crs:
                return False, "CRS mismatch"

        if lineage_path(path).exists():
            read_lineage(path)

    except (OSError, ValueError, rasterio.errors.RasterioError) as exc:
        return False, f"unreadable cache: {exc}"

    return True, None


def read_fusion_state_stream(path: str):
    """Yield a cached FusionState TIFF as a standard raster stream."""

    with FusionStore.open(path) as store:
        src = store.dataset
        yield src.profile.copy()
        for window in store.windows():
            yield (
                window,
                window,
                store.read(window).data,
                None,
                src.window_transform(window),
            )


def _stable(value, depth=0):
    if depth > 32:
        raise TypeError(
            "Processing settings are cyclic or too deeply nested; "
            "provide a finite sidestack_identity on the hook"
        )
    if value is None or type(value) in (str, int, bool):
        return value

    if isinstance(value, float):
        return repr(value)

    if isinstance(value, (list, tuple)):
        return [_stable(v, depth + 1) for v in value]

    if isinstance(value, dict):
        return {
            str(k): _stable(v, depth + 1)
            for k, v in sorted(value.items())
            if not str(k).startswith("_") and k not in ("stream", "raster_stream")
        }

    if hasattr(value, "wkb_hex"):
        return {"wkb": value.normalize().wkb_hex}

    if hasattr(value, "sidestack_identity"):
        identity = getattr(value, "sidestack_identity")
        return _stable(identity() if callable(identity) else identity, depth + 1)
    try:
        data = vars(value)
    except TypeError:
        return str(value)

    return {
        "hook": getattr(value, "name", type(value).__name__),
        "config": {
            str(k): _stable(v, depth + 1)
            for k, v in sorted(data.items())
            if not str(k).startswith("_")
            and k
            not in (
                "logger",
                "stream",
                "raster_stream",
                "dataset",
                "results",
                "session",
                # Runtime execution context may reference the complete pipeline,
                # including modules and hooks, creating recursive object graphs.
                # It is not part of a hook's processing identity.
                "context",
                # Active module reference is runtime state, not configuration.
                "current_mod",
            )
        },
    }


def source_processing_identity(module, entry):
    """Reuse native dataset_id with explicit processing selectors; no new ID hash."""
    hooks = list(getattr(module, "hooks", ()) or ()) + list(
        entry.get("hooks", ()) or ()
    )
    selectors = dict(
        module=module.name,
        data_type=_stable(entry.get("data_type")),
        profile=_stable(entry.get("profile")),
        source_crs=_stable(entry.get("src_srs")),
        stack_partition=entry.get("stack_partition"),
        module_weight=_stable(getattr(module, "weight", None)),
        module_uncertainty=_stable(getattr(module, "uncertainty", None)),
        entry_weight=_stable(entry.get("weight")),
        entry_uncertainty=_stable(entry.get("uncertainty")),
        processing=_stable(hooks),
        source_claims=_stable(
            {
                k: entry.get(k)
                for k in (
                    "claim_required",
                    "claim_geometry",
                    "accepted_geometry",
                    "excluded_geometry",
                    "claim_priority",
                )
            }
        ),
    )
    native = dict(entry)
    path = Path(entry.get("dst_fn") or "")
    url = str(entry.get("url") or "")

    # Remote source identity must not depend on whether acquisition
    # has already materialized the local file.
    is_remote = url.startswith(("http://", "https://", "ftp://"))

    asset_hash = file_digest(path) if not is_remote and path.is_file() else None
    # asset_hash = file_digest(path) if path.is_file() else None
    selectors["asset_sha256"] = asset_hash
    if not native.get("url") and entry.get("dst_fn"):
        native["url"] = path.resolve().as_uri()

    if not native.get("checksum") and asset_hash:
        native["checksum"] = asset_hash

    return dict(
        native_dataset_id=dataset_id(native, **selectors),
        identity_checksum=native.get("checksum"),
        asset_sha256=asset_hash,
        upstream_contribution_id=_stable(entry.get("contribution_id")),
        selectors=selectors,
        identity_owner="fetchez.entry.dataset_id",
    )


def unique_source_contributions(entries):
    """Select completed native source contributions once, retaining URL aliases.

    Only the opt-in native processing identity participates. Different class,
    weight and partition selectors remain distinct. Equal identities must have
    exactly equal grid geometry and all seven statistics; conflicts fail before
    reduction. Legacy entries without that identity retain their normal behavior.
    """
    selected = []
    seen = {}
    for module, entry in entries:
        processing = entry.get("_sidestack_processing_identity") or {}
        key = processing.get("native_dataset_id")
        if not key:
            selected.append((module, entry))
            continue

        if key not in seen:
            seen[key] = entry
            selected.append((module, entry))
            continue

        original = seen[key]
        if original is entry:
            continue

        paths = []
        for candidate in (original, entry):
            path = Path((candidate.get("artifacts") or {}).get("side-stack") or "")
            receipt = candidate.get("_sidestack_receipt") or {}
            if (
                not path.is_file()
                or receipt.get("schema") != "globato.side_stack.receipt.v1"
                or receipt.get("processing_identity")
                != candidate.get("_sidestack_processing_identity")
                or Path(receipt.get("path") or "").resolve() != path.resolve()
                or receipt.get("sha256") != file_digest(path)
            ):
                raise ValueError(
                    "Duplicate source lacks a valid completed native side-stack receipt"
                )

            if (
                receipt.get("created_in_fresh_namespace")
                and path.parent.name == receipt.get("namespace")
                and (path.parent / "receipt.json").exists()
            ):
                verify_fusion_receipt(path)

            paths.append(path)
        with rasterio.open(paths[0]) as a, rasterio.open(paths[1]) as b:
            if (
                (a.crs, a.transform, a.shape, a.count, a.dtypes, a.descriptions)
                != (b.crs, b.transform, b.shape, b.count, b.dtypes, b.descriptions)
                or a.count != len(FUSION_BANDS)
                or a.descriptions != tuple(FUSION_BANDS)
            ):
                raise ValueError(
                    "Conflicting grids for one native processing identity; declare distinct source partitions"
                )

            for _, window in a.block_windows(1):
                if a.read(window=window).tobytes() != b.read(window=window).tobytes():
                    raise ValueError(
                        "Conflicting statistics for one native processing identity; declare distinct source partitions"
                    )

        aliases = original.setdefault("_sidestack_aliases", [])
        aliases.append(
            dict(
                source_file=str(entry.get("dst_fn") or ""),
                source_url=entry.get("url"),
                side_stack=str(paths[1].resolve()),
                sha256=entry["_sidestack_receipt"]["sha256"],
                native_dataset_id=key,
                comparison="exact_seven_band_state",
            )
        )
        aliases.extend(entry.get("_sidestack_aliases", []))
        logger.info("Native source alias selected once: %s", entry.get("dst_fn"))

    return selected


def sidestack_cache_key(entry, grid, *, processing=None):
    modifiers = {} if processing is None else {"processing": processing}
    identity = dataset_id(
        entry,
        grid=grid,
        fusion_version=FUSION_STATE_VERSION,
        sidestack_version=SIDESTACK_CACHE_VERSION,
        **modifiers,
    )
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16]


def _cache_hit(path, grid, digest, layout, integrity):
    if layout == "bundle":
        cache, key = side_stack_cache(path, digest, integrity=integrity)
        try:
            bundle = cache.get(
                key, validator=side_stack_validator(grid, digest, validate_sidestack)
            )
        except ArtifactIntegrityError as exc:
            logger.warning("Ignoring invalid managed side-stack: %s", exc)
            # Do not hide corruption by falling back to a legacy file.
            return None, None

        if bundle is not None:
            return str(bundle.path), bundle

    valid, _ = validate_sidestack(path, grid, digest)
    return (path, None) if valid else (None, None)


def _set_cache_options(hook, layout, integrity):
    if layout not in {"legacy", "bundle"}:
        raise ValueError("cache_layout must be legacy or bundle")

    if integrity not in {"sha256", "size"}:
        raise ValueError("cache_integrity must be sha256 or size")

    hook._cache_layout = layout
    hook._cache_integrity = integrity


def _register_side_stack(hook, entry, path, bundle=None):
    entry["_sidestack_path"] = str(path)
    entry.setdefault("artifacts", {})["side-stack"] = str(path)
    publish_artifact(
        hook,
        "side-stack",
        path,
        fusion=True,
        bundle=bundle,
        metadata={"role": "side-stack"},
    )


class SideStackCheck(FetchHook):
    """Manifest-stage side-stack lookup.

    A valid hit installs a lazy FusionState raster stream directly on the entry.
    The original ``dst_fn`` is retained for source identity/provenance.
    ``cache_layout=bundle`` checks the managed cache first, then legacy flat
    files if no managed generation exists. Use the same layout in side_stack.
    """

    name = "side_stack_check"
    meta_stage = "manifest"

    def __init__(
        self,
        res="1s",
        crs="EPSG:4326",
        cache_dir=None,
        *,
        cache_layout="legacy",
        cache_integrity="sha256",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.res = res
        self.crs = crs
        self.cache_dir = cache_dir
        _set_cache_options(self, cache_layout, cache_integrity)

    def run(self, entries):
        for mod, entry in entries:
            region = getattr(mod, "region", None)
            if not region:
                continue

            entry.setdefault("_sidestack_source_dst_fn", entry.get("dst_fn"))

            cache_dir = self.cache_dir or getattr(
                mod,
                "_outdir",
                getattr(mod, "outdir", None),
            )

            grid = _resolve_grid(region, self.res, self.crs)
            processing = source_processing_identity(mod, entry)

            digest = sidestack_cache_key(entry, grid, processing=processing)

            cache_path = sidestack_path(entry, cache_dir, digest)

            entry["_sidestack_processing_identity"] = processing
            entry["_sidestack_hash"] = digest
            entry["_sidestack_path"] = cache_path
            # entry["_sidestack_path"] = sidestack_path(
            #     entry, cache_dir, digest
            # )

            hit_path, bundle = _cache_hit(
                cache_path, grid, digest, self._cache_layout, self._cache_integrity
            )

            if hit_path is not None:
                cache_path = hit_path
                logger.debug("Side-stack hit: %s", os.path.basename(cache_path))
                entry["_sidestack_hit"] = True
                entry["stream"] = read_fusion_state_stream(cache_path)
                entry["stream_type"] = "raster-stream"
                entry["data_type"] = "fusion-state"
                _register_side_stack(self, entry, cache_path, bundle)
            else:
                entry["_sidestack_hit"] = False
                (entry.get("artifacts") or {}).pop("side-stack", None)
                if os.path.exists(cache_path):
                    logger.debug(
                        "Ignoring invalid side-stack %s (%s)",
                        os.path.basename(cache_path),
                        "cache validation failed",
                    )

        return entries


class SideStackGenerate(FetchHook):
    """Generate per-source FusionState grids from incoming point streams.

    By default, existing side-stack caches may be reused. ``cache_layout=bundle``
    enables Fetchez-managed immutable generations for new ordinary cache misses.
    ``cache_integrity=sha256`` verifies every managed hit; ``size`` is weaker.

    When fresh=True, generate a new side-stack without reusing an
    existing cached result. Processing distinctions recorded in the
    entry's contribution metadata are reflected through dataset_id.

    A completion receipt (_sidestack_receipt) is published only
    after the input stream has been fully consumed and the output
    raster has been successfully finalized. Optional JSON-compatible
    entry['_sidestack_context'] metadata is preserved in the receipt
    for downstream consumers.

    Overlapping input chunks are accumulated rather than overwritten,
    ensuring all measurements contribute to the resulting FusionState.
    The writer cache version is incremented to invalidate older
    side-stacks created with the previous overwrite behavior.
    """

    name = "side_stack"
    meta_stage = "stream"

    def __init__(
        self,
        res="1s",
        crs="EPSG:4326",
        cache_dir=None,
        compress=True,
        skip_entry=None,
        *,
        fresh=False,
        cache_layout="legacy",
        cache_integrity="sha256",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.res = res
        self.crs = crs
        self.cache_dir = cache_dir
        _set_cache_options(self, cache_layout, cache_integrity)
        self.compress = str2bool(compress)
        self.fresh = str2bool(fresh)
        self.skip_entry = skip_entry
        self._writers = WeakSet()

    def _cache_stream(
        self,
        raster_stream,
        cache_path: str,
        *,
        digest: str,
        grid: dict,
        entry: dict,
        provenance: dict | None = None,
        replace_existing: bool = False,
        receipt: dict | None = None,
        managed_build=None,
    ):
        """Write FusionState atomically while yielding identical chunks onward."""

        profile = next(raster_stream)
        expected_crs = CRS.from_wkt(grid["crs"]) if grid["crs"] else None
        if CRS.from_user_input(profile["crs"]) != expected_crs:
            raise ValueError(
                "Side-stack source CRS differs from the build CRS. Apply "
                "stream_reproject before side_stack or stack_qc; changing a CRS "
                "label is not a transformation."
                f"\nExpected: {expected_crs} "
                f"\nGot: {CRS.from_user_input(profile['crs'])}"
            )

        if (
            profile["width"],
            profile["height"],
            profile["transform"],
            profile["count"],
        ) != (
            grid["width"],
            grid["height"],
            rasterio.Affine(*grid["transform"]),
            len(FUSION_BANDS),
        ):
            raise ValueError(
                "Side-stack input must use the build's exact native FusionState grid"
            )

        yield profile

        cache_dir = os.path.dirname(os.path.abspath(cache_path))
        os.makedirs(cache_dir, exist_ok=True)

        from globato.elevation.fusion.identity import contribution_from_processing
        from globato.elevation.fusion.lineage import (
            make_lineage,
            write_lineage,
            publish_lineage,
            remove_artifact,
        )

        workspace = None
        if managed_build is not None:
            # ArtifactCache owns this staging directory and its cleanup.
            tmp_path = cache_path
        else:
            workspace = ArtifactWorkspace(cache_dir, prefix=".sidestack-")
            workspace.__enter__()
            if workspace.path is not None:
                tmp_path = str(workspace.path / "state.tif")
        try:
            with FusionAccumulator(
                FusionGrid.from_profile(profile),
                tmp_path,
                sparse=True,
                compress="lzw" if self.compress else None,
                tags={
                    "GLOBATO_SIDESTACK_VERSION": str(SIDESTACK_CACHE_VERSION),
                    SIDESTACK_HASH_TAG: digest,
                    **sidestack_provenance(entry),
                },
            ) as accumulator:
                point_count = 0
                for chunk in raster_stream:
                    window, buff_win, data, ndv, transform = chunk
                    data = np.asarray(data, dtype=np.float64)
                    state = FusionState(data)
                    accumulator.add_state(state, window)
                    point_count += int(np.sum(state["count"]))
                    yield window, buff_win, data, ndv, transform
                accumulator.store.update_tags(GLOBATO_POINT_COUNT=str(point_count))

            processing = entry.get("_sidestack_processing_identity") or {}
            native = processing.get("native_dataset_id")
            contribution = contribution_from_processing(processing) if native else None
            reference: dict[str, Any] = {
                "role": "observations",
                "identity_basis": "native_processing",
            }
            if native:
                reference["native_dataset_id"] = native
                # Persist explicit selectors, not arbitrary hook configs (which
                # may contain credentials or transient state).
                selectors = processing.get("selectors") or {}
                reference["processing"] = {
                    key: selectors[key]
                    for key in (
                        "module",
                        "data_type",
                        "source_crs",
                        "stack_partition",
                        "module_weight",
                        "module_uncertainty",
                        "entry_weight",
                        "entry_uncertainty",
                        "asset_sha256",
                    )
                    if key in selectors
                }
                if processing.get("identity_checksum"):
                    reference["dataset_id"] = str(processing["identity_checksum"])
                elif entry.get("url") and not str(entry["url"]).startswith("file://"):
                    reference["dataset_id"] = dataset_id({"url": entry["url"]})

            if entry.get("url"):
                reference["source_id"] = source_id(entry)

            record = make_lineage(
                FusionGrid.from_profile(profile),
                "side-stack",
                [reference],
                settings={
                    "legacy_cache_key": digest,
                    "cache_version": SIDESTACK_CACHE_VERSION,
                },
                contribution=contribution,
                opaque=not bool(native),
            )
            write_lineage(tmp_path, record)
            if getattr(getattr(self, "context", None), "cancelled", False):
                raise FetchCancelled("Side-stack publication cancelled")

            # Concurrent misses may have produced this same cache entry.
            # Publish once so another build's copy stays stable.
            bundle = None
            if managed_build is not None:
                bundle = managed_build.commit(
                    primary=Path(cache_path).name,
                    companions={Path(cache_path).name + ".lineage.json": "lineage"},
                    artifact_id=record["artifact_id"],
                    metadata={"datatype": "FUSION_STATE"},
                )
                cache_path = str(bundle.path)
            else:
                with FileLock(cache_path + ".lock"):
                    if getattr(getattr(self, "context", None), "cancelled", False):
                        raise FetchCancelled("Side-stack publication cancelled")
                    valid, _ = validate_sidestack(cache_path, grid, digest)
                    if valid and not replace_existing:
                        remove_artifact(tmp_path)
                    else:
                        os.replace(tmp_path, cache_path)
                        publish_lineage(tmp_path, cache_path)

            if receipt is not None:
                # Fresh Stack QC outputs already have an isolated directory.
                # Retain its native entry receipt, adding a generic persistent
                # receipt without changing the legacy source-claim contract.
                if receipt.get("created_in_fresh_namespace"):
                    root = Path(cache_path).resolve().parent
                    if root.name != receipt.get("namespace"):
                        raise ValueError(
                            "Fresh side-stack receipt requires its isolated namespace"
                        )

                    from globato.elevation.fusion.lineage import read_lineage

                    bound = read_lineage(cache_path)
                    generic = ArtifactReceipt.create(
                        root,
                        cache_key=make_id(
                            "globato:side-stack-fresh:v1", digest, root.name, length=32
                        ),
                        primary=Path(cache_path).name,
                        companions={Path(cache_path).name + ".lineage.json": "lineage"},
                        artifact_id=bound["artifact_id"],
                        metadata={"datatype": "FUSION_STATE", "fresh": True},
                    )
                    generic.write(root)
                    bundle = ArtifactBundle(root, generic)

                entry["_sidestack_receipt"] = {
                    **receipt,
                    "path": str(Path(cache_path).resolve()),
                    "sha256": bundle.receipt.primary.sha256
                    if bundle is not None
                    else file_digest(cache_path),
                }
            _register_side_stack(self, entry, cache_path, bundle)
            logger.debug("Side-stack cached: %s", os.path.basename(cache_path))

        finally:
            if workspace is not None:
                workspace.__exit__(None, None, None)

    def _managed_stream(self, raster_stream, cache_path, *, digest, grid, entry):
        cache, key = side_stack_cache(
            cache_path, digest, integrity=self._cache_integrity
        )
        context = getattr(self, "context", None)
        try:
            with cache.build(
                key,
                validator=side_stack_validator(grid, digest, validate_sidestack),
                repair=True,
                cancelled=lambda: bool(getattr(context, "cancelled", False)),
            ) as build:
                if not build.hit:
                    yield from self._cache_stream(
                        raster_stream,
                        str(build.path / Path(cache_path).name),
                        digest=digest,
                        grid=grid,
                        entry=entry,
                        managed_build=build,
                    )
                    return

                bundle = build.bundle
            # Immutable completed generations can be read without a build lock.
            entry["_sidestack_hit"] = True
            _register_side_stack(self, entry, bundle.path, bundle)
            yield from read_fusion_state_stream(str(bundle.path))
        except ArtifactBuildCancelled as exc:
            raise FetchCancelled(str(exc)) from exc

    def teardown(self):
        # Fetchez also tears down after interrupted stream consumption. Close
        # retained writers so suspended generators release their cache locks.
        for writer in list(self._writers):
            writer.close()
        self._writers.clear()

    def run(self, entries):
        point_to_state = Point2PixelStream(
            x_inc=self.res,
            y_inc=self.res,
        )

        for mod, entry in entries:
            if self.skip_entry and entry.get(self.skip_entry):
                continue
            if self.fresh and (
                entry.get("_sidestack_hit") or entry.get("_sidestack_path")
            ):
                raise ValueError("Fresh side_stack requires an unbound source stream")
            if entry.get("_sidestack_hit"):
                continue

            region = getattr(mod, "region", None)
            if not region or not self.is_point_stream(entry):
                continue

            stream_crs = CRS.from_user_input(entry.get("src_srs", "EPSG:4326"))
            target_crs = CRS.from_user_input(self.crs) if self.crs else None
            if stream_crs != target_crs:
                raise ValueError(
                    f"side_stack input CRS {stream_crs} differs from grid CRS "
                    f"{target_crs}; add stream_reproject before side_stack"
                )

            cache_dir = self.cache_dir or getattr(
                mod,
                "_outdir",
                getattr(mod, "outdir", None),
            )

            grid = _resolve_grid(region, self.res, self.crs)
            receipt = None

            if self.fresh:
                # Opt-in branch identity uses Fetchez's existing dataset_id;
                # no separate source registry or alternate rasterizer.
                processing = source_processing_identity(mod, entry)
                entry["_sidestack_processing_identity"] = processing
                base = Path(
                    cache_dir or os.path.dirname(str(entry.get("dst_fn", "."))) or "."
                )
                base.mkdir(parents=True, exist_ok=True)
                cache_dir = tempfile.mkdtemp(prefix="sidestack_", dir=base)
                entry["_sidestack_namespace"] = Path(cache_dir).name
                entry["_sidestack_registered"] = True

                # Build a completion receipt for a freshly generated side-stack.

                # The receipt records the originating source, processing identity,
                # registered source claims, caller-supplied context, output artifact,
                # and its SHA-256 checksum.

                # A receipt is attached to the entry only after the input stream has
                # completed successfully and the output raster has been finalized
                # and published.

                # Receipts are currently in-memory entry metadata, not persistent
                # sidecar files. They support downstream artifact validation but do
                # not guarantee that the source or output remains unchanged afterward.

                receipt = {
                    "schema": "globato.side_stack.receipt.v1",
                    "created_in_fresh_namespace": True,
                    "sink": "globato.side_stack",
                    "namespace": entry["_sidestack_namespace"],
                    "source_file": str(entry.get("dst_fn") or ""),
                    "processing_identity": processing,
                    "context": json.loads(
                        json.dumps(entry.get("_sidestack_context", {}), sort_keys=True)
                    ),
                    "registered_claims": {
                        "entry_weight": entry.get("weight"),
                        "entry_uncertainty": entry.get("uncertainty"),
                        "module_weight": getattr(mod, "weight", None),
                        "module_uncertainty": getattr(mod, "uncertainty", None),
                    },
                }
                receipt = json.loads(json.dumps(receipt, sort_keys=True))
                digest = sidestack_cache_key(entry, grid, processing=processing)
                cache_path = sidestack_path(entry, cache_dir, digest)
                entry["_sidestack_hash"] = digest
                entry["_sidestack_path"] = cache_path
                entry.pop("_sidestack_receipt", None)
            else:
                processing = entry.get("_sidestack_processing_identity")
                digest = entry.get("_sidestack_hash")
                cache_path = entry.get("_sidestack_path")

                if not processing or not digest or not cache_path:
                    processing = source_processing_identity(mod, entry)
                    digest = sidestack_cache_key(entry, grid, processing=processing)
                    cache_path = sidestack_path(entry, cache_dir, digest)

                    entry["_sidestack_processing_identity"] = processing
                    entry["_sidestack_hash"] = digest
                    entry["_sidestack_path"] = cache_path

            layout = "legacy" if self.fresh else self._cache_layout
            hit_path, bundle = _cache_hit(
                cache_path, grid, digest, layout, self._cache_integrity
            )

            if hit_path is not None:
                cache_path = hit_path
                entry["_sidestack_hit"] = True
                entry["stream"] = read_fusion_state_stream(cache_path)
                entry["stream_type"] = "raster-stream"
                entry["data_type"] = "fusion-state"
                _register_side_stack(self, entry, cache_path, bundle)
                continue

            logger.debug(
                "Side-stack miss; generating %s",
                os.path.basename(cache_path),
            )

            fusion_stream = point_to_state._stream_wrapper(
                entry["stream"],
                entry=entry,
                region=region,
            )

            if layout == "bundle":
                entry["stream"] = self._managed_stream(
                    fusion_stream, cache_path, digest=digest, grid=grid, entry=entry
                )
            else:
                entry["stream"] = self._cache_stream(
                    fusion_stream,
                    cache_path,
                    digest=digest,
                    grid=grid,
                    entry=entry,
                    provenance=sidestack_provenance(entry),
                    receipt=receipt,
                )

            self._writers.add(entry["stream"])
            entry["stream_type"] = "raster-stream"
            entry["data_type"] = "fusion-state"
            # Completed artifact association is installed on stream exhaustion.
            if layout == "legacy":
                # Historical stream adapters may inspect the planned path.
                entry.setdefault("artifacts", {})["side-stack"] = cache_path
            else:
                entry.setdefault("artifacts", {}).pop("side-stack", None)

        return entries
