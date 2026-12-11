"""Current canonical river scientific-product cache."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import shutil
from typing import Any, Mapping

import geopandas as gpd
import rasterio
from fetchez.utils.identity import canonical_json

from globato.bathy.science.river.science.artifact_validation import (
    RIVER_CANONICAL_FLOW_LAYER,
    RIVER_CANONICAL_POLYGON_LAYER,
)
from globato.bathy.science.shared.files import write_json
from globato.utils import sha256_file
from globato.bathy.science.river.science.river_context import RiverWorkflowContext
from globato.bathy.science.shared.identity import (
    RIVER_SCIENTIFIC_PRODUCTS,
    canonical_fingerprint,
    stable_file_content_identity,
    stable_raster_data_science_identity,
    stable_raster_mask_science_identity,
)

# Version of the measured-grid materialization represented in the cache.
AUTHORITATIVE_TEMPLATE_CACHE_VERSION = (
    "cudem_template_materialization_v18_compact_source_footprints"
)


def stabilize_canonical_resolution_m(
    raw_resolution_m: float, *, quantum_m: float = 0.01
) -> float:
    raw = float(raw_resolution_m)
    quantum = float(quantum_m)
    if not math.isfinite(raw) or raw <= 0.0:
        raise ValueError("canonical_resolution_m_must_be_positive_finite")
    if not math.isfinite(quantum) or quantum <= 0.0:
        raise ValueError("canonical_resolution_quantum_m_must_be_positive_finite")
    snapped = round(round(raw / quantum) * quantum, 6)
    if snapped <= 0.0:
        raise ValueError("canonical_resolution_m_snapped_non_positive")
    return float(snapped)


def river_science_code_fingerprint() -> str:
    return RIVER_SCIENTIFIC_PRODUCTS.fingerprint


def build_river_network_identity_tag(
    *,
    river_system_id: str | None,
    solve_aoi: str,
    selected_reach_count: int | None,
    network_path: Path,
) -> dict[str, Any]:
    # Compare network contents because equivalent GeoPackages can differ in
    # their container metadata after materialization.
    layers = {}
    for layer in (RIVER_CANONICAL_FLOW_LAYER, RIVER_CANONICAL_POLYGON_LAYER):
        frame = gpd.read_file(network_path, layer=layer)
        attributes = frame.drop(columns=frame.geometry.name)
        attributes["geometry_wkb"] = frame.geometry.to_wkb(hex=True)
        layers[layer] = (
            str(frame.crs),
            attributes.to_json(orient="split", index=False, double_precision=15),
        )
    return {
        "solve_geometry": canonical_fingerprint(layers),
        "river_system_id": str(river_system_id)
        if river_system_id is not None
        else None,
        "solve_aoi": str(solve_aoi),
        "selected_reach_count": int(selected_reach_count)
        if selected_reach_count is not None
        else None,
    }


def river_cache_identity_payload(
    *,
    river_system_id: str | None,
    solve_aoi: str,
    projected_crs: str,
    target_resolution_m: float,
    network_identity: dict[str, Any],
    source_signature: str,
    river_settings: dict[str, Any],
) -> dict[str, Any]:
    return {
        "river_system_id": str(river_system_id)
        if river_system_id is not None
        else None,
        "solve_aoi": str(solve_aoi),
        "projected_crs": str(projected_crs),
        "target_resolution_m": float(target_resolution_m),
        "network_identity": dict(network_identity),
        "source_signature": str(source_signature),
        "river_settings": river_settings,
        "river_science_code_fingerprint": river_science_code_fingerprint(),
    }


def river_cache_key(**identity_values: Any) -> str:
    encoded = json.dumps(
        river_cache_identity_payload(**identity_values),
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:20]


def river_cache_root(*, cache_root: Path, cache_key: str) -> Path:
    return Path(cache_root) / "river_workflow_canonical" / str(cache_key)


RIVER_PRODUCT_CACHE_SCHEMA = "RiverProductCache/v20"

# The cache owns reusable scientific files, not Python stage-result classes.
# These names are stable scientific products; implementation objects may change
# without changing the cache representation.
_CACHE_ARTIFACT_FIELDS = (
    "centerline_points",
    "centerline_authoritative_bed_points",
    "centerline_observed_offset_points",
    "centerline_modeled_offset_points",
    "centerline_bed_backbone_points",
    "river_corridor_solve",
    "river_primary_surface_solve",
    "river_support_confidence_solve",
    "river_surface_uncertainty_solve",
)


_REQUIRED_SCIENCE_METRIC_COUNTS = (
    ("wse", "centerline_record_count"),
    ("wse", "centerline_supported_count"),
    ("wse", "finite_wse_count"),
    ("measured_bed", "record_count"),
    ("measured_bed", "finite_bed_count"),
    ("observed_offsets", "candidate_count"),
    ("observed_offsets", "retained_count"),
    ("observed_offsets", "finite_count"),
    ("observed_offsets", "excluded_count"),
    ("modeled_offsets", "record_count"),
    ("modeled_offsets", "finite_count"),
    ("backbone", "record_count"),
    ("backbone", "finite_backbone_count"),
    ("surface", "continuous_centerline_pixels"),
    ("surface", "finite_surface_pixels"),
    ("surface", "corridor_pixels"),
)


def _science_metrics_valid(metrics: Mapping[str, Any]) -> bool:
    """Return true only for the summary fields consumed on a cache hit."""

    for section, key in _REQUIRED_SCIENCE_METRIC_COUNTS:
        values = metrics.get(section)
        if not isinstance(values, Mapping) or key not in values:
            return False
        try:
            count = int(values[key])
        except (TypeError, ValueError, OverflowError):
            return False
        if count < 0:
            return False
    return True


def _grid_identity(path: Path) -> dict[str, Any]:
    with rasterio.open(path) as dataset:
        return {
            "path": str(path),
            "width": int(dataset.width),
            "height": int(dataset.height),
            "crs": str(dataset.crs),
            "transform": [float(value) for value in tuple(dataset.transform)[:6]],
        }


def _same_grid(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    keys = ("width", "height", "crs", "transform")
    return all(left.get(key) == right.get(key) for key in keys)


def _cache_artifact(*, source: Path, root: Path, name: str) -> Path:
    source = Path(source)
    if not source.is_file():
        raise FileNotFoundError(f"river_product_cache_missing_artifact:{name}:{source}")
    suffix = "".join(source.suffixes) or source.suffix
    destination = root / f"{name}{suffix}"
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source.resolve() != destination.resolve():
        shutil.copy2(source, destination)
    return destination


def _artifact_hashes_match(payload: Mapping[str, Any]) -> bool:
    artifacts = payload.get("artifacts")
    hashes = payload.get("artifact_sha256")
    if not isinstance(artifacts, Mapping) or set(artifacts) != set(
        _CACHE_ARTIFACT_FIELDS
    ):
        return False
    if not isinstance(hashes, Mapping) or set(hashes) != set(_CACHE_ARTIFACT_FIELDS):
        return False
    for name in _CACHE_ARTIFACT_FIELDS:
        path = Path(str(artifacts[name]))
        if not path.is_file() or sha256_file(path) != str(hashes[name]):
            return False
    return True


def load_river_product_cache(
    ctx: RiverWorkflowContext,
) -> dict[str, Any] | None:
    """Load validated reusable river artifacts and their scientific summaries."""

    index_path = Path(ctx.product_cache_index_path)
    if not index_path.is_file():
        return None
    try:
        payload = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    if payload.get("schema_version") != RIVER_PRODUCT_CACHE_SCHEMA:
        return None
    if payload.get("cache_key") != ctx.product_cache_key:
        return None
    if (
        payload.get("river_science_code_fingerprint")
        != river_science_code_fingerprint()
    ):
        return None
    cached_grid = payload.get("solve_grid")
    if not isinstance(cached_grid, Mapping):
        return None
    if not _same_grid(cached_grid, _grid_identity(Path(ctx.grid_template_path))):
        return None
    metrics = payload.get("science_metrics")
    if not isinstance(metrics, Mapping) or not _science_metrics_valid(metrics):
        return None
    if not _artifact_hashes_match(payload):
        return None
    return {
        "artifacts": {
            name: Path(str(payload["artifacts"][name]))
            for name in _CACHE_ARTIFACT_FIELDS
        },
        "science_metrics": dict(metrics),
    }


def materialize_river_product_cache(
    ctx: RiverWorkflowContext,
    cached: Mapping[str, Any],
) -> dict[str, Any]:
    """Copy validated cached products into the normal run-owned output paths."""

    artifacts = cached.get("artifacts")
    if not isinstance(artifacts, Mapping):
        raise RuntimeError("river_product_cache_missing_artifacts")
    for name in _CACHE_ARTIFACT_FIELDS:
        source = Path(str(artifacts[name]))
        destination = Path(getattr(ctx.paths, name))
        destination.parent.mkdir(parents=True, exist_ok=True)
        if source.resolve() != destination.resolve():
            temporary = destination.with_suffix(destination.suffix + ".tmp")
            temporary.unlink(missing_ok=True)
            shutil.copy2(source, temporary)
            temporary.replace(destination)
    metrics = cached.get("science_metrics")
    if not isinstance(metrics, Mapping):
        raise RuntimeError("river_product_cache_missing_science_metrics")
    return dict(metrics)


def write_river_product_cache(
    *,
    ctx: RiverWorkflowContext,
    science_metrics: Mapping[str, Any],
) -> Path:
    """Cache the expensive river scientific files plus concise summary metrics."""

    if not _science_metrics_valid(science_metrics):
        raise ValueError("river_product_cache_invalid_science_metrics")

    root = Path(ctx.product_cache_root)
    root.mkdir(parents=True, exist_ok=True)
    artifacts: dict[str, str] = {}
    hashes: dict[str, str] = {}
    for name in _CACHE_ARTIFACT_FIELDS:
        cached = _cache_artifact(
            source=Path(getattr(ctx.paths, name)),
            root=root,
            name=name,
        )
        artifacts[name] = str(cached)
        hashes[name] = sha256_file(cached)
    payload = {
        "schema_version": RIVER_PRODUCT_CACHE_SCHEMA,
        "cache_key": ctx.product_cache_key,
        "river_system_id": ctx.canonical_system_id,
        "solve_aoi": ctx.solve_aoi,
        "solve_grid": _grid_identity(Path(ctx.grid_template_path)),
        "river_science_code_fingerprint": river_science_code_fingerprint(),
        "artifacts": artifacts,
        "artifact_sha256": hashes,
        "science_metrics": dict(science_metrics),
    }

    return write_json(ctx.product_cache_index_path, payload, sort_keys=True)


# Canonical authoritative-source identity
@dataclass(frozen=True, kw_only=True)
class CanonicalSourceSignature:
    measured_raster_path: Path
    source_signature: str


def _raster_source_identity(
    path: Path | None,
    *,
    mask: bool = False,
) -> dict[str, Any] | None:
    """Return path- and container-independent scientific raster identity."""

    if path is None:
        return None
    candidate = Path(path)
    if not candidate.is_file():
        return {"kind": "raster_source", "exists": False}
    identity = (
        stable_raster_mask_science_identity(candidate)
        if mask
        else stable_raster_data_science_identity(candidate)
    )
    if not mask:
        with rasterio.open(candidate) as dataset:
            identity["band_descriptions"] = dataset.descriptions
    return {"kind": "raster_source", "exists": True, "identity": identity}


def resolve_canonical_source_signature(cfg: Any) -> CanonicalSourceSignature:
    """Build the application-prepared authoritative-source cache identity."""

    measured_raster = Path(cfg.measured_values).expanduser().resolve()
    source_signature = canonical_json(
        {
            "authoritative_measured_raster": _raster_source_identity(measured_raster),
            "authoritative_measured_mask": _raster_source_identity(
                cfg.measured_mask, mask=True
            ),
            "river_guidance_mask": _raster_source_identity(
                Path(cfg.river_guidance_mask).expanduser().resolve()
                if cfg.river_guidance_mask is not None
                else None,
                mask=True,
            ),
            "bed_osm_topology": stable_file_content_identity(cfg.bed_osm_topology)
            if cfg.bed_osm_topology is not None
            else None,
            "connected_water_mask": _raster_source_identity(
                cfg.source_connected_water_mask, mask=True
            ),
            "estuary_transition_mask": _raster_source_identity(
                cfg.estuary_transition_mask, mask=True
            ),
            "authoritative_materialization_cache_version": AUTHORITATIVE_TEMPLATE_CACHE_VERSION,
        }
    )
    return CanonicalSourceSignature(
        measured_raster_path=measured_raster,
        source_signature=source_signature,
    )
