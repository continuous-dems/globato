"""Select and cache the one connected river system used by river science.

Source preparation keeps the clipped NHDPlus HR topology intact and marks the
reaches that genuinely traverse Stream/River NHDArea interior. This module is
the sole owner of the next decision: which connected hydrographic system belongs
to the requested export AOI (or an explicit canonical seed AOI). It writes one
stable canonical GeoPackage schema consumed by every downstream river stage.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import shutil
from typing import Any, Mapping

from filelock import FileLock
import geopandas as gpd
import pandas as pd
from pyproj import CRS, Transformer
from shapely.geometry import box
from shapely.ops import transform

from globato.bathy.science.river.science.artifact_validation import (
    RIVER_CANONICAL_FLOW_LAYER,
    RIVER_CANONICAL_POLYGON_LAYER,
    validate_river_canonical_network_gpkg,
)
from globato.bathy.science.river.science.nhdarea_association import (
    ZONE_COLUMN,
    associate_flows_to_nhdarea,
    traversed_nhdarea_parts,
)
from globato.bathy.science.river.science.source_preparation.river_network import (
    NHD_AREA_SUPPORTED_COLUMN,
    RiverProviderNotApplicableError,
)
from globato.utils import sha256_file
from globato.bathy.science.shared.identity import (
    RIVER_CANONICAL_DOMAIN,
    canonical_fingerprint,
)
from globato.bathy.science.shared.spatial import (
    aoi_contains,
    format_aoi_wesn,
    require_aoi_wesn,
)

log = logging.getLogger(__name__)

CANONICAL_DOMAIN_CACHE_SCHEMA = "RiverCanonicalDomainCache/v9"
SCAFFOLD_FLOW_LAYER = "graph_edges"
SCAFFOLD_STREAM_RIVER_AREA_LAYER = "nhdarea_clip"
SCAFFOLD_NHDAREA_CONTEXT_LAYER = "nhdarea_aoi"
CANONICAL_NHDAREA_CONTEXT_LAYER = "nhdarea_context"


@dataclass(frozen=True)
class CanonicalRiverSolveDomainResult:
    canonical_system_id: str
    export_aoi: str
    canonical_solve_aoi: str
    selected_reach_count: int
    canonical_network_gpkg: Path


def _expand_aoi(aoi: str, halo_km: float) -> str:
    west, east, south, north = require_aoi_wesn(aoi)
    if halo_km <= 0:
        return format_aoi_wesn((west, east, south, north))
    halo_deg_lat = halo_km / 111.32
    mid_lat = max(min((south + north) / 2.0, 89.0), -89.0)
    halo_deg_lon = halo_km / max(111.32 * math.cos(math.radians(mid_lat)), 1.0)
    return format_aoi_wesn(
        (
            west - halo_deg_lon,
            east + halo_deg_lon,
            south - halo_deg_lat,
            north + halo_deg_lat,
        )
    )


def _clip_aoi_to_container(candidate: str, container: str, *, must_contain: str) -> str:
    cw, ce, cs, cn = require_aoi_wesn(str(candidate))
    kw, ke, ks, kn = require_aoi_wesn(str(container))
    clipped = format_aoi_wesn((max(cw, kw), min(ce, ke), max(cs, ks), min(cn, kn)))
    try:
        require_aoi_wesn(clipped)
    except ValueError:
        return str(candidate)
    if not aoi_contains(clipped, str(must_contain)):
        return str(candidate)
    return clipped


def active_raster_solve_aoi_for_export(
    *,
    export_aoi: str,
    source_domain_aoi: str | None,
    explicit_raster_solve_aoi: str | None,
    cfg: Any | None = None,
) -> str:
    """Return the dense raster AOI: export AOI plus the configured halo."""
    export_aoi = str(export_aoi)
    if explicit_raster_solve_aoi:
        return str(explicit_raster_solve_aoi)

    halo_km = float(getattr(getattr(cfg, "river", None), "active_raster_halo_km", 1.0))
    active = _expand_aoi(export_aoi, halo_km)
    if source_domain_aoi and aoi_contains(str(source_domain_aoi), export_aoi):
        active = _clip_aoi_to_container(
            active, str(source_domain_aoi), must_contain=export_aoi
        )
    if not aoi_contains(active, export_aoi):
        raise RuntimeError("river_active_raster_solve_aoi_must_contain_export_aoi")
    return active


def select_canonical_seed_aoi(export_aoi: str, cfg: Any | None = None) -> str:
    """Use one explicit seed override when supplied; otherwise seed from export."""

    explicit = getattr(cfg, "canonical_seed_aoi", None)
    return str(explicit or export_aoi)


def _source_network(ctx: Any) -> Path:
    value = getattr(ctx, "network_gpkg", None)
    if not value:
        raise RuntimeError("canonical_river_scaffold_unavailable")
    path = Path(value)
    if not path.is_file() or path.stat().st_size <= 0:
        raise RuntimeError(f"canonical_river_scaffold_unavailable:{path}")
    return path


def _read_required_layer(path: Path, layer: str) -> gpd.GeoDataFrame:
    names = set(gpd.list_layers(path)["name"].tolist())
    if layer not in names:
        raise RuntimeError(f"river_scaffold_missing_layer:{layer}")
    frame = gpd.read_file(path, layer=layer)
    if frame.empty or "geometry" not in frame:
        raise RuntimeError(f"river_scaffold_empty_layer:{layer}")
    return frame[frame.geometry.notna() & ~frame.geometry.is_empty].copy()


def _nhdarea_supported_mask(frame: gpd.GeoDataFrame) -> pd.Series:
    """Return the required explicit 2-D modeled-reach ownership mask."""

    if NHD_AREA_SUPPORTED_COLUMN not in frame.columns:
        raise ValueError("river_network_missing_nhdarea_supported")
    values = frame[NHD_AREA_SUPPORTED_COLUMN]
    if pd.api.types.is_bool_dtype(values.dtype):
        return values.fillna(False).astype(bool)
    numeric = pd.to_numeric(values, errors="coerce")
    return numeric.fillna(0).astype(int).ne(0)


def _nhdarea_supported_reaches(frame: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    return frame.loc[_nhdarea_supported_mask(frame)].copy()


def _aoi_geometry(aoi: str, crs: Any):
    west, east, south, north = require_aoi_wesn(aoi)
    geom = box(west, south, east, north)
    if crs is None:
        return geom
    target = CRS.from_user_input(str(crs))
    if target.to_epsg() in {4269, 4326}:
        source = CRS.from_epsg(4269 if target.to_epsg() == 4269 else 4326)
    else:
        source = CRS.from_epsg(4326)
    if source == target:
        return geom
    transformer = Transformer.from_crs(source, target, always_xy=True)
    return transform(transformer.transform, geom)


def _primary_seed_ids(reaches: gpd.GeoDataFrame, seed_geom) -> set[int]:
    """Seed the hydrologically strongest connected system intersecting the AOI.

    Rank each reach by its NHD hydrologic strength multiplied by the fraction
    of that reach inside the requested AOI. This keeps a large river that only
    grazes the AOI from defeating the local mainstem without a hard overlap
    threshold.
    """

    if reaches.empty or "_rowid" not in reaches.columns:
        return set()
    work = reaches.copy()
    work["_seed_overlap"] = work.geometry.apply(
        lambda geom: (
            float(geom.intersection(seed_geom).length)
            if geom is not None and not geom.is_empty
            else 0.0
        )
    )
    work["_seed_overlap_fraction"] = work.apply(
        lambda row: (
            float(row["_seed_overlap"]) / float(row.geometry.length)
            if row.geometry is not None
            and not row.geometry.is_empty
            and float(row.geometry.length) > 0.0
            else 0.0
        ),
        axis=1,
    )
    for source, target in (
        ("drainage_area_sqkm", "_drainage_rank"),
        ("stream_order", "_order_rank"),
    ):
        work[target] = (
            pd.to_numeric(work[source], errors="coerce").fillna(0.0)
            if source in work.columns
            else 0.0
        )
    work["_aoi_drainage_rank"] = work["_drainage_rank"] * work["_seed_overlap_fraction"]
    work["_aoi_order_rank"] = work["_order_rank"] * work["_seed_overlap_fraction"]

    if "component_id" in work.columns and work["component_id"].notna().any():
        component_rank = (
            work.loc[work["component_id"].notna()]
            .groupby("component_id", sort=True, dropna=True)
            .agg(
                _aoi_drainage=("_aoi_drainage_rank", "max"),
                _aoi_order=("_aoi_order_rank", "max"),
                _total_overlap=("_seed_overlap", "sum"),
            )
            .reset_index()
        )
        if not component_rank.empty:
            component_rank = component_rank.sort_values(
                ["_aoi_drainage", "_aoi_order", "_total_overlap", "component_id"],
                ascending=[False, False, False, True],
                kind="mergesort",
            )
            work = work.loc[
                work["component_id"] == component_rank.iloc[0]["component_id"]
            ].copy()

    row = work.sort_values(
        ["_aoi_drainage_rank", "_aoi_order_rank", "_seed_overlap", "_rowid"],
        ascending=[False, False, False, True],
        kind="mergesort",
    ).iloc[0]
    return {int(row["_rowid"])}


def _select_connected_component(
    lines: gpd.GeoDataFrame, seed_ids: set[int]
) -> gpd.GeoDataFrame:
    if not {"from_node", "to_node"}.issubset(lines.columns):
        raise ValueError("network_missing_required_columns")
    work = lines.copy()
    if "_rowid" not in work.columns:
        work["_rowid"] = range(len(work))
    selected_ids = {int(value) for value in seed_ids}
    frontier: set[Any] = set()
    seed = work[work["_rowid"].isin(selected_ids)]
    for column in ("from_node", "to_node"):
        frontier.update(value for value in seed[column].tolist() if pd.notna(value))
    while frontier:
        mask = (
            work["from_node"].isin(frontier) | work["to_node"].isin(frontier)
        ) & ~work["_rowid"].isin(selected_ids)
        newly_selected = work[mask]
        if newly_selected.empty:
            break
        selected_ids.update(int(value) for value in newly_selected["_rowid"].tolist())
        frontier = set()
        for column in ("from_node", "to_node"):
            frontier.update(
                value for value in newly_selected[column].tolist() if pd.notna(value)
            )
    return work[work["_rowid"].isin(selected_ids)].drop(columns="_rowid").copy()


def _to_epsg4269(frame: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    if frame.crs is None:
        raise ValueError("network_missing_crs")
    if CRS.from_user_input(frame.crs).to_epsg() == 4269:
        return frame.copy()
    return frame.to_crs("EPSG:4269")


def _solve_aoi_from_reaches(selected: gpd.GeoDataFrame) -> str:
    west, south, east, north = _to_epsg4269(selected).total_bounds.tolist()
    return format_aoi_wesn((float(west), float(east), float(south), float(north)))


def _selected_network_fingerprint(selected: gpd.GeoDataFrame) -> str:
    work = selected.copy()
    sort_columns = [
        column
        for column in ("component_id", "edge_id", "reach_id", "from_node", "to_node")
        if column in work.columns
    ]
    if sort_columns:
        work = work.sort_values(sort_columns, kind="mergesort")
    records: list[dict[str, Any]] = []
    for _, row in work.iterrows():
        geom = row.geometry
        records.append(
            {
                **{
                    column: None if pd.isna(row[column]) else str(row[column])
                    for column in sort_columns
                },
                "geometry_sha256": (
                    hashlib.sha256(geom.wkb).hexdigest()
                    if geom is not None and not geom.is_empty
                    else None
                ),
            }
        )
    return canonical_fingerprint({"records": records})


def _canonical_system_id(selected: gpd.GeoDataFrame, canonical_solve_aoi: str) -> str:
    payload = {
        "algorithm": RIVER_CANONICAL_DOMAIN.to_dict(),
        "canonical_solve_aoi": canonical_solve_aoi,
        "selected_network": _selected_network_fingerprint(selected),
    }
    return f"river_system_{canonical_fingerprint(payload)[:20]}"


def _canonical_polygons(
    *,
    source: Path,
    selected: gpd.GeoDataFrame,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    stream_river = _read_required_layer(source, SCAFFOLD_STREAM_RIVER_AREA_LAYER)
    context = _read_required_layer(source, SCAFFOLD_NHDAREA_CONTEXT_LAYER)
    target_crs = selected.crs
    if target_crs is None:
        raise ValueError("river_canonical_selected_network_missing_crs")
    if stream_river.crs != target_crs:
        stream_river = stream_river.to_crs(target_crs)

    # The canonical flow layer may include topology-only NHD reaches that connect
    # modeled Stream/River reaches through an areal waterbody/artificial path.
    # Only explicitly NHDArea-supported reaches own 2-D channel polygons.
    modeled = _nhdarea_supported_reaches(selected)
    if modeled.empty:
        raise RuntimeError("canonical_river_system_has_no_nhdarea_supported_reaches")
    association = associate_flows_to_nhdarea(modeled, stream_river)
    if association.unmatched_flow_count > 0:
        missing = association.flows.loc[
            association.flows[ZONE_COLUMN] <= 0, "edge_id"
        ].astype(str)
        raise RuntimeError(
            "canonical_river_system_selected_edge_missing_nhdarea:"
            f"edges={association.unmatched_flow_count}:"
            f"edge_ids={','.join(missing.head(5).tolist())}"
        )
    stream_river = traversed_nhdarea_parts(association).drop(
        columns=[ZONE_COLUMN], errors="ignore"
    )
    if stream_river.empty:
        raise RuntimeError("canonical_river_system_has_no_stream_river_nhdarea")
    return stream_river, context


def _write_canonical_network(ctx: Any, selected: gpd.GeoDataFrame) -> Path:
    source = _source_network(ctx)
    polygons, context = _canonical_polygons(source=source, selected=selected)
    destination = Path(ctx.paths.canonical_solve_network)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.unlink(missing_ok=True)
    selected.to_file(destination, layer=RIVER_CANONICAL_FLOW_LAYER, driver="GPKG")
    polygons.to_file(destination, layer=RIVER_CANONICAL_POLYGON_LAYER, driver="GPKG")
    context.to_file(destination, layer=CANONICAL_NHDAREA_CONTEXT_LAYER, driver="GPKG")
    validate_river_canonical_network_gpkg(destination)
    return destination


def _resolve_export_aoi(ctx: Any) -> str:
    raw = str(getattr(ctx, "export_aoi", "") or "").strip()
    if not raw:
        raise ValueError("missing_export_aoi")
    return format_aoi_wesn(require_aoi_wesn(raw))


def build_canonical_river_solve_domain(ctx: Any) -> CanonicalRiverSolveDomainResult:
    """Select one connected river topology anchored by NHDArea-supported reaches."""

    export_aoi = _resolve_export_aoi(ctx)
    seed_aoi = str(getattr(ctx, "seed_aoi", None) or export_aoi)
    source = _source_network(ctx)
    lines = _read_required_layer(source, SCAFFOLD_FLOW_LAYER)
    lines = lines.copy()
    lines["_rowid"] = range(len(lines))

    modeled_lines = _nhdarea_supported_reaches(lines)
    export_geom = _aoi_geometry(export_aoi, lines.crs)
    export_reaches = modeled_lines[
        modeled_lines.geometry.intersects(export_geom)
    ].copy()
    if export_reaches.empty:
        raise RiverProviderNotApplicableError(
            "no_export_intersecting_stream_river_nhdarea_reaches",
            "no Stream/River-NHDArea-supported reach intersects the export AOI",
        )

    seed_geom = _aoi_geometry(seed_aoi, lines.crs)
    seed_reaches = modeled_lines[modeled_lines.geometry.intersects(seed_geom)].copy()
    if seed_reaches.empty:
        seed_reaches = export_reaches
        seed_geom = export_geom
    selected = _select_connected_component(
        lines,
        _primary_seed_ids(seed_reaches, seed_geom),
    )
    if selected.empty:
        raise RuntimeError("canonical_river_component_selection_empty")

    # An explicit seed may point at a nearby but unrelated system. The export
    # AOI remains authoritative for applicability: a topology-only connector
    # touching the AOI is not enough; the selected component must contain a
    # modeled NHDArea-supported reach there.
    selected_modeled = _nhdarea_supported_reaches(selected)
    if selected_modeled.empty or not bool(
        selected_modeled.geometry.intersects(export_geom).any()
    ):
        selected = _select_connected_component(
            lines,
            _primary_seed_ids(export_reaches, export_geom),
        )
        selected_modeled = _nhdarea_supported_reaches(selected)
    if (
        selected.empty
        or selected_modeled.empty
        or not bool(selected_modeled.geometry.intersects(export_geom).any())
    ):
        raise RuntimeError("canonical_river_component_does_not_reach_export_aoi")

    selected = selected.drop(columns="_rowid", errors="ignore")
    canonical_solve_aoi = _solve_aoi_from_reaches(selected)
    network = _write_canonical_network(ctx, selected)
    system_id = _canonical_system_id(selected, canonical_solve_aoi)
    return CanonicalRiverSolveDomainResult(
        canonical_system_id=system_id,
        export_aoi=export_aoi,
        canonical_solve_aoi=canonical_solve_aoi,
        selected_reach_count=int(len(selected)),
        canonical_network_gpkg=network,
    )


def canonical_domain_cache_identity(ctx: Any) -> dict[str, Any] | None:
    cfg = getattr(ctx, "cfg", None)
    cache_root = getattr(cfg, "cache_root", None)
    if cache_root in (None, ""):
        return None
    source = _source_network(ctx)
    stat = source.stat()
    return {
        "schema": CANONICAL_DOMAIN_CACHE_SCHEMA,
        "algorithm": RIVER_CANONICAL_DOMAIN.to_dict(),
        "network": {"size": int(stat.st_size), "sha256": sha256_file(source)},
        "export_aoi": _resolve_export_aoi(ctx),
        "seed_aoi": str(getattr(ctx, "seed_aoi", None) or _resolve_export_aoi(ctx)),
    }


def _cache_paths(ctx: Any, identity: Mapping[str, Any]) -> tuple[str, Path, Path, Path]:
    key = canonical_fingerprint(dict(identity))[:20]
    root = Path(ctx.cfg.cache_root) / "river_scaffold"
    source = _source_network(ctx)
    try:
        relative = source.resolve().relative_to(root.resolve())
        scaffold_entry = root / relative.parts[0]
    except (ValueError, IndexError):
        scaffold_entry = root / f"external_{str(identity['network']['sha256'])[:20]}"
    entry = scaffold_entry / "canonical_domains" / key
    return key, entry, entry / "canonical_network.gpkg", entry / "canonical_domain.json"


def _valid_cache(
    network: Path,
    metadata: Path,
    *,
    key: str,
    identity: Mapping[str, Any],
) -> tuple[bool, dict[str, Any]]:
    if not network.is_file() or not metadata.is_file():
        return False, {}
    try:
        payload = json.loads(metadata.read_text(encoding="utf-8"))
        if payload.get("schema") != CANONICAL_DOMAIN_CACHE_SCHEMA:
            return False, {}
        if payload.get("cache_key") != key or payload.get("identity") != dict(identity):
            return False, {}
        recorded = payload["network"]
        result = payload["result"]
        stat = network.stat()
        if int(recorded["size"]) != int(stat.st_size):
            return False, {}
        if sha256_file(network) != str(recorded["sha256"]):
            return False, {}
        if int(result["selected_reach_count"]) <= 0:
            return False, {}
        require_aoi_wesn(str(result["canonical_solve_aoi"]))
        validate_river_canonical_network_gpkg(network)
        flows = gpd.read_file(network, layer=RIVER_CANONICAL_FLOW_LAYER)
        if len(flows) != int(result["selected_reach_count"]):
            return False, {}
        if _selected_network_fingerprint(flows) != str(
            recorded["selected_fingerprint"]
        ):
            return False, {}
        return True, payload
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        return False, {}


def _materialize_cache(
    ctx: Any, cached: Path, payload: Mapping[str, Any]
) -> CanonicalRiverSolveDomainResult:
    destination = Path(ctx.paths.canonical_solve_network)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.partial.{os.getpid()}")
    try:
        shutil.copy2(cached, temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    result = payload["result"]
    return CanonicalRiverSolveDomainResult(
        canonical_system_id=str(result["canonical_system_id"]),
        export_aoi=str(result["export_aoi"]),
        canonical_solve_aoi=str(result["canonical_solve_aoi"]),
        selected_reach_count=int(result["selected_reach_count"]),
        canonical_network_gpkg=destination,
    )


def _publish_cache(
    result: CanonicalRiverSolveDomainResult,
    *,
    entry: Path,
    network: Path,
    metadata: Path,
    key: str,
    identity: Mapping[str, Any],
) -> None:
    temporary = entry.with_name(f".{entry.name}.tmp.{os.getpid()}")
    shutil.rmtree(temporary, ignore_errors=True)
    temporary.mkdir(parents=True, exist_ok=True)
    try:
        cached_network = temporary / network.name
        shutil.copy2(result.canonical_network_gpkg, cached_network)
        flows = gpd.read_file(cached_network, layer=RIVER_CANONICAL_FLOW_LAYER)
        stat = cached_network.stat()
        payload = {
            "schema": CANONICAL_DOMAIN_CACHE_SCHEMA,
            "cache_key": key,
            "identity": dict(identity),
            "network": {
                "size": int(stat.st_size),
                "sha256": sha256_file(cached_network),
                "selected_fingerprint": _selected_network_fingerprint(flows),
            },
            "result": {
                "canonical_system_id": result.canonical_system_id,
                "export_aoi": result.export_aoi,
                "canonical_solve_aoi": result.canonical_solve_aoi,
                "selected_reach_count": result.selected_reach_count,
            },
        }
        cached_metadata = temporary / metadata.name
        cached_metadata.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        valid, _ = _valid_cache(
            cached_network,
            cached_metadata,
            key=key,
            identity=identity,
        )
        if not valid:
            raise RuntimeError("canonical_domain_cache_publication_validation_failed")
        shutil.rmtree(entry, ignore_errors=True)
        os.replace(temporary, entry)
    finally:
        shutil.rmtree(temporary, ignore_errors=True)


def load_or_build_canonical_river_solve_domain(
    ctx: Any,
    *,
    logger: logging.Logger,
) -> CanonicalRiverSolveDomainResult:
    identity = canonical_domain_cache_identity(ctx)
    if identity is None:
        return build_canonical_river_solve_domain(ctx)
    key, entry, cached_network, metadata = _cache_paths(ctx, identity)
    with FileLock(entry.with_suffix(".lock")):
        valid, payload = _valid_cache(
            cached_network,
            metadata,
            key=key,
            identity=identity,
        )
        if valid:
            logger.info("[RIVER][CANONICAL_DOMAIN_CACHE] HIT key=%s", key)
            return _materialize_cache(ctx, cached_network, payload)
        logger.info("[RIVER][CANONICAL_DOMAIN_CACHE] MISS key=%s", key)
        result = build_canonical_river_solve_domain(ctx)
        _publish_cache(
            result,
            entry=entry,
            network=cached_network,
            metadata=metadata,
            key=key,
            identity=identity,
        )
        return result


__all__ = [
    "CANONICAL_NHDAREA_CONTEXT_LAYER",
    "CanonicalRiverSolveDomainResult",
    "active_raster_solve_aoi_for_export",
    "build_canonical_river_solve_domain",
    "canonical_domain_cache_identity",
    "load_or_build_canonical_river_solve_domain",
    "select_canonical_seed_aoi",
]
