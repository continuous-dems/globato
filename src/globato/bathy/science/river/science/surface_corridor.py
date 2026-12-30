"""Solved river-corridor ownership on the raster solve grid.

This module owns the scientific domain question: which canonical NHDArea cells
are supported by the finite solved river network and can therefore receive a
2-D river surface.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, cast

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from rasterio.windows import Window
from pyproj import Transformer
from shapely.geometry import box
from shapely.geometry.base import BaseGeometry
from shapely.ops import transform as shp_transform
from scipy.ndimage import label

from globato.bathy.science.river.science.artifact_validation import (
    RIVER_CANONICAL_FLOW_LAYER,
    RIVER_CANONICAL_POLYGON_LAYER,
    validate_mask_raster,
)
from globato.bathy.science.river.science.nhdarea_association import (
    ZONE_COLUMN,
    associate_flows_to_nhdarea,
    traversed_nhdarea_parts,
)
from globato.bathy.science.river.science.river_context import RiverWorkflowContext
from globato.bathy.science.river.science.source_preparation.river_network import (
    NHD_AREA_SUPPORTED_COLUMN,
)
from globato.bathy.science.river.science.stage_results import (
    GridStageResult,
    SolveDomainStageResult,
)
from globato.bathy.science.river.science.topology import canonical_edge_id_value
from globato.bathy.science.shared.coastal_domain import read_aligned_mask


_FOUR_CONNECTED_STRUCTURE = np.array(
    [[0, 1, 0], [1, 1, 1], [0, 1, 0]],
    dtype=np.uint8,
)


def corridor_components_touched_by(
    corridor: np.ndarray,
    support_mask: np.ndarray,
) -> tuple[np.ndarray, dict[str, int]]:
    """Return four-connected corridor components touched by ``support_mask``.

    This helper owns only raster connectivity. Callers own the scientific meaning
    of the support mask and the failure reason when nothing is retained.
    """

    corridor_bool = np.asarray(corridor, dtype=bool)
    support_bool = np.asarray(support_mask, dtype=bool)
    if corridor_bool.shape != support_bool.shape:
        raise ValueError("river_corridor_component_support_shape_mismatch")
    components, component_count = label(
        corridor_bool,
        structure=_FOUR_CONNECTED_STRUCTURE,
    )
    retained_ids = np.unique(components[corridor_bool & support_bool])
    retained_ids = retained_ids[retained_ids > 0]
    keep = np.zeros(int(component_count) + 1, dtype=bool)
    if retained_ids.size:
        keep[retained_ids.astype(np.int64)] = True
    retained = keep[components]
    candidate_pixels = int(np.count_nonzero(corridor_bool))
    retained_pixels = int(np.count_nonzero(retained))
    return retained, {
        "candidate_component_count": int(component_count),
        "retained_component_count": int(retained_ids.size),
        "removed_fragment_count": int(component_count) - int(retained_ids.size),
        "candidate_corridor_pixels": candidate_pixels,
        "retained_corridor_pixels": retained_pixels,
        "removed_fragment_pixels": candidate_pixels - retained_pixels,
    }


def _read_required_layer(gpkg_path: Path, layer_name: str) -> gpd.GeoDataFrame:
    """Read one required canonical-network layer without hiding I/O failures."""
    try:
        names = set(gpd.list_layers(gpkg_path)["name"].astype(str))
    except (OSError, RuntimeError, ValueError) as exc:
        raise RuntimeError(
            f"river_surface_canonical_network_unreadable:{gpkg_path}"
        ) from exc
    if layer_name not in names:
        raise RuntimeError(
            f"river_surface_missing_canonical_layer:{layer_name}:{gpkg_path}"
        )
    try:
        gdf = gpd.read_file(gpkg_path, layer=layer_name)
    except (OSError, RuntimeError, ValueError) as exc:
        raise RuntimeError(
            f"river_surface_canonical_layer_unreadable:{layer_name}:{gpkg_path}"
        ) from exc
    if gdf is None or "geometry" not in gdf.columns:
        raise RuntimeError(
            f"river_surface_canonical_layer_invalid:{layer_name}:{gpkg_path}"
        )
    gdf = gdf.loc[gdf.geometry.notnull() & ~gdf.geometry.is_empty].copy()
    if gdf.empty:
        raise RuntimeError(
            f"river_surface_canonical_layer_empty:{layer_name}:{gpkg_path}"
        )
    if gdf.crs is None:
        raise RuntimeError(
            f"river_surface_canonical_layer_crs_missing:{layer_name}:{gpkg_path}"
        )
    return gdf


def _normalize_to_crs(gdf: gpd.GeoDataFrame, target_crs: str) -> gpd.GeoDataFrame:
    out = gdf.copy()
    if out.crs is None:
        raise RuntimeError("river_surface_input_crs_missing")
    if not target_crs:
        raise RuntimeError("river_surface_target_crs_missing")
    if str(out.crs) == str(target_crs):
        return out
    try:
        src_crs = str(out.crs)
        tx = Transformer.from_crs(src_crs, str(target_crs), always_xy=True)
        out = out.set_geometry(
            out.geometry.apply(
                lambda geom: (
                    shp_transform(tx.transform, geom)
                    if geom is not None and not geom.is_empty
                    else geom
                )
            )
        )
        out = out.set_crs(str(target_crs), allow_override=True)
    except Exception as exc:
        raise RuntimeError("river_surface_crs_transform_failed") from exc
    return out


def _read_canonical_flows(path: Path) -> gpd.GeoDataFrame:
    try:
        layers = gpd.list_layers(path)
        names = set(layers["name"].tolist())
    except (OSError, RuntimeError, ValueError) as exc:
        raise RuntimeError(
            f"river_workflow_corridor_canonical_network_unreadable:{path}"
        ) from exc
    if RIVER_CANONICAL_FLOW_LAYER not in names:
        raise RuntimeError(
            "river_workflow_corridor_missing_canonical_flow_layer:"
            f"{RIVER_CANONICAL_FLOW_LAYER}:{path}"
        )
    flows = gpd.read_file(path, layer=RIVER_CANONICAL_FLOW_LAYER)
    flows = flows[flows.geometry.notnull() & ~flows.geometry.is_empty].copy()
    if flows.empty:
        raise RuntimeError(f"river_workflow_corridor_empty_canonical_flows:{path}")
    return flows


def _grid_resolution_m(ds: rasterio.io.DatasetReader) -> float:
    return float(max(abs(float(ds.transform.a)), abs(float(ds.transform.e))))


def _modeled_canonical_flows(frame: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Exclude topology-only canonical reaches from 2-D river ownership."""

    if NHD_AREA_SUPPORTED_COLUMN not in frame.columns:
        raise ValueError("river_network_missing_nhdarea_supported")
    values = pd.to_numeric(frame[NHD_AREA_SUPPORTED_COLUMN], errors="coerce").fillna(0)
    return frame.loc[values.astype(int).ne(0)].copy()


def _canonical_nhdarea_polygons_for_flows(
    polygons: gpd.GeoDataFrame,
    canonical_flows: gpd.GeoDataFrame,
) -> gpd.GeoDataFrame:
    """Return NHDArea parts truly traversed by the active canonical edges."""

    if polygons.empty or canonical_flows.empty:
        return polygons.iloc[0:0].copy()
    modeled_flows = _modeled_canonical_flows(canonical_flows)
    if modeled_flows.empty:
        return polygons.iloc[0:0].copy()
    association = associate_flows_to_nhdarea(modeled_flows, polygons)
    return traversed_nhdarea_parts(association)


def _select_canonical_nhdarea_polygons(
    polygons: gpd.GeoDataFrame,
    canonical_flows: gpd.GeoDataFrame,
) -> tuple[BaseGeometry, dict[str, float | int | str | None]]:
    """Retain full channel polygons genuinely traversed by the active canonical reaches."""

    canonical_length_m = float(canonical_flows.length.sum())
    if canonical_length_m <= 0.0:
        raise RuntimeError("river_workflow_corridor_zero_length_canonical_network")

    selected = _canonical_nhdarea_polygons_for_flows(polygons, canonical_flows)
    if selected.empty:
        raise RuntimeError(
            "river_canonical_nhdarea_corridor_missing_after_supported_network_selection"
        )
    selected_union = selected.geometry.union_all()
    if selected_union is None or selected_union.is_empty:
        raise RuntimeError("river_workflow_corridor_empty_selected_polygon_union")

    polygon_area_m2 = float(selected.area.sum())
    equivalent_half_width_m = polygon_area_m2 / max(2.0 * canonical_length_m, 1.0)
    return selected_union, {
        "canonical_reach_count": int(len(canonical_flows)),
        "selected_polygon_count": int(len(selected)),
        "canonical_network_length_m": canonical_length_m,
        "retained_polygon_area_m2": polygon_area_m2,
        "equivalent_half_width_m": float(equivalent_half_width_m),
        "polygon_selection_rule": "active_edge_interior_traversal",
        "corridor_source": "canonical_stream_river_nhdarea",
        "width_limiter_m": None,
    }


def _active_surface_flows(
    *,
    canonical_flows: gpd.GeoDataFrame,
    backbone: gpd.GeoDataFrame,
    target_crs: str,
    active_bounds,
) -> gpd.GeoDataFrame:
    """Return only canonical edges represented by the finite solved backbone."""

    if "edge_id" not in backbone.columns:
        raise RuntimeError("river_surface_backbone_missing_edge_id")
    active_keys = set(backbone["edge_id"].astype(str))
    flows = _normalize_to_crs(_modeled_canonical_flows(canonical_flows), target_crs)
    flows = flows.loc[
        flows.geometry.notnull()
        & ~flows.geometry.is_empty
        & flows.geometry.intersects(active_bounds)
    ].copy()
    if flows.empty or not active_keys:
        return flows.iloc[0:0].copy()
    canonical_keys = pd.Series(
        [canonical_edge_id_value(row) for _, row in flows.iterrows()],
        index=flows.index,
        dtype=object,
    )
    return flows.loc[canonical_keys.astype(str).isin(active_keys)].copy()


def rasterize_surface_association_zones(
    *,
    canonical_network_path: Path,
    backbone: gpd.GeoDataFrame,
    grid_path: Path,
    active_window: Window,
    corridor: np.ndarray,
) -> tuple[np.ndarray, gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Prepare active NHDArea zones for single-owner surface translation.

    Midpoint association supplies each edge's preferred polygon at ambiguous
    junction boundaries. The later centerline rasterizer chooses one owning
    longitudinal profile for each retained polygon part from actual interior
    traversal; this function only prepares the polygon-zone raster and associated
    solved flows used by that decision.
    """

    polygons = _read_required_layer(
        canonical_network_path, RIVER_CANONICAL_POLYGON_LAYER
    )
    if polygons.empty:
        raise RuntimeError("river_surface_empty_canonical_nhdarea_polygons")
    canonical_flows = _read_canonical_flows(canonical_network_path)
    with rasterio.open(grid_path) as ds:
        target_crs = str(ds.crs)
        active_bounds = box(*ds.window_bounds(active_window))
        flows = _active_surface_flows(
            canonical_flows=canonical_flows,
            backbone=backbone,
            target_crs=target_crs,
            active_bounds=active_bounds,
        )
        if flows.empty:
            raise RuntimeError("river_surface_no_active_canonical_flows_for_zones")
        polygons = _normalize_to_crs(polygons, target_crs)
        polygons = polygons.loc[polygons.geometry.intersects(active_bounds)].copy()
        association = associate_flows_to_nhdarea(flows, polygons)
        if association.matched_flow_count <= 0:
            raise RuntimeError("river_surface_no_active_nhdarea_association_zones")
        if association.unmatched_flow_count > 0:
            raise RuntimeError(
                "river_surface_active_flow_missing_nhdarea_association:"
                f"flows={association.unmatched_flow_count}"
            )
        selected = traversed_nhdarea_parts(association)
        if selected.empty:
            raise RuntimeError("river_surface_empty_nhdarea_association_zones")
        shapes = [
            (cast(BaseGeometry, record.geometry), int(getattr(record, ZONE_COLUMN)))
            for record in selected.itertuples(index=False)
        ]
        labels = rasterize(
            shapes,
            out_shape=(int(active_window.height), int(active_window.width)),
            transform=ds.window_transform(active_window),
            fill=0,
            dtype="int32",
            all_touched=True,
        )
    labels = np.where(np.asarray(corridor, dtype=bool), labels, 0).astype(np.int32)
    missing = np.asarray(corridor, dtype=bool) & (labels <= 0)
    if np.any(missing):
        raise RuntimeError(
            "river_surface_corridor_cells_without_nhdarea_association_zone:"
            f"pixels={int(np.count_nonzero(missing))}"
        )
    return labels, association.flows, association.polygon_parts


def _build_canonical_corridor_mask(
    *,
    canonical_network_path: Path,
    grid_path: Path,
    active_edge_ids: set[str] | None = None,
) -> tuple[np.ndarray, dict[str, float | int | str | None]]:
    polygons = _read_required_layer(
        canonical_network_path, RIVER_CANONICAL_POLYGON_LAYER
    )
    if polygons.empty:
        raise RuntimeError("river_workflow_corridor_empty_canonical_polygons")
    canonical_flows = _modeled_canonical_flows(
        _read_canonical_flows(canonical_network_path)
    )
    if canonical_flows.empty:
        raise RuntimeError("river_workflow_corridor_no_nhdarea_supported_flows")
    if active_edge_ids is not None:
        active_keys = {str(value) for value in active_edge_ids}
        canonical_keys = pd.Series(
            [canonical_edge_id_value(row) for _, row in canonical_flows.iterrows()],
            index=canonical_flows.index,
            dtype=object,
        )
        canonical_flows = canonical_flows.loc[
            canonical_keys.astype(str).isin(active_keys)
        ].copy()
        if canonical_flows.empty:
            raise RuntimeError("river_workflow_corridor_no_active_numerical_flows")
    with rasterio.open(grid_path) as dataset:
        polygons_work = _normalize_to_crs(polygons, str(dataset.crs))
        flows_work = _normalize_to_crs(canonical_flows, str(dataset.crs))
        grid_footprint = box(
            float(dataset.bounds.left),
            float(dataset.bounds.bottom),
            float(dataset.bounds.right),
            float(dataset.bounds.top),
        ).buffer(
            _grid_resolution_m(dataset) * 1.5, cap_style="square", join_style="mitre"
        )
        polygons_work = polygons_work.loc[
            polygons_work.geometry.intersects(grid_footprint)
        ].copy()
        if polygons_work.empty:
            raise RuntimeError(
                "river_workflow_corridor_no_polygons_in_active_raster_solve"
            )
        corridor_geometry, summary = _select_canonical_nhdarea_polygons(
            polygons_work,
            flows_work,
        )
        if corridor_geometry is None or corridor_geometry.is_empty:
            raise RuntimeError("river_workflow_corridor_empty_canonical_polygon_domain")
        mask = rasterize(
            [(corridor_geometry, 1)],
            out_shape=(dataset.height, dataset.width),
            transform=dataset.transform,
            fill=0,
            dtype="uint8",
            all_touched=True,
        )
    return mask > 0, summary


def _write_corridor_mask(mask: np.ndarray, template_path: Path, dst_path: Path) -> None:
    with rasterio.open(template_path) as template_ds:
        profile = template_ds.profile.copy()
        for k in ("blockxsize", "blockysize", "BLOCKXSIZE", "BLOCKYSIZE"):
            profile.pop(k, None)
        profile.update(dtype="uint8", nodata=0, count=1, compress="deflate")
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        if dst_path.exists():
            dst_path.unlink()
        with rasterio.open(dst_path, "w", **profile) as out_ds:
            out_ds.write(np.asarray(mask, dtype=np.uint8), 1)
            out_ds.update_tags(
                CORRIDOR_SOURCE="finite_solved_flowline_owned_components",
                PROVIDER_OWNERSHIP="supported_components_only",
            )


def _rasterize_active_solved_flowlines(
    *,
    canonical_network_path: Path,
    grid_path: Path,
    active_edge_ids: set[str],
) -> np.ndarray:
    """Rasterize canonical modeled flowlines represented by the solved backbone."""

    flows = _modeled_canonical_flows(_read_canonical_flows(canonical_network_path))
    if flows.empty or not active_edge_ids:
        raise RuntimeError("river_workflow_corridor_no_active_solved_flowlines")
    keys = pd.Series(
        [canonical_edge_id_value(row) for _, row in flows.iterrows()],
        index=flows.index,
        dtype=object,
    )
    flows = flows.loc[keys.astype(str).isin({str(v) for v in active_edge_ids})].copy()
    if flows.empty:
        raise RuntimeError("river_workflow_corridor_no_active_solved_flowlines")
    with rasterio.open(grid_path) as grid_ds:
        flows = _normalize_to_crs(flows, str(grid_ds.crs))
        mask = rasterize(
            [
                (geometry, 1)
                for geometry in flows.geometry
                if geometry is not None and not geometry.is_empty
            ],
            out_shape=(grid_ds.height, grid_ds.width),
            transform=grid_ds.transform,
            fill=0,
            dtype="uint8",
            all_touched=True,
        )
    return mask > 0


def run_corridor_stage(
    ctx: RiverWorkflowContext,
    solve_result: SolveDomainStageResult,
    grid_result: GridStageResult,
    backbone: gpd.GeoDataFrame,
) -> tuple[Path, dict[str, Any]]:
    """Write provider ownership from finite solved canonical flowline geometry."""

    if backbone.empty:
        raise RuntimeError("river_workflow_corridor_missing_finite_backbone")
    required_backbone = {"edge_id", "bed_backbone_z_m", "wse_proxy_z_m"}
    missing_backbone = sorted(required_backbone.difference(backbone.columns))
    if missing_backbone:
        raise ValueError(
            "river_workflow_corridor_backbone_missing_columns:"
            + ",".join(missing_backbone)
        )
    finite_backbone = (
        np.isfinite(
            pd.to_numeric(backbone["bed_backbone_z_m"], errors="coerce").to_numpy(
                dtype=float
            )
        )
        & np.isfinite(
            pd.to_numeric(backbone["wse_proxy_z_m"], errors="coerce").to_numpy(
                dtype=float
            )
        )
        & backbone.geometry.notnull().to_numpy(dtype=bool)
        & ~backbone.geometry.is_empty.to_numpy(dtype=bool)
    )
    backbone = backbone.loc[finite_backbone].copy()
    if backbone.empty:
        raise RuntimeError("river_workflow_corridor_missing_finite_backbone")
    active_edge_ids = set(backbone["edge_id"].astype(str).tolist())

    corridor, summary = _build_canonical_corridor_mask(
        canonical_network_path=Path(solve_result.canonical_network_path),
        grid_path=Path(grid_result.solve_grid_template_path),
        active_edge_ids=active_edge_ids,
    )
    guidance_path = ctx.cfg.river_guidance_mask
    if guidance_path is None or not Path(guidance_path).is_file():
        raise RuntimeError("river_workflow_corridor_missing_prepared_guidance_domain")
    with rasterio.open(grid_result.solve_grid_template_path) as grid_ds:
        prepared_domain = (
            read_aligned_mask(guidance_path, grid_ds, fill_value=0, dtype="uint8") > 0
        )
    candidate_corridor_count = int(np.count_nonzero(corridor))
    corridor &= prepared_domain
    domain_clipped_count = candidate_corridor_count - int(np.count_nonzero(corridor))
    logging.getLogger(ctx.logger_name).info(
        "[RIVER][CORRIDOR] Applied prepared river domain: candidate_pixels=%d "
        "retained_pixels=%d excluded_estuary_transition_bank_pixels=%d",
        candidate_corridor_count,
        int(np.count_nonzero(corridor)),
        domain_clipped_count,
    )

    solved_flowline_mask = _rasterize_active_solved_flowlines(
        canonical_network_path=Path(solve_result.canonical_network_path),
        grid_path=Path(grid_result.solve_grid_template_path),
        active_edge_ids=active_edge_ids,
    )
    corridor, ownership_summary = corridor_components_touched_by(
        corridor, solved_flowline_mask
    )
    corridor_count = int(ownership_summary["retained_corridor_pixels"])
    if corridor_count <= 0:
        raise RuntimeError(
            "river_workflow_corridor_no_solved_flowline_owned_components"
        )
    logging.getLogger(ctx.logger_name).info(
        "[RIVER][CORRIDOR][OWNERSHIP] candidate_components=%s "
        "solved_flowline_components=%s excluded_components=%s candidate_pixels=%s "
        "retained_pixels=%s excluded_pixels=%s",
        ownership_summary["candidate_component_count"],
        ownership_summary["retained_component_count"],
        ownership_summary["removed_fragment_count"],
        ownership_summary["candidate_corridor_pixels"],
        ownership_summary["retained_corridor_pixels"],
        ownership_summary["removed_fragment_pixels"],
    )
    _write_corridor_mask(
        corridor,
        grid_result.solve_grid_template_path,
        ctx.paths.river_corridor_solve,
    )
    validate_mask_raster(
        raster_path=ctx.paths.river_corridor_solve,
        template_path=grid_result.solve_grid_template_path,
    )
    return ctx.paths.river_corridor_solve, {
        "corridor_pixel_count": corridor_count,
        "corridor_source": "finite_solved_flowline_owned_components",
        "canonical_reach_count": cast(int, summary["canonical_reach_count"]),
    }


__all__ = [
    "corridor_components_touched_by",
    "rasterize_surface_association_zones",
    "run_corridor_stage",
]
