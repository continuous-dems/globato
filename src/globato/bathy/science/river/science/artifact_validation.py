from __future__ import annotations

from math import isclose
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from shapely.geometry import box
from globato.bathy.science.shared.spatial import require_aoi_wesn

from globato.bathy.science.river.science.stage_results import (
    BACKBONE_REQUIRED_COLUMNS,
    CANONICAL_NETWORK_REQUIRED_COLUMNS,
    CENTERLINE_REQUIRED_COLUMNS,
    MODELED_OFFSET_REQUIRED_COLUMNS,
    WSE_PROXY_REQUIRED_COLUMNS,
)

# Stable canonical river GeoPackage layer names consumed by every science stage.
RIVER_CANONICAL_FLOW_LAYER = "linear_flows"
RIVER_CANONICAL_POLYGON_LAYER = "linear_polygons"


def _group_key_series(gdf: gpd.GeoDataFrame) -> pd.Series:
    """Return the longitudinal profile identity used by science validators."""

    required = ("component_id", "profile_group_id")
    if all(column in gdf.columns for column in required):
        return gdf[list(required)].astype(str).agg("|".join, axis=1)
    return pd.Series(["all"] * len(gdf), index=gdf.index, dtype=object)


def _validate_modeled_edge_ids(gdf: gpd.GeoDataFrame, *, error_prefix: str) -> None:
    if "edge_id" not in gdf.columns:
        raise ValueError(f"{error_prefix}_missing_edge_id")
    edge_id = gdf["edge_id"].astype("string")
    text = edge_id.fillna("").str.strip()
    invalid = edge_id.isna() | text.str.lower().isin(
        {"", "none", "nan", "null", "unknown"}
    )
    if bool(invalid.any()):
        raise ValueError(f"{error_prefix}_invalid_edge_id")
    if "reach_id" in gdf.columns:
        reach_counts = (
            pd.DataFrame({"edge_id": text, "reach_id": gdf["reach_id"].astype(str)})
            .groupby("edge_id", sort=False)["reach_id"]
            .nunique()
        )
        if bool((reach_counts > 1).any()):
            raise ValueError(f"{error_prefix}_edge_id_maps_to_multiple_reach_ids")


def _validate_nonincreasing_downstream(
    gdf: gpd.GeoDataFrame,
    *,
    value_column: str,
    station_column: str = "station_downstream_m",
    tolerance: float = 1.0e-6,
    error_name: str,
) -> None:
    """Validate that a profile does not rise when sorted downstream.

    This is intentionally small and stage-local: one input GeoDataFrame, one
    ordered value profile, one check.  It protects the core river-science
    invariant that WSE and final bed/backbone guidance should not create
    artificial upstream-to-downstream rises in the canonical profile.
    """
    if station_column not in gdf.columns:
        return
    group_keys = _group_key_series(gdf)
    for _, idx in group_keys.groupby(group_keys).groups.items():
        grp = gdf.loc[list(idx)].copy()
        grp[station_column] = pd.to_numeric(grp[station_column], errors="coerce")
        grp[value_column] = pd.to_numeric(grp[value_column], errors="coerce")
        grp = grp[
            np.isfinite(np.asarray(grp[station_column], dtype=float))
        ].sort_values(station_column, kind="mergesort")
        vals = np.asarray(grp[value_column], dtype=float)
        finite = np.isfinite(vals)
        if np.count_nonzero(finite) <= 1:
            continue
        rises = np.diff(vals[finite])
        if np.any(rises > float(tolerance)):
            max_rise = float(np.nanmax(rises))
            raise ValueError(f"{error_name}:max_rise_m={max_rise:.6g}")


def validate_export_aoi_contained_by_canonical_solve_aoi(
    *, export_aoi: str, canonical_solve_aoi: str, tolerance: float = 1e-12
) -> None:
    e_west, e_east, e_south, e_north = require_aoi_wesn(export_aoi)
    s_west, s_east, s_south, s_north = require_aoi_wesn(canonical_solve_aoi)
    if (
        e_west < s_west - tolerance
        or e_east > s_east + tolerance
        or e_south < s_south - tolerance
        or e_north > s_north + tolerance
    ):
        raise ValueError(
            "river_export_aoi_outside_canonical_solve:"
            f"export_aoi={export_aoi};canonical_solve_aoi={canonical_solve_aoi}"
        )


def validate_parent_grid_contains_bounds(
    *,
    parent_grid_path: Path,
    requested_bounds: tuple[float, float, float, float],
    label: str = "export",
) -> None:
    with rasterio.open(parent_grid_path) as parent_ds:
        left, bottom, right, top = parent_ds.bounds
    req_left, req_bottom, req_right, req_top = requested_bounds
    tol = 1e-9
    if (
        req_left < left - tol
        or req_right > right + tol
        or req_bottom < bottom - tol
        or req_top > top + tol
    ):
        raise ValueError(
            f"river_{label}_bounds_outside_parent_grid:"
            f"requested_bounds={requested_bounds};parent_bounds={(left, bottom, right, top)}"
        )


def validate_network_gpkg_exists_and_nonempty(path: Path) -> None:
    if not Path(path).exists():
        raise FileNotFoundError(str(path))
    layers = gpd.list_layers(path)
    if layers.empty:
        raise ValueError("river_network_no_layers")
    first = str(layers.iloc[0]["name"])
    gdf = gpd.read_file(path, layer=first)
    if gdf.empty:
        raise ValueError("river_network_empty")


def validate_river_canonical_network_gpkg(path: Path) -> None:
    validate_network_gpkg_exists_and_nonempty(path)
    layers = gpd.list_layers(path)
    names = set(layers["name"].tolist())
    if RIVER_CANONICAL_FLOW_LAYER not in names:
        raise ValueError(
            f"river_canonical_network_missing_flow_layer:expected={RIVER_CANONICAL_FLOW_LAYER}"
        )
    if RIVER_CANONICAL_POLYGON_LAYER not in names:
        raise ValueError(
            f"river_canonical_network_missing_polygon_layer:expected={RIVER_CANONICAL_POLYGON_LAYER}"
        )
    flows = gpd.read_file(path, layer=RIVER_CANONICAL_FLOW_LAYER)
    if flows.empty:
        raise ValueError("river_canonical_network_empty_flows")
    missing = set(CANONICAL_NETWORK_REQUIRED_COLUMNS).difference(flows.columns)
    if missing:
        raise ValueError(
            f"river_canonical_network_missing_topology_fields:{sorted(missing)}"
        )
    edge_ids = flows["edge_id"].astype("string")
    edge_text = edge_ids.fillna("").str.strip()
    invalid_edge = edge_ids.isna() | edge_text.str.lower().isin(
        {"", "none", "nan", "null", "unknown"}
    )
    if bool(invalid_edge.any()):
        raise ValueError("river_canonical_network_invalid_edge_id")
    if bool(edge_text.duplicated().any()):
        duplicates = sorted(edge_text.loc[edge_text.duplicated(keep=False)].unique())
        raise ValueError(
            "river_canonical_network_duplicate_edge_id:" + ",".join(duplicates[:5])
        )
    valid = flows["network_direction_valid"].fillna(False).astype(bool)
    if not bool(valid.any()):
        raise ValueError("river_canonical_network_no_valid_directed_edges")
    polygons = gpd.read_file(path, layer=RIVER_CANONICAL_POLYGON_LAYER)
    if polygons.empty:
        raise ValueError("river_canonical_network_empty_polygons")


def validate_grid_template(
    path: Path, *, expected_crs: str, expected_resolution_m: float
) -> None:
    with rasterio.open(path) as ds:
        if ds.width <= 0 or ds.height <= 0:
            raise ValueError("river_invalid_grid_shape")
        if ds.crs is None or ds.crs.to_string() != str(expected_crs):
            raise ValueError("river_invalid_grid_crs")
        xres, yres = ds.res
        if not isclose(
            float(xres), float(expected_resolution_m), rel_tol=0.0, abs_tol=1e-6
        ):
            raise ValueError("river_invalid_grid_xres")
        if not isclose(
            abs(float(yres)), float(expected_resolution_m), rel_tol=0.0, abs_tol=1e-6
        ):
            raise ValueError("river_invalid_grid_yres")


def validate_solve_contains_export(
    *, solve_grid_path: Path, export_grid_path: Path
) -> None:
    with (
        rasterio.open(solve_grid_path) as solve_ds,
        rasterio.open(export_grid_path) as export_ds,
    ):
        s_left, s_bottom, s_right, s_top = solve_ds.bounds
        e_left, e_bottom, e_right, e_top = export_ds.bounds
        if s_left > e_left or s_right < e_right or s_bottom > e_bottom or s_top < e_top:
            raise ValueError("river_solve_grid_does_not_contain_export_grid")


def validate_grid_alignment(*, solve_grid_path: Path, export_grid_path: Path) -> None:
    with (
        rasterio.open(solve_grid_path) as solve_ds,
        rasterio.open(export_grid_path) as export_ds,
    ):
        if solve_ds.crs != export_ds.crs:
            raise ValueError("river_grid_crs_mismatch")
        sx, sy = solve_ds.res
        ex, ey = export_ds.res
        if not (
            isclose(float(sx), float(ex), abs_tol=1e-6)
            and isclose(abs(float(sy)), abs(float(ey)), abs_tol=1e-6)
        ):
            raise ValueError("river_grid_resolution_mismatch")
        s0x, s0y = solve_ds.transform.c, solve_ds.transform.f
        e0x, e0y = export_ds.transform.c, export_ds.transform.f
        if not isclose(
            (e0x - s0x) / float(sx), round((e0x - s0x) / float(sx)), abs_tol=1e-6
        ):
            raise ValueError("river_grid_x_alignment_mismatch")
        if not isclose(
            (s0y - e0y) / abs(float(sy)),
            round((s0y - e0y) / abs(float(sy))),
            abs_tol=1e-6,
        ):
            raise ValueError("river_grid_y_alignment_mismatch")


def validate_raster_matches_template(*, raster_path: Path, template_path: Path) -> None:
    with rasterio.open(raster_path) as ds, rasterio.open(template_path) as template_ds:
        if ds.crs != template_ds.crs:
            raise ValueError("river_raster_template_crs_mismatch")
        if ds.transform != template_ds.transform:
            raise ValueError("river_raster_template_transform_mismatch")
        if ds.width != template_ds.width or ds.height != template_ds.height:
            raise ValueError("river_raster_template_shape_mismatch")


def validate_support_mask_matches_values(
    *, measured_path: Path, support_mask_path: Path
) -> None:
    with (
        rasterio.open(measured_path) as measured_ds,
        rasterio.open(support_mask_path) as mask_ds,
    ):
        measured = measured_ds.read(1)
        mask = mask_ds.read(1)
        nodata = measured_ds.nodata
        valid = np.isfinite(measured)
        if nodata is not None:
            valid &= measured != nodata
        mask_bool = mask > 0
        if valid.shape != mask_bool.shape:
            raise ValueError("river_support_mask_shape_mismatch")
        if not np.array_equal(valid, mask_bool):
            raise ValueError("river_support_mask_not_equal_to_support_value_validity")


def validate_centerline_points_gpkg(path: Path) -> None:
    gdf = gpd.read_file(path)
    missing = set(CENTERLINE_REQUIRED_COLUMNS).difference(gdf.columns)
    if missing:
        raise ValueError(f"river_centerline_missing_fields:{sorted(missing)}")
    if gdf.empty:
        raise ValueError("river_centerline_empty")
    _validate_modeled_edge_ids(gdf, error_prefix="river_centerline")
    if not bool(gdf["network_direction_valid"].fillna(False).astype(bool).all()):
        raise ValueError("river_centerline_invalid_network_direction")


def validate_centerline_points_overlap_template(
    *, path: Path, template_path: Path, min_points: int = 1
) -> None:
    gdf = gpd.read_file(path)
    if gdf.empty:
        raise ValueError("river_centerline_empty")
    with rasterio.open(template_path) as ds:
        bounds = ds.bounds
        bounds_poly = box(bounds.left, bounds.bottom, bounds.right, bounds.top)
    intersects = np.asarray(gdf.geometry.intersects(bounds_poly), dtype=bool)
    overlap_count = int(intersects.sum())
    if overlap_count <= 0:
        raise ValueError("river_centerline_no_export_overlap")
    if overlap_count < int(max(min_points, 1)):
        raise ValueError(
            f"river_centerline_insufficient_export_overlap:{overlap_count}"
        )


def validate_wse_proxy_frame(gdf: gpd.GeoDataFrame) -> None:
    missing = set(WSE_PROXY_REQUIRED_COLUMNS).difference(gdf.columns)
    if missing:
        raise ValueError(f"river_wse_proxy_missing_fields:{sorted(missing)}")
    _validate_modeled_edge_ids(gdf, error_prefix="river_wse_proxy")
    vals = np.asarray(pd.to_numeric(gdf["wse_proxy_z_m"], errors="coerce"), dtype=float)
    if not np.isfinite(vals).any():
        raise ValueError("river_wse_proxy_all_nan")

    _validate_nonincreasing_downstream(
        gdf,
        value_column="wse_proxy_z_m",
        station_column="station_downstream_m",
        tolerance=1.0e-6,
        error_name="river_wse_proxy_increases_downstream",
    )


def validate_authoritative_bed_points_gpkg(path: Path) -> None:
    gdf = gpd.read_file(path)
    required = {"point_id", "station_m", "authoritative_bed_z_m", "geometry"}
    missing = required.difference(gdf.columns)
    if missing:
        raise ValueError(f"river_authoritative_bed_missing_fields:{sorted(missing)}")
    if len(gdf) == 0:
        return
    vals = np.asarray(
        pd.to_numeric(gdf["authoritative_bed_z_m"], errors="coerce"), dtype=float
    )
    if not np.isfinite(vals).any():
        raise ValueError("river_authoritative_bed_all_nan")


def validate_observed_offset_points_gpkg(path: Path) -> None:
    gdf = gpd.read_file(path)
    required = {
        "point_id",
        "station_m",
        "wse_proxy_z_m",
        "authoritative_bed_z_m",
        "observed_offset_m",
        "geometry",
    }
    missing = required.difference(gdf.columns)
    if missing:
        raise ValueError(f"river_observed_offset_missing_fields:{sorted(missing)}")
    vals = np.asarray(
        pd.to_numeric(gdf["observed_offset_m"], errors="coerce"), dtype=float
    )
    # Zero finite offsets is a valid typed provider outcome: the river route
    # must degrade without calibration support rather than fabricate a depth.
    if len(gdf) == 0 or not np.isfinite(vals).any():
        return


def validate_modeled_offset_points_gpkg(path: Path) -> None:
    gdf = gpd.read_file(path)
    missing = set(MODELED_OFFSET_REQUIRED_COLUMNS).difference(gdf.columns)
    if missing:
        raise ValueError(f"river_modeled_offset_missing_fields:{sorted(missing)}")
    vals = np.asarray(
        pd.to_numeric(gdf["offset_modeled_m"], errors="coerce"), dtype=float
    )
    if not np.isfinite(vals).all():
        raise ValueError("river_modeled_offset_nonfinite")
    if np.any(vals <= 0.0):
        raise ValueError("river_modeled_offset_nonpositive")


def validate_backbone_points_gpkg(
    path: Path, *, require_monotonic: bool = False
) -> None:
    """Validate a centerline bed-backbone artifact.

    Stage 09 produces the raw centerline backbone from WSE and modeled offsets.
    That raw profile may contain small downstream rises, because the backbone step is now
    the single explicit monotonic-profile transformation.  Therefore this
    validator only hard-enforces downstream non-rise when a caller explicitly
    passes require_monotonic=True.  This preserves the one-stage responsibility:

        Stage 09: WSE/offset formula artifact
        the backbone step: monotonic backbone artifact
    """
    gdf = gpd.read_file(path)
    missing = set(BACKBONE_REQUIRED_COLUMNS).difference(gdf.columns)
    if missing:
        raise ValueError(f"river_backbone_missing_fields:{sorted(missing)}")
    _validate_modeled_edge_ids(gdf, error_prefix="river_backbone")

    vals = np.asarray(
        pd.to_numeric(gdf["bed_backbone_z_m"], errors="coerce"), dtype=float
    )
    if not np.isfinite(vals).all():
        raise ValueError("river_backbone_nonfinite")

    raw = np.asarray(
        pd.to_numeric(gdf["bed_backbone_raw_z_m"], errors="coerce"), dtype=float
    )
    wse = np.asarray(pd.to_numeric(gdf["wse_proxy_z_m"], errors="coerce"), dtype=float)
    offset = np.asarray(
        pd.to_numeric(gdf["offset_modeled_m"], errors="coerce"), dtype=float
    )
    finite_formula = np.isfinite(raw) & np.isfinite(wse) & np.isfinite(offset)
    if np.any(finite_formula):
        max_formula_abs_err = float(
            np.nanmax(
                np.abs(
                    raw[finite_formula] - (wse[finite_formula] - offset[finite_formula])
                )
            )
        )
        if max_formula_abs_err > 1.0e-6:
            raise ValueError(
                f"river_backbone_raw_formula_mismatch:max_abs_err_m={max_formula_abs_err:.6g}"
            )

    is_stage10_adjusted = "bed_backbone_adjustment_m" in gdf.columns
    enforce_monotonic = bool(require_monotonic)

    if is_stage10_adjusted:
        adjustment = np.asarray(
            pd.to_numeric(gdf["bed_backbone_adjustment_m"], errors="coerce"),
            dtype=float,
        )
        finite_adjustment = (
            np.isfinite(vals) & np.isfinite(raw) & np.isfinite(adjustment)
        )
        if np.any(finite_adjustment):
            max_adjustment_abs_err = float(
                np.nanmax(
                    np.abs(
                        (vals[finite_adjustment] - raw[finite_adjustment])
                        - adjustment[finite_adjustment]
                    )
                )
            )
            if max_adjustment_abs_err > 1.0e-6:
                raise ValueError(
                    f"river_backbone_adjustment_mismatch:max_abs_err_m={max_adjustment_abs_err:.6g}"
                )

    if enforce_monotonic and "station_downstream_m" in gdf.columns:
        _validate_nonincreasing_downstream(
            gdf,
            value_column="bed_backbone_z_m",
            station_column="station_downstream_m",
            tolerance=1.0e-6,
            error_name="river_backbone_rises_downstream",
        )


def validate_surface_raster(
    *, raster_path: Path, template_path: Path, allow_empty: bool = False
) -> None:
    validate_raster_matches_template(
        raster_path=raster_path, template_path=template_path
    )
    any_finite = False
    with rasterio.open(raster_path) as ds:
        nodata = ds.nodata
        for _, window in ds.block_windows(1):
            arr = ds.read(1, window=window)
            finite = np.isfinite(arr)
            if nodata is not None:
                finite &= arr != nodata
            if np.any(finite):
                any_finite = True
                break
    if not any_finite and not allow_empty:
        raise ValueError("river_surface_all_nodata")


def validate_mask_raster(*, raster_path: Path, template_path: Path) -> None:
    validate_raster_matches_template(
        raster_path=raster_path, template_path=template_path
    )
    with rasterio.open(raster_path) as ds:
        arr = ds.read(1)
        vals = np.unique(arr)
        allowed = {0, 1}
        if not set(int(v) for v in vals.tolist()).issubset(allowed):
            raise ValueError("river_mask_not_binary")


def validate_take_mask_raster(
    *,
    take_mask_path: Path,
    corridor_mask_path: Path,
    template_path: Path,
    guidance_path: Path,
    allow_empty_take: bool = False,
) -> None:
    validate_mask_raster(raster_path=take_mask_path, template_path=template_path)
    validate_mask_raster(raster_path=corridor_mask_path, template_path=template_path)
    validate_raster_matches_template(
        raster_path=guidance_path, template_path=template_path
    )
    with (
        rasterio.open(take_mask_path) as take_ds,
        rasterio.open(corridor_mask_path) as corridor_ds,
        rasterio.open(guidance_path) as guidance_ds,
    ):
        take = take_ds.read(1) > 0
        corridor = corridor_ds.read(1) > 0
        guidance = guidance_ds.read(1)
        guidance_valid = np.isfinite(guidance)
        if guidance_ds.nodata is not None and np.isfinite(float(guidance_ds.nodata)):
            guidance_valid &= guidance != np.asarray(
                guidance_ds.nodata, dtype=guidance.dtype
            )
        if allow_empty_take:
            if np.any(take):
                raise ValueError("river_take_mask_not_empty_for_no_guidance")
            return
        missing_surface = corridor & ~guidance_valid
        if np.any(missing_surface):
            raise ValueError(
                "river_surface_incomplete_inside_corridor:"
                f"missing_pixels={int(np.count_nonzero(missing_surface))}"
            )
        expected = corridor
        if np.any(take & ~corridor):
            raise ValueError("river_take_mask_outside_corridor")
        if not np.array_equal(take, expected):
            raise ValueError("river_take_mask_not_equal_to_complete_river_domain")
