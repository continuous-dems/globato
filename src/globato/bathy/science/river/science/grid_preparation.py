# Active numbered river workflow stage.
# This module owns the stage; bounded scientific helpers live beside the public stage owner.
from __future__ import annotations

from globato.bathy.science.river.science.stage_results import (
    GridStageResult,
    AuthoritativeStageResult,
)

import math
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.windows import Window, from_bounds, transform as window_transform

from globato.bathy.science.river.science.river_context import RiverWorkflowContext
from globato.bathy.science.river.science.stage_results import SolveDomainStageResult
from globato.bathy.science.shared.raster.vertical_reference import (
    ensure_raster_elevation_vertical_reference,
)
from globato.bathy.science.shared.spatial import (
    align_bounds_outward,
    project_aoi_bounds,
)
from globato.bathy.science.river.science.artifact_validation import (
    validate_export_aoi_contained_by_canonical_solve_aoi,
    validate_grid_alignment,
    validate_grid_template,
    validate_parent_grid_contains_bounds,
    validate_solve_contains_export,
    validate_raster_matches_template,
    validate_support_mask_matches_values,
)


def write_grid_template(
    path: Path,
    *,
    bounds: tuple[float, float, float, float],
    crs: str,
    resolution_m: float,
) -> tuple[int, int]:
    west, south, east, north = align_bounds_outward(bounds, resolution_m)
    width = max(1, int(round((east - west) / float(resolution_m))))
    height = max(1, int(round((north - south) / float(resolution_m))))
    transform = from_origin(west, north, float(resolution_m), float(resolution_m))
    arr = np.full((height, width), -9999.0, dtype="float32")
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=width,
        height=height,
        count=1,
        dtype="float32",
        crs=crs,
        transform=transform,
        nodata=-9999.0,
        compress="deflate",
    ) as ds:
        ds.write(arr, 1)
    return height, width


def _round_window(window: Window) -> Window:
    return Window(
        col_off=int(math.floor(float(window.col_off))),
        row_off=int(math.floor(float(window.row_off))),
        width=int(math.ceil(float(window.width))),
        height=int(math.ceil(float(window.height))),
    )


def _write_subset_template_from_parent(
    path: Path, *, parent_grid_path: Path, bounds: tuple[float, float, float, float]
) -> None:
    validate_parent_grid_contains_bounds(
        parent_grid_path=parent_grid_path, requested_bounds=bounds, label="export"
    )
    with rasterio.open(parent_grid_path) as parent_ds:
        window = _round_window(from_bounds(*bounds, transform=parent_ds.transform))
        if int(window.col_off) < 0 or int(window.row_off) < 0:
            raise ValueError("river_export_window_outside_parent_grid_negative_offset")
        if int(window.col_off) + int(window.width) > int(parent_ds.width) or int(
            window.row_off
        ) + int(window.height) > int(parent_ds.height):
            raise ValueError("river_export_window_outside_parent_grid_extent")
        transform = window_transform(window, parent_ds.transform)
        profile = parent_ds.profile.copy()
        for k in ("blockxsize", "blockysize", "BLOCKXSIZE", "BLOCKYSIZE"):
            profile.pop(k, None)
        profile.update(
            width=int(window.width),
            height=int(window.height),
            count=1,
            dtype="float32",
            nodata=-9999.0,
            transform=transform,
            compress="deflate",
        )
        arr = np.full((int(window.height), int(window.width)), -9999.0, dtype="float32")
        path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(path, "w", **profile) as ds:
            ds.write(arr, 1)


def run_grid_stage(
    ctx: RiverWorkflowContext, solve_result: SolveDomainStageResult
) -> GridStageResult:
    validate_export_aoi_contained_by_canonical_solve_aoi(
        export_aoi=ctx.export_aoi,
        canonical_solve_aoi=solve_result.canonical_solve_aoi,
    )
    solve_grid_path = Path(ctx.grid_template_path)
    if not solve_grid_path.is_file():
        raise RuntimeError(f"river_canonical_solve_grid_missing:{solve_grid_path}")
    _write_subset_template_from_parent(
        ctx.paths.export_grid_template,
        parent_grid_path=solve_grid_path,
        bounds=project_aoi_bounds(ctx.export_aoi, ctx.projected_crs),
    )
    validate_grid_template(
        solve_grid_path,
        expected_crs=ctx.projected_crs,
        expected_resolution_m=ctx.target_resolution_m,
    )
    validate_grid_template(
        ctx.paths.export_grid_template,
        expected_crs=ctx.projected_crs,
        expected_resolution_m=ctx.target_resolution_m,
    )
    validate_solve_contains_export(
        solve_grid_path=solve_grid_path, export_grid_path=ctx.paths.export_grid_template
    )
    validate_grid_alignment(
        solve_grid_path=solve_grid_path, export_grid_path=ctx.paths.export_grid_template
    )
    return GridStageResult(
        solve_grid_template_path=solve_grid_path,
        export_grid_template_path=ctx.paths.export_grid_template,
    )


def _require_canonical_materialized_authoritative_inputs(
    ctx: RiverWorkflowContext,
    grid_result: GridStageResult,
) -> tuple[Path, Path]:
    canonical_grid = Path(ctx.grid_template_path)
    measured = Path(ctx.authoritative_measured_only_path)
    support = Path(ctx.authoritative_support_mask_path)
    for path_value, label in (
        (canonical_grid, "canonical_grid_template"),
        (measured, "canonical_measured_only"),
        (support, "canonical_support_mask"),
    ):
        if not path_value.exists():
            raise RuntimeError(f"river_workflow_missing_{label}:{path_value}")
    if Path(grid_result.solve_grid_template_path).resolve() != canonical_grid.resolve():
        raise RuntimeError(
            f"river_workflow_solve_grid_not_canonical:{grid_result.solve_grid_template_path}:{canonical_grid}"
        )
    return measured, support


def run_authoritative_stage(
    ctx: RiverWorkflowContext,
    grid_result: GridStageResult,
) -> AuthoritativeStageResult:
    solve_measured_path, solve_support_path = (
        _require_canonical_materialized_authoritative_inputs(
            ctx,
            grid_result,
        )
    )
    validate_raster_matches_template(
        raster_path=solve_measured_path,
        template_path=grid_result.solve_grid_template_path,
    )
    vertical_epsg = int(ctx.cfg.working_vcrs_epsg)
    ensure_raster_elevation_vertical_reference(
        solve_measured_path,
        datum_epsg=vertical_epsg,
        role="river_canonical_authoritative_measured_elevation",
        extra_tags={
            "ELEVATION_ROLE": "authoritative_measured_bed_elevation",
            "AUTHORITATIVE": "true",
        },
    )
    validate_raster_matches_template(
        raster_path=solve_support_path,
        template_path=grid_result.solve_grid_template_path,
    )
    validate_support_mask_matches_values(
        measured_path=solve_measured_path,
        support_mask_path=solve_support_path,
    )
    return AuthoritativeStageResult(
        solve_authoritative_base_measured_only_path=solve_measured_path,
        solve_authoritative_support_mask_path=solve_support_path,
    )


__all__ = [
    "GridStageResult",
    "AuthoritativeStageResult",
    "run_grid_stage",
    "run_authoritative_stage",
]
