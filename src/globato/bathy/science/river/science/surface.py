"""Primary river-surface preparation, interpolation, and QC science."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.windows import Window

from globato.bathy.science.river.science.artifact_validation import (
    validate_mask_raster,
    validate_surface_raster,
)
from globato.bathy.science.river.science.river_context import RiverWorkflowContext
from globato.bathy.science.river.science.stage_results import GridStageResult
from globato.bathy.science.river.science.surface_corridor import (
    corridor_components_touched_by,
    rasterize_surface_association_zones,
)
from globato.bathy.science.river.science.surface_interpolation import (
    PrimarySurfaceKernelInput,
    build_primary_surface_arrays,
    rasterize_network_backbone,
)


@dataclass(frozen=True, kw_only=True)
class PrimarySurfaceStageRequest:
    context: RiverWorkflowContext
    grid_result: GridStageResult
    corridor_path: Path
    corridor_pixel_count: int
    finite_backbone_count: int
    backbone_frame: gpd.GeoDataFrame


@dataclass(frozen=True)
class PrimarySurfacePreparation:
    profile: dict[str, Any]
    corridor: np.ndarray | None
    centerline_bed_values: np.ndarray | None
    centerline_wse_values: np.ndarray | None
    centerline_support_confidence_values: np.ndarray | None
    centerline_uncertainty_values: np.ndarray | None
    centerline_mask: np.ndarray | None
    pixel_size_x_m: float | None
    pixel_size_y_m: float | None
    no_guidance: bool
    association_zone_labels: np.ndarray | None = None
    active_window: Window | None = None
    full_shape: tuple[int, int] | None = None


@dataclass(frozen=True)
class PrimarySurfaceConstructionResult:
    # ``surface`` is the active-window surface, not necessarily the full solve grid.
    # The publisher writes it back into the full solve-grid raster using
    # ``active_window``.  This keeps the surface step bounded-memory on broad canonical
    # parent domains.
    surface: np.ndarray | None
    support_confidence: np.ndarray | None
    surface_uncertainty: np.ndarray | None
    summary: dict[str, Any]
    active_window: Window | None = None
    full_shape: tuple[int, int] | None = None


@dataclass(frozen=True)
class PrimarySurfaceQCResult:
    failures: tuple[str, ...]


def construct_primary_surface(
    request: PrimarySurfaceStageRequest,
    prepared: PrimarySurfacePreparation,
) -> PrimarySurfaceConstructionResult:
    logger = logging.getLogger(request.context.logger_name)
    full_shape = prepared.full_shape or (
        int(prepared.profile["height"]),
        int(prepared.profile["width"]),
    )
    if prepared.no_guidance:
        summary: dict[str, Any] = {
            "corridor_pixel_count": int(request.corridor_pixel_count or 0),
            "continuous_centerline_pixel_count": 0,
            "finite_surface_count": 0,
            "channel_shape_pixel_count": 0,
            "dominant_value_fraction": None,
            "surface_min_m": None,
            "surface_max_m": None,
            "abrupt_step_count_gt_1m": 0,
            "surface_method": "not_applicable_no_calibration_support",
            "processing_mode": "empty_full_raster_write_no_dense_allocation",
            "bounded_memory_stage12": True,
            "status": "SKIPPED_NO_CALIBRATION_SUPPORT",
        }
        return PrimarySurfaceConstructionResult(
            surface=None,
            support_confidence=None,
            surface_uncertainty=None,
            summary=summary,
            active_window=None,
            full_shape=full_shape,
        )

    assert prepared.corridor is not None
    assert prepared.centerline_bed_values is not None
    assert prepared.centerline_wse_values is not None
    assert prepared.centerline_support_confidence_values is not None
    assert prepared.centerline_uncertainty_values is not None
    assert prepared.centerline_mask is not None
    assert prepared.association_zone_labels is not None
    assert prepared.pixel_size_x_m is not None
    assert prepared.pixel_size_y_m is not None
    assert prepared.active_window is not None

    logger.info(
        "[RIVER][PRIMARY_SURFACE] Translating network-station bed/WSE "
        "profiles from continuous flowlines into the river corridor."
    )
    kernel = build_primary_surface_arrays(
        PrimarySurfaceKernelInput(
            corridor=prepared.corridor,
            centerline_bed_values=prepared.centerline_bed_values,
            centerline_wse_values=prepared.centerline_wse_values,
            centerline_support_confidence_values=(
                prepared.centerline_support_confidence_values
            ),
            centerline_uncertainty_values=prepared.centerline_uncertainty_values,
            centerline_mask=prepared.centerline_mask,
            pixel_size_x_m=prepared.pixel_size_x_m,
            association_zone_labels=prepared.association_zone_labels,
            pixel_size_y_m=prepared.pixel_size_y_m,
        )
    )
    summary = dict(kernel.summary)
    summary.update(
        {
            "active_window": {
                "row_off": int(prepared.active_window.row_off),
                "col_off": int(prepared.active_window.col_off),
                "height": int(prepared.active_window.height),
                "width": int(prepared.active_window.width),
            },
            "full_grid_height": int(full_shape[0]),
            "full_grid_width": int(full_shape[1]),
        }
    )
    logger.info(
        "[RIVER][PRIMARY_SURFACE][DONE] finite_surface_count=%s "
        "centerline_pixels=%s positive_confidence_pixels=%s active_window=%sx%s",
        int(summary["finite_surface_count"] or 0),
        int(summary["continuous_centerline_pixel_count"] or 0),
        int(summary["positive_support_confidence_pixel_count"] or 0),
        int(prepared.active_window.width),
        int(prepared.active_window.height),
    )
    return PrimarySurfaceConstructionResult(
        surface=kernel.surface,
        support_confidence=kernel.support_confidence,
        surface_uncertainty=kernel.surface_uncertainty,
        summary=summary,
        active_window=prepared.active_window,
        full_shape=full_shape,
    )


def evaluate_primary_surface_qc(
    prepared: PrimarySurfacePreparation,
    constructed: PrimarySurfaceConstructionResult,
) -> PrimarySurfaceQCResult:
    """Check only the surface invariants required before publication."""

    if prepared.no_guidance:
        return PrimarySurfaceQCResult(failures=())

    assert prepared.corridor is not None
    assert prepared.centerline_mask is not None
    assert constructed.surface is not None
    corridor = prepared.corridor
    finite_surface = np.isfinite(constructed.surface) & (
        constructed.surface != np.float32(-9999.0)
    )

    failures: list[str] = []
    if not np.any(corridor):
        failures.append("empty_corridor")
    if not np.any(prepared.centerline_mask):
        failures.append("empty_continuous_centerline")
    if not np.any(finite_surface):
        failures.append("empty_surface")
    if np.any(finite_surface & ~corridor):
        failures.append("finite_surface_outside_corridor")
    if np.any(corridor & ~finite_surface):
        failures.append("river_surface_incomplete_inside_corridor")
    return PrimarySurfaceQCResult(failures=tuple(failures))


PRIMARY_SURFACE_WINDOW_PAD_PIXELS = 128

PRIMARY_SURFACE_MAX_ACTIVE_PIXELS = 120_000_000

PRIMARY_SURFACE_EST_BYTES_PER_PIXEL = 64

_CORRIDOR_SCAN_ROWS = 512


def _find_corridor_window(
    corridor_path: Path, *, pad_pixels: int
) -> tuple[Window | None, int]:
    """Find the nonzero corridor bounding window without loading the whole grid."""
    with rasterio.open(corridor_path) as ds:
        row_min: int | None = None
        row_max: int | None = None
        col_min: int | None = None
        col_max: int | None = None
        corridor_count = 0
        for row0 in range(0, ds.height, _CORRIDOR_SCAN_ROWS):
            h = min(_CORRIDOR_SCAN_ROWS, ds.height - row0)
            arr = ds.read(1, window=Window(0, row0, ds.width, h)) > 0
            if not np.any(arr):
                continue
            rows, cols = np.nonzero(arr)
            corridor_count += int(rows.size)
            local_row_min = int(rows.min()) + row0
            local_row_max = int(rows.max()) + row0
            local_col_min = int(cols.min())
            local_col_max = int(cols.max())
            row_min = local_row_min if row_min is None else min(row_min, local_row_min)
            row_max = local_row_max if row_max is None else max(row_max, local_row_max)
            col_min = local_col_min if col_min is None else min(col_min, local_col_min)
            col_max = local_col_max if col_max is None else max(col_max, local_col_max)
        if row_min is None or row_max is None or col_min is None or col_max is None:
            return None, 0
        row_off = max(0, row_min - int(pad_pixels))
        col_off = max(0, col_min - int(pad_pixels))
        row_stop = min(ds.height, row_max + int(pad_pixels) + 1)
        col_stop = min(ds.width, col_max + int(pad_pixels) + 1)
        return Window(
            col_off, row_off, col_stop - col_off, row_stop - row_off
        ), corridor_count


def _mask_surface_inputs_to_corridor(
    corridor: np.ndarray,
    *,
    centerline_mask: np.ndarray,
    centerline_bed_values: np.ndarray,
    centerline_wse_values: np.ndarray,
    centerline_support_confidence_values: np.ndarray,
    centerline_uncertainty_values: np.ndarray,
    association_zone_labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Apply solved-corridor ownership consistently to prepared surface inputs."""

    corridor = np.asarray(corridor, dtype=bool)
    return (
        np.asarray(centerline_mask, dtype=bool) & corridor,
        np.where(corridor, centerline_bed_values, np.nan).astype(np.float32),
        np.where(corridor, centerline_wse_values, np.nan).astype(np.float32),
        np.where(corridor, centerline_support_confidence_values, 0.0).astype(
            np.float32
        ),
        np.where(corridor, centerline_uncertainty_values, np.nan).astype(np.float32),
        np.where(corridor, association_zone_labels, 0).astype(
            association_zone_labels.dtype, copy=False
        ),
    )


def _empty_primary_surface_preparation(
    *,
    profile: dict[str, Any],
    pixel_size_x_m: float,
    pixel_size_y_m: float,
    full_shape: tuple[int, int],
    active_window: Window | None = None,
) -> PrimarySurfacePreparation:
    """Return the one explicit no-guidance preparation state."""

    return PrimarySurfacePreparation(
        profile=profile,
        corridor=None,
        centerline_bed_values=None,
        centerline_wse_values=None,
        centerline_support_confidence_values=None,
        centerline_uncertainty_values=None,
        centerline_mask=None,
        association_zone_labels=None,
        pixel_size_x_m=pixel_size_x_m,
        pixel_size_y_m=pixel_size_y_m,
        no_guidance=True,
        active_window=active_window,
        full_shape=full_shape,
    )


def _read_active_surface_corridor(
    corridor_path: Path,
    *,
    total_pixels: int,
    logger: logging.Logger,
) -> tuple[Window, np.ndarray]:
    """Read only the bounded solved-corridor window used by surface science."""

    active_window, corridor_count = _find_corridor_window(
        corridor_path, pad_pixels=PRIMARY_SURFACE_WINDOW_PAD_PIXELS
    )
    if active_window is None or corridor_count <= 0:
        raise RuntimeError("river_workflow_surface_empty_corridor")
    active_pixels = int(active_window.width) * int(active_window.height)
    if active_pixels > PRIMARY_SURFACE_MAX_ACTIVE_PIXELS:
        raise RuntimeError(
            "river_primary_surface_active_window_exceeds_safe_limit:"
            f"active_pixels={active_pixels};limit={PRIMARY_SURFACE_MAX_ACTIVE_PIXELS}"
        )
    logger.info(
        "[RIVER][PRIMARY_SURFACE][PREFLIGHT] full_pixels=%s active_pixels=%s "
        "corridor_pixels=%s est_active_memory_gib=%.2f",
        total_pixels,
        active_pixels,
        corridor_count,
        float(active_pixels * PRIMARY_SURFACE_EST_BYTES_PER_PIXEL / (1024**3)),
    )
    with rasterio.open(corridor_path) as corridor_ds:
        corridor = corridor_ds.read(1, window=active_window) > 0
    if not np.any(corridor):
        raise RuntimeError("river_workflow_surface_empty_corridor_window")
    return active_window, corridor


def prepare_primary_surface_inputs(
    request: PrimarySurfaceStageRequest,
) -> PrimarySurfacePreparation:
    logger = logging.getLogger(
        getattr(request.context, "logger_name", "river_workflow")
    )
    backbone = request.backbone_frame.copy()
    grid_path = Path(request.grid_result.solve_grid_template_path)
    corridor_path = Path(request.corridor_path)
    with rasterio.open(grid_path) as template_ds:
        profile = dict(template_ds.profile)
        transform = template_ds.transform
        pixel_size_x_m = float(abs(transform.a))
        pixel_size_y_m = float(abs(transform.e))
        full_shape = (int(template_ds.height), int(template_ds.width))
        total_pixels = int(template_ds.height) * int(template_ds.width)

    if backbone.empty or int(request.finite_backbone_count or 0) == 0:
        return _empty_primary_surface_preparation(
            profile=profile,
            pixel_size_x_m=pixel_size_x_m,
            pixel_size_y_m=pixel_size_y_m,
            full_shape=full_shape,
        )
    active_window, corridor = _read_active_surface_corridor(
        corridor_path, total_pixels=total_pixels, logger=logger
    )

    canonical_network_path = Path(request.context.paths.canonical_solve_network)
    association_zone_labels, associated_surface_flows, association_polygon_parts = (
        rasterize_surface_association_zones(
            canonical_network_path=canonical_network_path,
            backbone=backbone,
            grid_path=grid_path,
            active_window=active_window,
            corridor=corridor,
        )
    )
    (
        centerline_bed_values,
        centerline_wse_values,
        centerline_support_confidence_values,
        centerline_uncertainty_values,
        centerline_mask,
    ) = rasterize_network_backbone(
        backbone=backbone,
        canonical_flows=associated_surface_flows,
        association_zone_labels=association_zone_labels,
        association_polygon_parts=association_polygon_parts,
        grid_path=grid_path,
        active_window=active_window,
        spacing_m=max(min(pixel_size_x_m, pixel_size_y_m) * 0.5, 0.25),
    )
    if not np.any(centerline_mask):
        raise RuntimeError("river_workflow_surface_no_continuous_centerline_pixels")

    (
        centerline_mask,
        centerline_bed_values,
        centerline_wse_values,
        centerline_support_confidence_values,
        centerline_uncertainty_values,
        association_zone_labels,
    ) = _mask_surface_inputs_to_corridor(
        corridor,
        centerline_mask=centerline_mask,
        centerline_bed_values=centerline_bed_values,
        centerline_wse_values=centerline_wse_values,
        centerline_support_confidence_values=centerline_support_confidence_values,
        centerline_uncertainty_values=centerline_uncertainty_values,
        association_zone_labels=association_zone_labels,
    )
    retained_corridor, summary = corridor_components_touched_by(
        corridor, centerline_mask
    )
    if not np.array_equal(retained_corridor, corridor):
        logger.warning(
            "[RIVER][PRIMARY_SURFACE][DOMAIN] Removed corridor fragments without "
            "a continuous owner centerline: components=%s pixels=%s",
            summary["removed_fragment_count"],
            summary["removed_fragment_pixels"],
        )
        corridor = retained_corridor
        if not np.any(corridor):
            logger.warning(
                "[RIVER][PRIMARY_SURFACE][NO_GUIDANCE] No corridor component "
                "contains a continuous owner centerline."
            )
            return _empty_primary_surface_preparation(
                profile=profile,
                pixel_size_x_m=pixel_size_x_m,
                pixel_size_y_m=pixel_size_y_m,
                full_shape=full_shape,
                active_window=active_window,
            )
        (
            centerline_mask,
            centerline_bed_values,
            centerline_wse_values,
            centerline_support_confidence_values,
            centerline_uncertainty_values,
            association_zone_labels,
        ) = _mask_surface_inputs_to_corridor(
            corridor,
            centerline_mask=centerline_mask,
            centerline_bed_values=centerline_bed_values,
            centerline_wse_values=centerline_wse_values,
            centerline_support_confidence_values=centerline_support_confidence_values,
            centerline_uncertainty_values=centerline_uncertainty_values,
            association_zone_labels=association_zone_labels,
        )
    logger.info(
        "[RIVER][PRIMARY_SURFACE][INPUTS] continuous_centerline_pixels=%s active_window=%sx%s",
        int(np.count_nonzero(centerline_mask)),
        int(active_window.width),
        int(active_window.height),
    )
    return PrimarySurfacePreparation(
        profile=profile,
        corridor=corridor,
        centerline_bed_values=centerline_bed_values,
        centerline_wse_values=centerline_wse_values,
        centerline_support_confidence_values=centerline_support_confidence_values,
        centerline_uncertainty_values=centerline_uncertainty_values,
        centerline_mask=centerline_mask,
        association_zone_labels=association_zone_labels,
        pixel_size_x_m=pixel_size_x_m,
        pixel_size_y_m=pixel_size_y_m,
        no_guidance=False,
        active_window=active_window,
        full_shape=full_shape,
    )


# Canonical channel-corridor science used by the surface stage.


_RASTER_BLOCK_SIZE = 512


def _float_profile(
    profile: dict[str, Any], *, nodata: float = -9999.0
) -> dict[str, Any]:
    out_profile = profile.copy()
    for key in ("blockxsize", "blockysize", "BLOCKXSIZE", "BLOCKYSIZE"):
        out_profile.pop(key, None)
    out_profile.update(
        dtype="float32",
        nodata=np.float32(nodata),
        count=1,
        compress="deflate",
        tiled=True,
        blockxsize=_RASTER_BLOCK_SIZE,
        blockysize=_RASTER_BLOCK_SIZE,
        BIGTIFF="IF_SAFER",
    )
    return out_profile


def _initialise_dataset_to_nodata(
    dataset: rasterio.io.DatasetWriter, *, nodata: float
) -> None:
    """Write nodata blocks without materializing a full solve-grid array."""
    nodata32 = np.float32(nodata)
    for _, window in dataset.block_windows(1):
        block = np.full(
            (int(window.height), int(window.width)), nodata32, dtype=np.float32
        )
        dataset.write(block, 1, window=window)


def _write_windowed_float_raster(
    path: Path,
    array: np.ndarray | None,
    profile: dict[str, Any],
    *,
    window: Window | None = None,
    nodata: float = -9999.0,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    out_profile = _float_profile(profile, nodata=nodata)
    if path.exists():
        path.unlink()
    with rasterio.open(path, "w", **out_profile) as dataset:
        _initialise_dataset_to_nodata(dataset, nodata=nodata)
        if array is not None:
            data = np.asarray(array, dtype=np.float32)
            data = np.where(np.isfinite(data), data, np.float32(nodata)).astype(
                np.float32
            )
            if window is None:
                dataset.write(data, 1)
            else:
                dataset.write(data, 1, window=window)
    return path


def _validate_support_confidence_raster(path: Path) -> int:
    """Validate river support confidence blockwise and return positive-cell count.

    the surface step deliberately constructs only the active corridor window.  Do not
    defeat that bounded-memory design by loading the full solve-grid weight
    raster solely for publication validation.
    """

    positive_count = 0
    with rasterio.open(path) as dataset:
        nodata = dataset.nodata
        for _, window in dataset.block_windows(1):
            weight = dataset.read(1, window=window).astype(np.float32, copy=False)
            valid = np.isfinite(weight)
            if nodata is not None and np.isfinite(float(nodata)):
                valid &= weight != np.float32(nodata)
            if not np.any(valid):
                continue
            values = weight[valid]
            if np.any((values < 0.0) | (values > 1.0)):
                raise RuntimeError("river_support_confidence_outside_unit_interval")
            positive_count += int(np.count_nonzero(values > 0.0))
    return positive_count


def _validate_surface_uncertainty_raster(path: Path) -> int:
    """Validate nonnegative advisory uncertainty and return finite-cell count."""

    finite_count = 0
    with rasterio.open(path) as dataset:
        nodata = dataset.nodata
        for _, window in dataset.block_windows(1):
            values = dataset.read(1, window=window).astype(np.float32, copy=False)
            valid = np.isfinite(values)
            if nodata is not None and np.isfinite(float(nodata)):
                valid &= values != np.float32(nodata)
            if not np.any(valid):
                continue
            if np.any(values[valid] < 0.0):
                raise RuntimeError("river_surface_uncertainty_negative")
            finite_count += int(np.count_nonzero(valid))
    return finite_count


def _publish_final_corridor(
    request: PrimarySurfaceStageRequest,
    prepared: PrimarySurfacePreparation,
) -> None:
    """Persist the exact corridor used by the completed primary surface.

    The corridor stage writes the solved-flowline-owned candidate domain. Surface
    preparation can then remove disconnected fragments that do not contain a
    continuous owner centerline. Persist that final in-memory domain back to the
    established corridor raster so surface construction, export, and validation
    all consume one corridor definition.
    """

    if (
        prepared.no_guidance
        or prepared.corridor is None
        or prepared.active_window is None
    ):
        return

    corridor_path = Path(request.corridor_path)
    final_corridor = np.asarray(prepared.corridor, dtype=np.uint8)
    with rasterio.open(corridor_path, "r+") as dataset:
        expected_shape = (
            int(prepared.active_window.height),
            int(prepared.active_window.width),
        )
        if final_corridor.shape != expected_shape:
            raise RuntimeError(
                "river_final_corridor_window_shape_mismatch:"
                f"corridor={final_corridor.shape};window={expected_shape}"
            )
        dataset.write(final_corridor, 1, window=prepared.active_window)
        dataset.update_tags(
            CORRIDOR_SOURCE=(
                "finite_solved_flowline_owned_continuous_centerline_components"
            ),
            PROVIDER_OWNERSHIP="continuous_owner_centerline_supported_components_only",
        )

    validate_mask_raster(
        raster_path=corridor_path,
        template_path=request.grid_result.solve_grid_template_path,
    )


def _write_primary_surface(
    request: PrimarySurfaceStageRequest,
    prepared: PrimarySurfacePreparation,
    constructed: PrimarySurfaceConstructionResult,
) -> None:
    output_path = request.context.paths.river_primary_surface_solve
    _write_windowed_float_raster(
        output_path,
        constructed.surface,
        prepared.profile,
        window=constructed.active_window,
        nodata=-9999.0,
    )
    validate_surface_raster(
        raster_path=output_path,
        template_path=request.grid_result.solve_grid_template_path,
        allow_empty=prepared.no_guidance,
    )

    weight_path = request.context.paths.river_support_confidence_solve
    _write_windowed_float_raster(
        weight_path,
        constructed.support_confidence,
        prepared.profile,
        window=constructed.active_window,
        nodata=-9999.0,
    )
    _validate_support_confidence_raster(weight_path)

    uncertainty_path = request.context.paths.river_surface_uncertainty_solve
    _write_windowed_float_raster(
        uncertainty_path,
        constructed.surface_uncertainty,
        prepared.profile,
        window=constructed.active_window,
        nodata=-9999.0,
    )
    _validate_surface_uncertainty_raster(uncertainty_path)
    with rasterio.open(uncertainty_path, "r+") as uncertainty_ds:
        uncertainty_ds.update_tags(
            VALUE_SEMANTICS="advisory_river_surface_uncertainty",
            UNITS="m",
            CALIBRATION_STATUS="screening_estimate_not_calibrated_prediction_interval",
            USED_FOR_APPLICATION="false",
        )


def publish_primary_surface(
    request: PrimarySurfaceStageRequest,
    prepared: PrimarySurfacePreparation,
    constructed: PrimarySurfaceConstructionResult,
    qc: PrimarySurfaceQCResult,
) -> dict[str, Any]:
    if qc.failures:
        raise RuntimeError("river_workflow_surface_qc_failed:" + ",".join(qc.failures))
    _publish_final_corridor(request, prepared)
    _write_primary_surface(request, prepared, constructed)
    return {
        "continuous_centerline_pixels": int(
            constructed.summary["continuous_centerline_pixel_count"] or 0
        ),
        "finite_surface_pixels": int(constructed.summary["finite_surface_count"] or 0),
        "corridor_pixels": int(constructed.summary["corridor_pixel_count"] or 0),
        "support_confidence_positive_pixels": int(
            constructed.summary.get("positive_support_confidence_pixel_count", 0) or 0
        ),
        "surface_uncertainty_finite_pixels": int(
            constructed.summary.get("finite_surface_uncertainty_pixel_count", 0) or 0
        ),
    }


__all__ = ["publish_primary_surface"]
