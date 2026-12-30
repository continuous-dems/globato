"""Export the absolute river surface and its masks to the requested AOI grid."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.windows import Window, from_bounds

from globato.bathy.science.river.science.artifact_validation import (
    RIVER_CANONICAL_FLOW_LAYER,
    validate_mask_raster,
    validate_support_mask_matches_values,
    validate_surface_raster,
    validate_take_mask_raster,
)
from globato.bathy.science.shared.raster.vertical_reference import (
    ensure_raster_elevation_vertical_reference,
)

from globato.bathy.science.river.science.river_context import RiverWorkflowContext
from globato.bathy.science.river.science.stage_results import (
    AuthoritativeStageResult,
    GridStageResult,
)


def publish_river_science_package(*, ctx: RiverWorkflowContext) -> Path:
    """Publish one concise GIS package containing the river solve evidence."""

    destination = ctx.paths.river_science
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.stem + ".tmp.gpkg")
    temporary.unlink(missing_ok=True)
    try:
        network = gpd.read_file(
            ctx.paths.canonical_solve_network,
            layer=RIVER_CANONICAL_FLOW_LAYER,
        )
        network.to_file(temporary, layer="network", driver="GPKG")

        measured_bed = gpd.read_file(ctx.paths.centerline_authoritative_bed_points)
        measured_bed.to_file(temporary, layer="measured_bed", driver="GPKG")

        solution = gpd.read_file(ctx.paths.centerline_bed_backbone_points)
        observed_path = ctx.paths.centerline_observed_offset_points
        if observed_path.is_file() and "point_id" in solution.columns:
            observed = gpd.read_file(observed_path)
            observed_fields = [
                name
                for name in (
                    "point_id",
                    "observed_offset_m",
                    "offset_support_class",
                    "offset_confidence",
                    "offset_anchor_weight",
                    "offset_qc_class",
                )
                if name in observed.columns
                and (name == "point_id" or name not in solution.columns)
            ]
            if len(observed_fields) > 1:
                solution = solution.merge(
                    observed[observed_fields].drop_duplicates(subset=["point_id"]),
                    on="point_id",
                    how="left",
                )
                solution = gpd.GeoDataFrame(
                    solution, geometry="geometry", crs=solution.crs
                )
        solution.to_file(temporary, layer="centerline_solution", driver="GPKG")
        temporary.replace(destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return destination


# -----------------------------------------------------------------------------
# Exact-grid export stage entry point
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class ExactRasterWindow:
    col_off: int
    row_off: int
    width: int
    height: int

    def rasterio_window(self) -> Window:
        return Window(self.col_off, self.row_off, self.width, self.height)


def exact_window_from_template(
    source_path: Path | str, template_path: Path | str
) -> ExactRasterWindow:
    """Resolve an integer source window exactly matching a same-CRS template."""

    with rasterio.open(source_path) as source, rasterio.open(template_path) as template:
        if source.crs != template.crs:
            raise ValueError(
                f"exact_window_crs_mismatch:source={source.crs}:template={template.crs}"
            )
        if not (
            np.isclose(float(source.res[0]), float(template.res[0]), atol=1e-6)
            and np.isclose(
                abs(float(source.res[1])), abs(float(template.res[1])), atol=1e-6
            )
        ):
            raise ValueError("exact_window_resolution_mismatch")
        raw = from_bounds(*template.bounds, transform=source.transform)
        window = Window(
            col_off=int(round(float(raw.col_off))),
            row_off=int(round(float(raw.row_off))),
            width=int(round(float(raw.width))),
            height=int(round(float(raw.height))),
        )
        if window.width <= 0 or window.height <= 0:
            raise ValueError("exact_window_empty")
        if (
            window.col_off < 0
            or window.row_off < 0
            or window.col_off + window.width > source.width
            or window.row_off + window.height > source.height
        ):
            raise ValueError("exact_window_outside_source")
        if source.window_transform(window) != template.transform:
            raise ValueError("exact_window_transform_mismatch")
        if (window.height, window.width) != (template.height, template.width):
            raise ValueError("exact_window_shape_mismatch")
        return ExactRasterWindow(
            col_off=int(window.col_off),
            row_off=int(window.row_off),
            width=int(window.width),
            height=int(window.height),
        )


def _clean_profile(profile: Mapping[str, Any]) -> dict[str, Any]:
    cleaned = dict(profile)
    for key in ("blockxsize", "blockysize", "BLOCKXSIZE", "BLOCKYSIZE"):
        cleaned.pop(key, None)
    return cleaned


def subset_float_raster_to_template_exact(
    *,
    src_path: Path,
    template_path: Path,
    dst_path: Path,
    dst_nodata: float = -9999.0,
) -> int:
    exact = exact_window_from_template(src_path, template_path)
    with rasterio.open(template_path) as template, rasterio.open(src_path) as source:
        profile = _clean_profile(template.profile)
        values = source.read(1, window=exact.rasterio_window()).astype(np.float32)
        values[source.read_masks(1, window=exact.rasterio_window()) == 0] = np.float32(
            dst_nodata
        )
        dataset_tags = dict(source.tags() or {})
        band_tags = dict(source.tags(1) or {})
        if source.nodata is not None:
            values[values == np.float32(source.nodata)] = np.float32(dst_nodata)
        values[~np.isfinite(values)] = np.float32(dst_nodata)
    profile.update(
        dtype="float32", count=1, nodata=np.float32(dst_nodata), compress="deflate"
    )
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if dst_path.exists():
        dst_path.unlink()
    with rasterio.open(dst_path, "w", **profile) as destination:
        destination.write(values, 1)
        if dataset_tags:
            destination.update_tags(**dataset_tags)
        if band_tags:
            destination.update_tags(1, **band_tags)
    return int(np.count_nonzero(values != np.float32(dst_nodata)))


def subset_binary_mask_to_template_exact(
    *, src_path: Path, template_path: Path, dst_path: Path
) -> int:
    exact = exact_window_from_template(src_path, template_path)
    with rasterio.open(template_path) as template, rasterio.open(src_path) as source:
        profile = _clean_profile(template.profile)
        values = source.read(1, window=exact.rasterio_window())
        dataset_tags = dict(source.tags() or {})
        band_tags = dict(source.tags(1) or {})
        valid = np.isfinite(values) & (
            source.read_masks(1, window=exact.rasterio_window()) > 0
        )
        if source.nodata is not None and np.isfinite(float(source.nodata)):
            valid &= values != source.nodata
        mask = np.asarray(valid & (values > 0), dtype=np.uint8)
    profile.update(dtype="uint8", count=1, nodata=0, compress="deflate")
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if dst_path.exists():
        dst_path.unlink()
    with rasterio.open(dst_path, "w", **profile) as destination:
        destination.write(mask, 1)
        if dataset_tags:
            destination.update_tags(**dataset_tags)
        if band_tags:
            destination.update_tags(1, **band_tags)
    return int(np.count_nonzero(mask))


def _valid_raster_mask(arr: np.ndarray, nodata: float | int | None) -> np.ndarray:
    valid = np.isfinite(arr)
    if nodata is not None and np.isfinite(float(nodata)):
        valid &= arr != np.asarray(nodata, dtype=arr.dtype)
    return valid


def build_take_mask(
    *,
    corridor_mask_path: Path,
    guidance_path: Path,
    dst_path: Path,
) -> int:
    """Build the river application mask from the finite river surface.

    Every finite surface cell inside the canonical river corridor is eligible
    for full replacement. Support confidence remains a separate QC product and
    never gates application.
    """
    with rasterio.open(corridor_mask_path) as corridor_ds:
        corridor_values = corridor_ds.read(1)
        corridor = (
            _valid_raster_mask(corridor_values, corridor_ds.nodata)
            & (corridor_values > 0)
            & (corridor_ds.read_masks(1) > 0)
        )
        expected_shape = corridor.shape
        profile = corridor_ds.profile.copy()
        expected_grid = (corridor_ds.transform, corridor_ds.crs)
    with rasterio.open(guidance_path) as guidance_ds:
        guidance = guidance_ds.read(1)
        if guidance.shape != expected_shape:
            raise ValueError("river_take_mask_guidance_shape_mismatch")
        if (guidance_ds.transform, guidance_ds.crs) != expected_grid:
            raise ValueError("river_take_mask_guidance_grid_mismatch")
        guidance_valid = _valid_raster_mask(guidance, guidance_ds.nodata) & (
            guidance_ds.read_masks(1) > 0
        )

    missing_surface = corridor & ~guidance_valid
    if np.any(missing_surface):
        raise ValueError(
            "river_surface_incomplete_inside_corridor:"
            f"missing_pixels={int(np.count_nonzero(missing_surface))}"
        )
    take_u8 = np.asarray(corridor, dtype=np.uint8)
    for k in ("blockxsize", "blockysize", "BLOCKXSIZE", "BLOCKYSIZE"):
        profile.pop(k, None)
    profile.update(dtype="uint8", count=1, nodata=0, compress="deflate")
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if dst_path.exists():
        dst_path.unlink()
    with rasterio.open(dst_path, "w", **profile) as out_ds:
        out_ds.write(take_u8, 1)
    return int(np.count_nonzero(take_u8))


@dataclass(frozen=True)
class RiverProviderExportPaths:
    authoritative_measured: Path
    authoritative_support_mask: Path
    guidance: Path
    support_confidence: Path
    surface_uncertainty: Path
    corridor_mask: Path
    take_mask: Path


@dataclass(frozen=True)
class RiverProviderExportRequest:
    template_path: Path
    measured_source: Path
    support_source_role: str
    guidance_source: Path
    support_confidence_source: Path
    surface_uncertainty_source: Path
    corridor_source: Path
    authoritative_support_source: Path
    outputs: RiverProviderExportPaths
    vertical_datum_epsg: int = 5703
    route_tag: str = "river_provider_export"


@dataclass(frozen=True)
class ExportStageResult:
    export_grid_template_path: Path
    export_authoritative_support_mask_path: Path
    river_guidance_export_path: Path
    river_corridor_mask_export_path: Path
    river_take_mask_export_path: Path
    corridor_export_pixel_count: int
    support_export_pixel_count: int
    take_export_pixel_count: int
    positive_support_confidence_export_count: int = 0
    finite_surface_uncertainty_export_count: int = 0


def _subset_float(*, src_path: Path, template_path: Path, dst_path: Path) -> int:
    try:
        return subset_float_raster_to_template_exact(
            src_path=src_path, template_path=template_path, dst_path=dst_path
        )
    except ValueError as exc:
        raise ValueError(
            f"river_export_template_not_exact_parent_subset_float:src={src_path};"
            f"template={template_path};dst={dst_path}"
        ) from exc


def _subset_binary(*, src_path: Path, template_path: Path, dst_path: Path) -> int:
    try:
        return subset_binary_mask_to_template_exact(
            src_path=src_path, template_path=template_path, dst_path=dst_path
        )
    except ValueError as exc:
        raise ValueError(
            f"river_export_template_not_exact_parent_subset_binary:src={src_path};"
            f"template={template_path};dst={dst_path}"
        ) from exc


def _mask_guidance_to_take_domain(*, guidance_path: Path, take_mask_path: Path) -> int:
    """Make the exported surface footprint exactly match river ownership."""

    valid_count = 0
    with (
        rasterio.open(guidance_path, "r+") as guidance,
        rasterio.open(take_mask_path) as take_mask,
    ):
        if (
            guidance.width != take_mask.width
            or guidance.height != take_mask.height
            or guidance.transform != take_mask.transform
            or guidance.crs != take_mask.crs
        ):
            raise RuntimeError("river_export_guidance_take_grid_mismatch")
        nodata = guidance.nodata
        if nodata is None or not np.isfinite(float(nodata)):
            raise RuntimeError("river_export_guidance_requires_finite_nodata")
        nodata_value = np.asarray(nodata, dtype=np.float32)
        for _, window in guidance.block_windows(1):
            values = guidance.read(1, window=window).astype(np.float32)
            take_values = take_mask.read(1, window=window)
            take = (
                _valid_raster_mask(take_values, take_mask.nodata)
                & (take_values > 0)
                & (take_mask.read_masks(1, window=window) > 0)
            )
            finite = (
                np.isfinite(values)
                & (values != nodata_value)
                & (guidance.read_masks(1, window=window) > 0)
            )
            missing = take & ~finite
            if np.any(missing):
                raise RuntimeError(
                    "river_export_surface_missing_inside_take_domain:"
                    f"missing_pixels={int(np.count_nonzero(missing))}"
                )
            values[~take] = nodata_value
            guidance.write(values, 1, window=window)
            valid_count += int(np.count_nonzero(take))
        guidance.update_tags(
            APPLICATION_FOOTPRINT="exact_river_take_mask",
            APPLICATION_MASK_REFERENCE=str(take_mask_path),
        )
    return valid_count


def export_provider_components(
    *, request: RiverProviderExportRequest
) -> ExportStageResult:
    """Export one scientifically complete river-provider handoff to the AOI grid."""
    out = request.outputs
    template_path = request.template_path
    _subset_float(
        src_path=request.measured_source,
        template_path=template_path,
        dst_path=out.authoritative_measured,
    )
    _subset_float(
        src_path=request.guidance_source,
        template_path=template_path,
        dst_path=out.guidance,
    )
    _subset_float(
        src_path=request.support_confidence_source,
        template_path=template_path,
        dst_path=out.support_confidence,
    )
    _subset_float(
        src_path=request.surface_uncertainty_source,
        template_path=template_path,
        dst_path=out.surface_uncertainty,
    )
    corridor_count = _subset_binary(
        src_path=request.corridor_source,
        template_path=template_path,
        dst_path=out.corridor_mask,
    )
    support_count = _subset_binary(
        src_path=request.authoritative_support_source,
        template_path=template_path,
        dst_path=out.authoritative_support_mask,
    )
    take_count = build_take_mask(
        corridor_mask_path=out.corridor_mask,
        guidance_path=out.guidance,
        dst_path=out.take_mask,
    )

    guidance_count = _mask_guidance_to_take_domain(
        guidance_path=out.guidance,
        take_mask_path=out.take_mask,
    )
    if int(guidance_count) != int(take_count):
        raise RuntimeError(
            "river_export_guidance_take_count_mismatch:"
            f"guidance={guidance_count};take={take_count}"
        )

    with rasterio.open(out.support_confidence) as weight_ds:
        weight = weight_ds.read(1).astype(np.float32)
        valid = np.isfinite(weight)
        if weight_ds.nodata is not None and np.isfinite(float(weight_ds.nodata)):
            valid &= weight != np.float32(weight_ds.nodata)
        if np.any(valid & ((weight < 0.0) | (weight > 1.0))):
            raise RuntimeError("river_export_support_confidence_outside_unit_interval")
        positive_confidence_count = int(np.count_nonzero(valid & (weight > 0.0)))

    with rasterio.open(out.surface_uncertainty) as uncertainty_ds:
        uncertainty = uncertainty_ds.read(1).astype(np.float32)
        uncertainty_valid = np.isfinite(uncertainty)
        if uncertainty_ds.nodata is not None and np.isfinite(
            float(uncertainty_ds.nodata)
        ):
            uncertainty_valid &= uncertainty != np.float32(uncertainty_ds.nodata)
        if np.any(uncertainty_valid & (uncertainty < 0.0)):
            raise RuntimeError("river_export_surface_uncertainty_negative")
        finite_uncertainty_count = int(np.count_nonzero(uncertainty_valid))
    with rasterio.open(out.surface_uncertainty, "r+") as uncertainty_ds:
        uncertainty_ds.update_tags(
            VALUE_SEMANTICS="advisory_river_surface_uncertainty",
            UNITS="m",
            CALIBRATION_STATUS="screening_estimate_not_calibrated_prediction_interval",
            USED_FOR_APPLICATION="false",
        )

    common_route_tag = {"VERTICAL_REFERENCE_PUBLICATION_ROUTE": request.route_tag}
    ensure_raster_elevation_vertical_reference(
        out.authoritative_measured,
        datum_epsg=request.vertical_datum_epsg,
        role="river_export_bed_support_elevation",
        extra_tags={
            "ELEVATION_ROLE": "authoritative_measured_bed_elevation",
            "AUTHORITATIVE": "true",
            "RIVER_SUPPORT_SOURCE_ROLE": request.support_source_role,
            **common_route_tag,
        },
    )
    ensure_raster_elevation_vertical_reference(
        out.guidance,
        datum_epsg=request.vertical_datum_epsg,
        role="river_export_bed_surface",
        extra_tags={
            "ELEVATION_ROLE": "river_generated_bed_surface",
            "AUTHORITATIVE": "false",
            "APPLICATION_SEMANTICS": "full_replacement_inside_river_application_mask",
            "SUPPORT_CONFIDENCE_USED_FOR_APPLICATION": "false",
            **common_route_tag,
        },
    )
    validate_surface_raster(
        raster_path=out.guidance,
        template_path=template_path,
    )
    for mask_path in (out.corridor_mask, out.authoritative_support_mask):
        validate_mask_raster(raster_path=mask_path, template_path=template_path)
    validate_support_mask_matches_values(
        measured_path=out.authoritative_measured,
        support_mask_path=out.authoritative_support_mask,
    )
    validate_take_mask_raster(
        take_mask_path=out.take_mask,
        corridor_mask_path=out.corridor_mask,
        guidance_path=out.guidance,
        template_path=template_path,
    )
    return ExportStageResult(
        export_grid_template_path=template_path,
        export_authoritative_support_mask_path=out.authoritative_support_mask,
        river_guidance_export_path=out.guidance,
        river_corridor_mask_export_path=out.corridor_mask,
        river_take_mask_export_path=out.take_mask,
        positive_support_confidence_export_count=int(positive_confidence_count),
        finite_surface_uncertainty_export_count=int(finite_uncertainty_count),
        corridor_export_pixel_count=int(corridor_count),
        support_export_pixel_count=int(support_count),
        take_export_pixel_count=int(take_count),
    )


def export_river_surface(
    ctx: RiverWorkflowContext,
    grid_result: GridStageResult,
    authoritative_result: AuthoritativeStageResult,
) -> ExportStageResult:
    """Export the completed river surface and controls to the AOI grid."""

    outputs = RiverProviderExportPaths(
        authoritative_measured=ctx.paths.export_authoritative_base_measured_only,
        authoritative_support_mask=ctx.paths.export_authoritative_support_mask,
        guidance=ctx.paths.river_guidance_export,
        support_confidence=ctx.paths.river_support_confidence_export,
        surface_uncertainty=ctx.paths.river_surface_uncertainty_export,
        corridor_mask=ctx.paths.river_corridor_mask_export,
        take_mask=ctx.paths.river_take_mask_export,
    )
    request = RiverProviderExportRequest(
        template_path=grid_result.export_grid_template_path,
        measured_source=authoritative_result.solve_authoritative_base_measured_only_path,
        support_source_role="authoritative_measured_raster",
        guidance_source=ctx.paths.river_primary_surface_solve,
        support_confidence_source=Path(ctx.paths.river_support_confidence_solve),
        surface_uncertainty_source=Path(ctx.paths.river_surface_uncertainty_solve),
        corridor_source=ctx.paths.river_corridor_solve,
        authoritative_support_source=authoritative_result.solve_authoritative_support_mask_path,
        outputs=outputs,
        vertical_datum_epsg=int(ctx.cfg.working_vcrs_epsg),
        route_tag="direct_river_surface_export",
    )
    return export_provider_components(request=request)


__all__ = [
    "ExactRasterWindow",
    "RiverProviderExportPaths",
    "RiverProviderExportRequest",
    "ExportStageResult",
    "exact_window_from_template",
    "subset_float_raster_to_template_exact",
    "subset_binary_mask_to_template_exact",
    "build_take_mask",
    "export_provider_components",
    "export_river_surface",
]
