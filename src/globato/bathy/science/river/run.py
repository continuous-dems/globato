"""One direct river production route.

The application supplies explicit measured-first inputs and the already selected
canonical river system. This module materializes run-specific measured support,
runs the fixed scientific sequence, reuses the validated river product cache when
available, exports to the AOI grid, and publishes accepted bed elevations.
Numerical methods remain in :mod:`river.science`.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
import logging
from pathlib import Path
import time
from typing import Any


from globato.bathy.science.river.configuration import RiverConfig
from globato.bathy.science.shared.source_products import (
    ElevationSource,
    publish_elevation_source,
)

from globato.bathy.science.river.science.backbone import (
    BackboneStageRequest,
    construct_bed_backbone,
    prepare_backbone_support,
    review_backbone_export_subset_flatness,
    publish_bed_backbone,
)
from globato.bathy.science.river.science.centerline import run_centerline_stage
from globato.bathy.science.river.science.export_products import (
    ExportStageResult,
    export_river_surface,
    publish_river_science_package,
)
from globato.bathy.science.river.science.grid_preparation import (
    run_authoritative_stage,
    run_grid_stage,
)
from globato.bathy.science.river.science.measurements import (
    run_authoritative_bed_stage,
    run_observed_offset_stage,
)
from globato.bathy.science.river.science.modeled_offsets import run_modeled_offset_stage
from globato.bathy.science.river.science.product_cache import (
    load_river_product_cache,
    materialize_river_product_cache,
    write_river_product_cache,
)
from globato.bathy.science.river.science.request import RiverRunRequest
from globato.bathy.science.river.science.river_context import RiverWorkflowContext
from globato.bathy.science.river.science.solve_domain import run_solve_domain_stage
from globato.bathy.science.river.science.source_preparation.river_network import (
    RiverProviderNotApplicableError,
)
from globato.bathy.science.river.science.source_preparation.source_bundle import (
    prepare_river_workflow_context,
)
from globato.bathy.science.river.science.stage_results import GridStageResult
from globato.bathy.science.river.science.surface_corridor import run_corridor_stage
from globato.bathy.science.river.science.surface import (
    PrimarySurfaceStageRequest,
    construct_primary_surface,
    evaluate_primary_surface_qc,
    prepare_primary_surface_inputs,
    publish_primary_surface,
)
from globato.bathy.science.river.science.wse import run_wse_proxy_stage
from globato.bathy.science.river.science.wse_profiles import WSEProfilesUnavailableError

RIVER_SCIENTIFIC_STEP_COUNT = 6


@dataclass(frozen=True)
class RiverWorkflowPipelineResult:
    """Final products returned by the direct river science route."""

    export_result: ExportStageResult
    science_metrics: dict[str, Any]
    river_product_cache_reused: bool
    canonical_system_id: str
    canonical_selected_reach_count: int
    canonical_solve_aoi: str
    cache_key: str
    river_science_path: Path | None
    river_surface_path: Path
    river_support_confidence_path: Path
    river_surface_uncertainty_path: Path

    def to_run_metrics(self) -> dict[str, Any]:
        metrics = {
            "cache_reused": self.river_product_cache_reused,
            "cache_stages": {
                "scientific_products": (
                    "HIT" if self.river_product_cache_reused else "BUILT"
                ),
            },
            "canonical_system_id": self.canonical_system_id,
            "canonical_selected_reach_count": int(self.canonical_selected_reach_count),
            "canonical_solve_aoi": self.canonical_solve_aoi,
            **self.science_metrics,
            "scientific_outputs": {
                "river_science": str(self.river_science_path)
                if self.river_science_path
                else None,
                "river_bed_surface": str(self.river_surface_path),
                "river_support_confidence": str(self.river_support_confidence_path),
                "river_surface_uncertainty": str(self.river_surface_uncertainty_path),
                "river_export_elevation": str(
                    self.export_result.river_guidance_export_path
                ),
                "river_export_support": str(
                    self.export_result.river_take_mask_export_path
                ),
                "river_export_corridor": str(
                    self.export_result.river_corridor_mask_export_path
                ),
                "river_export_measured_mask": str(
                    self.export_result.export_authoritative_support_mask_path
                ),
            },
        }
        metrics["export"] = {
            "support_confidence_positive_pixels": int(
                self.export_result.positive_support_confidence_export_count or 0
            ),
            "surface_uncertainty_finite_pixels": int(
                self.export_result.finite_surface_uncertainty_export_count or 0
            ),
            "aoi_grid_surface_pixels": int(
                self.export_result.take_export_pixel_count or 0
            ),
            "corridor_pixels": int(self.export_result.corridor_export_pixel_count or 0),
            "authoritative_support_pixels": int(
                self.export_result.support_export_pixel_count or 0
            ),
        }
        return metrics


@contextmanager
def _river_step(
    logger: logging.Logger,
    number: int,
    title: str,
    *,
    cache_reused: bool,
) -> Iterator[None]:
    """Log one visible step around direct scientific work."""

    started = time.monotonic()
    logger.info("[RIVER][STEP %d/%d] %s.", number, RIVER_SCIENTIFIC_STEP_COUNT, title)
    yield
    logger.info(
        "[RIVER][STEP %d/%d][COMPLETE] %s duration_s=%.3f cache_reused=%s",
        number,
        RIVER_SCIENTIFIC_STEP_COUNT,
        title,
        max(0.0, time.monotonic() - started),
        cache_reused,
    )


def _require_measurement_support(
    metrics: dict[str, Any], *, config: RiverConfig
) -> None:
    if int(metrics["wse"]["centerline_supported_count"] or 0) <= 0:
        raise RiverProviderNotApplicableError(
            "no_centerline_wse_support",
            "No centerline record had measured bank-edge water-surface support",
        )
    if config.depth_mode == "fixed":
        return
    if int(metrics["measured_bed"]["finite_bed_count"] or 0) <= 0:
        # Auto must not bypass QC when bed observations exist but all offsets fail.
        if (
            config.depth_mode == "auto"
            and int(metrics["observed_offsets"]["finite_count"] or 0) == 0
        ):
            return
        raise RiverProviderNotApplicableError(
            "no_measured_river_bed_support",
            "No finite authoritative river-bed measurements were available",
        )
    if int(metrics["observed_offsets"]["finite_count"] or 0) <= 0:
        reasons = dict(metrics["observed_offsets"].get("rejection_reasons") or {})
        detail = "No finite measured WSE-to-bed offsets were available"
        if reasons:
            detail += "; rejected=" + ",".join(
                f"{key}:{value}" for key, value in sorted(reasons.items())
            )
        raise RiverProviderNotApplicableError(
            "no_observed_river_bed_offsets",
            detail,
        )


def _require_finite_river_science(metrics: dict[str, Any]) -> None:
    if int(metrics["modeled_offsets"]["finite_count"] or 0) <= 0:
        raise RuntimeError("river_no_finite_modeled_offsets_after_measured_support")
    if int(metrics["backbone"]["finite_backbone_count"] or 0) <= 0:
        raise RuntimeError("river_no_finite_backbone_after_measured_support")
    if int(metrics["surface"]["finite_surface_pixels"] or 0) <= 0:
        raise RuntimeError("river_no_finite_surface_after_measured_support")


def _require_export_application(export_result: ExportStageResult) -> None:
    if int(export_result.take_export_pixel_count or 0) <= 0:
        raise RuntimeError("river_no_application_pixels_after_completed_surface")


def _build_backbone(
    ctx: RiverWorkflowContext,
    wse_frame: Any,
    modeled_offset_points_path: Path,
    modeled_offset_metrics: dict[str, Any],
) -> tuple[dict[str, Any], Any]:
    request = BackboneStageRequest(
        context=ctx,
        wse=wse_frame,
        modeled_offset_points_path=modeled_offset_points_path,
        finite_modeled_offset_count=int(modeled_offset_metrics["finite_count"] or 0),
    )
    prepared = prepare_backbone_support(request)
    constructed = construct_bed_backbone(request, prepared)
    return publish_bed_backbone(request, constructed), constructed.frame


def _build_surface(
    ctx: RiverWorkflowContext,
    grid_result: GridStageResult,
    corridor_path: Path,
    corridor_metrics: dict[str, Any],
    backbone_metrics: dict[str, Any],
    backbone_frame: Any,
) -> dict[str, Any]:
    request = PrimarySurfaceStageRequest(
        context=ctx,
        grid_result=grid_result,
        corridor_path=corridor_path,
        corridor_pixel_count=int(corridor_metrics["corridor_pixel_count"] or 0),
        finite_backbone_count=int(backbone_metrics["finite_backbone_count"] or 0),
        backbone_frame=backbone_frame,
    )
    prepared = prepare_primary_surface_inputs(request)
    constructed = construct_primary_surface(request, prepared)
    qc = evaluate_primary_surface_qc(prepared, constructed)
    return publish_primary_surface(request, prepared, constructed, qc)


def _run_river_science(ctx: RiverWorkflowContext) -> RiverWorkflowPipelineResult:
    """Run the fixed river route directly from scientific owners."""

    logger = logging.getLogger(ctx.logger_name)
    cached = load_river_product_cache(ctx)
    cache_reused = cached is not None
    science_metrics: dict[str, Any] = (
        materialize_river_product_cache(ctx, cached) if cached is not None else {}
    )

    with _river_step(
        logger,
        1,
        "Resolve connected river and working grid",
        cache_reused=False,
    ):
        solve_result = run_solve_domain_stage(ctx)
        logger.info(
            "[RIVER][WORKING_REGION] system_id=%s", solve_result.canonical_system_id
        )
        logger.info(
            "[RIVER][WORKING_REGION] domain=%s", solve_result.canonical_solve_aoi
        )
        logger.info(
            "[RIVER][SOLVE] Requested AOI will be subset from the larger-domain river result after construction."
        )
        grid_result = run_grid_stage(ctx, solve_result)
        authoritative_result = run_authoritative_stage(ctx, grid_result)

    with _river_step(
        logger, 2, "Build centerline and channel domain", cache_reused=cache_reused
    ):
        if cached is None:
            centerline_path = run_centerline_stage(
                ctx,
                solve_result,
                authoritative_result,
                grid_result,
            )

    with _river_step(
        logger,
        3,
        "Estimate WSE and collect measured bed support",
        cache_reused=cache_reused,
    ):
        if cached is None:
            wse_metrics, wse_frame = run_wse_proxy_stage(ctx, centerline_path)
            authoritative_bed_path, measured_bed_metrics = run_authoritative_bed_stage(
                ctx,
                centerline_path,
                authoritative_result,
            )
            observed_offset_path, observed_offset_metrics = run_observed_offset_stage(
                ctx,
                wse_frame,
                authoritative_bed_path,
            )
            measurement_metrics: dict[str, Any] = {
                "wse": {
                    "centerline_record_count": int(wse_metrics["record_count"] or 0),
                    "centerline_supported_count": int(
                        wse_metrics["centerline_support_count"] or 0
                    ),
                    "support_count_source": "wse_support_source",
                    "finite_wse_count": int(wse_metrics["finite_wse_count"] or 0),
                },
                "measured_bed": measured_bed_metrics,
                "observed_offsets": observed_offset_metrics,
            }
        else:
            measurement_metrics = {
                name: science_metrics[name]
                for name in ("wse", "measured_bed", "observed_offsets")
            }
        logger.info(
            "[RIVER][MEASURED_SUPPORT] wse_centerline=%d authoritative_bed=%d "
            "offset_candidates=%d offsets_accepted=%d offsets_rejected=%d "
            "median_accepted_offset_m=%s rejection_reasons=%s",
            int(measurement_metrics["wse"]["centerline_supported_count"] or 0),
            int(measurement_metrics["measured_bed"]["finite_bed_count"] or 0),
            int(measurement_metrics["observed_offsets"]["candidate_count"] or 0),
            int(measurement_metrics["observed_offsets"]["finite_count"] or 0),
            int(measurement_metrics["observed_offsets"]["excluded_count"] or 0),
            (
                f"{float(measurement_metrics['observed_offsets']['median_m']):.3f}"
                if measurement_metrics["observed_offsets"].get("median_m") is not None
                else "none"
            ),
            dict(
                measurement_metrics["observed_offsets"].get("rejection_reasons") or {}
            ),
        )
        _require_measurement_support(measurement_metrics, config=ctx.cfg.river)
        logger.info(
            "[RIVER][DEPTH] mode=%s assumed_depth=%s m",
            ctx.cfg.river.depth_mode,
            ctx.cfg.river.depth,
        )

    with _river_step(
        logger, 4, "Build the centerline bed backbone", cache_reused=cache_reused
    ):
        if cached is not None:
            review_backbone_export_subset_flatness(
                ctx,
                ctx.paths.centerline_bed_backbone_points,
            )
        else:
            modeled_offset_path, modeled_offset_metrics = run_modeled_offset_stage(
                ctx,
                wse_frame,
                observed_offset_path,
            )
            backbone_metrics, backbone_frame = _build_backbone(
                ctx,
                wse_frame,
                modeled_offset_path,
                modeled_offset_metrics,
            )

    with _river_step(
        logger, 5, "Create the channel surface", cache_reused=cache_reused
    ):
        if cached is None:
            corridor_path, corridor_metrics = run_corridor_stage(
                ctx,
                solve_result,
                grid_result,
                backbone_frame,
            )
            surface_metrics = _build_surface(
                ctx,
                grid_result,
                corridor_path,
                corridor_metrics,
                backbone_metrics,
                backbone_frame,
            )
            science_metrics = {
                **measurement_metrics,
                "modeled_offsets": modeled_offset_metrics,
                "backbone": backbone_metrics,
                "surface": surface_metrics,
            }
        _require_finite_river_science(science_metrics)

    if cached is None:
        write_river_product_cache(ctx=ctx, science_metrics=science_metrics)

    with _river_step(
        logger, 6, "Export river surface and masks to AOI grid", cache_reused=False
    ):
        export_result = export_river_surface(
            ctx,
            grid_result,
            authoritative_result,
        )
        _require_export_application(export_result)

    return RiverWorkflowPipelineResult(
        export_result=export_result,
        science_metrics=science_metrics,
        river_product_cache_reused=bool(cache_reused),
        canonical_system_id=str(ctx.canonical_system_id),
        canonical_selected_reach_count=int(ctx.selected_reach_count),
        canonical_solve_aoi=str(ctx.solve_aoi),
        cache_key=str(ctx.product_cache_key),
        river_science_path=publish_river_science_package(ctx=ctx),
        river_surface_path=Path(ctx.paths.river_primary_surface_solve),
        river_support_confidence_path=Path(ctx.paths.river_support_confidence_solve),
        river_surface_uncertainty_path=Path(ctx.paths.river_surface_uncertainty_solve),
    )


def execute_river_application(
    *,
    request: RiverRunRequest,
    log: logging.Logger | None = None,
) -> tuple[ElevationSource | None, dict[str, Any]]:
    """Build River source elevations and diagnostics from prepared inputs."""
    from globato.bathy.science.shared.identity import RIVER_SCIENTIFIC_PRODUCTS

    logger = log or logging.getLogger(__name__)
    (request.output_root / "river_workflow").mkdir(parents=True, exist_ok=True)
    try:
        with prepare_river_workflow_context(request, logger=logger) as context:
            pipeline = _run_river_science(context)
    except WSEProfilesUnavailableError as exc:
        return None, {
            "status": "not_applicable",
            "reason": "no_finite_wse_profiles",
            "detail": str(exc),
        }
    except RiverProviderNotApplicableError as exc:
        return None, {
            "status": "not_applicable",
            "reason": exc.reason_code,
            "detail": exc.detail,
        }

    export = pipeline.export_result
    product = publish_elevation_source(
        provider="river",
        elevation=export.river_guidance_export_path,
        support=export.river_take_mask_export_path,
        protected=export.export_authoritative_support_mask_path
        if request.exclude_measured_from_source
        else None,
        permission=request.source_permission_mask,
        connected_water=request.source_connected_water_mask,
        destination=request.output_root / "sources/river",
        evidence={
            "method": RIVER_SCIENTIFIC_PRODUCTS.to_dict(),
            "canonical_system_id": pipeline.canonical_system_id,
            "cache_key": pipeline.cache_key,
            "quality": "advisory_support_not_calibrated_probability",
            "configured_depth_prior_used_m": pipeline.science_metrics[
                "modeled_offsets"
            ].get("configured_depth_prior_used_m"),
        },
    )
    return product, {
        "status": "accepted_source_ready" if product else "not_applicable",
        "reason": None if product else "NO_ACCEPTED_SOURCE_CELLS",
        "metrics": pipeline.to_run_metrics(),
    }
