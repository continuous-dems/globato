"""River artifact paths and direct run-level workflow context."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from globato.bathy.science.shared.files import ensure_dir
from globato.bathy.science.river.science.request import RiverRunRequest


@dataclass(frozen=True)
class RiverWorkflowPaths:
    river_science: Path
    canonical_solve_network: Path
    export_grid_template: Path
    export_authoritative_base_measured_only: Path
    export_authoritative_support_mask: Path
    centerline_points: Path
    centerline_authoritative_bed_points: Path
    centerline_observed_offset_points: Path
    centerline_modeled_offset_points: Path
    centerline_bed_backbone_points: Path
    river_primary_surface_solve: Path
    river_support_confidence_solve: Path
    river_surface_uncertainty_solve: Path
    river_corridor_solve: Path
    river_guidance_export: Path
    river_support_confidence_export: Path
    river_surface_uncertainty_export: Path
    river_corridor_mask_export: Path
    river_take_mask_export: Path


def build_river_workflow_paths(
    out_dir: str | Path,
    *,
    work_root: str | Path | None = None,
) -> RiverWorkflowPaths:
    root = ensure_dir(Path(out_dir))
    work_dir = ensure_dir(Path(work_root) if work_root is not None else root / "_work")
    science_dir = ensure_dir(root / "science")
    solve_domain_dir = ensure_dir(root / "solve_domain")
    grids_dir = ensure_dir(root / "grids")
    authoritative_dir = ensure_dir(root / "authoritative")
    sparse_points_dir = ensure_dir(work_dir / "centerline")
    surfaces_dir = ensure_dir(root / "surfaces")
    export_dir = ensure_dir(root / "export")
    return RiverWorkflowPaths(
        river_science=science_dir / "river_science.gpkg",
        canonical_solve_network=solve_domain_dir / "canonical_solve_network.gpkg",
        export_grid_template=grids_dir / "export_grid_template.tif",
        export_authoritative_base_measured_only=authoritative_dir
        / "export_authoritative_values.tif",
        export_authoritative_support_mask=authoritative_dir
        / "export_authoritative_support_mask.tif",
        centerline_points=sparse_points_dir / "centerline_points.gpkg",
        centerline_authoritative_bed_points=sparse_points_dir
        / "centerline_authoritative_bed_points.gpkg",
        centerline_observed_offset_points=sparse_points_dir
        / "centerline_observed_offset_points.gpkg",
        centerline_modeled_offset_points=sparse_points_dir
        / "centerline_modeled_offset_points.gpkg",
        centerline_bed_backbone_points=sparse_points_dir
        / "centerline_bed_backbone_points.gpkg",
        river_primary_surface_solve=surfaces_dir / "river_primary_surface_solve.tif",
        river_support_confidence_solve=surfaces_dir
        / "river_support_confidence_solve.tif",
        river_surface_uncertainty_solve=surfaces_dir
        / "river_surface_uncertainty_solve.tif",
        river_corridor_solve=surfaces_dir / "river_corridor_solve.tif",
        river_guidance_export=export_dir / "river_guidance_export.tif",
        river_support_confidence_export=export_dir
        / "river_support_confidence_export.tif",
        river_surface_uncertainty_export=export_dir
        / "river_surface_uncertainty_export.tif",
        river_corridor_mask_export=export_dir / "river_corridor_mask_export.tif",
        river_take_mask_export=export_dir / "river_take_mask_export.tif",
    )


@dataclass(frozen=True)
class RiverWorkflowContext:
    """Direct run-level values shared by river science stages.

    This is intentionally flat.  It replaces the previous request/domain/source/
    cache bundle nesting so numerical owners do not have to traverse transport
    objects to reach their inputs.
    """

    cfg: RiverRunRequest
    out_dir: Path
    run_id: str
    export_aoi: str
    projected_crs: str
    target_resolution_m: float
    network_gpkg: Path
    solve_aoi: str
    grid_template_path: Path
    canonical_system_id: str
    selected_reach_count: int
    authoritative_measured_only_path: Path
    authoritative_support_mask_path: Path
    product_cache_root: Path
    product_cache_index_path: Path
    product_cache_key: str
    run_output_root: Path | None = None
    logger_name: str = "river_workflow"
    paths: RiverWorkflowPaths | None = None

    def __post_init__(self) -> None:
        for field_name in (
            "out_dir",
            "network_gpkg",
            "grid_template_path",
            "authoritative_measured_only_path",
            "authoritative_support_mask_path",
            "product_cache_root",
            "product_cache_index_path",
        ):
            object.__setattr__(self, field_name, Path(getattr(self, field_name)))
        object.__setattr__(
            self,
            "run_output_root",
            Path(self.run_output_root)
            if self.run_output_root is not None
            else Path(self.out_dir).parent,
        )
        if self.paths is None:
            object.__setattr__(
                self,
                "paths",
                build_river_workflow_paths(
                    self.out_dir,
                    work_root=(
                        Path(self.run_output_root)
                        / "scratch"
                        / "derived_cache"
                        / str(self.run_id)
                        / "river_workflow"
                    ),
                ),
            )
