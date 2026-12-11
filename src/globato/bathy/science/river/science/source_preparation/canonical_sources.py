"""Resolve and materialize canonical river source artifacts."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import logging
from pathlib import Path
import shutil
from typing import Any

from filelock import FileLock
import rasterio

from globato.bathy.science.shared.files import ensure_dir
from globato.bathy.science.shared.raster.contract import (
    validate_raster_has_valid_pixels,
)
from globato.bathy.science.shared.spatial import (
    project_aoi_bounds,
)
from globato.bathy.science.river.science.grid_preparation import write_grid_template
from globato.bathy.science.river.science.product_cache import (
    build_river_network_identity_tag,
    river_cache_key,
    river_cache_root,
    stabilize_canonical_resolution_m,
)
from globato.bathy.science.river.science.river_context import RiverWorkflowContext
from globato.bathy.science.river.science.source_preparation.authoritative_support import (
    materialize_prepared_authoritative_measurements,
)

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class CanonicalMaterializedSources:
    """All files produced by canonical authoritative-source materialization."""

    authoritative_measured_only_path: Path
    authoritative_support_mask_path: Path
    authoritative_bed_path: Path


def canonical_materialized_source_paths(
    materialized_dir: Path,
) -> CanonicalMaterializedSources:
    return CanonicalMaterializedSources(
        authoritative_measured_only_path=materialized_dir
        / "canonical_solve_authoritative_measured_only.tif",
        authoritative_support_mask_path=materialized_dir
        / "canonical_solve_authoritative_support_mask.tif",
        authoritative_bed_path=materialized_dir
        / "canonical_solve_bed_observations.tif",
    )


def _validate_canonical_measured_support(outputs: CanonicalMaterializedSources) -> None:
    validate_raster_has_valid_pixels(
        outputs.authoritative_measured_only_path,
        operation="river_canonical_authoritative_measurements",
    )
    validate_raster_has_valid_pixels(
        outputs.authoritative_support_mask_path,
        operation="river_canonical_authoritative_support_mask",
    )


def materialize_canonical_authoritative_sources(
    *,
    cfg: Any,
    template_path: Path,
    materialized_dir: Path,
    measured_raster_path: Path,
    logger: logging.Logger,
) -> CanonicalMaterializedSources:
    """Align application-prepared authoritative measurements to the solve grid."""

    outputs = canonical_materialized_source_paths(Path(materialized_dir))
    try:
        materialize_prepared_authoritative_measurements(
            measured_values=measured_raster_path,
            template_path=template_path,
            authoritative_out_path=outputs.authoritative_measured_only_path,
            support_mask_out_path=outputs.authoritative_support_mask_path,
            measured_mask=cfg.measured_mask,
            bed_output=outputs.authoritative_bed_path,
            bed_domain_mask=cfg.river_guidance_mask,
            connected_water_mask=cfg.source_connected_water_mask,
            bed_osm_topology=cfg.bed_osm_topology,
            logger=logger,
        )
        _validate_canonical_measured_support(outputs)
    except (FileNotFoundError, ValueError) as exc:
        raise RuntimeError(
            f"river_prepared_authoritative_measurements_invalid:{exc}"
        ) from exc
    except Exception as exc:
        raise RuntimeError(
            "river_workflow_canonical_authoritative_materialization_failed"
        ) from exc
    return outputs


def write_canonical_solve_grid_template(
    path: Path,
    *,
    canonical_solve_aoi: str,
    projected_crs: str,
    target_resolution_m: float,
) -> Path:
    bounds = project_aoi_bounds(canonical_solve_aoi, projected_crs)
    write_grid_template(
        path,
        bounds=bounds,
        crs=projected_crs,
        resolution_m=target_resolution_m,
    )
    return path


def read_template_resolution_m(path: Path) -> float:
    with rasterio.open(path) as ds:
        return float(abs(ds.transform.a))


def ensure_canonical_solve_grid_template(
    path: Path,
    *,
    canonical_solve_aoi: str,
    projected_crs: str,
    target_resolution_m: float,
) -> Path:
    if Path(path).exists():
        return Path(path)
    return write_canonical_solve_grid_template(
        path,
        canonical_solve_aoi=canonical_solve_aoi,
        projected_crs=projected_crs,
        target_resolution_m=target_resolution_m,
    )


@contextmanager
def build_river_workflow_context(
    cfg: Any,
    *,
    domain: Any,
    measured_raster_path: Path,
    source_signature: str,
    logger: logging.Logger,
) -> Iterator[RiverWorkflowContext]:
    """Materialize and lock shared solve files until the caller finishes using them."""

    canonical = domain.canonical
    solve_aoi = str(domain.raster_solve_aoi)
    raw_resolution_m = float(domain.target_resolution_m)
    target_resolution_m = stabilize_canonical_resolution_m(raw_resolution_m)
    network_identity = build_river_network_identity_tag(
        river_system_id=str(canonical.canonical_system_id),
        solve_aoi=solve_aoi,
        selected_reach_count=int(canonical.selected_reach_count),
        network_path=canonical.canonical_network_gpkg,
    )
    identity_values = {
        "river_system_id": str(canonical.canonical_system_id),
        "solve_aoi": solve_aoi,
        "projected_crs": str(domain.projected_crs),
        "target_resolution_m": float(target_resolution_m),
        "network_identity": network_identity,
        "source_signature": str(source_signature),
        "river_settings": asdict(cfg.river),
    }
    cache_key = river_cache_key(**identity_values)
    bundle_root = ensure_dir(
        river_cache_root(cache_root=Path(cfg.cache_root), cache_key=cache_key)
    )
    logger.info(
        "[RIVER][WORKFLOW] Prepared larger-domain sources: export_aoi=%s solve_aoi=%s "
        "system_id=%s selected_reaches=%d cache_key=%s",
        domain.export_aoi,
        solve_aoi,
        canonical.canonical_system_id,
        int(canonical.selected_reach_count),
        cache_key,
    )

    with FileLock(bundle_root / ".scientific_products.lock"):
        stable_network_path = Path(bundle_root) / "01_river_solve_network.gpkg"
        if not stable_network_path.exists():
            shutil.copy2(Path(canonical.canonical_network_gpkg), stable_network_path)

        materialized_dir = ensure_dir(Path(bundle_root) / "materialized_sources")
        grid_path = ensure_canonical_solve_grid_template(
            Path(materialized_dir) / "river_solve_grid_template.tif",
            canonical_solve_aoi=solve_aoi,
            projected_crs=str(domain.projected_crs),
            target_resolution_m=float(target_resolution_m),
        )
        resolution_m = stabilize_canonical_resolution_m(
            read_template_resolution_m(grid_path)
        )
        materialized = materialize_canonical_authoritative_sources(
            cfg=cfg,
            template_path=grid_path,
            materialized_dir=materialized_dir,
            measured_raster_path=measured_raster_path,
            logger=logger,
        )

        product_cache_root = ensure_dir(Path(bundle_root) / "scientific_products")
        cache_index_path = product_cache_root / "index.json"
        yield RiverWorkflowContext(
            cfg=cfg,
            out_dir=Path(cfg.output_root) / "river_workflow",
            run_output_root=Path(cfg.output_root),
            run_id=str(cfg.run_id),
            export_aoi=str(domain.export_aoi),
            projected_crs=str(domain.projected_crs),
            target_resolution_m=float(resolution_m),
            network_gpkg=stable_network_path,
            solve_aoi=solve_aoi,
            grid_template_path=grid_path,
            canonical_system_id=str(canonical.canonical_system_id),
            selected_reach_count=int(canonical.selected_reach_count),
            authoritative_measured_only_path=materialized.authoritative_measured_only_path,
            authoritative_support_mask_path=materialized.authoritative_support_mask_path,
            authoritative_bed_path=materialized.authoritative_bed_path,
            product_cache_root=product_cache_root,
            product_cache_index_path=cache_index_path,
            product_cache_key=cache_key,
        )
