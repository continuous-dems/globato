"""Coordinate canonical river domain, source identity, and materialization."""

from __future__ import annotations

from contextlib import AbstractContextManager
from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Any

from globato.bathy.science.shared.files import ensure_dir
from globato.bathy.science.river.science.product_cache import (
    resolve_canonical_source_signature,
)
from globato.bathy.science.river.science.river_context import (
    RiverWorkflowContext,
    build_river_workflow_paths,
)
from globato.bathy.science.river.science.source_preparation.canonical_domain import (
    active_raster_solve_aoi_for_export,
    load_or_build_canonical_river_solve_domain,
    select_canonical_seed_aoi,
)
from globato.bathy.science.river.science.source_preparation.canonical_sources import (
    build_river_workflow_context,
)


@dataclass(frozen=True, kw_only=True)
class CanonicalSourceContext:
    """Inputs used only while selecting/caching the canonical river network."""

    cache_root: Path
    export_aoi: str
    seed_aoi: str
    projected_crs: str
    target_resolution_m: float
    network_gpkg: Path
    paths: Any


@dataclass(frozen=True, kw_only=True)
class CanonicalSourceDomain:
    """Application-prepared canonical river domain and source geometry."""

    canonical: Any
    raster_solve_aoi: str
    export_aoi: str
    projected_crs: str
    target_resolution_m: float
    network_gpkg: Path


def prepare_canonical_source_domain(
    *,
    derived_cache_root: Path,
    cache_root: Path,
    canonical_seed_aoi: str | None,
    active_raster_halo_km: float,
    source_domain_aoi: str,
    export_aoi: str,
    explicit_raster_solve_aoi: str | None,
    projected_crs: str,
    target_resolution_m: float,
    network_gpkg: Path,
    logger: logging.Logger,
) -> CanonicalSourceDomain:
    """Resolve the connected network and the dense active raster AOI once."""

    seed_aoi = select_canonical_seed_aoi(str(export_aoi), canonical_seed_aoi)
    logger.info(
        "[RIVER][WORKFLOW] Canonical solve seed: seed_aoi=%s export_aoi=%s source_domain_aoi=%s",
        seed_aoi,
        export_aoi,
        source_domain_aoi,
    )
    temp_root = ensure_dir(Path(derived_cache_root) / "river_source_preparation")
    context = CanonicalSourceContext(
        cache_root=cache_root,
        export_aoi=str(export_aoi),
        seed_aoi=str(seed_aoi),
        projected_crs=str(projected_crs),
        target_resolution_m=float(target_resolution_m),
        network_gpkg=Path(network_gpkg),
        paths=build_river_workflow_paths(temp_root),
    )
    canonical = load_or_build_canonical_river_solve_domain(
        context,
        logger=logger,
    )
    raster_aoi = active_raster_solve_aoi_for_export(
        export_aoi=str(export_aoi),
        source_domain_aoi=str(source_domain_aoi),
        explicit_raster_solve_aoi=explicit_raster_solve_aoi,
        active_raster_halo_km=active_raster_halo_km,
    )
    logger.info(
        "[RIVER][WORKFLOW] Raster solve AOI: raster_aoi=%s canonical_aoi=%s export_aoi=%s",
        raster_aoi,
        canonical.canonical_solve_aoi,
        export_aoi,
    )
    return CanonicalSourceDomain(
        canonical=canonical,
        raster_solve_aoi=str(raster_aoi),
        export_aoi=str(export_aoi),
        projected_crs=str(projected_crs),
        target_resolution_m=float(target_resolution_m),
        network_gpkg=Path(network_gpkg),
    )


def prepare_river_workflow_context(
    cfg: Any,
    *,
    logger: logging.Logger,
) -> AbstractContextManager[RiverWorkflowContext]:
    """Validate the prepared domain, materialize sources, and return river context."""

    domain = getattr(cfg, "canonical_source_domain", None)
    if domain is None:
        raise RuntimeError("river_canonical_source_domain_not_prepared")
    if str(domain.export_aoi) != str(cfg.export_aoi):
        raise RuntimeError(
            "prepared_river_domain_export_aoi_mismatch:"
            f"expected={cfg.export_aoi};actual={domain.export_aoi}"
        )
    if str(domain.projected_crs) != str(cfg.working_srs):
        raise RuntimeError(
            "prepared_river_domain_crs_mismatch:"
            f"expected={cfg.working_srs};actual={domain.projected_crs}"
        )
    if not Path(domain.network_gpkg).is_file():
        raise RuntimeError("prepared_canonical_river_network_missing")
    if not (float(domain.target_resolution_m) > 0.0):
        raise RuntimeError("prepared_river_domain_invalid_resolution")

    logger.info(
        "[RIVER][WORKFLOW] Using application-prepared canonical domain: "
        "system_id=%s reaches=%d network=%s",
        domain.canonical.canonical_system_id,
        int(domain.canonical.selected_reach_count),
        domain.canonical.canonical_network_gpkg,
    )
    signature = resolve_canonical_source_signature(cfg)
    return build_river_workflow_context(
        cfg,
        domain=domain,
        measured_raster_path=signature.measured_raster_path,
        source_signature=signature.source_signature,
        logger=logger,
    )
