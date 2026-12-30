"""Materialize the prepared canonical river network for the numerical stages."""

from __future__ import annotations

from pathlib import Path
import shutil

from globato.bathy.science.shared.spatial import format_aoi_wesn, require_aoi_wesn

from globato.bathy.science.river.science.artifact_validation import (
    validate_river_canonical_network_gpkg,
)
from globato.bathy.science.river.science.river_context import RiverWorkflowContext
from globato.bathy.science.river.science.stage_results import SolveDomainStageResult


def run_solve_domain_stage(ctx: RiverWorkflowContext) -> SolveDomainStageResult:
    """Copy the one canonical network; no second layer-selection route exists here."""

    source = Path(ctx.network_gpkg)
    destination = Path(ctx.paths.canonical_solve_network)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source.resolve() != destination.resolve():
        shutil.copy2(source, destination)
    validate_river_canonical_network_gpkg(destination)

    if not str(ctx.canonical_system_id).strip():
        raise RuntimeError("river_canonical_system_id_missing")
    canonical_solve_aoi = format_aoi_wesn(require_aoi_wesn(str(ctx.solve_aoi)))
    return SolveDomainStageResult(
        canonical_network_path=destination,
        canonical_solve_aoi=canonical_solve_aoi,
        canonical_system_id=str(ctx.canonical_system_id),
    )


__all__ = ["SolveDomainStageResult", "run_solve_domain_stage"]
