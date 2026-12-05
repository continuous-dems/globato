"""Stage 3 coordinator for the river water-surface elevation profile.

The public stage remains here. Measured support sampling, independent profile
fitting, and network-parent continuity have direct scientific owners in
``wse_support.py``, ``wse_profiles.py``, and ``wse_confluences.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
import time
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd

from globato.bathy.science.river.science.artifact_validation import (
    validate_wse_proxy_frame,
)
from globato.bathy.science.river.science.river_context import RiverWorkflowContext
from globato.bathy.science.river.science.wse_confluences import (
    WSEConfluenceParameters,
    apply_network_confluence_wse_continuity,
)
from globato.bathy.science.river.science.wse_profiles import (
    fit_independent_wse_profiles,
)
from globato.bathy.science.river.science.wse_support import (
    WSESupportPreparation,
    prepare_wse_support,
)


@dataclass(frozen=True)
class WSEProfileFitResult:
    frame: gpd.GeoDataFrame
    canonical_measured: Path
    support_source_meta: dict[str, Any]


def _confluence_parameters(ctx: RiverWorkflowContext) -> WSEConfluenceParameters:
    river = ctx.cfg.river
    return WSEConfluenceParameters(
        anchor_density_radius_m=float(river.anchor_density_radius_m),
        scaffold_transition_m=float(river.scaffold_transition_m),
    )


def fit_longitudinal_wse_profiles(
    ctx: RiverWorkflowContext,
    prepared: WSESupportPreparation,
) -> WSEProfileFitResult:
    logger = logging.getLogger(getattr(ctx, "logger_name", __name__))
    logger.info(
        "[RIVER][WSE] Fitting independent longitudinal profiles: points=%s",
        int(len(prepared.frame)),
    )
    started = time.monotonic()
    independent = fit_independent_wse_profiles(prepared)
    logger.info(
        "[RIVER][WSE] Independent longitudinal profiles fitted: "
        "finite_points=%s/%s duration_s=%.3f",
        int(
            np.count_nonzero(
                np.isfinite(
                    pd.to_numeric(
                        independent.frame["wse_proxy_z_m"], errors="coerce"
                    ).to_numpy(dtype=float)
                )
            )
        ),
        int(len(independent.frame)),
        time.monotonic() - started,
    )
    logger.info("[RIVER][WSE] Applying network confluence continuity.")
    continuity_started = time.monotonic()
    out = apply_network_confluence_wse_continuity(
        independent.frame,
        _confluence_parameters(ctx),
    )
    logger.info(
        "[RIVER][WSE] Network confluence continuity complete: duration_s=%.3f",
        time.monotonic() - continuity_started,
    )
    return WSEProfileFitResult(
        frame=out,
        canonical_measured=prepared.canonical_measured,
        support_source_meta=prepared.support_source_meta,
    )


def _centerline_support_count(metadata: dict[str, Any]) -> int:
    value = metadata.get("centerline_support_count")
    if value is None:
        reference = metadata.get("centerline_support_reference")
        if isinstance(reference, dict):
            value = reference.get("centerline_support_count")
    return int(value or 0)


def summarize_wse_proxy(
    fitted: WSEProfileFitResult,
) -> dict[str, int]:
    out = fitted.frame
    finite = int(
        np.count_nonzero(
            np.isfinite(
                pd.to_numeric(out["wse_proxy_z_m"], errors="coerce").to_numpy(
                    dtype=float
                )
            )
        )
    )
    if finite == 0:
        raise RuntimeError("river_workflow_wse_profile_all_nan")
    validate_wse_proxy_frame(out)
    return {
        "record_count": int(len(out)),
        "finite_wse_count": finite,
        "centerline_support_count": _centerline_support_count(
            fitted.support_source_meta
        ),
    }


def run_wse_proxy_stage(
    ctx: RiverWorkflowContext,
    centerline_points_path: Path,
) -> tuple[dict[str, int], gpd.GeoDataFrame]:
    prepared = prepare_wse_support(ctx, centerline_points_path)
    fitted = fit_longitudinal_wse_profiles(ctx, prepared)
    return summarize_wse_proxy(fitted), fitted.frame


__all__ = [
    "WSESupportPreparation",
    "WSEProfileFitResult",
    "fit_longitudinal_wse_profiles",
    "summarize_wse_proxy",
    "run_wse_proxy_stage",
]
