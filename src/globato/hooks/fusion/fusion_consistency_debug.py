"""Optional, per-source FusionState QC debug rasters (30-band extended schema).

Importing this module has no side effects; constructing diagnostic arrays only happens
when an individual source is selected for debugging.
"""

from __future__ import annotations
from pathlib import Path
import numpy as np
from globato.hooks.transforms.point_pixels import FUSION_BAND_MAP

_COUNT = FUSION_BAND_MAP["count"] - 1

DEBUG_BANDS = (
    "qc_factor",
    "external_factor",
    "internal_factor",
    "external_abs_residual_m",
    "internal_abs_residual_m",
    "source_count",
    "external_peer_count",
    "internal_peer_count",
    "external_coherence",
    "internal_coherence",
    "external_support_ratio",
    "internal_support_ratio",
    "qc_flags",
    "external_adaptive_threshold_m",
    "external_residual_strength",
    "external_effective_scrutiny",
    "external_local_comparable_cells",
    "external_direct_peer_fraction",
    "external_direct_scrutiny",
    "external_direct_eligible",
    "external_spatial_scrutiny",
    "external_spatial_eligible",
    "external_extreme_scrutiny",
    "external_extreme_eligible",
    "external_dispersion_scrutiny",
    "external_dispersion_eligible",
    "source_stddev_m",
    "external_peer_stddev_m",
    "external_peer_terrain_stddev_m",
    "external_dispersion_ratio",
)


def _selectors(value):
    """Normalize optional comma-separated debug source/group selectors."""
    if value is None:
        return ()
    if isinstance(value, str):
        return tuple(x.strip().casefold() for x in value.split(",") if x.strip())
    return tuple(str(x).strip().casefold() for x in value if str(x).strip())


DEBUG_FLAGS = (
    "1=external_disagree,2=internal_disagree,4=internally_protected,"
    "8=weak_protection_denied,16=hard_rejected,32=no_external_peer,"
    "64=no_internal_peer,128=extreme_evidence,256=dispersion_evidence"
)


def debug_selected(enabled, groups, sources, entry, path, group_key, label):
    if not enabled:
        return False
    if not (groups or sources):
        return True
    group_text = group_key.casefold()
    label = label.casefold()
    filename = Path(path).name.casefold()
    return any(s in group_text for s in groups) or any(
        s in label or s in filename for s in sources
    )


def debug_profile(dst_profile):
    profile = dst_profile.copy()
    profile.update(
        dtype="float32",
        count=len(DEBUG_BANDS),
        nodata=np.nan,
        compress="deflate",
        predictor=3,
        interleave="band",
        bigtiff="IF_SAFER",
    )
    return profile


def initialize_debug(dst, *, digest, source_path, group_key):
    for i, name in enumerate(DEBUG_BANDS, 1):
        dst.set_band_description(i, name)
    dst.update_tags(
        GLOBATO_QC_ID=digest,
        GLOBATO_QC_SOURCE=source_path,
        GLOBATO_QC_GROUP=group_key,
        GLOBATO_QC_FLAGS=DEBUG_FLAGS,
    )


def build_debug(
    factor,
    *,
    index,
    source_buf,
    external_factor,
    external_debug,
    use_internal,
    internal_factor=None,
    internal_debug=None,
    strong_internal_agreement=None,
    agrees=None,
    extreme_eligible=None,
    extreme_scrutiny=None,
    hard=False,
    hard_threshold=1.0,
    protect_internal_agreement=True,
):
    """Serialize only requested diagnostics; retain historical 24-band ordering."""
    shape = factor.shape
    nan = np.full(shape, np.nan, dtype=np.float64)
    zero = np.zeros(shape, dtype=np.float64)
    if use_internal:
        i_factor = internal_factor[index]
        i_residual = internal_debug["abs_residual"][index]
        i_count = internal_debug["peer_count"][index]
        i_coherence = internal_debug["coherence"][index]
        i_ratio = internal_debug["support_ratio"][index]
    else:
        i_factor = np.ones(shape)
        i_residual, i_count, i_coherence, i_ratio = nan, zero, zero, zero
    e_factor = external_factor[index]
    flags = np.zeros(shape, dtype=np.uint16)
    flags |= np.where(external_debug["disagreement"][index], 1, 0).astype(np.uint16)
    if use_internal:
        flags |= np.where(internal_debug["disagreement"][index], 2, 0).astype(np.uint16)
        if protect_internal_agreement:
            flags |= np.where(
                strong_internal_agreement[index] & (e_factor < 0.999999),
                4,
                0,
            ).astype(np.uint16)
        flags |= np.where(
            agrees[index] & ~strong_internal_agreement[index] & (e_factor < 0.999999),
            8,
            0,
        ).astype(np.uint16)
    if hard:
        flags |= np.where(
            (source_buf[_COUNT][index] > 0)
            & (factor < 0.999999)
            & (factor <= hard_threshold),
            16,
            0,
        ).astype(np.uint16)
    flags |= np.where(
        (source_buf[_COUNT][index] > 0) & (external_debug["peer_count"][index] <= 0),
        32,
        0,
    ).astype(np.uint16)
    if use_internal:
        flags |= np.where(
            (source_buf[_COUNT][index] > 0) & (i_count <= 0),
            64,
            0,
        ).astype(np.uint16)
    flags |= np.where(
        extreme_eligible[index] & (extreme_scrutiny[index] > 0),
        128,
        0,
    ).astype(np.uint16)
    flags |= np.where(
        external_debug["dispersion_eligible"][index]
        & (external_debug["dispersion_scrutiny"][index] > 0),
        256,
        0,
    ).astype(np.uint16)
    debug = np.stack(
        (
            factor,
            e_factor,
            i_factor,
            external_debug["abs_residual"][index],
            i_residual,
            external_debug["source_count"][index],
            external_debug["peer_count"][index],
            i_count,
            external_debug["coherence"][index],
            i_coherence,
            external_debug["support_ratio"][index],
            i_ratio,
            flags.astype(np.float64),
            external_debug["adaptive_threshold"][index],
            external_debug["residual_strength"][index],
            external_debug["effective_scrutiny"][index],
            external_debug["local_comparable"][index],
            external_debug["direct_fraction"][index],
            external_debug["direct_scrutiny"][index],
            external_debug["direct_eligible"][index].astype(np.float64),
            external_debug["spatial_scrutiny"][index],
            external_debug["spatial_eligible"][index].astype(np.float64),
            extreme_scrutiny[index],
            extreme_eligible[index].astype(np.float64),
            external_debug["dispersion_scrutiny"][index],
            external_debug["dispersion_eligible"][index].astype(np.float64),
            external_debug["source_stddev"][index],
            external_debug["peer_stddev"][index],
            external_debug["peer_terrain_std"][index],
            external_debug["dispersion_ratio"][index],
        )
    ).astype(np.float32)
    # Missing source cells are not candidate anomalies; make them
    # transparent in the debug raster, including all flag bands.
    absent = source_buf[_COUNT][index] <= 0
    debug[:, absent] = np.nan
    return debug
