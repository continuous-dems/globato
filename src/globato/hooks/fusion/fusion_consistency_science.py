"""FusionState consistency numeric primitives, independent of hook lifecycle."""

from __future__ import annotations
import numpy as np

import scipy.ndimage

from .fusion_consistency_debug import build_debug
from globato.hooks.transforms.point_pixels import FUSION_BAND_MAP

_ZW = FUSION_BAND_MAP["z_weighted_sum"] - 1
_COUNT = FUSION_BAND_MAP["count"] - 1
_W = FUSION_BAND_MAP["weight_sum"] - 1
_Z2W = FUSION_BAND_MAP["z2_weighted_sum"] - 1
_WU2 = FUSION_BAND_MAP["weighted_uncertainty_sq"] - 1
_XW = FUSION_BAND_MAP["x_weighted_sum"] - 1
_YW = FUSION_BAND_MAP["y_weighted_sum"] - 1
_LINEAR_WEIGHTED_BANDS = (_ZW, _W, _Z2W, _XW, _YW)


def _finalized_fields(state: np.ndarray):
    count = state[_COUNT].astype(np.float64, copy=False)
    weight = state[_W].astype(np.float64, copy=False)
    valid = (count > 0) & np.isfinite(weight) & (np.abs(weight) > 1e-12)

    z = np.full(count.shape, np.nan, dtype=np.float64)
    stddev = np.zeros(count.shape, dtype=np.float64)

    with np.errstate(divide="ignore", invalid="ignore"):
        z[valid] = state[_ZW][valid] / weight[valid]
        second = state[_Z2W][valid] / weight[valid]
        variance = second - np.square(z[valid])
        stddev[valid] = np.sqrt(np.clip(variance, 0.0, None))

    return z, stddev, count, valid


def _filter_fusion_state(
    state: np.ndarray,
    factor: np.ndarray,
    *,
    hard: bool = False,
    hard_threshold: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply consistency factors while preserving FusionState semantics.

    Soft mode treats ``factor`` as a per-point weight multiplier. Count remains
    unchanged because the observations still exist.

    Hard mode removes source cells whose soft factor is at or below
    ``hard_threshold``. All sufficient-statistic bands, including count, are
    set to zero so the cell behaves as if
    the source contributed no observations there. This is important for
    ``mixed`` and ``supercede`` where a nonzero count could otherwise affect
    source/tier selection even with zero weight.

    Returns ``(filtered_state, removed_mask)``.
    """

    out = state.astype(np.float64, copy=True)
    factor = np.asarray(factor, dtype=np.float64)
    flagged = (state[_COUNT] > 0) & (factor < 0.999999)

    if hard:
        threshold = float(np.clip(hard_threshold, 0.0, 1.0))
        removed = flagged & (factor <= threshold)
        out[:, removed] = 0.0
        return out, removed

    for band in _LINEAR_WEIGHTED_BANDS:
        out[band] *= factor

    # sum((w*u)^2): scaling each w by f scales this sufficient statistic by f^2.
    out[_WU2] *= np.square(factor)

    # Count intentionally remains unchanged in soft mode.
    return out, np.zeros(flagged.shape, dtype=bool)


# The evaluation mixin is numerical only: no raster I/O or Fetchez lifecycle.
# The hook passes buffered FusionStates and a core-window index here.


class ConsistencyScoring:
    """Numerical FusionState consistency evaluation.

    Configuration attributes are initialized by the concrete hook.
    """

    radius: int
    sigma: float
    min_residual: float
    residual_span: float
    floor: float
    min_peer_cells: int

    preserve_coherence: float
    support_weighted_coherence: bool
    support_count_cap: float

    internal_min_count: int
    internal_min_peer_cells: int
    protect_internal_agreement: bool

    direct_evidence_scrutiny: bool
    direct_min_peer_count: int
    direct_support_ratio: float
    direct_support_full_ratio: float
    direct_residual_multiplier: float
    direct_residual_full_multiplier: float

    direct_spatial_evidence: bool
    direct_spatial_min_peer_count: int
    direct_spatial_min_cells: int
    direct_spatial_full_cells: int

    extreme_evidence: bool
    extreme_min_peer_count: int
    extreme_min_cells: int
    extreme_full_cells: int
    extreme_residual_multiplier: float
    extreme_residual_full_multiplier: float

    dispersion_evidence: bool
    dispersion_min_peer_count: int
    dispersion_min_cells: int
    dispersion_full_cells: int
    dispersion_min_source_std_m: float
    dispersion_max_peer_std_m: float
    dispersion_max_peer_terrain_std_m: float
    dispersion_peer_std_floor_m: float
    dispersion_std_ratio: float
    dispersion_full_std_ratio: float
    dispersion_residual_multiplier: float
    dispersion_residual_full_multiplier: float

    hard: bool
    hard_threshold: float

    def _consistency_factor(
        self,
        source_state: np.ndarray,
        peer_state: np.ndarray,
        *,
        group_suspicion: float = 0.0,
        min_peer_cells: int | None = None,
        return_evidence: bool = False,
        return_diagnostics: bool = False,
        extreme_no_internal_peer: np.ndarray | None = None,
    ):
        """Compare observed source cells to observed peers, without interpolation.

        When enabled, spatial coherence is weighted by capped source counts,
        then its *protective* effect is reduced if the source has less local
        observation support than the peer. An optional direct-evidence
        scrutiny term independently caps coherence protection when a source
        disagrees strongly with better-supported observed peers. An optional
        spatial route also allows high-confidence contradictions supported by
        widespread direct observed overlap, even when source counts dominate. No count
        by itself triggers a penalty; missing comparisons stay neutral.
        """
        source_z, source_stddev, source_count, source_valid = _finalized_fields(
            source_state
        )
        peer_z, peer_stddev, peer_count, peer_valid = _finalized_fields(peer_state)
        comparable = source_valid & peer_valid
        factor = np.ones(source_valid.shape, dtype=np.float64)

        # Return actual observed counts for interpreting support in QGIS.
        source_obs = np.where(source_valid, np.maximum(source_count, 0.0), 0.0)
        peer_obs = np.where(peer_valid, np.maximum(peer_count, 0.0), 0.0)
        residual = np.full(factor.shape, np.nan, dtype=np.float64)
        coherence = np.zeros_like(factor)
        support_ratio = np.zeros_like(factor)
        supported = np.zeros_like(comparable)
        agrees = np.zeros_like(comparable)
        disagreement = np.zeros_like(comparable)
        adaptive_threshold = np.full_like(factor, np.nan)
        residual_strength = np.zeros_like(factor)
        effective_scrutiny = np.zeros_like(factor)
        local_comparable = np.zeros_like(factor)
        direct_fraction = np.zeros_like(factor)
        direct_scrutiny = np.zeros_like(factor)
        direct_eligible = np.zeros_like(comparable)
        spatial_scrutiny = np.zeros_like(factor)
        spatial_eligible = np.zeros_like(comparable)
        extreme_scrutiny = np.zeros_like(factor)
        extreme_eligible = np.zeros_like(comparable)
        dispersion_scrutiny = np.zeros_like(factor)
        dispersion_eligible = np.zeros_like(comparable)
        peer_terrain_std = None
        dispersion_ratio = None

        if np.any(comparable):
            residual[comparable] = np.abs(source_z[comparable] - peer_z[comparable])
            adaptive_threshold = np.maximum(
                self.min_residual,
                self.sigma * peer_stddev,
            )
            disagreement = comparable & (residual > adaptive_threshold)
            size = (2 * self.radius) + 1
            area = float(size * size)
            local_comparable = (
                scipy.ndimage.uniform_filter(
                    comparable.astype(np.float64),
                    size=size,
                    mode="nearest",
                )
                * area
            )

            if self.support_weighted_coherence:
                # Cap counts to avoid a dense single track overwhelming the
                # neighborhood. The peer count is kept separate from source
                # priority weights, which can reflect acquisition recency.
                src_support = np.where(
                    comparable,
                    np.minimum(source_obs, self.support_count_cap),
                    0.0,
                )
                peer_support = np.where(
                    comparable,
                    np.minimum(peer_obs, self.support_count_cap),
                    0.0,
                )
                weighted_disagreement = (
                    scipy.ndimage.uniform_filter(
                        src_support * disagreement,
                        size=size,
                        mode="nearest",
                    )
                    * area
                )
                weighted_comparable = (
                    scipy.ndimage.uniform_filter(
                        src_support,
                        size=size,
                        mode="nearest",
                    )
                    * area
                )
                coherence = np.divide(
                    weighted_disagreement,
                    weighted_comparable,
                    out=np.zeros_like(factor),
                    where=weighted_comparable > 0,
                )
                local_src = weighted_comparable
                local_peer = (
                    scipy.ndimage.uniform_filter(
                        peer_support,
                        size=size,
                        mode="nearest",
                    )
                    * area
                )
                # 1 when equally/stronger supported, <1 for sparse anomalous
                # patches compared with well-supported observed peers.
                support_ratio = np.clip(
                    np.divide(
                        local_src,
                        local_peer,
                        out=np.zeros_like(factor),
                        where=local_peer > 0,
                    ),
                    0.0,
                    1.0,
                )
                protective_coherence = coherence * support_ratio
            else:
                local_disagreement = (
                    scipy.ndimage.uniform_filter(
                        disagreement.astype(np.float64),
                        size=size,
                        mode="nearest",
                    )
                    * area
                )
                coherence = np.divide(
                    local_disagreement,
                    local_comparable,
                    out=np.zeros_like(factor),
                    where=local_comparable > 0,
                )
                support_ratio[comparable] = 1.0
                protective_coherence = coherence

            isolatedness = np.clip(
                1.0 - protective_coherence / self.preserve_coherence,
                0.0,
                1.0,
            )
            effective_scrutiny = np.maximum(
                isolatedness,
                float(np.clip(group_suspicion, 0.0, 1.0)),
            )
            if self.direct_evidence_scrutiny or self.direct_spatial_evidence:
                # Both evidence routes require observed same-cell peers and a
                # residual exceeding the existing uncertainty-aware threshold.
                # Neither a high sounding count nor spatial coverage alone
                # constitutes evidence of an elevation error.
                total_count = source_obs + peer_obs
                direct_fraction = np.divide(
                    peer_obs,
                    total_count,
                    out=np.zeros_like(factor),
                    where=total_count > 0,
                )
                ratio = np.divide(
                    residual,
                    adaptive_threshold,
                    out=np.zeros_like(factor),
                    where=comparable
                    & np.isfinite(adaptive_threshold)
                    & (adaptive_threshold > 0),
                )
                residual_confidence = np.clip(
                    (ratio - self.direct_residual_multiplier)
                    / (
                        self.direct_residual_full_multiplier
                        - self.direct_residual_multiplier
                    ),
                    0.0,
                    1.0,
                )

                if self.direct_evidence_scrutiny:
                    direct_eligible = (
                        disagreement
                        & (peer_obs >= self.direct_min_peer_count)
                        & (direct_fraction >= self.direct_support_ratio)
                        & (ratio >= self.direct_residual_multiplier)
                    )
                    support_confidence = np.clip(
                        (direct_fraction - self.direct_support_ratio)
                        / (self.direct_support_full_ratio - self.direct_support_ratio),
                        0.0,
                        1.0,
                    )
                    direct_scrutiny = np.where(
                        direct_eligible,
                        support_confidence * residual_confidence,
                        0.0,
                    )

                if self.direct_spatial_evidence:
                    # Alternative to peer count dominance: observed direct
                    # overlap over enough neighboring cells. Only the center
                    # cell is tested for residual/peer count; neighborhood
                    # coverage modulates confidence, not the mean elevation.
                    spatial_eligible = (
                        disagreement
                        & (peer_obs >= self.direct_spatial_min_peer_count)
                        & (local_comparable >= self.direct_spatial_min_cells)
                        & (ratio >= self.direct_residual_multiplier)
                    )
                    spatial_confidence = np.clip(
                        (local_comparable - self.direct_spatial_min_cells)
                        / (
                            self.direct_spatial_full_cells
                            - self.direct_spatial_min_cells
                        ),
                        0.0,
                        1.0,
                    )
                    spatial_scrutiny = np.where(
                        spatial_eligible,
                        spatial_confidence * residual_confidence,
                        0.0,
                    )

                effective_scrutiny = np.maximum.reduce(
                    (
                        effective_scrutiny,
                        direct_scrutiny,
                        spatial_scrutiny,
                    )
                )
            # The extreme route has no within-survey protection: it is only
            # eligible for sources with *zero* same-cell internal peer counts.
            # Evaluate it alongside relative/spatial evidence, not in a second
            # pass over the final factor.
            if self.extreme_evidence and extreme_no_internal_peer is not None:
                ratio = np.divide(
                    residual,
                    adaptive_threshold,
                    out=np.zeros_like(factor),
                    where=np.isfinite(adaptive_threshold) & (adaptive_threshold > 0),
                )
                extreme_eligible = (
                    extreme_no_internal_peer
                    & disagreement
                    & (peer_obs >= self.extreme_min_peer_count)
                    & (local_comparable >= self.extreme_min_cells)
                    & (ratio >= self.extreme_residual_multiplier)
                )
                residual_confidence = np.clip(
                    (ratio - self.extreme_residual_multiplier)
                    / (
                        self.extreme_residual_full_multiplier
                        - self.extreme_residual_multiplier
                    ),
                    0.0,
                    1.0,
                )
                spatial_confidence = np.clip(
                    (local_comparable - self.extreme_min_cells)
                    / (self.extreme_full_cells - self.extreme_min_cells),
                    0.0,
                    1.0,
                )
                extreme_scrutiny = np.where(
                    extreme_eligible,
                    residual_confidence * spatial_confidence,
                    0.0,
                )
                effective_scrutiny = np.maximum(effective_scrutiny, extreme_scrutiny)

            # Optional dispersion corroboration: a variable source can be
            # contradicted by a stable, flat observed peer neighborhood even
            # when the source has many more soundings. Avoid slope artifacts:
            # compare *observed* peer elevation variation across local cells,
            # not just within-cell variance. Never infer values into empty cells.
            # Like extreme evidence, this cannot overrule same-cell internal peers.
            if self.dispersion_evidence and extreme_no_internal_peer is not None:
                valid_peer = comparable & np.isfinite(peer_z)
                size = 2 * self.radius + 1
                area = float(size * size)
                n = (
                    scipy.ndimage.uniform_filter(
                        valid_peer.astype(np.float64),
                        size=size,
                        mode="nearest",
                    )
                    * area
                )
                peer_values = np.where(valid_peer, peer_z, 0.0)
                local_mean = np.divide(
                    scipy.ndimage.uniform_filter(peer_values, size=size, mode="nearest")
                    * area,
                    n,
                    out=np.zeros_like(factor),
                    where=n > 0,
                )
                local_second = np.divide(
                    scipy.ndimage.uniform_filter(
                        peer_values * peer_values, size=size, mode="nearest"
                    )
                    * area,
                    n,
                    out=np.zeros_like(factor),
                    where=n > 0,
                )
                peer_terrain_std = np.sqrt(
                    np.maximum(local_second - local_mean * local_mean, 0.0)
                )
                dispersion_ratio = np.divide(
                    source_stddev,
                    np.maximum(peer_stddev, self.dispersion_peer_std_floor_m),
                    out=np.zeros_like(factor),
                    where=comparable,
                )
                residual_ratio = np.divide(
                    residual,
                    adaptive_threshold,
                    out=np.zeros_like(factor),
                    where=comparable
                    & np.isfinite(adaptive_threshold)
                    & (adaptive_threshold > 0),
                )
                dispersion_eligible = (
                    extreme_no_internal_peer
                    & disagreement
                    & (peer_obs >= self.dispersion_min_peer_count)
                    & (n >= self.dispersion_min_cells)
                    & (source_stddev >= self.dispersion_min_source_std_m)
                    & (peer_stddev <= self.dispersion_max_peer_std_m)
                    & (peer_terrain_std <= self.dispersion_max_peer_terrain_std_m)
                    & (dispersion_ratio >= self.dispersion_std_ratio)
                    & (residual_ratio >= self.dispersion_residual_multiplier)
                )
                dispersion_confidence = np.clip(
                    (dispersion_ratio - self.dispersion_std_ratio)
                    / (self.dispersion_full_std_ratio - self.dispersion_std_ratio),
                    0.0,
                    1.0,
                )
                residual_confidence = np.clip(
                    (residual_ratio - self.dispersion_residual_multiplier)
                    / (
                        self.dispersion_residual_full_multiplier
                        - self.dispersion_residual_multiplier
                    ),
                    0.0,
                    1.0,
                )
                coverage_confidence = np.clip(
                    (n - self.dispersion_min_cells)
                    / (self.dispersion_full_cells - self.dispersion_min_cells),
                    0.0,
                    1.0,
                )
                dispersion_scrutiny = np.where(
                    dispersion_eligible,
                    dispersion_confidence * residual_confidence * coverage_confidence,
                    0.0,
                )
                effective_scrutiny = np.maximum(effective_scrutiny, dispersion_scrutiny)

            # Missing peers have NaN residuals. Multiplying a zero disagreement
            # mask by NaN still gives NaN, which previously poisoned the final
            # factor and silently bypassed hard rejection. Missing evidence is
            # neutral: only finite, observed disagreements carry severity.
            measurable = (
                disagreement & np.isfinite(residual) & np.isfinite(adaptive_threshold)
            )
            residual_strength[measurable] = np.clip(
                (residual[measurable] - adaptive_threshold[measurable])
                / self.residual_span,
                0.0,
                1.0,
            )
            required_cells = (
                self.min_peer_cells if min_peer_cells is None else min_peer_cells
            )
            sufficient_context = local_comparable >= required_cells
            supported = comparable & sufficient_context
            agrees = supported & ~disagreement
            penalty = disagreement & sufficient_context
            factor = np.clip(
                1.0
                - (1.0 - self.floor) * penalty * residual_strength * effective_scrutiny,
                self.floor,
                1.0,
            )

        if return_diagnostics:
            diagnostics = {
                "abs_residual": residual,
                "source_count": source_obs,
                "peer_count": peer_obs,
                "coherence": coherence,
                "support_ratio": support_ratio,
                "disagreement": disagreement,
                "supported": supported,
                "adaptive_threshold": adaptive_threshold,
                "residual_strength": residual_strength,
                "effective_scrutiny": effective_scrutiny,
                "local_comparable": local_comparable,
                "direct_fraction": direct_fraction,
                "direct_scrutiny": direct_scrutiny,
                "direct_eligible": direct_eligible,
                "spatial_scrutiny": spatial_scrutiny,
                "spatial_eligible": spatial_eligible,
                "extreme_scrutiny": extreme_scrutiny,
                "extreme_eligible": extreme_eligible,
                "source_stddev": source_stddev,
                "peer_stddev": peer_stddev,
                "peer_terrain_std": (
                    peer_terrain_std
                    if peer_terrain_std is not None
                    else np.zeros_like(factor)
                ),
                "dispersion_ratio": (
                    dispersion_ratio
                    if dispersion_ratio is not None
                    else np.zeros_like(factor)
                ),
                "dispersion_scrutiny": dispersion_scrutiny,
                "dispersion_eligible": dispersion_eligible,
            }
            if return_evidence:
                return factor, supported, agrees, diagnostics
            return factor, diagnostics
        if return_evidence:
            return factor, supported, agrees
        return factor

    def _score_buffer(
        self,
        source_buf,
        group_buf,
        global_buf,
        index,
        *,
        group_suspicion: float = 0.0,
        internal_suspicion: float = 0.0,
        use_internal: bool = False,
        return_metrics: bool = False,
        return_debug: bool = False,
    ):
        """QC for a window with a radius halo; comparisons only use observations."""
        # All three external evidence routes are resolved in one score pass.
        # Missing internal peers are only considered for the extreme route.
        internal_peer = group_buf - source_buf if use_internal else None

        no_internal_peer = None
        if self.extreme_evidence or self.dispersion_evidence:
            if internal_peer is not None:
                no_internal_peer = internal_peer[_COUNT] <= 0
            else:
                no_internal_peer = np.ones(source_buf.shape[-2:], dtype=bool)
        external_peer = global_buf - group_buf
        external_result = self._consistency_factor(
            source_buf,
            external_peer,
            group_suspicion=group_suspicion,
            extreme_no_internal_peer=no_internal_peer,
            return_diagnostics=return_debug,
        )
        if return_debug:
            external_factor, external_debug = external_result
        else:
            external_factor = external_result

        metrics = {
            "internal_supported": 0,
            "internal_agreed": 0,
            "internal_adjusted": 0,
            "external_protected": 0,
            "weak_support_protection_denied": 0,
            "internal_strong_agreement": 0,
        }
        factor_buf = external_factor
        if use_internal and internal_peer is not None:
            result = self._consistency_factor(
                source_buf,
                internal_peer,
                group_suspicion=internal_suspicion,
                min_peer_cells=self.internal_min_peer_cells,
                return_evidence=True,
                return_diagnostics=return_debug,
            )
            if return_debug:
                internal_factor, supported, agrees, internal_debug = result
            else:
                internal_factor, supported, agrees = result
            # Require real same-cell peer soundings for protection. Sparse
            # comparisons still participate in the rejection calculation.
            strong_internal_agreement = agrees & (
                internal_peer[_COUNT] >= self.internal_min_count
            )
            factor_buf = np.minimum(external_factor, internal_factor)
            if self.protect_internal_agreement:
                factor_buf = np.where(
                    strong_internal_agreement,
                    internal_factor,
                    factor_buf,
                )

        if return_debug:
            extreme_scrutiny = external_debug["extreme_scrutiny"]
            extreme_eligible = external_debug["extreme_eligible"]

        factor = factor_buf[index]
        # Fail loudly if another non-finite scoring path is introduced. NaNs
        # must never silently pass through hard rejection or soft weighting.
        observed = source_buf[_COUNT][index] > 0
        if not np.all(np.isfinite(factor[observed])):
            raise ValueError(
                "fusion_consistency produced non-finite QC factor for observed cells"
            )
        if use_internal:
            metrics["internal_supported"] = int(np.count_nonzero(supported[index]))
            metrics["internal_agreed"] = int(np.count_nonzero(agrees[index]))
            metrics["internal_adjusted"] = int(
                np.count_nonzero((internal_factor[index] < 0.999999) & supported[index])
            )
            metrics["external_protected"] = (
                int(
                    np.count_nonzero(
                        strong_internal_agreement[index]
                        & (external_factor[index] < 0.999999)
                    )
                )
                if self.protect_internal_agreement
                else 0
            )
            metrics["internal_strong_agreement"] = int(
                np.count_nonzero(strong_internal_agreement[index])
            )
            metrics["weak_support_protection_denied"] = int(
                np.count_nonzero(
                    agrees[index]
                    & ~strong_internal_agreement[index]
                    & (external_factor[index] < 0.999999)
                )
            )

        if return_debug:
            debug = build_debug(
                factor,
                index=index,
                source_buf=source_buf,
                external_factor=external_factor,
                external_debug=external_debug,
                use_internal=use_internal,
                internal_factor=internal_factor if use_internal else None,
                internal_debug=internal_debug if use_internal else None,
                strong_internal_agreement=strong_internal_agreement
                if use_internal
                else None,
                agrees=agrees if use_internal else None,
                extreme_eligible=extreme_eligible,
                extreme_scrutiny=extreme_scrutiny,
                hard=self.hard,
                hard_threshold=self.hard_threshold,
                protect_internal_agreement=self.protect_internal_agreement,
            )
            return factor, metrics, debug
        return (factor, metrics) if return_metrics else factor
