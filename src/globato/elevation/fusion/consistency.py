#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
globato.elevation.fusion.consistency
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Independent-acquisition FusionState consistency QC.

Consumes completed FusionStates and returns QC-adjusted FusionState artifacts.
"""

from __future__ import annotations
import hashlib
import json
import logging
import os
import tempfile
from contextlib import nullcontext, ExitStack
from pathlib import Path
import numpy as np
import rasterio
from rasterio.windows import Window
from typing import Any

from fetchez.utils import str2bool

from .collection import FusionCollection
from .grid import FusionGrid
from .storage import FusionStore
from .state import FusionState
from .operations import _distinct_output
from .schema import FUSION_STATE_VERSION
from .grouping import (
    source_label as _source_label,
)
from .consistency_science import (
    _COUNT,
    _finalized_fields,
    _filter_fusion_state,
    ConsistencyScoring,
)
from .consistency_debug import (
    _selectors,
    debug_selected,
    debug_profile,
    initialize_debug,
)

logger = logging.getLogger(__name__)

# Optional per-source GeoTIFF diagnostics, all in source-grid coordinates.


def _validate_compatible(paths):
    """Compatibility helper; use the canonical schema/grid validation."""
    return FusionCollection(paths).grid.to_profile()


def _build_global_state(paths, output, profile):
    return str(
        FusionCollection(paths, grid=FusionGrid.from_profile(profile)).aggregate(
            output, overwrite=True
        )
    )


def _expand_window(window: Window, radius: int, width: int, height: int) -> Window:
    col0 = max(0, int(window.col_off) - radius)
    row0 = max(0, int(window.row_off) - radius)
    col1 = min(width, int(window.col_off + window.width) + radius)
    row1 = min(height, int(window.row_off + window.height) + radius)
    return Window(col0, row0, col1 - col0, row1 - row0)


class CollectionConsistency(ConsistencyScoring):
    """Evaluate materialized FusionStates against independent and within-group peers.

    External comparisons exclude the entire survey; optional internal comparisons
    exclude only the current source from its survey.  Internal agreement can
    protect coherent, locally confirmed features from external disagreement.

    Membership is explicit in FusionCollection. The legacy group_by setting
    is retained solely as a label in the historical QC artifact digest.
    """

    name = "fusion_consistency"

    def __init__(
        self,
        radius=5,
        floor=0.1,
        hard=False,
        hard_threshold=1.0,
        sigma=4.0,
        min_residual=25.0,
        residual_span=200.0,
        preserve_coherence=0.60,
        min_peer_cells=8,
        group_by="survey_id",
        group_bad_fraction=0.25,
        group_bias_threshold=50.0,
        group_bias_span=150.0,
        group_sample_limit=100000,
        keep_intermediates=False,
        reuse_unchanged=True,
        internal_consistency=True,
        internal_min_peer_cells=None,
        internal_min_count=10,
        protect_internal_agreement=True,
        support_weighted_coherence=True,
        support_count_cap=32,
        direct_evidence_scrutiny=False,
        direct_min_peer_count=8,
        direct_support_ratio=0.65,
        direct_support_full_ratio=0.80,
        direct_residual_multiplier=3.0,
        direct_residual_full_multiplier=4.0,
        direct_spatial_evidence=False,
        direct_spatial_min_peer_count=8,
        direct_spatial_min_cells=24,
        direct_spatial_full_cells=48,
        extreme_evidence=False,
        extreme_min_peer_count=8,
        extreme_min_cells=12,
        extreme_full_cells=24,
        extreme_residual_multiplier=20.0,
        extreme_residual_full_multiplier=50.0,
        dispersion_evidence=False,
        dispersion_min_peer_count=5,
        dispersion_min_cells=16,
        dispersion_full_cells=32,
        dispersion_min_source_std_m=10.0,
        dispersion_max_peer_std_m=3.0,
        dispersion_max_peer_terrain_std_m=12.0,
        dispersion_peer_std_floor_m=2.0,
        dispersion_std_ratio=4.0,
        dispersion_full_std_ratio=8.0,
        dispersion_residual_multiplier=8.0,
        dispersion_residual_full_multiplier=16.0,
        debug=False,
        debug_groups=None,
        debug_sources=None,
        debug_dir=None,
    ):
        self.radius = max(1, int(radius))
        self.floor = float(np.clip(float(floor), 0.0, 1.0))
        self.hard = str2bool(hard)
        self.hard_threshold = float(np.clip(float(hard_threshold), 0.0, 1.0))
        self.sigma = max(float(sigma), 0.0)
        self.min_residual = max(float(min_residual), 0.0)
        self.residual_span = max(float(residual_span), 1e-6)
        self.preserve_coherence = float(np.clip(float(preserve_coherence), 1e-6, 1.0))
        self.min_peer_cells = max(1, int(min_peer_cells))
        self.group_by = (
            None if group_by in (None, "", "none", "None") else str(group_by)
        )
        self.group_bad_fraction = float(
            np.clip(float(group_bad_fraction), 0.0, 0.999999)
        )
        self.group_bias_threshold = max(float(group_bias_threshold), 0.0)
        self.group_bias_span = max(float(group_bias_span), 1e-6)
        self.group_sample_limit = max(1000, int(group_sample_limit))
        self.keep_intermediates = str2bool(keep_intermediates)
        self.reuse_unchanged = str2bool(reuse_unchanged)
        self.internal_consistency = str2bool(internal_consistency)
        self.internal_min_peer_cells = (
            self.min_peer_cells
            if internal_min_peer_cells is None
            else max(1, int(internal_min_peer_cells))
        )
        self.protect_internal_agreement = str2bool(protect_internal_agreement)
        self.internal_min_count = max(0, int(internal_min_count))
        self.support_weighted_coherence = str2bool(support_weighted_coherence)
        self.support_count_cap = max(1, int(support_count_cap))
        self.direct_evidence_scrutiny = str2bool(direct_evidence_scrutiny)
        self.direct_min_peer_count = max(1, int(direct_min_peer_count))
        self.direct_support_ratio = float(
            np.clip(float(direct_support_ratio), 0.0, 0.999999)
        )
        self.direct_support_full_ratio = float(
            np.clip(
                float(direct_support_full_ratio),
                self.direct_support_ratio + 1e-6,
                1.0,
            )
        )
        self.direct_residual_multiplier = max(1.0, float(direct_residual_multiplier))
        self.direct_residual_full_multiplier = max(
            self.direct_residual_multiplier + 1e-6,
            float(direct_residual_full_multiplier),
        )
        self.direct_spatial_evidence = str2bool(direct_spatial_evidence)
        self.direct_spatial_min_peer_count = max(1, int(direct_spatial_min_peer_count))
        self.direct_spatial_min_cells = max(1, int(direct_spatial_min_cells))
        self.direct_spatial_full_cells = max(
            self.direct_spatial_min_cells + 1,
            int(direct_spatial_full_cells),
        )
        self.extreme_evidence = str2bool(extreme_evidence)
        self.extreme_min_peer_count = max(1, int(extreme_min_peer_count))
        self.extreme_min_cells = max(1, int(extreme_min_cells))
        self.extreme_full_cells = max(
            self.extreme_min_cells + 1,
            int(extreme_full_cells),
        )
        self.extreme_residual_multiplier = max(
            1.0,
            float(extreme_residual_multiplier),
        )
        self.extreme_residual_full_multiplier = max(
            self.extreme_residual_multiplier + 1e-6,
            float(extreme_residual_full_multiplier),
        )
        self.dispersion_evidence = str2bool(dispersion_evidence)
        self.dispersion_min_peer_count = max(1, int(dispersion_min_peer_count))
        self.dispersion_min_cells = max(1, int(dispersion_min_cells))
        self.dispersion_full_cells = max(
            self.dispersion_min_cells + 1, int(dispersion_full_cells)
        )
        self.dispersion_min_source_std_m = max(0.0, float(dispersion_min_source_std_m))
        self.dispersion_max_peer_std_m = max(0.0, float(dispersion_max_peer_std_m))
        self.dispersion_max_peer_terrain_std_m = max(
            0.0, float(dispersion_max_peer_terrain_std_m)
        )
        self.dispersion_peer_std_floor_m = max(1e-6, float(dispersion_peer_std_floor_m))
        self.dispersion_std_ratio = max(1.0, float(dispersion_std_ratio))
        self.dispersion_full_std_ratio = max(
            self.dispersion_std_ratio + 1e-6, float(dispersion_full_std_ratio)
        )
        self.dispersion_residual_multiplier = max(
            1.0, float(dispersion_residual_multiplier)
        )
        self.dispersion_residual_full_multiplier = max(
            self.dispersion_residual_multiplier + 1e-6,
            float(dispersion_residual_full_multiplier),
        )
        self.debug = str2bool(debug)
        self.debug_groups = _selectors(debug_groups)
        self.debug_sources = _selectors(debug_sources)
        self.debug_dir = debug_dir

    def _settings(self):
        return {
            k: getattr(self, k)
            for k in (
                "radius",
                "floor",
                "hard",
                "hard_threshold",
                "sigma",
                "min_residual",
                "residual_span",
                "preserve_coherence",
                "min_peer_cells",
                "group_by",
                "group_bad_fraction",
                "group_bias_threshold",
                "group_bias_span",
                "group_sample_limit",
                "internal_consistency",
                "internal_min_peer_cells",
                "internal_min_count",
                "protect_internal_agreement",
                "support_weighted_coherence",
                "support_count_cap",
                "direct_evidence_scrutiny",
                "direct_min_peer_count",
                "direct_support_ratio",
                "direct_support_full_ratio",
                "direct_residual_multiplier",
                "direct_residual_full_multiplier",
                "direct_spatial_evidence",
                "direct_spatial_min_peer_count",
                "direct_spatial_min_cells",
                "direct_spatial_full_cells",
                "extreme_evidence",
                "extreme_min_peer_count",
                "extreme_min_cells",
                "extreme_full_cells",
                "extreme_residual_multiplier",
                "extreme_residual_full_multiplier",
                "dispersion_evidence",
                "dispersion_min_peer_count",
                "dispersion_min_cells",
                "dispersion_full_cells",
                "dispersion_min_source_std_m",
                "dispersion_max_peer_std_m",
                "dispersion_max_peer_terrain_std_m",
                "dispersion_peer_std_floor_m",
                "dispersion_std_ratio",
                "dispersion_full_std_ratio",
                "dispersion_residual_multiplier",
                "dispersion_residual_full_multiplier",
            )
        }

    def _debug_selected(self, entry, path, group_key):
        return debug_selected(
            self.debug,
            self.debug_groups,
            self.debug_sources,
            entry,
            path,
            group_key,
            _source_label(entry, path),
        )

    def _group_health(
        self,
        group_path: str,
        global_path: str,
    ) -> dict[str, Any]:
        """Estimate broad group inconsistency against independent peers."""

        comparable_count = 0
        disagreement_count = 0
        samples = []
        sampled = 0

        with rasterio.open(group_path) as grp, rasterio.open(global_path) as glob:
            for _, window in grp.block_windows(1):
                group_state = grp.read(window=window).astype(np.float64, copy=False)
                global_state = glob.read(window=window).astype(np.float64, copy=False)
                peer_state = (
                    FusionState(global_state).subtract(FusionState(group_state)).data
                )

                group_z, _, _, group_valid = _finalized_fields(group_state)
                peer_z, peer_stddev, _, peer_valid = _finalized_fields(peer_state)
                comparable = group_valid & peer_valid
                n = int(np.count_nonzero(comparable))
                if not n:
                    continue

                signed = group_z - peer_z
                threshold = np.maximum(self.min_residual, self.sigma * peer_stddev)
                disagreement = comparable & (np.abs(signed) > threshold)

                comparable_count += n
                disagreement_count += int(np.count_nonzero(disagreement))

                remaining = self.group_sample_limit - sampled
                if remaining > 0:
                    vals = signed[comparable]
                    if vals.size > remaining:
                        step = max(1, int(np.ceil(vals.size / remaining)))
                        vals = vals[::step][:remaining]
                    samples.append(np.asarray(vals, dtype=np.float64))
                    sampled += vals.size

        bad_fraction = (
            disagreement_count / comparable_count if comparable_count else 0.0
        )

        if samples:
            residuals = np.concatenate(samples)
            median_signed = float(np.nanmedian(residuals))
            mad = float(np.nanmedian(np.abs(residuals - median_signed)))
        else:
            median_signed = 0.0
            mad = 0.0

        bad_strength = np.clip(
            (bad_fraction - self.group_bad_fraction)
            / max(1.0 - self.group_bad_fraction, 1e-6),
            0.0,
            1.0,
        )
        bias_strength = np.clip(
            (abs(median_signed) - self.group_bias_threshold) / self.group_bias_span,
            0.0,
            1.0,
        )
        suspicion = float(max(bad_strength, bias_strength))

        return {
            "comparable": comparable_count,
            "bad_fraction": float(bad_fraction),
            "median_signed": median_signed,
            "mad": mad,
            "suspicion": suspicion,
        }

    def _factor_for_window(
        self,
        src,
        glob,
        exclusion,
        window: Window,
        *,
        group_suspicion: float = 0.0,
        internal_suspicion: float = 0.0,
        use_internal: bool = False,
        return_metrics: bool = False,
        return_debug: bool = False,
    ):
        """Read a bounded halo, evaluate observed evidence, return the core window."""
        buffered = _expand_window(window, self.radius, src.width, src.height)
        source = src.read(window=buffered).astype(np.float64, copy=False)
        group = exclusion.read(window=buffered).astype(np.float64, copy=False)
        global_state = glob.read(window=buffered).astype(np.float64, copy=False)
        row = int(window.row_off - buffered.row_off)
        col = int(window.col_off - buffered.col_off)
        core = np.s_[row : row + int(window.height), col : col + int(window.width)]
        return self._score_buffer(
            source,
            group,
            global_state,
            core,
            group_suspicion=group_suspicion,
            internal_suspicion=internal_suspicion,
            use_internal=use_internal,
            return_metrics=return_metrics,
            return_debug=return_debug,
        )

    def process(self, collection: FusionCollection, root, *, max_open=None):
        """Score a materialized collection; return per-source artifacts and metrics.

        Group membership is supplied by the collection, not inferred from filenames.
        The caller owns entry metadata and decides how to publish these results.
        """
        from .lineage import (
            make_lineage,
            write_lineage,
            publish_lineage,
            remove_artifact,
            IDENTITY_TAGS,
            write_record,
            write_json,
        )
        from fetchez.utils.identity import make_id

        paths = [str(path) for path in collection.paths]
        references_by_source = collection.lineage_inputs(include_groups=True)
        candidates = [
            (member.metadata, str(member.path)) for member in collection.members
        ]
        membership = {str(member.path): member.group for member in collection.members}
        from globato.elevation.artifacts import require_writable_output
        from fetchez.artifacts import ArtifactWorkspace

        root = Path(root)
        require_writable_output(root)
        if self.debug_dir:
            require_writable_output(self.debug_dir)
        root.mkdir(parents=True, exist_ok=True)
        results: dict[str, Any] = {}
        identity = []

        for entry, path in candidates:
            with rasterio.open(path) as src:
                stat = os.stat(path)
                identity.append(
                    (
                        path,
                        src.tags().get("GLOBATO_SIDESTACK_HASH"),
                        stat.st_size,
                        stat.st_mtime_ns,
                        membership[path],
                    )
                )

        logger.info("Fusion candidates built.")
        key = hashlib.sha256(
            json.dumps(
                {"inputs": identity, "settings": self._settings()}, sort_keys=True
            ).encode()
        ).hexdigest()[:20]
        context = make_lineage(
            collection.grid,
            "consistency-context",
            references_by_source,
            settings=self._settings(),
            representation="COLLECTION_CONTEXT",
        )
        context_path = root / f"fusion_consistency_context_{key}.json"
        write_record(context_path, context)
        context_ref = dict(
            role="reference_evidence",
            path=str(context_path.resolve()),
            artifact_id=context["artifact_id"],
            lineage_id=context["lineage_id"],
            identity_basis="context_record",
        )
        source_refs = {ref["path"]: ref for ref in references_by_source}

        # Rebuild aggregate each invocation: cheap and eliminates stale reference risks.
        groups = collection.groups()

        logger.info("Fusion groups built.")

        # Temporary peer states belong to this invocation, not a shared
        # deterministic filename another concurrent QC run may overwrite.
        with ExitStack() as stack:
            reference_root = (
                root
                if self.keep_intermediates
                else stack.enter_context(
                    ArtifactWorkspace(parent=root, prefix=".fusion-consistency-")
                ).path
            )
            global_path = reference_root / f"fusion_consistency_global_{key}.tif"
            group_outputs = {
                group_key: reference_root
                / f"fusion_consistency_group_{hashlib.sha256((key + group_key).encode()).hexdigest()[:20]}.tif"
                for group_key, members in groups.items()
                if len(members) > 1
            }
            references = stack.enter_context(
                collection.references(
                    global_path,
                    group_outputs,
                    keep=self.keep_intermediates,
                    overwrite=True,
                    max_open=max_open,
                )
            )
            group_paths = {
                key: str(path) for key, path in references.group_paths.items()
            }
            group_health = {
                group_key: self._group_health(path, str(global_path))
                for group_key, path in group_paths.items()
            }
            logger.info(
                "fusion_consistency: %d sources, %d independent groups (internal=%s)",
                len(paths),
                len(groups),
                self.internal_consistency,
            )
            for entry, source_path in candidates:
                group_key = membership[source_path]
                health = group_health[group_key]
                # The QC identity depends on all peers, source grouping, and settings.
                digest = hashlib.sha256((key + source_path).encode()).hexdigest()[:20]
                qc_path = root / f"{Path(source_path).stem}_{digest}_qc.tif"
                own = source_refs[source_path]
                settings = dict(
                    external_excludes="source_group",
                    internal_excludes="source",
                    group=group_key,
                )
                effective = (
                    make_id(
                        "globato:contribution-qc:v1",
                        own["contribution_id"],
                        context["artifact_id"],
                        settings,
                        length=32,
                    )
                    if own.get("contribution_id")
                    else None
                )
                lineage = make_lineage(
                    collection.grid,
                    "consistency",
                    [own, context_ref],
                    settings=settings,
                    contribution=effective,
                )
                _distinct_output(qc_path, [*paths, global_path, *group_paths.values()])
                populated = adjusted_cells = removed_cells = 0
                internal_counts = {
                    "internal_supported": 0,
                    "internal_agreed": 0,
                    "internal_adjusted": 0,
                    "external_protected": 0,
                    "weak_support_protection_denied": 0,
                    "internal_strong_agreement": 0,
                }
                use_internal = self.internal_consistency and len(groups[group_key]) > 1
                debug_this = self._debug_selected(entry, source_path, group_key)
                # debug_path = None
                # debug_staging = None

                # Evaluate the quality of the individual source against the
                # rest of its survey. This catches consistently bad lines that
                # coherence alone could otherwise protect.
                internal_health = (
                    self._group_health(source_path, group_paths[group_key])
                    if use_internal
                    else None
                )

                if debug_this:
                    debug_root = (
                        Path(self.debug_dir)
                        if self.debug_dir
                        else root / "fusion_consistency_debug"
                    )
                    debug_root.mkdir(parents=True, exist_ok=True)
                    debug_path = (
                        debug_root / f"{Path(source_path).stem}_{digest}_debug.tif"
                    )
                    _distinct_output(
                        debug_path, [*paths, global_path, *group_paths.values()]
                    )
                    fd, debug_staging = tempfile.mkstemp(
                        prefix=f".{debug_path.stem}.",
                        suffix=".tmp.tif",
                        dir=debug_root,
                    )
                    os.close(fd)
                    os.unlink(debug_staging)

                # Always rebuild: source can be amended outside the side-stack cache.
                fd, staging = tempfile.mkstemp(
                    prefix=f".{qc_path.stem}.", suffix=".tmp.tif", dir=root
                )
                os.close(fd)
                os.unlink(staging)
                try:
                    with (
                        rasterio.open(source_path) as src,
                        rasterio.open(global_path) as glob,
                        rasterio.open(group_paths[group_key]) as exclusion,
                    ):
                        dst_profile = src.profile.copy()
                        dst_profile.update(driver="GTiff", dtype="float64", nodata=None)
                        dst_profile.update(tiled=True, blockxsize=256, blockysize=256)
                        # dbg_profile = debug_profile(dst_profile) if debug_this else None
                        tags = src.tags().copy()
                        tags.update(
                            GLOBATO_DATATYPE="FUSION_STATE",
                            GLOBATO_FUSION_VERSION=str(FUSION_STATE_VERSION),
                            GLOBATO_QC_HOOK=self.name,
                            GLOBATO_QC_ID=digest,
                            GLOBATO_QC_SOURCE=str(source_path),
                            GLOBATO_QC_GROUP=group_key,
                            GLOBATO_QC_MODE="hard" if self.hard else "soft",
                        )
                        tags.pop("GLOBATO_SIDESTACK_HASH", None)
                        tags.pop("GLOBATO_SIDESTACK_IDENTITY", None)
                        for identity_tag in IDENTITY_TAGS:
                            tags.pop(identity_tag, None)
                        compression = (
                            src.compression.value.lower() if src.compression else None
                        )
                        with (
                            FusionStore.create(
                                staging,
                                collection.grid,
                                sparse=True,
                                compress=compression,
                                tags=tags,
                            ) as dst,
                            (
                                rasterio.open(
                                    debug_staging, "w", **debug_profile(dst_profile)
                                )
                                if debug_this
                                else nullcontext(None)
                            ) as debug_dst,
                        ):
                            if debug_dst is not None:
                                initialize_debug(
                                    debug_dst,
                                    digest=digest,
                                    source_path=source_path,
                                    group_key=group_key,
                                )
                            for _, window in src.block_windows(1):
                                source = src.read(window=window).astype(
                                    np.float64, copy=False
                                )
                                result = self._factor_for_window(
                                    src,
                                    glob,
                                    exclusion,
                                    window,
                                    group_suspicion=health["suspicion"],
                                    internal_suspicion=(internal_health or {}).get(
                                        "suspicion", 0.0
                                    ),
                                    use_internal=use_internal,
                                    return_metrics=True,
                                    return_debug=debug_this,
                                )
                                if debug_this and debug_dst is not None:
                                    factor, window_metrics, debug_data = result
                                    debug_dst.write(debug_data, window=window)
                                else:
                                    factor, window_metrics = result

                                for metric, count in window_metrics.items():
                                    internal_counts[metric] += count

                                filtered, removed = _filter_fusion_state(
                                    source,
                                    factor,
                                    hard=self.hard,
                                    hard_threshold=self.hard_threshold,
                                )
                                populated += int(np.count_nonzero(source[_COUNT] > 0))
                                adjusted_cells += int(
                                    np.count_nonzero(
                                        (source[_COUNT] > 0) & (factor < 0.999999)
                                    )
                                )
                                removed_cells += int(np.count_nonzero(removed))
                                dst.write(FusionState(filtered), window)

                    write_lineage(staging, lineage)
                    os.replace(staging, qc_path)
                    publish_lineage(staging, qc_path)
                    if debug_this:
                        os.replace(debug_staging, debug_path)

                finally:
                    remove_artifact(staging)

                    if debug_this:
                        if debug_staging and os.path.exists(debug_staging):
                            os.unlink(debug_staging)

                if adjusted_cells == 0 and self.reuse_unchanged:
                    remove_artifact(qc_path)
                    published_path = source_path
                else:
                    published_path = str(qc_path)

                qc_metrics = {
                    "group": group_key,
                    "populated_cells": populated,
                    "adjusted_cells": adjusted_cells,
                    "removed_cells": removed_cells,
                    "group_health": health,
                    "internal_health": internal_health,
                    "internal_counts": internal_counts,
                    "mode": "hard" if self.hard else "soft",
                    "qc_id": digest,
                }
                results[source_path] = {
                    "path": published_path,
                    "debug_path": str(debug_path) if debug_this else None,
                    "metrics": qc_metrics,
                    "lineage": {
                        "operation": lineage,
                        "reused_input": published_path == source_path,
                    },
                }
                logger.info(
                    "QC %s [%s]: adjusted=%d removed=%d of %d cells; "
                    "internal_supported=%d internal_adjusted=%d external_protected=%d",
                    _source_label(entry, source_path),
                    group_key,
                    adjusted_cells,
                    removed_cells,
                    populated,
                    internal_counts["internal_supported"],
                    internal_counts["internal_adjusted"],
                    internal_counts["external_protected"],
                )
        report = root / f"fusion_consistency_results_{key}.json"
        for result in results.values():
            result["lineage"]["report_path"] = str(report.resolve())

        write_json(
            report,
            {
                "schema": "globato.fusion.consistency-results/v1",
                "context": str(context_path.resolve()),
                "results": results,
            },
        )
        return results
