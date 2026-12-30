"""
globato.elevation.hooks.fusion.consistency
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Fetchez adapter for collection consistency scoring.
"""

from pathlib import Path
import logging

from fetchez.hooks import FetchHook

from globato.elevation.fusion.collection import FusionCollection, FusionContribution
from globato.elevation.fusion.grouping import source_group_key as _group_key
from globato.elevation.fusion.consistency import (
    CollectionConsistency,
    _validate_compatible as _validate_compatible,
    _build_global_state as _build_global_state,
    _expand_window as _expand_window,
)
from globato.elevation.fusion.consistency_science import (
    _COUNT as _COUNT,
    _finalized_fields as _finalized_fields,
    _filter_fusion_state as _filter_fusion_state,
    ConsistencyScoring as ConsistencyScoring,
)

logger = logging.getLogger(__name__)


class FusionConsistency(CollectionConsistency, FetchHook):
    """Evaluate completed side-stacks against independent and internal peers."""

    name = "fusion_consistency"
    meta_stage = "collection"
    meta_category = "fusion"
    meta_desc = "Group-aware consistency QC of completed side-stack FusionStates."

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
        cache_dir=None,
        source_artifact="side-stack",
        output_artifact="qc-side-stack",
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
        debug_artifact="fusion-consistency-debug",
        **kwargs,
    ):
        FetchHook.__init__(self, **kwargs)
        CollectionConsistency.__init__(
            self,
            radius=radius,
            floor=floor,
            hard=hard,
            hard_threshold=hard_threshold,
            sigma=sigma,
            min_residual=min_residual,
            residual_span=residual_span,
            preserve_coherence=preserve_coherence,
            min_peer_cells=min_peer_cells,
            group_by=group_by,
            group_bad_fraction=group_bad_fraction,
            group_bias_threshold=group_bias_threshold,
            group_bias_span=group_bias_span,
            group_sample_limit=group_sample_limit,
            keep_intermediates=keep_intermediates,
            reuse_unchanged=reuse_unchanged,
            internal_consistency=internal_consistency,
            internal_min_peer_cells=internal_min_peer_cells,
            internal_min_count=internal_min_count,
            protect_internal_agreement=protect_internal_agreement,
            support_weighted_coherence=support_weighted_coherence,
            support_count_cap=support_count_cap,
            direct_evidence_scrutiny=direct_evidence_scrutiny,
            direct_min_peer_count=direct_min_peer_count,
            direct_support_ratio=direct_support_ratio,
            direct_support_full_ratio=direct_support_full_ratio,
            direct_residual_multiplier=direct_residual_multiplier,
            direct_residual_full_multiplier=direct_residual_full_multiplier,
            direct_spatial_evidence=direct_spatial_evidence,
            direct_spatial_min_peer_count=direct_spatial_min_peer_count,
            direct_spatial_min_cells=direct_spatial_min_cells,
            direct_spatial_full_cells=direct_spatial_full_cells,
            extreme_evidence=extreme_evidence,
            extreme_min_peer_count=extreme_min_peer_count,
            extreme_min_cells=extreme_min_cells,
            extreme_full_cells=extreme_full_cells,
            extreme_residual_multiplier=extreme_residual_multiplier,
            extreme_residual_full_multiplier=extreme_residual_full_multiplier,
            dispersion_evidence=dispersion_evidence,
            dispersion_min_peer_count=dispersion_min_peer_count,
            dispersion_min_cells=dispersion_min_cells,
            dispersion_full_cells=dispersion_full_cells,
            dispersion_min_source_std_m=dispersion_min_source_std_m,
            dispersion_max_peer_std_m=dispersion_max_peer_std_m,
            dispersion_max_peer_terrain_std_m=dispersion_max_peer_terrain_std_m,
            dispersion_peer_std_floor_m=dispersion_peer_std_floor_m,
            dispersion_std_ratio=dispersion_std_ratio,
            dispersion_full_std_ratio=dispersion_full_std_ratio,
            dispersion_residual_multiplier=dispersion_residual_multiplier,
            dispersion_residual_full_multiplier=dispersion_residual_full_multiplier,
            debug=debug,
            debug_groups=debug_groups,
            debug_sources=debug_sources,
            debug_dir=debug_dir,
        )
        self.cache_dir = cache_dir
        self.source_artifact = source_artifact
        self.output_artifact = output_artifact
        self.debug_artifact = str(debug_artifact)

    def run(self, entries):
        entries = entries if isinstance(entries, list) else list(entries)
        candidates = []
        duplicates = {}
        groups = {}
        for _, entry in entries:
            path = (entry.get("artifacts") or {}).get(self.source_artifact)
            if not path:
                continue

            path = str(Path(path).resolve())
            if not Path(path).is_file():
                raise FileNotFoundError(
                    f"QC source artifact is not materialized: {path}"
                )

            group = _group_key(entry, path, self.group_by)
            associated = duplicates.setdefault(path, [])
            if not associated:
                candidates.append(FusionContribution(path, group, entry))
                groups[path] = group
            elif group != groups[path]:
                raise ValueError(f"Conflicting groups for {path}")

            associated.append(entry)

        if not candidates:
            logger.info("fusion_consistency: no %s artifacts", self.source_artifact)
            return entries

        collection = FusionCollection(candidates)
        try:
            plan_outdir = self.context.plan.recipe_context.outdir
        except Exception:
            plan_outdir = None

        root = Path(self.cache_dir or plan_outdir or collection.paths[0].parent)
        results = self.process(collection, root)
        for path, result in results.items():
            for entry in duplicates[path]:
                artifacts = entry.setdefault("artifacts", {})
                artifacts[self.output_artifact] = result["path"]
                if result["debug_path"] is not None:
                    artifacts[self.debug_artifact] = result["debug_path"]

                entry.setdefault("metadata", {})["fusion_consistency"] = result[
                    "metrics"
                ].copy()
                entry["_fusion_consistency_lineage"] = result["lineage"]
                artifacts["fusion-consistency-lineage"] = result["lineage"][
                    "report_path"
                ]

        return entries

    def teardown(self):
        return None
