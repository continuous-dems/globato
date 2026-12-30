"""
globato.elevation.fusion
~~~~~~~~~~~~~~~~~~~~~~~~

Public elevation fusion API, independent of hook execution.
"""

from .grid import FusionGrid
from .identity import (
    contribution_id,
    contribution_from_processing,
    fusion_id,
    artifact_id,
)
from .lineage import make_lineage, read_lineage, write_lineage, lineage_path
from .operations import (
    accumulate,
    combine,
    compare,
    finalize,
    initialize,
    inspect,
    reduce,
    validate,
)
from .accumulator import FusionAccumulator
from .recovery import checkpoint_path, checkpoint_status, verify_checkpoint
from .collection import FusionCollection, FusionContribution, CollectionReferences
from .consistency import CollectionConsistency
from .quality import support_factor, consistency_factor, finalized_quality_factor
from .reduction import FusionReduction, StackUpdate, ReductionEvent, VALID_STRATEGIES
from .pixels import PointPixels, PreparedPoints
from .schema import (
    FINALIZED_FUSION_BAND_INDEX,
    FINALIZED_FUSION_BAND_MAP,
    FINALIZED_FUSION_BANDS,
    FINALIZED_FUSION_DATATYPE,
    FINALIZED_FUSION_DTYPE,
    FINALIZED_FUSION_STORAGE_TAG,
    FUSION_BAND_INDEX,
    FUSION_BAND_MAP,
    FUSION_BANDS,
    FUSION_DTYPE,
    FUSION_NODATA,
    FUSION_STATE_BAND_INDEX,
    FUSION_STATE_BAND_MAP,
    FUSION_STATE_BANDS,
    FUSION_STATE_DATATYPE,
    FUSION_STATE_VERSION,
    MULTISTACK_BAND_INDEX,
    MULTISTACK_BAND_MAP,
    MULTISTACK_BANDS,
)
from .state import (
    FinalizedFusion,
    FusionState,
    finalize_block,
    finalize_fusion_state,
    merge_fusion_states,
)
from .storage import FusionStore
from .validation import (
    detect_fusion_datatype,
    finalized_fusion_schema_errors,
    finalized_numerical_errors,
    fusion_grid_errors,
    fusion_schema_errors,
    fusion_state_schema_errors,
    numerical_errors,
    validate_finalized_fusion,
    validate_fusion_state,
)

__all__ = [
    "FusionGrid",
    "contribution_id",
    "contribution_from_processing",
    "fusion_id",
    "artifact_id",
    "make_lineage",
    "read_lineage",
    "write_lineage",
    "lineage_path",
    "FusionAccumulator",
    "checkpoint_path",
    "checkpoint_status",
    "verify_checkpoint",
    "FusionCollection",
    "FusionContribution",
    "CollectionReferences",
    "CollectionConsistency",
    "support_factor",
    "consistency_factor",
    "finalized_quality_factor",
    "FusionReduction",
    "StackUpdate",
    "ReductionEvent",
    "VALID_STRATEGIES",
    "PointPixels",
    "PreparedPoints",
    "accumulate",
    "reduce",
    "FusionState",
    "FinalizedFusion",
    "FusionStore",
    "finalize_fusion_state",
    "finalize_block",
    "merge_fusion_states",
    "detect_fusion_datatype",
    "fusion_schema_errors",
    "fusion_state_schema_errors",
    "finalized_fusion_schema_errors",
    "fusion_grid_errors",
    "validate_fusion_state",
    "validate_finalized_fusion",
    "numerical_errors",
    "finalized_numerical_errors",
    "combine",
    "compare",
    "finalize",
    "initialize",
    "inspect",
    "validate",
    "FUSION_STATE_BANDS",
    "FUSION_STATE_BAND_MAP",
    "FUSION_STATE_BAND_INDEX",
    "FUSION_STATE_DATATYPE",
    "FUSION_STATE_VERSION",
    "FINALIZED_FUSION_BANDS",
    "FINALIZED_FUSION_BAND_MAP",
    "FINALIZED_FUSION_BAND_INDEX",
    "FINALIZED_FUSION_DATATYPE",
    "FINALIZED_FUSION_STORAGE_TAG",
    "FINALIZED_FUSION_DTYPE",
    "FUSION_BANDS",
    "FUSION_BAND_MAP",
    "FUSION_BAND_INDEX",
    "FUSION_DTYPE",
    "FUSION_NODATA",
    "MULTISTACK_BANDS",
    "MULTISTACK_BAND_MAP",
    "MULTISTACK_BAND_INDEX",
]
