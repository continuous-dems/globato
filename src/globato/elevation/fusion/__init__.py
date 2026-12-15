"""Public elevation fusion API, independent of hook execution."""

from .grid import FusionGrid
from .state import (
    FusionState,
    FinalizedFusion,
    finalize_fusion_state,
    finalize_block,
    merge_fusion_states,
)
from .storage import FusionStore
from .validation import (
    fusion_state_schema_errors,
    fusion_grid_errors,
    validate_fusion_state,
    numerical_errors,
)
from .operations import combine, compare, finalize, initialize, inspect, validate
from .schema import (
    FUSION_BANDS,
    FUSION_BAND_MAP,
    FUSION_BAND_INDEX,
    FUSION_DTYPE,
    FUSION_NODATA,
    FUSION_STATE_DATATYPE,
    FUSION_STATE_VERSION,
    MULTISTACK_BANDS,
    MULTISTACK_BAND_MAP,
    MULTISTACK_BAND_INDEX,
)


__all__ = [
    "FusionGrid",
    "FusionState",
    "FinalizedFusion",
    "FusionStore",
    "finalize_fusion_state",
    "finalize_block",
    "merge_fusion_states",
    "fusion_state_schema_errors",
    "fusion_grid_errors",
    "validate_fusion_state",
    "numerical_errors",
    "combine",
    "compare",
    "finalize",
    "initialize",
    "inspect",
    "validate",
    "FUSION_BANDS",
    "FUSION_BAND_MAP",
    "FUSION_BAND_INDEX",
    "FUSION_DTYPE",
    "FUSION_NODATA",
    "FUSION_STATE_DATATYPE",
    "FUSION_STATE_VERSION",
    "MULTISTACK_BANDS",
    "MULTISTACK_BAND_MAP",
    "MULTISTACK_BAND_INDEX",
]
