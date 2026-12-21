"""
globato.elevation.fusion.reduction
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Native contribution reduction policies.
"""

from dataclasses import dataclass

import numpy as np
from rasterio.windows import Window

from .schema import FUSION_STATE_BAND_INDEX, FUSION_STATE_BANDS

VALID_STRATEGIES = frozenset({"mean", "weighted_mean", "mixed", "supercede"})
_COUNT = FUSION_STATE_BAND_INDEX["count"]
_WEIGHT = FUSION_STATE_BAND_INDEX["weight_sum"]


@dataclass(frozen=True)
class StackUpdate:
    accepted: np.ndarray
    replaced: np.ndarray


class FusionReduction:
    """Reduce one contribution at a time, preserving native priority semantics."""

    def __init__(self, strategy="mean", weight_threshold="1"):
        self.strategy = strategy.lower()
        if self.strategy not in VALID_STRATEGIES:
            raise ValueError(f"Unknown fusion strategy: {strategy!r}")

        self.wts = np.sort([float(x) for x in str(weight_threshold).split("/")])
        if not np.all(np.isfinite(self.wts)):
            raise ValueError("Weight thresholds must be finite")

    @staticmethod
    def mean_weight(data):
        count = data[_COUNT]
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(count > 0, data[_WEIGHT] / count, 0.0)

    def reduce(self, current, incoming):
        """Mutate current float64 band-first array; return provenance masks."""
        if (
            current.shape != incoming.shape
            or current.ndim != 3
            or current.shape[0] != len(FUSION_STATE_BANDS)
        ):
            raise ValueError("Incompatible reduction arrays")

        if current.dtype != np.float64:
            raise ValueError("Working state must be float64")

        valid = incoming[_COUNT] > 0
        if self.strategy in {"mean", "weighted_mean"}:
            current[:, valid] += incoming[:, valid]
            return StackUpdate(valid, np.zeros_like(valid))

        old = self.mean_weight(current)
        new = self.mean_weight(incoming)
        if self.strategy == "supercede":
            replaced = valid & ((current[_COUNT] == 0) | (new > old))
            current[:, replaced] = incoming[:, replaced]
            return StackUpdate(replaced, replaced)

        old_tier = np.digitize(old, self.wts)
        old_tier[current[_COUNT] == 0] = -1
        new_tier = np.digitize(new, self.wts)
        replaced = valid & (new_tier > old_tier)
        merged = valid & (new_tier == old_tier)
        current[:, replaced] = incoming[:, replaced]
        current[:, merged] += incoming[:, merged]

        return StackUpdate(replaced | merged, replaced)


@dataclass(frozen=True)
class ReductionEvent:
    contribution_id: str
    window: Window
    accepted: np.ndarray
    replaced: np.ndarray
