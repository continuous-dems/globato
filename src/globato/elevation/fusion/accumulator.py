"""
globato.elevation.fusion.accumulator
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Incremental disk-backed accumulation, independent of hooks and identities.
"""

from __future__ import annotations
import json
import threading
from pathlib import Path
import numpy as np
from rasterio.windows import Window
from .pixels import PointPixels
from .state import FusionState, finalize_block
from .storage import FusionStore
from .reduction import FusionReduction


class FusionAccumulator:
    """Own a working store. Each update is one native reduction unit.

    Use add_state for pure additive accumulation, or update_state for policy
    reduction. Priority policies are not invariant to contribution grouping.
    Resume is not transactional; callers own completion and registration.
    """

    PROVENANCE_TAG = "GLOBATO_PROVENANCE"

    def __init__(
        self,
        grid,
        state_fn,
        *,
        strategy="mean",
        weight_threshold="1",
        resume=False,
        sparse=True,
        compress="lzw",
        tags=None,
        overwrite=False,
    ):
        self.grid = grid
        self.state_fn = str(Path(state_fn).absolute())
        self.reduction = FusionReduction(strategy, weight_threshold)
        self.strategy = self.reduction.strategy
        self.wts = self.reduction.wts
        self.lock = threading.RLock()
        self.pixel_binner = PointPixels(grid)
        metadata = dict(tags or {})
        metadata.update(
            GLOBATO_STACK_STRATEGY=self.strategy,
            GLOBATO_WEIGHT_TIERS=json.dumps(self.wts.tolist()),
        )
        metadata.setdefault(self.PROVENANCE_TAG, "[]")
        if resume and Path(self.state_fn).exists():
            self.store = FusionStore.open(self.state_fn, "r+", grid=grid)
            try:
                old = self.store.tags
                if (
                    old.get("GLOBATO_STACK_STRATEGY") != self.strategy
                    or json.loads(old.get("GLOBATO_WEIGHT_TIERS", "null"))
                    != self.wts.tolist()
                ):
                    raise ValueError("Resume reduction strategy or weight tiers differ")
            except BaseException:
                self.store.close()
                raise
        else:
            self.store = FusionStore.create(
                self.state_fn,
                grid,
                sparse=sparse,
                compress=compress,
                tags=metadata,
                overwrite=overwrite,
            )

        self.dataset = self.store.dataset

    @staticmethod
    def _state_to_array(state):
        if isinstance(state, FusionState):
            return state.data

        if isinstance(state, np.ndarray):
            return FusionState(state).data

        return FusionState.from_mapping(state).data

    @staticmethod
    def _mean_weight(data):
        return FusionReduction.mean_weight(data)

    def reduce_state(self, current, incoming):
        return self.reduction.reduce(current, incoming)

    def update_state(self, state, window, dataset_id=None):
        incoming = FusionState(self._state_to_array(state))
        with self.lock:
            current = self.store.read(window)
            result = self.reduce_state(current.data, incoming.data)
            if np.any(result.accepted):
                self.store.write(current, window)

            return result

    def add_state(self, state, window):
        """Unconditional sufficient-statistics addition, for source accumulation."""
        if self.strategy not in {"mean", "weighted_mean"}:
            raise ValueError("add_state requires additive strategy")

        incoming = FusionState(self._state_to_array(state))
        with self.lock:
            current = self.store.read(window)
            self.store.write(current.add(incoming), window)

    def update(
        self, points, dataset_id=None, *, source_weight=1.0, source_uncertainty=0.0
    ):
        state, win = self.pixel_binner.accumulate(
            points, source_weight=source_weight, source_uncertainty=source_uncertainty
        )
        if state is not None:
            return self.update_state(state, Window(*win), dataset_id)

        return None

    def add_points(self, points, *, source_weight=1.0, source_uncertainty=0.0):
        state, win = self.pixel_binner.accumulate(
            points, source_weight=source_weight, source_uncertainty=source_uncertainty
        )
        if state is not None:
            self.add_state(state, Window(*win))

    def update_raster_state(self, chunk, dataset_id=None):
        if not isinstance(chunk, tuple) or len(chunk) < 3:
            raise TypeError("Expected raster-stream tuple")

        return self.update_state(FusionState(chunk[2]), chunk[0], dataset_id)

    def is_registered(self, dataset_id):
        with self.lock:
            return bool(
                dataset_id
                and not self.dataset.closed
                and dataset_id
                in json.loads(self.store.tags.get(self.PROVENANCE_TAG, "[]"))
            )

    def mark_registered(self, dataset_id):
        if dataset_id:
            with self.lock:
                registry = json.loads(self.store.tags.get(self.PROVENANCE_TAG, "[]"))
                if dataset_id not in registry:
                    registry.append(dataset_id)
                    self.store.update_tags(
                        **{self.PROVENANCE_TAG: json.dumps(registry)}
                    )

    @staticmethod
    def finalized_block(state_data, ndv):
        return finalize_block(state_data, ndv=ndv)

    def finalize(self, output, *, ndv=-9999, overwrite=False):
        from .operations import finalize

        self.close()
        return finalize(self.state_fn, output, ndv=ndv, overwrite=overwrite)

    def close(self):
        with self.lock:
            self.store.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
