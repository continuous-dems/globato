"""
globato.elevation.fusion.accumulator
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Incremental disk-backed accumulation, independent of hooks and identities.
"""

from __future__ import annotations

import json
import threading
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window

from fetchez.utils.identity import canonicalize

from .pixels import PointPixels
from .state import FusionState, finalize_block
from .storage import FusionStore
from .schema import FUSION_STATE_VERSION
from .reduction import FusionReduction, ReductionEvent


class FusionAccumulator:
    """Own a working store. Each update is one native reduction unit.

    Use add_state for pure additive accumulation, or update_state for policy
    reduction. Priority policies are not invariant to contribution grouping.
    Resume requires an explicitly sealed numerical checkpoint. Interrupted
    states must be rebuilt; there is no rollback journal.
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
        observer=None,
        checkpoint=False,
        resume_configuration=None,
    ):
        self.grid = grid
        self.state_fn = str(Path(state_fn).absolute())
        self.reduction = FusionReduction(strategy, weight_threshold)
        self.strategy = self.reduction.strategy
        self.wts = self.reduction.wts
        self.lock = threading.RLock()
        self.pixel_binner = PointPixels(grid)
        self.completed_inputs = []
        self._stream_lineage_record = None
        self.resumed_existing = bool(resume and Path(self.state_fn).exists())
        if observer is not None and self.resumed_existing:
            raise ValueError("Tracking resumed state requires a compatible checkpoint")

        self.observer = observer
        self.observer_failed = False
        self.update_failed = False
        self._recovery = None
        self._sealed = False
        metadata = dict(tags or {})
        metadata.update(
            GLOBATO_STACK_STRATEGY=self.strategy,
            GLOBATO_WEIGHT_TIERS=json.dumps(self.wts.tolist()),
        )
        metadata.setdefault(self.PROVENANCE_TAG, "[]")
        from .recovery import FusionRecovery, checkpoint_status

        # Ordinary staged accumulators do not leave lock/receipt companions.
        if checkpoint or resume or checkpoint_status(self.state_fn) != "untracked":
            if observer is not None and resume:
                raise ValueError(
                    "Observed state cannot be checkpointed without provenance recovery"
                )

            self._recovery = FusionRecovery(
                self.state_fn,
                {
                    "grid": grid.to_dict(),
                    "strategy": self.strategy,
                    "fusion_schema_version": FUSION_STATE_VERSION,
                    "weight_tiers": self.wts.tolist(),
                    "settings": resume_configuration or {},
                },
            )
            self._recovery.lock.acquire()
        try:
            self.resumed_existing = bool(resume and Path(self.state_fn).exists())
            if self.resumed_existing:
                self.completed_inputs = self._recovery.verify()
                # Invalidate BEFORE opening for any mutation. A crash cannot
                # subsequently present the previous receipt as complete.
                self._recovery.begin()
                self.store = FusionStore.open(self.state_fn, "r+", grid=grid)
                try:
                    old = self.store.tags
                    if (
                        old.get("GLOBATO_STACK_STRATEGY") != self.strategy
                        or json.loads(old.get("GLOBATO_WEIGHT_TIERS", "null"))
                        != self.wts.tolist()
                    ):
                        raise ValueError(
                            "Resume reduction strategy or weight tiers differ"
                        )
                except BaseException:
                    self.store.close()
                    raise
            else:
                if self._recovery is not None and (
                    overwrite or not Path(self.state_fn).exists()
                ):
                    self._recovery.begin()

                self.store = FusionStore.create(
                    self.state_fn,
                    grid,
                    sparse=sparse,
                    compress=compress,
                    tags=metadata,
                    overwrite=overwrite,
                )
        except BaseException:
            if self._recovery is not None:
                self._recovery.lock.release()

            raise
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

    def notify_reduction(self, dataset_id, window, result):
        if self.observer is not None:
            try:
                self.observer(
                    ReductionEvent(
                        dataset_id,
                        window,
                        result.accepted.copy(),
                        result.replaced.copy(),
                    )
                )
            except BaseException:
                self.observer_failed = True
                raise

    def require_observer_identity(self, dataset_id):
        if self.update_failed or self.observer_failed:
            raise RuntimeError("Working state failed; discard working state")

        if self.observer is not None and (
            not isinstance(dataset_id, str) or not dataset_id
        ):
            raise ValueError("Observed reduction requires contribution identity")

    @contextmanager
    def mutation(self):
        with self.lock:
            if (
                self.update_failed
                or self.observer_failed
                or self._sealed
                or self.dataset.closed
            ):
                raise RuntimeError(
                    "Working state is not writable; discard or reopen a completed checkpoint"
                )

            try:
                yield
            except BaseException:
                self.update_failed = True
                raise

    def update_state(self, state, window, dataset_id=None):
        incoming = FusionState(self._state_to_array(state))
        self.require_observer_identity(dataset_id)
        with self.mutation():
            self.require_observer_identity(dataset_id)
            current = self.store.read(window)
            result = self.reduce_state(current.data, incoming.data)
            if np.any(result.accepted):
                try:
                    self.store.write(current, window)
                except BaseException:
                    if self.observer is not None:
                        self.observer_failed = True
                    raise

            self.notify_reduction(dataset_id, window, result)
            return result

    def add_state(self, state, window, dataset_id=None):
        """Unconditional sufficient-statistics addition, for source accumulation."""
        if self.strategy not in {"mean", "weighted_mean"}:
            raise ValueError("add_state requires additive strategy")

        incoming = FusionState(self._state_to_array(state))
        self.require_observer_identity(dataset_id)
        with self.mutation():
            self.require_observer_identity(dataset_id)
            current = self.store.read(window)
            try:
                self.store.write(current.add(incoming), window)
            except BaseException:
                if self.observer is not None:
                    self.observer_failed = True
                raise

            if self.observer is not None:
                from .reduction import StackUpdate

                accepted = incoming.observation_mask()
                self.notify_reduction(
                    dataset_id, window, StackUpdate(accepted, np.zeros_like(accepted))
                )

    def update(
        self, points, dataset_id=None, *, source_weight=1.0, source_uncertainty=0.0
    ):
        state, win = self.pixel_binner.accumulate(
            points, source_weight=source_weight, source_uncertainty=source_uncertainty
        )
        if state is not None:
            return self.update_state(state, Window(*win), dataset_id)

        return None

    def add_points(
        self, points, dataset_id=None, *, source_weight=1.0, source_uncertainty=0.0
    ):
        state, win = self.pixel_binner.accumulate(
            points, source_weight=source_weight, source_uncertainty=source_uncertainty
        )
        if state is not None:
            self.add_state(state, Window(*win), dataset_id)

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

    def mark_registered(self, dataset_id, *, lineage_reference=None):
        if dataset_id:
            if lineage_reference is not None:
                lineage_reference = canonicalize(lineage_reference)

            with self.mutation():
                registry = json.loads(self.store.tags.get(self.PROVENANCE_TAG, "[]"))
                if dataset_id not in registry:
                    registry.append(dataset_id)
                    self.store.update_tags(
                        **{self.PROVENANCE_TAG: json.dumps(registry)}
                    )
                    if lineage_reference is not None:
                        self.completed_inputs.append(lineage_reference)

    @staticmethod
    def finalized_block(state_data, ndv):
        return finalize_block(state_data, ndv=ndv)

    def record_stream_lineage(self):
        """Snapshot completed registrations, not a replayable reduction history.

        Streams may be interleaved or partially applied before interruption;
        legacy registries are not proof of complete membership.
        """
        if self.observer_failed or self.update_failed:
            raise RuntimeError("Working state failed; discard working state")

        if self._stream_lineage_record is not None:
            return self._stream_lineage_record

        if self._sealed:
            raise RuntimeError("Cannot change lineage after checkpoint completion")

        from .lineage import make_lineage, write_lineage

        self._close_store()
        with rasterio.open(self.state_fn) as src:
            registrations = json.loads(src.tags().get(self.PROVENANCE_TAG, "[]"))

        record = make_lineage(
            self.grid,
            "stream-accumulate",
            self.completed_inputs,
            settings=dict(
                strategy=self.strategy,
                weight_tiers=self.wts.tolist(),
                registration_order="completion_not_reduction",
                legacy_registrations=registrations,
                resumed_existing=self.resumed_existing,
            ),
            opaque=True,
        )

        self._stream_lineage_record = write_lineage(self.state_fn, record)
        return self._stream_lineage_record

    def finalize(self, output, *, ndv=-9999, overwrite=False):
        from .operations import finalize

        if self.observer_failed or self.update_failed:
            raise RuntimeError("Working state failed; discard working state")

        self._close_store()
        return finalize(
            self.state_fn, output, ndv=ndv, overwrite=overwrite, allow_working=True
        )

    def _close_store(self):
        with self.lock:
            self.store.close()

    def seal_checkpoint(self, *, resumable=True):
        """Explicitly declare all updates complete; never called by close()."""
        if type(resumable) is not bool:
            raise ValueError("resumable must be a boolean")

        with self.lock:
            if self._recovery is None or not self._recovery.lock.is_locked:
                raise RuntimeError(
                    "Checkpoint requires an active recovery-enabled accumulator"
                )

            if (
                self.update_failed
                or self.observer_failed
                or (self.observer is not None and resumable)
            ):
                raise RuntimeError(
                    "Cannot checkpoint failed state or resume provenance-tracked state"
                )

            self._close_store()
            marker = self._recovery.seal(self.completed_inputs, resumable=resumable)
            self._sealed = True
            return marker

    def close(self):
        try:
            self._close_store()
        finally:
            if self._recovery is not None:
                self._recovery.lock.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
