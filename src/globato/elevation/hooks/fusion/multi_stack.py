"""
globato.elevation.hooks.fusion.multi_stack
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Fetchez MultiStack orchestration and legacy accumulator compatibility.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
from pathlib import Path

import numpy as np
import rasterio

from fetchez.core import FetchCancelled
from fetchez.hooks import FetchHook
from fetchez.spatial import Region, parse_increment_pair
from fetchez.utils import BOLD, CYAN, colorize, format_dataset_id, str2bool
from fetchez.artifacts import ArtifactWorkspace, file_digest
from fetchez.entry import dataset_id as native_dataset_id, source_id, entry_id

from globato import __version__
from globato.elevation.fusion import (
    FusionGrid,
    FusionState,
    FUSION_BANDS,
    FUSION_BAND_MAP as FUSION_BAND_MAP,
    FUSION_STATE_VERSION as FUSION_STATE_VERSION,
    MULTISTACK_BANDS as MULTISTACK_BANDS,
    MULTISTACK_BAND_MAP as MULTISTACK_BAND_MAP,
    finalize_fusion_state as finalize_fusion_state,
)
from globato.elevation.fusion.accumulator import FusionAccumulator
from globato.elevation.fusion.reduction import (
    StackUpdate as StackUpdate,
    VALID_STRATEGIES as VALID_STRATEGIES,
)
from globato.elevation.fusion.operations import finalize
from globato.elevation.artifacts import require_writable_output, publish_artifact
from globato.elevation.provenance import (
    GenerationTracker,
    publish_tracker,
    read_manifest,
)
from globato.elevation.provenance.metadata import source_tags

logger = logging.getLogger(__name__)
INIT_LOCK = threading.Lock()


class MultiStackAccumulator(FusionAccumulator):
    """Compatibility facade retaining the legacy constructor and output API."""

    STATE_TAG = "GLOBATO_DATATYPE"
    STATE_TYPE = "FUSION_STATE"

    def __init__(
        self,
        region,
        x_inc,
        y_inc,
        output_fn,
        *,
        strategy="mean",
        weight_threshold="1",
        crs="EPSG:4326",
        compress_state=True,
        verbose=False,
        state_fn=None,
        resume=True,
        sparse_state=False,
        checkpoint=None,
        resume_configuration=None,
    ):
        self.region = Region.from_list(region)
        self.x_inc = abs(float(x_inc))
        self.y_inc = abs(float(y_inc))
        self.output_fn = output_fn
        self.crs = crs
        self.verbose = verbose
        self.compress_state = str2bool(compress_state)
        self.resume = bool(resume)
        self.sparse_state = bool(sparse_state)
        self.xcount, self.ycount, self.dst_gt = self.region.geo_transform(
            x_inc=self.x_inc, y_inc=self.y_inc, node="grid"
        )
        self.transform = rasterio.transform.from_origin(
            self.dst_gt[0], self.dst_gt[3], self.dst_gt[1], abs(self.dst_gt[5])
        )
        grid = FusionGrid(self.xcount, self.ycount, self.transform, crs)
        self._persistent_state = state_fn is not None
        if state_fn is None:
            os.makedirs("tmp", exist_ok=True)
            fd, state_fn = tempfile.mkstemp(
                prefix=os.path.splitext(os.path.basename(output_fn))[0] + "_",
                suffix=".fusion.tif",
                dir="tmp",
            )
            os.close(fd)
            os.unlink(state_fn)

        require_writable_output(state_fn)
        require_writable_output(output_fn)
        if Path(state_fn).resolve() == Path(output_fn).resolve() or (
            Path(state_fn).exists()
            and Path(output_fn).exists()
            and Path(state_fn).samefile(output_fn)
        ):
            raise ValueError("MultiStack state and output must differ")

        os.makedirs(os.path.dirname(os.path.abspath(state_fn)), exist_ok=True)
        super().__init__(
            grid,
            state_fn,
            strategy=strategy,
            weight_threshold=weight_threshold,
            resume=self.resume and self._persistent_state,
            sparse=self.sparse_state,
            compress="lzw" if self.compress_state else None,
            overwrite=not self.resume,
            tags={"GLOBATO_VERSION": __version__},
            checkpoint=self._persistent_state if checkpoint is None else checkpoint,
            resume_configuration=resume_configuration,
        )

    @staticmethod
    def _state_from_array(data):
        return FusionState(data).to_mapping()

    def finalize(self, ndv=-9999, *, statistics=True, checkpoint=True):
        self.record_stream_lineage()
        finalize(
            self.state_fn,
            self.output_fn,
            ndv=ndv,
            overwrite=True,
            preserve_tags=True,
            statistics=statistics,
            tags={"VERSION": __version__},
            allow_working=True,
        )
        if checkpoint and self._recovery is not None:
            self.seal_checkpoint(resumable=self.observer is None)
            self.close()

        return self.output_fn


class MultiStackHook(FetchHook):
    """Accumulate point or FusionState streams into a MultiStack.

    ``strategy`` describes source-to-source stacking policy. ``mode`` is
    accepted as a temporary compatibility alias but should not be used in new
    recipes.
    """

    name = "multi_stack"
    meta_stage = "stream"
    meta_category = "stream-sink"
    meta_desc = "Reduce elevation sources into a persistent Globato FusionState."
    meta_aliases = ["multi-stack"]

    def __init__(
        self,
        res="1s",
        output="multi_stack_output.tif",
        *,
        strategy=None,
        mode=None,
        weight_threshold="1",
        crs=None,
        drop_classes=None,
        state=None,
        resume=True,
        compress_state=True,
        provenance_dir=None,
        provenance_storage="disk",
        **kwargs,
    ):
        super().__init__(**kwargs)

        # Backward-compatible migration path. New recipes should say strategy.
        if strategy is None:
            strategy = mode or "mean"
        elif mode is not None and mode.lower() != strategy.lower():
            raise ValueError(
                f"Conflicting MultiStack strategy={strategy!r} and mode={mode!r}"
            )

        self.res = res
        self.output = output
        self.strategy = strategy.lower()
        self.weight_threshold = weight_threshold
        self.crs = crs
        self.drop_classes = (
            [int(x) for x in str(drop_classes).split("/")] if drop_classes else []
        )
        self.state = state
        self.resume = str2bool(resume)
        self.compress_state = str2bool(compress_state)
        self._accumulator = None
        self.provenance_dir = provenance_dir
        self.provenance_storage = provenance_storage
        self._tracker = self._tracker_workspace = self._provenance_path = None
        self._tracked_entries = []
        self._pending_streams = set()
        self._pending_registrations = set()
        self._product_entries = []
        self._run_failed = False
        self._tracking_metadata = {}
        if self.provenance_dir and self.resume:
            raise ValueError("Live provenance tracking requires resume=False")

    def create_accumulator(
        self,
        region,
        *,
        output,
        state=None,
        resume=False,
        sparse_state=False,
        compress_state=None,
    ):
        """Create an independent native state without changing this hook's lifecycle.

        ``compress_state`` overrides the hook's setting for this state only.
        """

        x_inc, y_inc = parse_increment_pair(self.res)
        logger.info(
            "Initializing MultiStack: %s @ %s,%s (%s)",
            self.output,
            x_inc,
            y_inc,
            self.strategy,
        )

        return MultiStackAccumulator(
            region=region,
            x_inc=x_inc,
            y_inc=y_inc,
            output_fn=output,
            strategy=self.strategy,
            weight_threshold=self.weight_threshold,
            crs=self.crs,
            compress_state=(
                self.compress_state if compress_state is None else compress_state
            ),
            state_fn=state,
            resume=resume,
            sparse_state=sparse_state,
            checkpoint=bool(state),
            resume_configuration={
                "drop_classes": sorted(set(self.drop_classes)),
                "globato_version": __version__,
            },
        )

    def _init_accumulator(self, region):
        with INIT_LOCK:
            if self._accumulator is None:
                if self.provenance_dir:
                    path = Path(self.provenance_dir)
                    suffix = region.format("fn")
                    if suffix not in path.stem:
                        path = path.with_name(f"{path.stem}_{suffix}{path.suffix}")

                    self._provenance_path = path.resolve()
                    if self._provenance_path.exists():
                        raise FileExistsError(self._provenance_path)

                    if any(
                        path
                        and Path(path).resolve().is_relative_to(self._provenance_path)
                        for path in (self.output, self.state)
                    ):
                        raise ValueError(
                            "Numerical outputs must differ from provenance directory"
                        )

                self._accumulator = self.create_accumulator(
                    region, output=self.output, state=self.state, resume=self.resume
                )
                if self._provenance_path is not None:
                    self._tracker_workspace = ArtifactWorkspace(
                        prefix="multi-stack-provenance-"
                    )
                    try:
                        self._tracker_workspace.__enter__()
                        self._tracker = GenerationTracker(
                            self._accumulator.grid,
                            self._tracker_workspace.path / "generations",
                            storage=self.provenance_storage,
                        )
                        self._accumulator.observer = self._tracker
                    except BaseException:
                        self._accumulator.close()
                        self._accumulator = None
                        self._tracker_workspace.__exit__(None, None, None)
                        raise

    @staticmethod
    def _dataset_id(entry, module_weight=1.0):
        """Identify an input, optionally scoped to a named processing branch.

        Separate class-selection branches can read the same physical file at
        the same weight, and a filter can change what a file contributes
        (``contribution_id``). Keep their registrations independent while
        preserving the historical identifiers for plain entries.
        """
        checksum = entry.get("checksum")
        if checksum:
            dataset_id = f"{checksum}|w={module_weight}"
        else:
            url = entry.get("url", "")
            dst_fn = entry.get("dst_fn")
            if url and not url.startswith("file://"):
                dataset_id = f"{url}|w={module_weight}"
            elif dst_fn and os.path.exists(dst_fn):
                size = os.path.getsize(dst_fn)
                dataset_id = f"{os.path.basename(dst_fn)}|{size}B|w={module_weight}"
            else:
                dataset_id = os.path.basename(dst_fn or url or "unknown_dataset")

        partition = entry.get("stack_partition")
        if partition is not None:
            dataset_id += "|partition=" + json.dumps(str(partition), ensure_ascii=True)

        # Hooks that change what an entry contributes record it with fetchez's
        # entry.set_contribution_id; entries without one keep their historical id.
        contribution = entry.get("contribution_id")
        if contribution:
            dataset_id += "|contribution=" + json.dumps(
                contribution, sort_keys=True, separators=(",", ":"), default=str
            )

        return dataset_id

    @staticmethod
    def _is_fusion_state_chunk(chunk):
        return (
            isinstance(chunk, tuple)
            and len(chunk) >= 3
            and isinstance(chunk[2], np.ndarray)
            and chunk[2].ndim == 3
            and chunk[2].shape[0] == len(FUSION_BANDS)
        )

    def run(self, entries):
        try:
            return self._run_entries(entries)
        except BaseException:
            self._run_failed = True
            raise

    def _run_entries(self, entries):
        if not self._accumulator:
            region = next(
                (mod.region for mod, _ in entries if getattr(mod, "region", None)),
                None,
            )
            if not region:
                return entries

            region_str = region.format("fn")
            base, ext = os.path.splitext(self.output)
            if region_str not in base:
                self.output = f"{base}_{region_str}{ext}"

            self._init_accumulator(region)

        for mod, entry in entries:
            dataset_id = self._dataset_id(
                entry,
                module_weight=getattr(mod, "weight", 1.0),
            )
            # dataset_id = self._dataset_id(entry)

            if self._accumulator and self._accumulator.is_registered(dataset_id):
                if self._accumulator.resumed_existing:
                    current_reference = self._lineage_reference(mod, entry, dataset_id)
                    prior = [
                        ref
                        for ref in self._accumulator.completed_inputs
                        if ref.get("legacy_registration") == dataset_id
                    ]
                    if len(prior) != 1 or prior[0] != current_reference:
                        raise ValueError(
                            "Resume source processing identity differs or is missing; rebuild with resume=False"
                        )

                logger.debug(
                    "Dataset %r already inside stack. Skipping.",
                    dataset_id,
                )

                entry.pop("stream", None)
                entry.pop("raster_stream", None)

            elif self.has_stream(entry):
                if dataset_id in self._pending_registrations:
                    raise ValueError(
                        f"Duplicate pending MultiStack contribution: {dataset_id}"
                    )

                stream_token = object()
                self._pending_streams.add(stream_token)
                self._pending_registrations.add(dataset_id)
                if self._tracker is not None:
                    self._tracked_entries.append(entry)
                    self._tracking_metadata[dataset_id] = dict(
                        description=Path(entry.get("dst_fn") or dataset_id).stem,
                        tags=source_tags(mod, entry),
                    )

                entry["stream"] = self._intercept(
                    entry.get("stream"),
                    dataset_id,
                    self._lineage_reference(mod, entry, dataset_id),
                    stream_token=stream_token,
                )

            self._product_entries.append(entry)
            entry.setdefault("artifacts", {})[self.name] = self.output
            if self._accumulator:
                entry["artifacts"]["fusion-state"] = self._accumulator.state_fn

        return entries

    def _lineage_reference(self, mod, entry, registration):
        reference = dict(
            role="observations",
            identity_basis="stream_registration",
            legacy_registration=registration,
            drop_classes=sorted(set(self.drop_classes)),
        )
        try:
            reference["dataset_id"] = native_dataset_id(entry)
        except (ValueError, TypeError, OSError):
            pass

        try:
            reference["source_id"] = source_id(entry)
        except (ValueError, TypeError, OSError):
            pass

        if self._accumulator is not None and self._accumulator._recovery is not None:
            reference["entry_id"] = entry_id(entry)
            path = Path(entry.get("dst_fn") or "")
            if path.is_file():
                reference["source_sha256"] = file_digest(path)

            for key in ("weight", "uncertainty"):
                value = getattr(mod, key, None)
                reference["module_" + key] = None if value is None else str(value)
                value = entry.get(key)
                reference["entry_" + key] = None if value is None else str(value)

        if callable(getattr(mod, "module_id", None)):
            try:
                reference["module_id"] = str(mod.module_id())
            except (ValueError, TypeError, OSError):
                pass

        return reference

    def _intercept(
        self, stream, dataset_id, lineage_reference=None, *, stream_token=None
    ):
        """Feed point or FusionState chunks into the accumulator and pass through."""

        count = 0
        z_min = float("inf")
        z_max = float("-inf")
        w_min = float("inf")
        w_max = float("-inf")
        u_min = float("inf")
        u_max = float("-inf")

        dataset_str = format_dataset_id(dataset_id)
        logger.debug("Streaming data from: %s", dataset_str)

        for chunk in stream:
            if getattr(getattr(self, "context", None), "cancelled", False):
                raise FetchCancelled("MultiStack accumulation cancelled")
            chunk_to_stack = chunk

            if self._is_fusion_state_chunk(chunk):
                data = chunk[2]
                final = FusionState(data).finalize()
                valid = final.valid

                if np.any(valid):
                    count += int(np.sum(final.count[valid]))
                    z_min = min(z_min, float(np.nanmin(final.z[valid])))
                    z_max = max(z_max, float(np.nanmax(final.z[valid])))
                    w_min = min(w_min, float(np.nanmin(final.mean_weight[valid])))
                    w_max = max(w_max, float(np.nanmax(final.mean_weight[valid])))
                    u_min = min(u_min, float(np.nanmin(final.uncertainty[valid])))
                    u_max = max(u_max, float(np.nanmax(final.uncertainty[valid])))

                if self._accumulator:
                    self._accumulator.update_raster_state(chunk, dataset_id)

            elif (
                isinstance(chunk, np.ndarray)
                and chunk.dtype.names
                and "z" in chunk.dtype.names
            ):
                if self.drop_classes and "classification" in chunk.dtype.names:
                    keep = ~np.isin(chunk["classification"], self.drop_classes)
                    chunk_to_stack = chunk[keep]
                    if len(chunk_to_stack) == 0:
                        continue

                finite_z = np.isfinite(chunk_to_stack["z"])
                valid_z = chunk_to_stack["z"][finite_z]
                count += int(valid_z.size)

                if valid_z.size:
                    z_min = min(z_min, float(np.min(valid_z)))
                    z_max = max(z_max, float(np.max(valid_z)))

                if "w" in chunk_to_stack.dtype.names:
                    valid_w = chunk_to_stack["w"][np.isfinite(chunk_to_stack["w"])]
                    if valid_w.size:
                        w_min = min(w_min, float(np.min(valid_w)))
                        w_max = max(w_max, float(np.max(valid_w)))

                if "u" in chunk_to_stack.dtype.names:
                    valid_u = chunk_to_stack["u"][np.isfinite(chunk_to_stack["u"])]
                    if valid_u.size:
                        u_min = min(u_min, float(np.min(valid_u)))
                        u_max = max(u_max, float(np.max(valid_u)))

                if self._accumulator:
                    self._accumulator.update(chunk_to_stack, dataset_id)

            else:
                logger.debug(
                    "Ignoring unsupported chunk type from %s: %s",
                    dataset_str,
                    type(chunk).__name__,
                )

            yield chunk_to_stack

        if z_min == float("inf"):
            stats_str = "No valid Z data"
        else:
            z_str = (
                f"Z: [{z_min:.2e} to {z_max:.2e}]"
                if abs(z_min) > 1e10 or abs(z_max) > 1e10
                else f"Z: [{z_min:,.2f} to {z_max:,.2f}]"
            )

            w_str = ""
            if w_min != float("inf"):
                w_str = (
                    f" | W: [{w_min:.2f}]"
                    if w_min == w_max
                    else f" | W: [{w_min:.2f} to {w_max:.2f}]"
                )

            u_str = ""
            if u_min != float("inf"):
                u_str = (
                    f" | U: [{u_min:.2f}]"
                    if u_min == u_max
                    else f" | U: [{u_min:.2f} to {u_max:.2f}]"
                )

            stats_str = f"{z_str}{w_str}{u_str}"

        logger.info(
            "Stacked %s -> %s %s",
            dataset_str,
            colorize(f"{count:,}", BOLD) + " pts",
            colorize(f"({stats_str})", CYAN),
        )

        if getattr(getattr(self, "context", None), "cancelled", False):
            raise FetchCancelled("MultiStack accumulation cancelled")

        if self._accumulator and dataset_id:
            self._accumulator.mark_registered(
                dataset_id, lineage_reference=lineage_reference
            )

        if stream_token is not None:
            self._pending_streams.discard(stream_token)
            self._pending_registrations.discard(dataset_id)

    def teardown(self):
        if self._accumulator is None:
            self._run_failed = False
            return

        logger.debug("Streams finished. Finalizing MultiStack...")

        accumulator = self._accumulator

        completed = False
        try:
            if getattr(getattr(self, "context", None), "cancelled", False):
                logger.warning(
                    "Skipping MultiStack publication after cancellation; working state may be incomplete"
                )
                return

            if self._run_failed or self._pending_streams:
                raise ValueError(
                    "Cannot publish MultiStack for incomplete streams; working state may be incomplete"
                )

            accumulator.finalize(checkpoint=False)
            if self._tracker is not None:
                publish_tracker(
                    self._tracker,
                    self._provenance_path,
                    accumulator.state_fn,
                    inputs=accumulator.completed_inputs,
                    metadata=self._tracking_metadata,
                )
                for entry in self._tracked_entries:
                    entry.setdefault("artifacts", {})["spatial-provenance"] = str(
                        self._provenance_path / "manifest.json"
                    )

            if getattr(getattr(self, "context", None), "cancelled", False):
                return

            if accumulator._recovery is not None:
                accumulator.seal_checkpoint(resumable=self._tracker is None)

            product_metadata = {"finalized": str(Path(accumulator.output_fn).resolve())}
            if self._tracker is not None:
                product_metadata["spatial_provenance"] = str(
                    self._provenance_path / "manifest.json"
                )

            publish_artifact(
                self,
                "fusion-state",
                accumulator.state_fn,
                fusion=True,
                metadata={"role": "combined", **product_metadata},
            )
            publish_artifact(
                self,
                self.name,
                accumulator.output_fn,
                fusion=True,
                metadata={"role": "finalized", "fusion_state": accumulator.state_fn},
            )
            if self._tracker is not None:
                manifest = read_manifest(self._provenance_path)
                publish_artifact(
                    self,
                    "spatial-provenance",
                    self._provenance_path / "manifest.json",
                    metadata={
                        "target": str(Path(accumulator.state_fn).resolve()),
                        "manifest_id": manifest["manifest_id"],
                    },
                )
            completed = True
        finally:
            if not completed:
                for entry in self._product_entries:
                    artifacts = entry.get("artifacts", {})
                    for name, path in (
                        (self.name, self.output),
                        ("fusion-state", accumulator.state_fn),
                    ):
                        if artifacts.get(name) == path:
                            artifacts.pop(name, None)

                    if self._provenance_path is not None and artifacts.get(
                        "spatial-provenance"
                    ) == str(self._provenance_path / "manifest.json"):
                        artifacts.pop("spatial-provenance", None)

            self._product_entries.clear()
            accumulator.close()
            self._accumulator = None
            if self._tracker_workspace is not None:
                self._tracker_workspace.__exit__(None, None, None)

            self._tracker = self._tracker_workspace = None
            self._run_failed = False
            self._pending_streams.clear()
            self._pending_registrations.clear()
            self._tracked_entries.clear()
            self._tracking_metadata.clear()
