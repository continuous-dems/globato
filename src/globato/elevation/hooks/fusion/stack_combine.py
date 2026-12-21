#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
globato.hooks.tools.stack_combine
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Assemble a MultiStack from completed, compatible side-stack FusionStates.

This is a collection-stage hook: source processing and side-stack caching must
finish before it runs. It deliberately reads raster artifacts directly rather
than routing them through another point/raster stream.
"""

from __future__ import annotations

import logging
import os
import tempfile
import json
from time import perf_counter
from pathlib import Path

import rasterio

from fetchez.core import FetchCancelled
from fetchez.hooks import FetchHook
from fetchez.spatial import parse_increments
from fetchez.utils import str2bool
from fetchez.artifacts import ArtifactWorkspace

from globato import __version__
from globato.elevation.artifacts import require_writable_output, publish_artifact
from globato.elevation.fusion import (
    FusionGrid,
    FusionCollection,
    FusionAccumulator,
    VALID_STRATEGIES,
)
from globato.elevation.fusion.operations import finalize
from globato.elevation.fusion.validation import validate_fusion_state
from globato.elevation.fusion.lineage import (
    make_lineage,
    write_lineage,
    publish_lineage,
    remove_artifact,
)
from globato.elevation.fusion.recovery import forget_checkpoint
from globato.elevation.provenance import (
    GenerationTracker,
    publish_tracker,
    read_manifest,
)
from globato.elevation.provenance.collection import member_key, member_details
from globato.elevation.provenance.metadata import source_tags


logger = logging.getLogger(__name__)


class StackCombine(FetchHook):
    """Build a finalized MultiStack and its FusionState from side-stack artifacts.

    All inputs must match the requested destination grid exactly. Both additive
    and priority-based strategies use the shared FusionCollection. Rebuilds
    from side-stacks by default (no resume/deltas).

    Outputs are available immediately after ``run()`` so later collection hooks
    (including focus-sink) can consume them; ``teardown()`` only cleans up.
    """

    name = "stack_combine"
    meta_stage = "collection"
    meta_category = "system"
    meta_desc = "Combine cached side-stack FusionStates into a MultiStack."

    def __init__(
        self,
        res="1s",
        output="multi_stack_output.tif",
        *,
        state=None,
        crs="EPSG:4326",
        strategy="mean",
        weight_threshold="1",
        compress_state=True,
        ndv=-9999,
        source_artifact="side-stack",
        missing="skip",
        provenance_dir=None,
        provenance_storage="disk",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.res = res
        self.output = output
        self.state = state
        self.crs = crs
        self.strategy = str(strategy).lower()
        if self.strategy not in VALID_STRATEGIES:
            raise ValueError(f"Invalid stack strategy {strategy!r}")

        self.weight_threshold = weight_threshold
        self.compress_state = str2bool(compress_state)
        self.ndv = float(ndv)
        self.source_artifact = source_artifact
        self.missing = str(missing).lower()
        if self.missing not in {"skip", "error"}:
            raise ValueError("missing must be skip or error")

        self.provenance_dir = provenance_dir
        self.provenance_storage = provenance_storage
        self._accumulator = None
        self._temporary_paths = []

    @staticmethod
    def _region_name(path, region):
        """Append the region suffix once, preserving the original configured path."""
        path = Path(path)
        suffix = region.format("fn")
        if suffix not in path.stem:
            path = path.with_name(f"{path.stem}_{suffix}{path.suffix}")

        return path.absolute()

    @staticmethod
    def _temp_path(destination):
        destination.parent.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(
            prefix=f".{destination.stem}-", suffix=".tif", dir=destination.parent
        )
        os.close(fd)
        os.unlink(name)
        return name

    @staticmethod
    def _sources(entries, artifact, missing="skip"):
        """Pick declared side-stack artifacts, ignoring repeated references."""
        selected = []
        seen = set()
        for _, entry in entries:
            artifacts = entry.get("artifacts") or {}
            path = artifacts.get(artifact)
            if path is None:
                if missing == "error" and artifacts.get("side-stack"):
                    raise ValueError(
                        f"Missing required {artifact!r} artifact for entry {entry.get('dst_fn', '<unknown>')!r}"
                    )

                continue

            if not isinstance(path, (str, os.PathLike)):
                raise TypeError("side-stack artifact must be one raster filename")

            canonical = str(Path(path).resolve())
            if canonical not in seen:
                seen.add(canonical)
                selected.append(canonical)

        return selected

    @staticmethod
    def _validate_source(src, path, accumulator):
        """Validate the FusionState schema and destination grid, not cache identity.

        ``side_stack`` validates its own cache hash using Fetchez ``dataset_id``
        and the producing entry. At collection time the selected artifact may be
        a QC-adjusted side-stack, so its filename/hash need not equal the original
        entry's cache digest. Recreating that digest here would be incorrect.
        """
        validate_fusion_state(src, grid=accumulator.grid)

    def run(self, entries):
        entries = entries if isinstance(entries, list) else list(entries)
        started = perf_counter()
        sources = self._sources(entries, self.source_artifact, self.missing)
        contributions = sorted(
            {
                entry.get("artifacts", {}).get("stack_qc_contributions")
                for _, entry in entries
                if entry.get("artifacts", {}).get("stack_qc_contributions")
            }
        )
        if contributions:
            identities = {}
            for path in contributions:
                for record in json.loads(Path(path).read_text())["sources"]:
                    identities[str(Path(record["output"]).resolve())] = record[
                        "source_id"
                    ]

            for path in sources:
                if path not in identities:
                    with rasterio.open(path) as src:
                        tags = src.tags()

                    identities[path] = (
                        (tags.get("GLOBATO_SOURCE_ID") or "")
                        + "|"
                        + (tags.get("GLOBATO_SIDESTACK_HASH") or Path(path).name)
                    )

            # New joint contexts reduce in source-identity order. Legacy recipes
            # retain their original reduction order for frozen preservation.
            sources.sort(key=lambda path: identities[path])
        if not sources:
            logger.info("stack_combine: no side-stack artifacts; nothing to assemble")
            return entries

        region = next(
            (mod.region for mod, _ in entries if getattr(mod, "region", None)),
            None,
        )
        if region is None:
            raise ValueError("stack_combine requires a module region")

        output_path = self._region_name(self.output, region)
        state_path = (
            self._region_name(self.state, region)
            if self.state is not None
            else output_path.with_name(output_path.stem + ".fusion.tif")
        )
        if output_path.resolve() == state_path.resolve() or (
            output_path.exists()
            and state_path.exists()
            and output_path.samefile(state_path)
        ):
            raise ValueError("stack_combine output and state paths must differ")

        logger.info(
            "StackCombine configuration: res=%r, crs=%r, source_artifact=%r",
            self.res,
            self.crs,
            self.source_artifact,
        )
        inc = abs(float(parse_increments(self.res, crs=self.crs)))
        width, height, gt = region.geo_transform(x_inc=inc, y_inc=inc, node="grid")
        grid = FusionGrid(width, height, rasterio.Affine.from_gdal(*gt), self.crs)
        collection = FusionCollection(sources, grid=grid)

        require_writable_output(output_path)
        require_writable_output(state_path)
        collection.check_outputs((output_path, state_path), overwrite=True)

        references = collection.lineage_inputs()
        provenance_path = (
            self._region_name(self.provenance_dir, region)
            if self.provenance_dir
            else None
        )
        tracker = tracker_workspace = None

        if provenance_path is not None:
            require_writable_output(provenance_path)
            if provenance_path.exists():
                raise FileExistsError(provenance_path)

            if any(
                path.resolve().is_relative_to(provenance_path.resolve())
                for path in (output_path, state_path)
            ):
                raise ValueError(
                    "Numerical outputs must differ from provenance directory"
                )

        # Stage both artifacts before publication (not a two-file transaction).
        try:
            work_output = self._temp_path(output_path)
            self._temporary_paths.append(work_output)

            work_state = self._temp_path(state_path)
            self._temporary_paths.append(work_state)

            if provenance_path is not None:
                tracker_workspace = ArtifactWorkspace(prefix="stack-provenance-")
                tracker_workspace.__enter__()
                tracker = GenerationTracker(
                    grid,
                    tracker_workspace.path / "generations",
                    storage=self.provenance_storage,
                )
            accumulator = FusionAccumulator(
                grid,
                work_state,
                strategy=self.strategy,
                weight_threshold=self.weight_threshold,
                sparse=False,
                compress="lzw" if self.compress_state else None,
                tags={"GLOBATO_VERSION": __version__},
                observer=tracker,
            )
            self._accumulator = accumulator

            def check_cancelled():
                if getattr(getattr(self, "context", None), "cancelled", False):
                    raise FetchCancelled("Stack combination cancelled")

            collection.reduce_into(
                accumulator,
                check_cancelled=check_cancelled,
                registration_key=lambda member, tags: (
                    tags.get("GLOBATO_QC_HASH")
                    or tags.get("GLOBATO_SIDESTACK_HASH")
                    or str(member.path)
                ),
            )
            check_cancelled()
            settings = dict(
                strategy=accumulator.strategy, weight_tiers=accumulator.wts.tolist()
            )
            accumulator.close()
            write_lineage(
                work_state, make_lineage(grid, "reduce", references, settings=settings)
            )
            finalize(
                work_state,
                work_output,
                ndv=self.ndv,
                preserve_tags=True,
                statistics=True,
                tags={"VERSION": __version__},
                source_hint=state_path,
            )
            self._accumulator = None
            if getattr(getattr(self, "context", None), "cancelled", False):
                raise FetchCancelled("Stack combination cancelled")

            os.replace(work_state, state_path)
            publish_lineage(work_state, state_path)
            os.replace(work_output, output_path)
            publish_lineage(work_output, output_path)
            forget_checkpoint(state_path)
            self._temporary_paths.clear()
            if tracker is not None:
                by_path = {
                    str(
                        Path((e.get("artifacts") or {})[self.source_artifact]).resolve()
                    ): (m, e)
                    for m, e in entries
                    if (e.get("artifacts") or {}).get(self.source_artifact)
                }
                details = {}
                for member in collection.members:
                    item = member_details(member)
                    if str(member.path) in by_path:
                        mod, entry = by_path[str(member.path)]
                        item["tags"].update(source_tags(mod, entry))

                    details[member_key(member)] = item

                publish_tracker(
                    tracker,
                    provenance_path,
                    state_path,
                    inputs=references,
                    metadata=details,
                )
        finally:
            self.teardown()
            if tracker_workspace is not None:
                tracker_workspace.__exit__(None, None, None)

        product_metadata = {"finalized": str(output_path)}
        if provenance_path is not None:
            product_metadata["spatial_provenance"] = str(
                provenance_path / "manifest.json"
            )

        publish_artifact(
            self,
            "fusion-state",
            state_path,
            fusion=True,
            metadata={"role": "combined", **product_metadata},
        )
        for name in (self.name, "multi_stack"):
            publish_artifact(
                self,
                name,
                output_path,
                fusion=True,
                metadata={"role": "finalized", "fusion_state": str(state_path)},
            )

        if provenance_path is not None:
            manifest = read_manifest(provenance_path)
            publish_artifact(
                self,
                "spatial-provenance",
                provenance_path / "manifest.json",
                metadata={
                    "target": str(state_path),
                    "manifest_id": manifest["manifest_id"],
                },
            )

        for _, entry in entries:
            artifacts = entry.setdefault("artifacts", {})
            artifacts[self.name] = str(output_path)
            artifacts["multi_stack"] = str(output_path)
            artifacts["fusion-state"] = str(state_path)
            if provenance_path is not None:
                artifacts["spatial-provenance"] = str(provenance_path / "manifest.json")

        profiles = sorted(
            {
                entry.get("artifacts", {}).get("stack_qc_profile")
                for _, entry in entries
                if entry.get("artifacts", {}).get("stack_qc_profile")
            }
        )
        if profiles:
            from globato.qc.stack.profile import write_stage

            profile_path = str(output_path) + ".profile.json"
            write_stage(
                profile_path,
                "stack_combine",
                perf_counter() - started,
                dict(
                    sources=sources, qc_profiles=profiles, contributions=contributions
                ),
                dict(stack=str(output_path), state=str(state_path)),
            )
            for _, entry in entries:
                entry["artifacts"]["stack_combine_profile"] = profile_path
                if len(contributions) == 1:
                    entry["artifacts"]["stack_qc_contributions"] = contributions[0]

        logger.info(
            "Combined %d side-stacks: %s (state: %s)",
            len(sources),
            output_path,
            state_path,
        )
        return entries

    def teardown(self):
        """Release resources and remove staging files (safe after run/failure)."""
        if self._accumulator is not None:
            self._accumulator.close()
            self._accumulator = None

        for path in self._temporary_paths:
            remove_artifact(path)

        self._temporary_paths.clear()
