#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
globato.hooks.metadata.fusion_provenance
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Collection-stage provenance for side-stack + stack_combine workflows.

Produces persistent per-contribution coverage masks, then renders VRT/GPKG
independently. No point-stream interception. Only MultiStack lineage is supported;
interpolation (binary_cudem) lineage is not inferred.

Initial implementation: ``mode=build`` recomputes mask state from selected
side-stacks; ``mode=render`` reuses stored masks and metadata to change presentation.
"""

from __future__ import annotations

import json
import logging
import os
from collections import Counter
from pathlib import Path

import numpy as np
import rasterio

from fetchez.hooks import FetchHook
from fetchez.utils import str2bool
from fetchez.entry import dataset_id

from globato.elevation.provenance import MaskSet
from globato.elevation.provenance.coverage import write_legacy_coverage
from globato.elevation.artifacts import publish_artifact

logger = logging.getLogger(__name__)
MANIFEST_VERSION = 1


def _fingerprint(path):
    """A cheap change detector, NOT a content hash; see production caveats."""
    stat = os.stat(path)
    return {
        "path": str(Path(path).resolve()),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def _tags(mod, entry, src):
    tags = {
        "MODULE": getattr(mod, "name", None),
        "DATASET": getattr(mod, "title", getattr(mod, "name", None)),
        "CATEGORY": getattr(mod, "meta_category", None),
        "AGENCY": getattr(mod, "meta_agency", None),
        "DATATYPE": entry.get("data_type"),
        "RESOLUTION": getattr(mod, "meta_resolution", None),
        "URL": entry.get("url"),
        "WEIGHT": getattr(mod, "weight", None),
    }
    if isinstance(entry.get("metadata"), dict):
        tags.update({str(k).upper(): v for k, v in entry["metadata"].items()})

    # Explicit source metadata in the side-stack takes precedence if present.
    for key in ("GLOBATO_SOURCE_ID", "GLOBATO_SURVEY_ID"):
        if key in src.tags():
            tags[key] = src.tags()[key]

    return {
        str(k): str(v)
        for k, v in tags.items()
        if v is not None and str(v) not in ("", "None", "Unknown")
    }


def _validate(src, expected):
    from globato.elevation.fusion import FusionGrid, validate_fusion_state

    validate_fusion_state(src, grid=FusionGrid.from_dataset(expected))


def _strategy(fusion):
    strategy = fusion.tags().get("GLOBATO_STACK_STRATEGY", "").lower()
    if strategy not in ("mixed", "mean", "weighted_mean"):
        raise ValueError(
            f"Unsupported provenance reducer {strategy!r}; "
            "supercede requires explicit winner decisions"
        )

    try:
        tiers = np.sort(
            np.asarray(
                json.loads(fusion.tags().get("GLOBATO_WEIGHT_TIERS", "[]")),
                dtype=np.float64,
            )
        )
    except (ValueError, TypeError) as exc:
        raise ValueError("Invalid GLOBATO_WEIGHT_TIERS") from exc

    if strategy == "mixed" and (tiers.size >= 255 or not np.all(np.isfinite(tiers))):
        raise ValueError("Invalid mixed weight tiers (maximum 254 thresholds)")

    return strategy, tiers


class FusionProvenance(FetchHook):
    """Generate source or reduced-stack lineage from selected FusionStates.

    ``mode=build`` rebuilds mask state (no unsafe resume), then renders requested
    outputs. ``mode=render`` uses saved state and never reads side-stack inputs.

    ``stage=source``: selected side-stack count > 0.
    ``stage=stack``: sources surviving stack_combine's mean/weighted_mean/mixed
    strategy, using the same tier reconstruction as stack_provenance.
    """

    name = "fusion_provenance"
    meta_stage = "collection"
    meta_category = "metadata"
    meta_desc = "Build and render collection-stage FusionState provenance."

    def __init__(
        self,
        stage="stack",
        tracking="legacy",
        mode="build",
        source_artifact="side-stack",
        state_dir="fusion_provenance_state",
        fusion_state=None,
        output="fusion_sources.vrt",
        vector_output=None,
        missing="error",
        group_by=None,
        vector_max_size=2048,
        vector_simplify=0.0,
        qgis_style=True,
        qgis_style_field="SOURCE_ID",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.provenance_stage = str(stage).lower()
        self.tracking = str(tracking).lower()
        if self.tracking not in {"legacy", "replay"}:
            raise ValueError("tracking must be legacy or replay")

        self.mode = str(mode).lower()
        self.source_artifact = source_artifact
        self.state_dir = Path(state_dir).resolve()
        self.fusion_state = fusion_state
        self.output = output
        self.vector_output = vector_output
        self.missing = str(missing).lower()
        self.group_by = group_by
        self.vector_max_size = int(vector_max_size)
        self.vector_simplify = float(vector_simplify)
        self.qgis_style = str2bool(qgis_style)
        self.qgis_style_field = qgis_style_field
        if self.provenance_stage not in ("source", "stack"):
            raise ValueError("stage must be 'source' or 'stack' (DEM lineage pending)")

        if self.mode not in ("build", "render"):
            raise ValueError("mode must be 'build' or 'render'")

        if self.missing not in ("error", "skip"):
            raise ValueError("missing must be 'error' or 'skip'")

    @property
    def _manifest_path(self):
        return self.state_dir / "manifest.json"

    def _selected(self, entries):
        """Match stack_combine's path deduplication and preserve source metadata."""
        selected = []
        seen_paths = set()
        for mod, entry in entries:
            artifacts = entry.get("artifacts") or {}
            path = artifacts.get(self.source_artifact)
            if path is None:
                # As in stack_combine: an entry is missing its artifact only if
                # it has a side-stack.
                if self.missing == "error" and artifacts.get("side-stack"):
                    raise ValueError(
                        f"Missing {self.source_artifact!r} for {entry.get('dst_fn')!r}"
                    )
                continue

            path = str(Path(path).resolve())
            if path in seen_paths:
                continue

            seen_paths.add(path)
            selected.append((mod, entry, path, dataset_id(entry)))

        # One file can supply several independently processed side-stacks.
        # Use the selected artifact's identity for shared dataset IDs.
        counts = Counter(sid for _, _, _, sid in selected)
        resolved = []
        seen_ids = {}
        for mod, entry, path, sid in selected:
            if counts[sid] > 1:
                with rasterio.open(path) as src:
                    tags = src.tags()
                digest = tags.get("GLOBATO_QC_HASH") or tags.get(
                    "GLOBATO_SIDESTACK_HASH"
                )
                if not digest:
                    raise ValueError(
                        f"{sid!r} supplies several side-stacks, but {path!r} has no "
                        "GLOBATO_SIDESTACK_HASH or GLOBATO_QC_HASH tag to give it a "
                        "contribution identity. Regenerate it with side_stack or "
                        "stack_qc, or give each branch of this file its own "
                        "stack_partition (drop-class)."
                    )
                sid = dataset_id(entry, side_stack=digest)

            if sid in seen_ids:
                raise ValueError(
                    f"{seen_ids[sid]!r} and {path!r} share contribution identity "
                    f"{sid!r}: the same file seems to be stacked twice with the same "
                    "processing. Remove the duplicate entry, or give each branch its "
                    "own stack_partition (drop-class)."
                )

            seen_ids[sid] = path
            resolved.append((mod, entry, path, sid))
        return resolved

    def _fusion_path(self, entries):
        from globato.elevation.artifacts import resolve_product

        return resolve_product(
            self, entries, "fusion-state", explicit=self.fusion_state
        )

    def _maskset(self, fusion, *, output, resume):
        from globato.elevation.fusion import FusionGrid

        return MaskSet.from_grid(
            FusionGrid.from_dataset(fusion),
            output,
            output_dir=str(self.state_dir / "masks"),
            vector_output=self.vector_output,
            mask_type="FUSION_PROVENANCE_MASK",
            resume=resume,
            vector_max_size=self.vector_max_size,
            vector_simplify=self.vector_simplify,
            qgis_style=self.qgis_style,
            qgis_style_field=self.qgis_style_field,
            group_by=self.group_by,
        )

    def _build(self, entries):
        if self._manifest_path.exists():
            existing = json.loads(self._manifest_path.read_text(encoding="utf8"))
            if existing.get("schema") == "globato.elevation.provenance/v1":
                raise ValueError(
                    "Refusing to overwrite a completed provenance bundle with legacy masks"
                )

        selected = self._selected(entries)
        if not selected:
            raise ValueError("No selected side-stack contributions")

        fusion_path = self._fusion_path(entries)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        # Build into fresh masks. State is not incrementally OR-ed across reruns.
        mask_dir = self.state_dir / "masks"
        mask_dir.mkdir(exist_ok=True)
        records = []
        empty = 0
        with rasterio.open(fusion_path) as fusion:
            _validate(fusion, fusion)  # includes tagged FusionState schema
            strategy, tiers = (
                _strategy(fusion) if self.provenance_stage == "stack" else (None, None)
            )
            masks = self._maskset(fusion, output=self.output, resume=False)
            used_paths = set()
            for mod, entry, path, sid in selected:
                with rasterio.open(path) as src:
                    _validate(src, fusion)
                    # A FusionState that contributed nothing gets no mask (the
                    # vector output already leaves such sources out).
                    if src.tags().get("GLOBATO_POINT_COUNT") == "0":
                        empty += 1
                        continue

                    tags = _tags(mod, entry, src)
                    description = Path(entry.get("dst_fn") or path).stem
                    mask_path = masks.register(sid, description=description, tags=tags)
                    used_paths.add(str(Path(mask_path).resolve()))
                    write_legacy_coverage(
                        src,
                        fusion,
                        mask_path,
                        stage=self.provenance_stage,
                        strategy=strategy,
                        tiers=tiers,
                    )

                    records.append(
                        {
                            "source_id": sid,
                            "path": path,
                            "fingerprint": _fingerprint(path),
                            "description": description,
                            "tags": tags,
                        }
                    )
            if not records:
                raise ValueError(
                    f"All {empty} selected side-stack contributions are empty "
                    "(GLOBATO_POINT_COUNT=0); there is no provenance to record"
                )
            if empty:
                logger.info(
                    "fusion_provenance: %d empty contributions get no mask", empty
                )
            # Remove orphan masks from a preceding build: only this selection is valid.
            for old in mask_dir.glob("*_mask.tif"):
                if str(old.resolve()) not in used_paths:
                    old.unlink()

            manifest = {
                "version": MANIFEST_VERSION,
                "stage": self.provenance_stage,
                "fusion_state": _fingerprint(fusion_path),
                "strategy": strategy,
                "tiers": tiers.tolist() if tiers is not None else None,
                "sources": records,
            }
            tmp = self._manifest_path.with_suffix(".json.tmp")
            with open(tmp, "w", encoding="utf8") as f:
                json.dump(manifest, f, indent=2, sort_keys=True)

            os.replace(tmp, self._manifest_path)
        return manifest

    def _render(self):
        with open(self._manifest_path, encoding="utf8") as f:
            manifest = json.load(f)

        if manifest.get("version") != MANIFEST_VERSION:
            raise ValueError("Incompatible fusion provenance manifest version")

        if manifest.get("stage") != self.provenance_stage:
            raise ValueError("Requested stage differs from persisted provenance stage")

        fusion_path = manifest["fusion_state"]["path"]
        # Render does not trust changed/removed original fusion grids.
        if _fingerprint(fusion_path) != manifest["fusion_state"]:
            raise ValueError("Final FusionState changed since provenance was built")

        with rasterio.open(fusion_path) as fusion:
            masks = self._maskset(fusion, output=self.output, resume=True)
            for record in manifest["sources"]:
                path = masks._path(record["source_id"])
                # Never let MaskSet.register create an empty replacement on render.
                if not os.path.isfile(path) or not masks._validate(
                    path, record["source_id"]
                ):
                    raise ValueError(f"Missing or invalid persisted mask: {path}")
                masks.register(
                    record["source_id"],
                    description=record["description"],
                    tags=record["tags"],
                )

            masks.finalize()

        return manifest

    def _build_replay(self, entries):
        from globato.elevation.fusion import (
            FusionCollection,
            FusionContribution,
            read_lineage,
        )
        from globato.elevation.provenance import build_provenance

        selected = []
        for mod, entry in entries:
            path = (entry.get("artifacts") or {}).get(self.source_artifact)
            if path is None:
                if self.missing == "error" and (entry.get("artifacts") or {}).get(
                    "side-stack"
                ):
                    raise ValueError(f"Missing {self.source_artifact!r}")
                continue

            with rasterio.open(path) as src:
                selected.append(
                    FusionContribution(path, metadata=_tags(mod, entry, src))
                )

        collection = FusionCollection(selected)
        target = (
            self._fusion_path(entries) if self.provenance_stage == "stack" else None
        )
        if target:
            record = read_lineage(target)
            if record is not None:
                # Use the recorded assembly order, not a later hook's entry order.
                refs = record["inputs"]
                by_path = {str(m.path): m for m in collection.members}
                by_artifact = {
                    m.artifact_id: m for m in collection.members if m.artifact_id
                }
                ordered = [
                    by_artifact.get(ref.get("artifact_id"))
                    or by_path.get(ref.get("path"))
                    for ref in refs
                ]
                if (
                    any(m is None for m in ordered)
                    or len(ordered) != len(collection.members)
                    or len({m.path for m in ordered}) != len(ordered)
                ):
                    raise ValueError(
                        "Selected provenance inputs differ from target lineage"
                    )

                collection = FusionCollection(ordered, grid=collection.grid)

        return build_provenance(
            collection, self.state_dir, stage=self.provenance_stage, target=target
        )

    def run(self, entries):
        entries = list(entries)
        if self.mode == "build":
            if self.tracking == "replay":
                self._build_replay(entries)
            else:
                self._build(entries)

        with open(self._manifest_path, encoding="utf8") as stream:
            manifest = json.load(stream)

        if manifest.get("schema") == "globato.elevation.provenance/v1":
            from globato.elevation.provenance import render_manifest

            if manifest.get("stage") != self.provenance_stage:
                raise ValueError(
                    "Requested stage differs from persisted provenance stage"
                )

            render_manifest(
                self.state_dir,
                output=self.output,
                vector_output=self.vector_output,
                vector_max_size=self.vector_max_size,
                vector_simplify=self.vector_simplify,
                qgis_style=self.qgis_style,
                qgis_style_field=self.qgis_style_field,
                group_by=self.group_by,
            )
        else:
            self._render()

        publish_artifact(self, self.name, self._manifest_path)
        for name, path in (
            ("fusion-provenance-vrt", self.output),
            ("fusion-provenance-vector", self.vector_output),
        ):
            if path and Path(path).is_file():
                publish_artifact(self, name, path)

        for _, entry in entries:
            artifacts = entry.setdefault("artifacts", {})
            artifacts[self.name] = str(self._manifest_path)
            if self.output:
                artifacts["fusion-provenance-vrt"] = str(Path(self.output).resolve())

            if self.vector_output:
                artifacts["fusion-provenance-vector"] = str(
                    Path(self.vector_output).resolve()
                )

        return entries
