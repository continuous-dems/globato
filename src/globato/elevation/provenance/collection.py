"""
globato.elevation.provenance.collection
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Build spatial provenance for materialized contributions.

Stack builds replay the actual ordered reducer and compare all seven statistics
with the supplied target. A matching replay is not proof of historical lineage
for legacy artifacts; the caller must supply the original ordered membership.
"""

import json
from pathlib import Path
import tempfile
import shutil
import rasterio

from fetchez.artifacts import ArtifactWorkspace

from globato.elevation.fusion import FusionAccumulator, FusionStore, compare
from globato.elevation.fusion.lineage import input_reference, read_lineage

from .storage import MaskSet
from .tracking import GenerationTracker
from .manifest import write_manifest


def member_key(member):
    return member.contribution_id or member.artifact_id or str(member.path)


def member_details(member):
    with rasterio.open(member.path) as src:
        tags = src.tags().copy()

    tags.update(
        {str(k).upper(): str(v) for k, v in member.metadata.items() if v is not None}
    )
    from globato.elevation.fusion.lineage import IDENTITY_TAGS

    for name in IDENTITY_TAGS:
        tags.pop(name, None)

    for field in ("source_id", "dataset_id", "artifact_id", "contribution_id"):
        value = getattr(member, field)
        if value:
            tags[
                "GLOBATO_INPUT_ARTIFACT_ID"
                if field == "artifact_id"
                else "GLOBATO_" + field.upper()
            ] = value

    # MaskSet reserves GLOBATO_SOURCE_ID for its mask key; preserve the source URL separately.
    if tags.get("GLOBATO_SOURCE_ID"):
        tags["GLOBATO_ORIGINAL_SOURCE_ID"] = tags["GLOBATO_SOURCE_ID"]

    tags["GLOBATO_GROUP"] = member.group
    return dict(description=member.path.stem, tags=tags)


def replay_into_masks(
    collection, target, masks, *, metadata=None, max_open=None, storage="disk"
):
    """Generate exact reducer masks in a fresh MaskSet, after validating replay."""
    target = Path(target).resolve()
    with FusionStore.open(target, grid=collection.grid) as src:
        strategy = src.tags.get("GLOBATO_STACK_STRATEGY")
        tiers = json.loads(src.tags.get("GLOBATO_WEIGHT_TIERS", "[]"))

    if strategy not in ("mean", "weighted_mean", "mixed", "supercede"):
        raise ValueError("Target has no supported reduction strategy")

    if not tiers and strategy == "mixed":
        raise ValueError("Missing target weight tiers")

    references = collection.lineage_inputs()
    lineage = read_lineage(target)
    if lineage is not None:
        if lineage["opaque"] or lineage["operation"] not in (
            "reduce",
            "combine",
            "aggregate",
        ):
            raise ValueError(
                "Target does not describe replayable collection membership"
            )

        expected = lineage["inputs"]

        def key(ref):
            if ref.get("identity_basis") == "manifest_bound":
                return ("bound", ref.get("artifact_id"))

            return ("legacy", ref.get("path"), ref.get("size"), ref.get("mtime_ns"))

        if [key(x) for x in expected] != [key(x) for x in references]:
            raise ValueError("Ordered collection differs from target lineage")

    with ArtifactWorkspace(prefix="fusion-provenance-") as workspace:
        tmp = workspace.path
        tracker = GenerationTracker(
            collection.grid, tmp / "generations", storage=storage
        )
        work = tmp / "replay.tif"
        with FusionAccumulator(
            collection.grid,
            work,
            strategy=strategy,
            weight_threshold="/".join(map(str, tiers)) or "1",
            observer=tracker,
        ) as accumulator:
            collection.reduce_into(accumulator, max_open=max_open)

        if not compare(target, work)["equal"]:
            raise ValueError(
                "Replay does not reproduce target FusionState; no masks published"
            )

        tracker.validate_target(target)
        tracker.materialize(
            masks,
            metadata=metadata
            or {member_key(m): member_details(m) for m in collection.members},
        )

    return (
        "verified-ordered-replay"
        if lineage is not None
        else "legacy-numerically-matched-replay"
    )


def build_provenance(
    collection, directory, *, stage="source", target=None, max_open=None, storage="disk"
):
    """Publish a fresh, portable spatial mask bundle; rendering is separate."""
    if stage not in ("source", "stack") or (stage == "stack" and target is None):
        raise ValueError("Stack provenance requires a target FusionState")

    from globato.elevation.artifacts import require_writable_output

    directory = Path(directory).resolve()
    require_writable_output(directory)
    if directory.exists():
        raise FileExistsError(directory)

    directory.parent.mkdir(parents=True, exist_ok=True)
    refs = collection.lineage_inputs()
    details = {member_key(m): member_details(m) for m in collection.members}
    if len(details) != len(collection.members):
        raise ValueError("Conflicting provenance membership keys")

    tmp = Path(
        tempfile.mkdtemp(prefix="." + directory.name + "-", dir=directory.parent)
    )
    try:
        masks = MaskSet.from_grid(
            collection.grid,
            None,
            output_dir=str(tmp / "masks"),
            mask_type="FUSION_PROVENANCE_MASK",
            resume=False,
        )
        if stage == "source":
            for member in collection.members:
                key = member_key(member)
                path = masks.register(key, **details[key])
                with (
                    FusionStore.open(member.path, grid=collection.grid) as src,
                    rasterio.open(path, "r+") as dst,
                ):
                    for window in src.windows():
                        keep = src.read(window).observation_mask()
                        if keep.any():
                            dst.write(keep.astype("uint8"), 1, window=window)

            method = "observed-count"
        else:
            method = replay_into_masks(
                collection,
                target,
                masks,
                metadata=details,
                max_open=max_open,
                storage=storage,
            )

        record = write_manifest(
            tmp,
            masks,
            stage=stage,
            method=method,
            inputs=refs,
            target=input_reference(target) if target else None,
        )
        # Fresh directory publication; refuse reuse of an existing bundle.
        if directory.exists():
            raise FileExistsError(directory)

        tmp.rename(directory)
        return record
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)


def publish_tracker(tracker, directory, target, *, inputs, metadata=None):
    """Publish masks from an already observed, completed numerical build.

    Caller must supply the exact input records and discard the tracker if the
    numerical build fails. This is not a resume or multi-artifact transaction.
    """
    tracker.validate_target(target)
    from globato.elevation.artifacts import require_writable_output

    directory = Path(directory).resolve()
    require_writable_output(directory)
    if directory.exists():
        raise FileExistsError(directory)

    directory.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(
        tempfile.mkdtemp(prefix="." + directory.name + "-", dir=directory.parent)
    )
    try:
        masks = MaskSet.from_grid(
            tracker.grid,
            None,
            output_dir=str(tmp / "masks"),
            mask_type="FUSION_PROVENANCE_MASK",
            resume=False,
        )
        tracker.materialize(masks, metadata=metadata)
        record = write_manifest(
            tmp,
            masks,
            stage="stack",
            method="ordered-reduction-events",
            inputs=inputs,
            target=input_reference(target),
        )
        if directory.exists():
            raise FileExistsError(directory)

        tmp.rename(directory)
        return record
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)


def reduce_with_provenance(
    collection,
    output,
    directory,
    *,
    strategy="mixed",
    weight_threshold="1",
    overwrite=False,
    max_open=None,
    storage="disk",
):
    """Reduce once, observing actual decisions; publish a separate mask bundle."""
    from globato.elevation.artifacts import require_writable_output

    directory = Path(directory).resolve()
    require_writable_output(directory)
    if directory.exists():
        raise FileExistsError(directory)

    require_writable_output(output)
    if Path(output).resolve().is_relative_to(directory):
        raise ValueError("Numerical output must differ from provenance bundle")

    references = collection.lineage_inputs()
    metadata = {
        member_key(member): member_details(member) for member in collection.members
    }
    with ArtifactWorkspace(prefix="fusion-provenance-live-") as workspace:
        tracker = GenerationTracker(
            collection.grid, workspace.path / "generations", storage=storage
        )
        result = collection.reduce(
            output,
            strategy=strategy,
            weight_threshold=weight_threshold,
            overwrite=overwrite,
            max_open=max_open,
            observer=tracker,
        )
        publish_tracker(
            tracker, directory, result, inputs=references, metadata=metadata
        )

    return result
