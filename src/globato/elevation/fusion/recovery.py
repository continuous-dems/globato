"""
globato.elevation.fusion.recovery
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Explicit completion receipts for mutable numerical states.

An interrupted writer leaves an intent marker before opening the raster for
mutation. Completion publishes a Fetchez receipt and removes the marker last.
This is fail-closed append recovery, not a rollback journal.
"""

from pathlib import Path
from filelock import FileLock
import json

from fetchez.artifacts import ArtifactIntegrityError, ArtifactReceipt
from fetchez.utils.identity import canonicalize, make_id
from fetchez.utils import atomic_output

from .lineage import lineage_path


def checkpoint_path(path):
    return Path(str(Path(path).resolve()) + ".checkpoint.json")


def working_path(path):
    return Path(str(Path(path).resolve()) + ".working.json")


def _write_json(path, record):
    with atomic_output(path) as tmp:
        Path(tmp).write_text(json.dumps(record, sort_keys=True), encoding="utf-8")


def checkpoint_status(path):
    """Cheap declared status, not integrity validation."""
    if working_path(path).exists():
        return "working"

    if checkpoint_path(path).exists():
        return "completed-declared"

    return "untracked"


def invalidate_checkpoint(path):
    """Mark known state incomplete before changing any of its bytes."""
    if checkpoint_status(path) != "untracked":
        mark_working(path)


def mark_working(path):
    marker = working_path(path)
    _write_json(marker, {"schema": "globato.fusion.working/v1", "status": "working"})
    checkpoint_path(path).unlink(missing_ok=True)


def forget_checkpoint(path):
    """Only after replacement by an independently completed artifact."""
    checkpoint_path(path).unlink(missing_ok=True)
    working_path(path).unlink(missing_ok=True)


def _load_receipt(path):
    if working_path(path).exists():
        raise ArtifactIntegrityError("Working state has not been completed")
    marker = checkpoint_path(path)
    try:
        raw = json.loads(marker.read_text(encoding="utf-8"))
        receipt = ArtifactReceipt.from_dict(raw)
        if raw.get("receipt_id") != receipt.receipt_id:
            raise ArtifactIntegrityError("Checkpoint receipt identity differs")

        return receipt

    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise ArtifactIntegrityError(
            f"Invalid or missing checkpoint: {marker}"
        ) from exc


def verify_checkpoint(path):
    """Verify numerical completion, including the required lineage companion.

    Does not certify source identity or coordinate concurrent reader lifetimes.
    A non-resumable (e.g. provenance-tracked) receipt is valid for consumption.
    """
    import rasterio
    from .grid import FusionGrid
    from .schema import FUSION_STATE_VERSION
    from .validation import validate_fusion_state
    from .lineage import read_lineage

    path = Path(path).resolve()
    receipt = _load_receipt(path)
    config = receipt.metadata.get("configuration")
    if not isinstance(config, dict) or receipt.cache_key != make_id(
        "globato:fusion-checkpoint:v1", config, length=32
    ):
        raise ArtifactIntegrityError("Invalid checkpoint configuration identity")

    if receipt.primary.path != path.name:
        raise ArtifactIntegrityError("Checkpoint primary differs")

    companions = {f.path for f in receipt.files if f.role != "primary"}
    expected = {lineage_path(path).name} if lineage_path(path).exists() else set()
    if companions != expected:
        raise ArtifactIntegrityError("Checkpoint lineage companions differ")

    inputs = receipt.metadata.get("completed_inputs")
    if not isinstance(inputs, list) or any(not isinstance(ref, dict) for ref in inputs):
        raise ArtifactIntegrityError("Invalid completed input records")

    if type(receipt.metadata.get("resumable")) is not bool:
        raise ArtifactIntegrityError("Missing checkpoint resume policy")

    receipt.verify(path.parent)

    with rasterio.open(path) as src:
        validate_fusion_state(src)
        tags = src.tags()
        if (
            config.get("grid") != FusionGrid.from_dataset(src).to_dict()
            or config.get("fusion_schema_version") != FUSION_STATE_VERSION
            or config.get("strategy") != tags.get("GLOBATO_STACK_STRATEGY")
            or config.get("weight_tiers")
            != json.loads(tags.get("GLOBATO_WEIGHT_TIERS", "null"))
        ):
            raise ArtifactIntegrityError("Checkpoint raster configuration differs")

    if expected:
        record = read_lineage(path)
        if record["artifact_id"] != receipt.artifact_id:
            raise ArtifactIntegrityError(
                "Checkpoint and lineage artifact identities differ"
            )

        if record["operation"] == "stream-accumulate" and record["inputs"] != inputs:
            raise ArtifactIntegrityError(
                "Checkpoint and stream lineage membership differ"
            )

    elif receipt.artifact_id is not None:
        raise ArtifactIntegrityError("Checkpoint artifact identity lacks lineage")

    if _load_receipt(path).receipt_id != receipt.receipt_id:
        raise ArtifactIntegrityError("Checkpoint changed during validation")

    return receipt


def require_completed_state(path):
    """Reject known incomplete states; allow untracked legacy artifacts."""
    status = checkpoint_status(path)
    if status == "working":
        raise ArtifactIntegrityError(
            f"Incomplete working FusionState: {path}; rebuild before reuse"
        )

    if status == "completed-declared":
        return verify_checkpoint(path)

    return None


class FusionRecovery:
    def __init__(self, path, configuration):
        self.path = Path(path).resolve()
        self.marker = checkpoint_path(path)
        self.configuration = canonicalize(configuration)
        self.key = make_id(
            "globato:fusion-checkpoint:v1", self.configuration, length=32
        )
        self.lock = FileLock(str(self.marker) + ".lock", timeout=3600)

    def verify(self):
        try:
            receipt = verify_checkpoint(self.path)
            if (
                receipt.cache_key != self.key
                or receipt.metadata.get("configuration") != self.configuration
                or not receipt.metadata["resumable"]
            ):
                raise ArtifactIntegrityError(
                    "Checkpoint configuration or resume policy differs"
                )

            return receipt.metadata["completed_inputs"]

        except (OSError, ValueError, TypeError, KeyError) as exc:
            raise ValueError(
                f"Resume requires a valid completed checkpoint for {self.path}; "
                "rebuild with resume=False or from cached contributions"
            ) from exc

    def begin(self):
        mark_working(self.path)

    def seal(self, completed_inputs, *, resumable=True):
        from .lineage import read_lineage

        companion = lineage_path(self.path)
        record = read_lineage(self.path) if companion.exists() else None
        receipt = ArtifactReceipt.create(
            self.path.parent,
            cache_key=self.key,
            primary=self.path.name,
            companions={companion.name: "lineage"} if companion.exists() else {},
            artifact_id=record["artifact_id"] if record else None,
            metadata={
                "configuration": self.configuration,
                "completed_inputs": completed_inputs,
                "resumable": resumable,
            },
        )
        _write_json(self.marker, dict(receipt.to_dict(), receipt_id=receipt.receipt_id))
        # Removing intent is the final commit. Crash before this is fail-closed.
        working_path(self.path).unlink(missing_ok=True)
        return self.marker
