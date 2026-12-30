"""
globato.elevation.provenance.metadata
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Descriptive entry metadata and historical mask registration keys.

New bundles use FusionContribution identities; these helpers retain legacy output keys.
"""

import os


def module_details(mod):
    """Descriptive invocation fields; Fetchez owns its canonical identity."""
    details = dict(
        module=mod.name, module_id=mod.module_id(), weight=getattr(mod, "weight", 1.0)
    )
    for field in ("datatype", "survey_id", "instance_id"):
        value = getattr(mod, field, None)
        if value is not None:
            details[field] = str(value)

    return details


def source_id(entry):
    """Return the same stable source identity used by persistent stack state."""

    checksum = entry.get("checksum")
    if checksum:
        return str(checksum)

    url = entry.get("url", "")
    dst_fn = entry.get("dst_fn")

    if url and not url.startswith("file://"):
        return url

    if dst_fn and os.path.exists(dst_fn):
        size = os.path.getsize(dst_fn)
        return f"{os.path.basename(dst_fn)}|{size}B"

    return os.path.basename(dst_fn or url or "unknown_dataset")


def source_tags(mod, entry, *, resolution=True):
    """Descriptive tags for a source's mask."""

    tags = {
        "MODULE": getattr(mod, "name", None),
        "DATASET": getattr(mod, "title", getattr(mod, "name", None)),
        "CATEGORY": getattr(mod, "meta_category", None),
        "AGENCY": getattr(mod, "meta_agency", None),
        "DATATYPE": entry.get("data_type"),
        "URL": entry.get("url"),
        "WEIGHT": getattr(mod, "weight", 1.0),
    }
    if resolution:
        tags["RESOLUTION"] = getattr(mod, "meta_resolution", None)

    if callable(getattr(mod, "module_id", None)):
        tags["MODULE_ID"] = mod.module_id()

    for field in ("datatype", "survey_id", "instance_id"):
        value = getattr(mod, field, None)
        if value is not None:
            tags["MODULE_" + field.upper()] = str(value)

    if isinstance(entry.get("metadata"), dict):
        tags.update({str(k).upper(): v for k, v in entry["metadata"].items()})

    return tags
