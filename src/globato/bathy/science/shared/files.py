"""Small filesystem helpers shared by all workflow stages."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping
from xml.etree import ElementTree

from fetchez.utils import atomic_output
from globato.utils import sha256_file


def ensure_dir(path: str | Path) -> Path:
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    return target


def file_input_record(path: str | Path) -> dict[str, Any]:
    """Identify a file and raster sidecars that can change its interpreted values."""
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"publication_input_missing:{source}")
    return {
        "path": str(source),
        "sha256": sha256_file(source),
        "sidecars": {
            suffix: sha256_file(Path(str(source) + suffix))
            for suffix in (".msk", ".aux.xml")
            if Path(str(source) + suffix).is_file()
        },
    }


_PAM_STATISTICS_KEYS = frozenset(
    {
        "STATISTICS_MINIMUM",
        "STATISTICS_MAXIMUM",
        "STATISTICS_MEAN",
        "STATISTICS_STDDEV",
        "STATISTICS_APPROXIMATE",
        "STATISTICS_VALID_PERCENT",
        "STATISTICS_SKIPFACTORX",
        "STATISTICS_SKIPFACTORY",
    }
)


def _statistics_only_pam(path: Path) -> bool:
    """Recognize only bounded, default-domain GDAL band-statistics XML.

    Unknown XML and anything that could change raster interpretation stay
    byte-sensitive. Never treat all PAM metadata as harmless.
    """
    try:
        if path.stat().st_size > 64 * 1024:
            return False
        raw = path.read_bytes()
        if b"<!DOCTYPE" in raw.upper() or b"<!ENTITY" in raw.upper():
            return False
        root = ElementTree.fromstring(raw.decode("utf-8"))
        if root.tag != "PAMDataset" or root.attrib or not len(root):
            return False
        count = 0
        for band in root:
            if band.tag != "PAMRasterBand" or set(band.attrib) != {"band"}:
                return False
            if (
                not band.attrib["band"].isdigit()
                or int(band.attrib["band"]) < 1
                or not len(band)
            ):
                return False
            for metadata in band:
                if metadata.tag != "Metadata" or metadata.attrib or not len(metadata):
                    return False
                for item in metadata:
                    if item.tag != "MDI" or set(item.attrib) != {"key"} or len(item):
                        return False
                    if item.attrib["key"] not in _PAM_STATISTICS_KEYS:
                        return False
                    count += 1
        return count > 0
    except (OSError, ValueError, ElementTree.ParseError):
        return False


def file_input_record_matches(
    record: Mapping[str, Any], *, allow_added_statistics: bool = False
) -> bool:
    """Check a persisted byte receipt, including compact summaries.

    Publication may explicitly allow a newly added statistics-only PAM file.
    An already recorded auxiliary file remains byte-strict: its historic
    contents cannot be inferred from a hash when that file has changed.
    """
    expected = {"sidecars": {}, **record}
    current = file_input_record(expected["path"])
    if current == expected:
        return True
    if allow_added_statistics and ".aux.xml" not in expected["sidecars"]:
        sidecar = Path(str(expected["path"]) + ".aux.xml")
        if ".aux.xml" in current["sidecars"] and _statistics_only_pam(sidecar):
            filtered = dict(
                current,
                sidecars={
                    key: value
                    for key, value in current["sidecars"].items()
                    if key != ".aux.xml"
                },
            )
            # All other recorded fields, TIFF bytes and masks still must match.
            return filtered == expected
    return False


def write_json(
    path: str | Path, payload: Mapping[str, Any], *, sort_keys: bool = False
) -> Path:
    """Atomically write one JSON document and return its path."""
    target = Path(path)
    with atomic_output(target) as temporary:
        temporary.write_text(
            json.dumps(dict(payload), indent=2, sort_keys=sort_keys, default=str)
            + "\n",
            encoding="utf-8",
        )
    return target
