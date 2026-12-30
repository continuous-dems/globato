"""Canonical directed-river topology helpers used by downstream science.

The source-preparation network owner creates the topology fields.  WSE, bed,
offset, uncertainty, and surface science consume those fields through this
small module rather than reinterpreting direction or parent relationships.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

PROFILE_GROUP_FIELDS = ("component_id", "profile_group_id")
_INVALID_TOPOLOGY_TEXT = {"", "none", "nan", "null", "unknown"}


def canonical_edge_id_value(record: Any) -> str:
    """Return the required canonical ``edge_id`` for one modeled river edge."""

    value = record.get("edge_id") if hasattr(record, "get") else None
    if value is None or pd.isna(value):
        raise RuntimeError("river_canonical_topology_missing_edge_id")
    text = str(value).strip()
    if text.lower() in _INVALID_TOPOLOGY_TEXT:
        raise RuntimeError("river_canonical_topology_invalid_edge_id")
    return text


def profile_group_key(frame: pd.DataFrame) -> pd.Series:
    """Return the required canonical component/profile-segment key for each record."""

    missing = [column for column in PROFILE_GROUP_FIELDS if column not in frame.columns]
    if missing:
        raise RuntimeError(
            "river_canonical_topology_missing_profile_fields:" + ",".join(missing)
        )
    component = frame["component_id"].astype("string")
    profile = frame["profile_group_id"].astype("string")
    component_text = component.fillna("").str.strip()
    profile_text = profile.fillna("").str.strip()
    invalid = (
        component.isna()
        | profile.isna()
        | component_text.str.lower().isin(_INVALID_TOPOLOGY_TEXT)
        | profile_text.str.lower().isin(_INVALID_TOPOLOGY_TEXT)
    )
    if bool(invalid.any()):
        raise RuntimeError("river_canonical_topology_invalid_profile_identity")
    return component_text.str.cat(profile_text, sep="|")


def profile_group_indices(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    """Return row positions for each canonical profile without repeated full scans."""

    keys = profile_group_key(frame).reset_index(drop=True)
    return {
        str(key): np.asarray(positions, dtype=np.int64)
        for key, positions in keys.groupby(keys, sort=False).indices.items()
    }


def mode_string(values: Any) -> str | None:
    """Return one stable non-empty modal string."""

    series = pd.Series(values, dtype=object).dropna().astype(str)
    series = series[~series.str.lower().isin({"", "none", "nan"})]
    if series.empty:
        return None
    counts = series.value_counts()
    maximum = int(counts.max())
    return sorted(str(value) for value in counts[counts == maximum].index)[0]


def parent_by_profile_group(
    frame: pd.DataFrame,
) -> tuple[dict[str, np.ndarray], dict[str, str | None]]:
    """Return positional profile membership and downstream-parent relationships."""

    keys = profile_group_key(frame).reset_index(drop=True)
    grouped_positions = keys.groupby(keys, sort=False).indices
    groups = {
        str(key): np.asarray(positions, dtype=np.int64)
        for key, positions in grouped_positions.items()
    }
    if "parent_profile_group_id" not in frame.columns:
        raise RuntimeError("river_canonical_topology_missing_parent_profile_field")

    component = frame["component_id"].astype("string").fillna("").str.strip()
    profile = frame["profile_group_id"].astype("string").fillna("").str.strip()
    parent = frame["parent_profile_group_id"].astype("string").fillna("").str.strip()
    valid_parent = ~parent.str.lower().isin(_INVALID_TOPOLOGY_TEXT) & (
        parent != profile
    )
    parent_rows = pd.DataFrame(
        {
            "group_key": keys,
            "component": component.reset_index(drop=True),
            "parent": parent.reset_index(drop=True),
        }
    )[valid_parent.to_numpy(dtype=bool)]

    parents: dict[str, str | None] = {key: None for key in groups}
    if parent_rows.empty:
        return groups, parents

    parent_counts = parent_rows.groupby("group_key", sort=False)["parent"].nunique()
    inconsistent = parent_counts[parent_counts > 1]
    if not inconsistent.empty:
        key = str(inconsistent.index[0])
        values = sorted(
            set(parent_rows.loc[parent_rows["group_key"] == key, "parent"].astype(str))
        )
        raise RuntimeError(
            "river_canonical_topology_inconsistent_parent_profile:"
            f"group={key};parents={values}"
        )

    first_parent = parent_rows.drop_duplicates("group_key", keep="first")
    for row in first_parent.itertuples(index=False):
        parent_key = f"{row.component}|{row.parent}"
        parents[str(row.group_key)] = parent_key if parent_key in groups else None
    return groups, parents


def profile_group_depth(group_key: str, parent_by_group: dict[str, str | None]) -> int:
    """Return the number of canonical parent links below a profile group."""

    depth = 0
    current = group_key
    visited: set[str] = set()
    while current not in visited:
        visited.add(current)
        parent = parent_by_group.get(current)
        if parent is None or parent not in parent_by_group:
            return depth
        depth += 1
        current = parent
    raise RuntimeError(
        f"river_canonical_topology_parent_cycle:group={group_key};cycle_at={current}"
    )


def junction_distance(frame: pd.DataFrame, junction_id: str) -> np.ndarray:
    """Return each record's canonical along-network distance to a junction."""

    distance = np.full(len(frame), np.nan, dtype=float)
    for id_column, distance_column in (
        ("downstream_junction_id", "distance_to_downstream_junction_m"),
        ("upstream_junction_id", "distance_to_upstream_junction_m"),
    ):
        if id_column not in frame.columns or distance_column not in frame.columns:
            continue
        matches = frame[id_column].astype(str).to_numpy(dtype=object) == str(
            junction_id
        )
        values = pd.to_numeric(frame[distance_column], errors="coerce").to_numpy(
            dtype=float
        )
        take = (
            matches
            & np.isfinite(values)
            & (~np.isfinite(distance) | (values < distance))
        )
        distance[take] = values[take]
    return distance


def canonical_downstream_station(frame: pd.DataFrame, *, group_key: str) -> np.ndarray:
    """Return normalized canonical downstream station or fail the topology contract."""

    if "station_downstream_m" not in frame.columns:
        raise RuntimeError(
            f"river_canonical_topology_missing_station_downstream_m:group={group_key}"
        )
    station = pd.to_numeric(frame["station_downstream_m"], errors="coerce").to_numpy(
        dtype=float
    )
    valid = (
        frame.get("network_direction_valid", pd.Series(False, index=frame.index))
        .fillna(False)
        .astype(bool)
        .to_numpy(dtype=bool)
    )
    if (
        station.size == 0
        or not bool(np.isfinite(station).all())
        or not bool(valid.all())
    ):
        raise RuntimeError(
            f"river_canonical_topology_invalid_direction_or_station:group={group_key}"
        )
    return station - float(np.nanmin(station))
