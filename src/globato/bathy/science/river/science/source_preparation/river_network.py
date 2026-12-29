"""Prepare local NHD hydrography for the River solver.

Start with ``nhd_network_layers``: prepare channel polygons, clip and connect
flowlines, then annotate the directed network. The output contains the graph
and the two area layers consumed by canonical domain selection. This module
neither acquires data nor estimates elevations.
"""

import hashlib
import heapq
import logging
import math
from numbers import Integral
from typing import Any, Iterable, Mapping, Sequence, cast

from fetchez.spatial import region_center
from fetchez.utils import wgs84_to_utm_zone
import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import Transformer
from shapely import line_merge
from shapely.geometry import LineString, Point

from globato.bathy.science.river.science.nhdarea_association import (
    ZONE_COLUMN,
    associate_flows_to_nhdarea,
)
from globato.bathy.science.shared.spatial import aoi_geometry, require_aoi_wesn

log = logging.getLogger(__name__)
DEFAULT_AREA_FTYPES = (460,)

NHD_AREA_SUPPORTED_COLUMN = "nhdarea_supported"


class RiverProviderNotApplicableError(RuntimeError):
    """Evidence-based absence of a usable river domain, not an execution failure."""

    def __init__(self, reason_code: str, detail: str):
        self.reason_code = str(reason_code)
        self.detail = str(detail)
        super().__init__(f"{self.reason_code}:{self.detail}")


def _normalize_columns(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Normalize external NHD fields once into the internal river schema."""

    out = gdf.copy()
    out.columns = [str(column).strip().lower() for column in out.columns]
    alias_groups = {
        "from_node": ("from_node", "fromnode"),
        "to_node": ("to_node", "tonode"),
        "stream_order": (
            "stream_order",
            "streamorde",
            "streamorder",
            "streamord",
            "strahler",
        ),
        "stream_level": ("stream_level", "streamleve", "streamlevel"),
        "levelpath_id": ("levelpath_id", "levelpathi", "level_path_id", "levelpathid"),
        "reach_id": (
            "reach_id",
            "nhdplusid",
            "comid",
            "permanent_identifier",
            "reachcode",
            "objectid",
        ),
        "drainage_area_sqkm": (
            "drainage_area_sqkm",
            "totdasqkm",
            "areasqkm",
            "drainarea",
            "drainage_a",
            "upa_km2",
            "divdasqkm",
        ),
        "arbolate_km": ("arbolate_km", "arbolatesu", "arbsumkm", "arbolate"),
        "terminal_flag": ("terminal_flag", "terminalfl"),
        "length_km": ("length_km", "lengthkm"),
        "mean_width_m": ("mean_width_m", "width_m", "width", "meanwidth"),
    }
    aliases_to_drop: set[str] = set()
    for canonical, aliases in alias_groups.items():
        if canonical not in out.columns:
            source = next((name for name in aliases if name in out.columns), None)
            if source is not None:
                out[canonical] = out[source]
        aliases_to_drop.update(name for name in aliases if name != canonical)
    out = out.drop(
        columns=sorted(aliases_to_drop.intersection(out.columns)), errors="ignore"
    )
    if "geometry" in out.columns:
        out = out[out.geometry.notnull() & ~out.geometry.is_empty].copy()
    return out


def _nhdarea_support_mask(
    flows: gpd.GeoDataFrame,
    stream_river_areas: gpd.GeoDataFrame,
) -> pd.Series:
    """Mark reaches using the canonical NHDArea association rule.

    Support and later polygon ownership must have one geometric owner.  Derive
    the boolean flag from :func:`associate_flows_to_nhdarea` rather than
    reimplementing the interior-traversal predicate here; otherwise a numerical
    edge case can be admitted by one stage and rejected by the next.
    """

    result = pd.Series(False, index=flows.index, dtype=bool)
    if flows.empty or stream_river_areas.empty:
        return result
    association = associate_flows_to_nhdarea(flows, stream_river_areas)
    if association.flows.empty:
        return result
    supported = association.flows[ZONE_COLUMN].to_numpy(dtype=np.int32) > 0
    result.loc[association.flows.index] = supported
    return result


def _clip_to_aoi(gdf: gpd.GeoDataFrame, aoi: str) -> gpd.GeoDataFrame:
    """Intersect with the AOI polygon and retain nonempty geometries."""
    if gdf.empty:
        return gdf.copy()
    geom = aoi_geometry(aoi, gdf.crs)
    work = gdf[gdf.geometry.intersects(geom)].copy()
    if work.empty:
        return work
    work["geometry"] = work.geometry.apply(lambda value: value.intersection(geom))
    return work[work.geometry.notnull() & ~work.geometry.is_empty].copy()


def _projected_crs_for(aoi: str) -> str:
    lon, lat = region_center(require_aoi_wesn(aoi))
    # Use the AOI centre for both zone and hemisphere, as before. The Fetchez
    # region utility otherwise chooses the hemisphere from its southern bound.
    return str(wgs84_to_utm_zone((lon, lon, lat, lat))["primary_epsg"])


def _node_value(value: Any) -> int | None:
    if value is None or pd.isna(value):
        return None
    if isinstance(value, Integral):
        return int(value)
    try:
        return int(round(float(value)))
    except (TypeError, ValueError, OverflowError):
        return None


def _quantized_endpoint_id(x: float, y: float, snap_m: float) -> int:
    scale = max(float(snap_m), 0.01)
    token = f"{round(float(x) / scale)}:{round(float(y) / scale)}"
    # Negative IDs avoid colliding with positive NHD node identifiers.
    return -int(hashlib.sha1(token.encode("utf-8")).hexdigest()[:14], 16)


def _component_ids(from_nodes: Sequence[int], to_nodes: Sequence[int]) -> list[str]:
    """Return deterministic connected-component labels for edge endpoints."""

    adjacency: dict[int, set[int]] = {}
    for left, right in zip(from_nodes, to_nodes, strict=True):
        adjacency.setdefault(int(left), set()).add(int(right))
        adjacency.setdefault(int(right), set()).add(int(left))
    node_roots: dict[int, int] = {}
    for start_node in sorted(adjacency):
        if start_node in node_roots:
            continue
        component: set[int] = set()
        pending = [start_node]
        while pending:
            node = pending.pop()
            if node in component:
                continue
            component.add(node)
            pending.extend(adjacency[node] - component)
        root = min(component)
        node_roots.update({node: root for node in component})
    roots = sorted(set(node_roots.values()))
    names = {
        root: f"component_{index + 1:04d}_{abs(root)}"
        for index, root in enumerate(roots)
    }
    return [names[node_roots[int(node)]] for node in from_nodes]


def _choose_component_root(component: pd.DataFrame) -> int:
    """Choose an outlet, preferring NHD terminal flags over inferred sinks.

    Rank multiple candidates by available drainage area, stream order and
    length. With no terminal candidate, use the smallest node ID as a
    deterministic fallback; this is not an observed hydraulic outlet.
    """
    from_nodes = {
        node
        for value in component["from_node"]
        if (node := _node_value(value)) is not None
    }
    to_nodes = {
        node
        for value in component["to_node"]
        if (node := _node_value(value)) is not None
    }
    terminal_candidates = sorted(to_nodes - from_nodes)
    if "terminal_flag" in component.columns:
        terminal_rows = component.loc[
            pd.to_numeric(component["terminal_flag"], errors="coerce")
            .fillna(0)
            .astype(int)
            == 1
        ]
        explicit = [
            node
            for value in terminal_rows.get("to_node", [])
            if (node := _node_value(value)) is not None
        ]
        if explicit:
            terminal_candidates = sorted(set(explicit))
    if terminal_candidates:
        if len(terminal_candidates) == 1:
            return int(terminal_candidates[0])
        ranked = component.loc[component["to_node"].isin(terminal_candidates)].copy()
        for column in ("drainage_area_sqkm", "stream_order", "length_m"):
            if column in ranked.columns:
                ranked[column] = pd.to_numeric(ranked[column], errors="coerce").fillna(
                    0.0
                )
        sort_columns = [
            column
            for column in ("drainage_area_sqkm", "stream_order", "length_m")
            if column in ranked.columns
        ]
        if sort_columns and not ranked.empty:
            ranked = ranked.sort_values(
                sort_columns, ascending=[False] * len(sort_columns), kind="mergesort"
            )
            candidate = _node_value(ranked.iloc[0]["to_node"])
            if candidate is not None:
                return candidate
        return int(terminal_candidates[0])
    all_nodes = sorted(from_nodes | to_nodes)
    if not all_nodes:
        raise RuntimeError("river component contains no usable node identifiers")
    return int(all_nodes[0])


def _node_distances(component: pd.DataFrame, root_node: int) -> dict[int, float]:
    """Compute shortest network distances to the outlet using Dijkstra's algorithm.

    Traverse both directions here: the outlet distances are used later to
    establish an orientation, rather than assuming all source directions agree.
    """
    adjacency: dict[int, list[tuple[int, float]]] = {}
    for _, row in component.iterrows():
        left = _node_value(row["from_node"])
        right = _node_value(row["to_node"])
        if left is None or right is None:
            continue
        length = float(
            pd.to_numeric(pd.Series([row.get("length_m")]), errors="coerce")
            .fillna(0.0)
            .iloc[0]
        )
        length = max(length, 0.001)
        adjacency.setdefault(left, []).append((right, length))
        adjacency.setdefault(right, []).append((left, length))
    distances = {int(root_node): 0.0}
    queue: list[tuple[float, int]] = [(0.0, int(root_node))]
    while queue:
        distance, node = heapq.heappop(queue)
        if distance > distances.get(node, float("inf")):
            continue
        for neighbor, weight in adjacency.get(node, []):
            candidate = distance + weight
            if candidate < distances.get(neighbor, float("inf")):
                distances[neighbor] = candidate
                heapq.heappush(queue, (candidate, neighbor))
    return distances


def _edge_rank_tuple(row: pd.Series) -> tuple[float, float, float, str]:
    """Rank candidate downstream parents by drainage, order, length and ID."""
    drainage = float(
        pd.to_numeric(pd.Series([row.get("drainage_area_sqkm")]), errors="coerce")
        .fillna(0.0)
        .iloc[0]
    )
    order = float(
        pd.to_numeric(pd.Series([row.get("stream_order")]), errors="coerce")
        .fillna(0.0)
        .iloc[0]
    )
    length = float(
        pd.to_numeric(pd.Series([row.get("length_m")]), errors="coerce")
        .fillna(0.0)
        .iloc[0]
    )
    return drainage, order, length, str(row["edge_id"])


def _directed_cycle_nodes(
    *,
    upstream_nodes: Iterable[int],
    downstream_nodes: Iterable[int],
    valid_edges: Iterable[bool],
) -> set[int]:
    """Find nodes left after topological sorting of direction-valid edges."""
    adjacency: dict[int, list[int]] = {}
    indegree: dict[int, int] = {}
    for upstream, downstream, valid in zip(
        upstream_nodes, downstream_nodes, valid_edges, strict=True
    ):
        if not valid:
            continue
        upstream = int(upstream)
        downstream = int(downstream)
        adjacency.setdefault(upstream, []).append(downstream)
        adjacency.setdefault(downstream, [])
        indegree.setdefault(upstream, 0)
        indegree[downstream] = indegree.get(downstream, 0) + 1
    queue = [node for node in sorted(adjacency) if indegree.get(node, 0) == 0]
    visited = 0
    while queue:
        node = heapq.heappop(queue)
        visited += 1
        for neighbor in adjacency.get(node, []):
            indegree[neighbor] -= 1
            if indegree[neighbor] == 0:
                heapq.heappush(queue, neighbor)
    if visited == len(adjacency):
        return set()
    return {node for node in adjacency if indegree.get(node, 0) > 0}


def _junction_role(
    *, upstream_edge_count: int, downstream_edge_count: int, is_root: bool
) -> str:
    if is_root or downstream_edge_count == 0:
        return "outlet"
    if upstream_edge_count == 0:
        return "headwater"
    if upstream_edge_count >= 2 and downstream_edge_count >= 2:
        return "confluence_divergence"
    if upstream_edge_count >= 2:
        return "confluence"
    if downstream_edge_count >= 2:
        return "divergence"
    return "through"


def _annotate_canonical_profile_segments(
    out: gpd.GeoDataFrame,
    *,
    upstream_edges_by_node: Mapping[int, list[Any]],
    downstream_edges_by_node: Mapping[int, list[Any]],
    levelpath_column: str | None,
) -> gpd.GeoDataFrame:
    """Split source level paths into unambiguous directed profile segments.

    NHD source level-path identifiers are useful provenance, but they are not a
    guaranteed one-parent profile contract: one identifier can be reused on
    disconnected pieces or cross a branch.  Downstream WSE and bed science need
    maximal one-to-one directed chains with exactly one selected downstream
    parent.  This source-preparation owner creates that canonical identity once
    and preserves the original level-path identifier separately.
    """

    result = out.copy()
    if levelpath_column is None:
        source_levelpath = result["component_id"].astype(str)
    else:
        source_levelpath = (
            result[levelpath_column]
            .where(result[levelpath_column].notna(), result["component_id"])
            .astype(str)
        )
    result["source_levelpath_id"] = source_levelpath

    def same_profile_neighbors(index: Any, *, downstream: bool) -> list[Any]:
        row = result.loc[index]
        node = int(row["downstream_node_id"] if downstream else row["upstream_node_id"])
        candidates = (
            downstream_edges_by_node if downstream else upstream_edges_by_node
        ).get(node, [])
        component = str(row["component_id"])
        source = str(row["source_levelpath_id"])
        return [
            candidate
            for candidate in candidates
            if bool(result.loc[candidate, "network_direction_valid"])
            and str(result.loc[candidate, "component_id"]) == component
            and str(result.loc[candidate, "source_levelpath_id"]) == source
        ]

    def continues_from_predecessor(index: Any) -> bool:
        predecessors = same_profile_neighbors(index, downstream=False)
        if len(predecessors) != 1:
            return False
        return same_profile_neighbors(predecessors[0], downstream=True) == [index]

    def edge_sort_key(index: Any) -> tuple[float, int, int, str]:
        row = result.loc[index]
        station_values = pd.to_numeric(
            pd.Series(
                [
                    row.get("station_downstream_from_m"),
                    row.get("station_downstream_to_m"),
                ]
            ),
            errors="coerce",
        ).to_numpy(dtype=float)
        finite = station_values[np.isfinite(station_values)]
        station = float(np.nanmin(finite)) if finite.size else float("inf")
        return (
            station,
            int(row["upstream_node_id"]),
            int(row["downstream_node_id"]),
            str(row["edge_id"]),
        )

    unassigned = set(result.index)
    raw_segments: list[list[Any]] = []
    starts = sorted(
        [index for index in result.index if not continues_from_predecessor(index)],
        key=edge_sort_key,
    )
    for start in starts:
        if start not in unassigned:
            continue
        segment: list[Any] = []
        current = start
        while current in unassigned:
            segment.append(current)
            unassigned.remove(current)
            successors = same_profile_neighbors(current, downstream=True)
            if len(successors) != 1:
                break
            successor = successors[0]
            if len(same_profile_neighbors(successor, downstream=False)) != 1:
                break
            current = successor
        raw_segments.append(segment)

    # Directed cycles are rejected earlier.  This fallback keeps malformed or
    # direction-invalid isolated rows explicit rather than silently dropping them.
    for index in sorted(unassigned, key=edge_sort_key):
        raw_segments.append([index])

    segments_by_source: dict[tuple[str, str], list[list[Any]]] = {}
    for segment in raw_segments:
        first = result.loc[segment[0]]
        key = (str(first["component_id"]), str(first["source_levelpath_id"]))
        segments_by_source.setdefault(key, []).append(segment)

    edge_to_profile: dict[Any, str] = {}
    for (_, source), segments in sorted(segments_by_source.items()):
        for number, segment in enumerate(
            sorted(segments, key=lambda values: edge_sort_key(values[0])),
            start=1,
        ):
            profile_id = f"{source}::segment:{number:03d}"
            for index in segment:
                edge_to_profile[index] = profile_id

    result["profile_group_id"] = [edge_to_profile[index] for index in result.index]
    edge_id_to_index = {str(row["edge_id"]): index for index, row in result.iterrows()}
    parent_by_profile: dict[tuple[str, str], str | None] = {}
    grouped = result.groupby(["component_id", "profile_group_id"], sort=False).groups
    for group_key, indexes in grouped.items():
        component_id, profile_id = cast(tuple[str, str], group_key)
        ordered = sorted(list(indexes), key=edge_sort_key)
        terminal = result.loc[ordered[-1]]
        parent_edge_id = terminal.get("parent_edge_id")
        parent_index = (
            edge_id_to_index.get(str(parent_edge_id))
            if pd.notna(parent_edge_id)
            else None
        )
        parent_profile = (
            edge_to_profile.get(parent_index) if parent_index is not None else None
        )
        if parent_profile == str(profile_id):
            parent_profile = None
        parent_by_profile[(str(component_id), str(profile_id))] = parent_profile

    result["parent_profile_group_id"] = [
        parent_by_profile[(str(component), str(profile_id))]
        for component, profile_id in zip(
            result["component_id"], result["profile_group_id"], strict=True
        )
    ]
    return result


def _annotate_directed_topology(
    flows: gpd.GeoDataFrame,
    *,
    roots: Mapping[str, int],
    component_node_distances: Mapping[str, Mapping[int, float]],
) -> gpd.GeoDataFrame:
    """Attach outlet-oriented topology, stationing, and junction fields.

    Distance to outlet decreases downstream; downstream station increases.
    The from/to suffixes refer to geometry endpoints, not inferred direction.
    A direction is valid when endpoint distances differ, and trusted only
    when both source IDs are present and their direction agrees.
    """

    out = flows.copy()
    component_max_distance = {
        str(component_id): max(
            (
                float(value)
                for value in distances.values()
                if math.isfinite(float(value))
            ),
            default=0.0,
        )
        for component_id, distances in component_node_distances.items()
    }
    orientation: list[dict[str, Any]] = []
    for _, row in out.iterrows():
        component_id = str(row["component_id"])
        distances = component_node_distances[component_id]
        left, right = int(row["from_node"]), int(row["to_node"])
        if left == right:
            raise RuntimeError(
                f"river_network_self_loop:component={component_id}:node={left}"
            )
        left_distance = float(distances.get(left, float("nan")))
        right_distance = float(distances.get(right, float("nan")))
        separated = (
            math.isfinite(left_distance)
            and math.isfinite(right_distance)
            and not math.isclose(
                left_distance, right_distance, rel_tol=0.0, abs_tol=1.0e-6
            )
        )
        source_complete = bool(
            row.get("source_from_node_present", False)
            and row.get("source_to_node_present", False)
        )
        if separated and left_distance > right_distance:
            upstream, downstream, source_consistent = left, right, True
            method = (
                "source_topology_confirmed_by_outlet_distance"
                if source_complete
                else "outlet_distance_from_geometry_endpoints"
            )
        elif separated:
            upstream, downstream, source_consistent = right, left, False
            method = (
                "source_topology_reversed_by_outlet_distance"
                if source_complete
                else "outlet_distance_from_geometry_endpoints_reversed"
            )
        else:
            upstream, downstream, source_consistent = left, right, source_complete
            method = "ambiguous_equal_or_missing_outlet_distance"
        maximum = component_max_distance[component_id]
        orientation.append(
            {
                "upstream_node_id": upstream,
                "downstream_node_id": downstream,
                "network_direction_method": method,
                "network_direction_valid": separated,
                "network_direction_trusted": separated
                and source_complete
                and source_consistent,
                "source_direction_consistent": source_consistent,
                "station_downstream_from_m": maximum - left_distance
                if math.isfinite(left_distance)
                else float("nan"),
                "station_downstream_to_m": maximum - right_distance
                if math.isfinite(right_distance)
                else float("nan"),
            }
        )
    directed = pd.DataFrame(orientation, index=out.index)
    cycle_nodes = _directed_cycle_nodes(
        upstream_nodes=directed["upstream_node_id"],
        downstream_nodes=directed["downstream_node_id"],
        valid_edges=directed["network_direction_valid"],
    )
    if cycle_nodes:
        raise RuntimeError(
            f"river_network_irreconcilable_directed_cycle:nodes={sorted(cycle_nodes)}"
        )
    out[directed.columns] = directed
    out["distance_to_outlet_from_m"] = pd.to_numeric(out["s_m_from"], errors="coerce")
    out["distance_to_outlet_to_m"] = pd.to_numeric(out["s_m_to"], errors="coerce")

    # Incoming edges end at the node; outgoing edges start there.
    upstream_edges_by_node: dict[int, list[Any]] = {}
    downstream_edges_by_node: dict[int, list[Any]] = {}
    for index, row in out.loc[out["network_direction_valid"]].iterrows():
        upstream, downstream = (
            int(row["upstream_node_id"]),
            int(row["downstream_node_id"]),
        )
        downstream_edges_by_node.setdefault(upstream, []).append(index)
        upstream_edges_by_node.setdefault(downstream, []).append(index)

    node_components: dict[int, str] = {}
    for component_key, group in out.groupby("component_id", sort=True):
        nodes = set(group["from_node"].astype(int)) | set(group["to_node"].astype(int))
        node_components.update({int(node): str(component_key) for node in nodes})
    all_nodes = sorted(node_components)
    node_roles = {
        node: _junction_role(
            upstream_edge_count=len(upstream_edges_by_node.get(node, [])),
            downstream_edge_count=len(downstream_edges_by_node.get(node, [])),
            is_root=roots.get(node_components.get(node, "unknown")) == node,
        )
        for node in all_nodes
    }
    significant_roles = {
        "outlet",
        "headwater",
        "confluence",
        "divergence",
        "confluence_divergence",
    }
    junction_ids = {
        node: f"junction_{node_components.get(node, 'unknown')}_{node}"
        if node_roles[node] in significant_roles
        else None
        for node in all_nodes
    }

    # Visit nodes from farthest to nearest outlet so incoming branch orders
    # are available before assigning outgoing orders (Strahler-style).
    branch_order: dict[Any, int] = {}
    for component_key, group in out.groupby("component_id", sort=True):
        distances = component_node_distances[str(component_key)]
        ordered_nodes = sorted(
            set(group["from_node"].astype(int)) | set(group["to_node"].astype(int)),
            key=lambda node: (-float(distances.get(node, 0.0)), node),
        )
        for node in ordered_nodes:
            incoming = [
                branch_order[index]
                for index in upstream_edges_by_node.get(node, [])
                if index in branch_order
            ]
            order = 1
            if incoming:
                maximum = max(incoming)
                order = maximum + 1 if incoming.count(maximum) >= 2 else maximum
            for index in downstream_edges_by_node.get(node, []):
                branch_order[index] = order
    out["branch_order"] = [int(branch_order.get(index, 0)) for index in out.index]

    def nearest_junction(
        node: int,
        edges_by_node: Mapping[int, list[Any]],
        next_node_column: str,
    ) -> tuple[str | None, float]:
        current, distance, visited = int(node), 0.0, set()
        while current not in visited:
            visited.add(current)
            if junction_ids.get(current) is not None:
                return junction_ids[current], distance
            candidates = edges_by_node.get(current, [])
            if len(candidates) != 1:
                break
            edge = out.loc[candidates[0]]
            distance += float(edge["length_m"])
            current = int(edge[next_node_column])
        return None, distance

    # Each edge chooses one downstream parent, even at a divergence.
    levelpath_column = "levelpath_id" if "levelpath_id" in out.columns else None
    parent_edge_ids: list[str | None] = []
    parent_levelpaths: list[str | None] = []
    downstream_junction_ids: list[str | None] = []
    upstream_junction_ids: list[str | None] = []
    downstream_offsets: list[float] = []
    upstream_offsets: list[float] = []
    for _, row in out.iterrows():
        downstream_node = int(row["downstream_node_id"])
        parent_index = max(
            downstream_edges_by_node.get(downstream_node, []),
            key=lambda index: _edge_rank_tuple(cast(pd.Series, out.loc[index])),
            default=None,
        )
        parent = out.loc[parent_index] if parent_index is not None else None
        parent_edge_ids.append(str(parent["edge_id"]) if parent is not None else None)
        parent_levelpaths.append(
            str(parent[levelpath_column])
            if parent is not None
            and levelpath_column
            and pd.notna(parent.get(levelpath_column))
            else None
        )
        junction_id, offset = nearest_junction(
            downstream_node, downstream_edges_by_node, "downstream_node_id"
        )
        downstream_junction_ids.append(junction_id)
        downstream_offsets.append(offset)
        junction_id, offset = nearest_junction(
            int(row["upstream_node_id"]), upstream_edges_by_node, "upstream_node_id"
        )
        upstream_junction_ids.append(junction_id)
        upstream_offsets.append(offset)

    out["parent_edge_id"] = parent_edge_ids
    out["parent_levelpath_id"] = parent_levelpaths
    out = _annotate_canonical_profile_segments(
        out,
        upstream_edges_by_node=upstream_edges_by_node,
        downstream_edges_by_node=downstream_edges_by_node,
        levelpath_column=levelpath_column,
    )
    out["downstream_junction_id"] = downstream_junction_ids
    out["upstream_junction_id"] = upstream_junction_ids
    out["downstream_junction_offset_m"] = downstream_offsets
    out["upstream_junction_offset_m"] = upstream_offsets

    return out


def _assign_endpoint_nodes(
    flows: gpd.GeoDataFrame, *, snap_m: float
) -> gpd.GeoDataFrame:
    """Assign graph nodes to clipped, projected reaches.

    Preserve source IDs at intact endpoints. Reconcile missing IDs only in
    the existing geometric snap bins. Assign each cut endpoint a separate
    ID so an excluded reach cannot reconnect across the AOI boundary.
    """
    from_values: list[int] = []
    to_values: list[int] = []
    source_from_present: list[bool] = []
    source_to_present: list[bool] = []
    known_nodes: dict[int, set[int]] = {}
    missing_endpoints: set[int] = set()
    for index, row in flows.iterrows():
        geom = row.geometry
        coords = list(geom.coords)
        start = Point(coords[0])
        end = Point(coords[-1])
        source_from = _node_value(row.get("from_node")) if row["_keeps_start"] else None
        source_to = _node_value(row.get("to_node")) if row["_keeps_end"] else None
        source_from_present.append(source_from is not None)
        source_to_present.append(source_to is not None)
        # Reserve distinct IDs outside the range of the existing 56-bit
        # endpoint hash. Boundary pieces cannot snap to each other.
        boundary_id = -(1 << 56) - 2 * int(cast(int, index)) - 1
        from_node = source_from
        to_node = source_to
        if from_node is None:
            from_node = (
                _quantized_endpoint_id(start.x, start.y, snap_m)
                if row["_keeps_start"]
                else boundary_id
            )
        if to_node is None:
            to_node = (
                _quantized_endpoint_id(end.x, end.y, snap_m)
                if row["_keeps_end"]
                else boundary_id - 1
            )
        # Use the same endpoint bins for known and missing IDs. Only original
        # endpoints participate; AOI-cut nodes remain distinct.
        for point, kept, source_node in (
            (start, row["_keeps_start"], source_from),
            (end, row["_keeps_end"], source_to),
        ):
            if kept:
                endpoint = _quantized_endpoint_id(point.x, point.y, snap_m)
                if source_node is None:
                    missing_endpoints.add(endpoint)
                else:
                    known_nodes.setdefault(endpoint, set()).add(source_node)
        from_values.append(from_node)
        to_values.append(to_node)
    resolved: dict[int, int] = {}
    for endpoint in sorted(missing_endpoints):
        candidates = known_nodes.get(endpoint, set())
        if len(candidates) > 1:
            raise ValueError(
                "Ambiguous NHD endpoint with missing node ID: "
                f"snap bin contains distinct source node IDs {sorted(candidates)}"
            )
        if candidates:
            resolved[endpoint] = next(iter(candidates))
    from_values = [
        node if present else resolved.get(node, node)
        for node, present in zip(from_values, source_from_present, strict=True)
    ]
    to_values = [
        node if present else resolved.get(node, node)
        for node, present in zip(to_values, source_to_present, strict=True)
    ]
    if "terminal_flag" in flows.columns:
        flows.loc[~flows["_keeps_end"], "terminal_flag"] = 0
    flows = flows.drop(columns=["_keeps_start", "_keeps_end"])
    flows["from_node"] = from_values
    flows["to_node"] = to_values
    flows["source_from_node_present"] = source_from_present
    flows["source_to_node_present"] = source_to_present
    return flows


def _remove_tiny_retraces(geometry: LineString, transformer: Transformer) -> LineString:
    """Remove exact sub-metre A-B-A spikes, never infer a new junction.

    Only an exact return to the same source coordinate is eligible. Limit
    the total removed path length to two metres per reach and preserve both
    endpoints and coordinate order. Leave ambiguous geometry for validation.
    """
    coords = list(geometry.coords)
    clean: list[tuple[float, ...]] = []
    removed_m = 0.0
    for point in coords:
        if len(clean) >= 2 and point == clean[-2] and point != clean[-1]:
            ax, ay = transformer.transform(point[0], point[1])
            bx, by = transformer.transform(clean[-1][0], clean[-1][1])
            distance = math.hypot(bx - ax, by - ay)
            if not math.isfinite(distance) or distance > 1.0:
                return geometry
            removed_m += 2.0 * distance
            if removed_m > 2.0:
                return geometry
            clean.pop()
        else:
            clean.append(point)
    if len(clean) < 2 or clean[0] != coords[0] or clean[-1] != coords[-1]:
        return geometry
    if not removed_m:
        return geometry
    result = LineString(clean)
    if not result.is_simple or result.is_ring or result.length <= 0:
        return geometry
    return result


def _prepare_flowlines(
    raw: gpd.GeoDataFrame,
    *,
    network_aoi: str,
    snap_m: float,
    stream_river_areas: gpd.GeoDataFrame,
    projected_crs: str,
) -> gpd.GeoDataFrame:
    """Clip reaches, mark channel support, and build the directed graph."""
    flows = _normalize_columns(raw)
    if flows.empty:
        raise RiverProviderNotApplicableError(
            "no_network_flowlines_in_network_aoi",
            "Local NHD data contains no usable flowlines for the network AOI",
        )
    # Ignore reaches that do not intersect the network AOI before checking
    # their line structure.
    flows = flows.loc[
        flows.geometry.intersects(aoi_geometry(network_aoi, flows.crs))
    ].copy()
    # Record actual reach endpoints before clipping. Cut endpoints are not
    # NHD junctions, even when multiple pieces carry the same reach ID.
    # A connected multipart line can be merged without reversing its parts.
    flows["geometry"] = flows.geometry.map(
        lambda geometry: (
            line_merge(geometry, directed=True)
            if geometry.geom_type == "MultiLineString"
            else geometry
        )
    )
    if not flows.geometry.geom_type.eq("LineString").all():
        raise ValueError("NHD flowlines must have unambiguous directed line geometry")
    malformed = ~flows.geometry.is_simple
    if malformed.any():
        transformer = Transformer.from_crs(flows.crs, projected_crs, always_xy=True)
        repaired = flows.loc[malformed, "geometry"].map(
            lambda geometry: _remove_tiny_retraces(geometry, transformer)
        )
        flows.loc[malformed, "geometry"] = repaired
        if not flows.geometry.is_simple.all():
            raise ValueError("NHD flowlines must not self-intersect before clipping")
        log.info(
            "[RIVER][NETWORK] Removed tiny exact retraces from %d NHD reaches",
            int(malformed.sum()),
        )
    original_starts = flows.geometry.map(lambda geometry: Point(geometry.coords[0]))
    original_ends = flows.geometry.map(lambda geometry: Point(geometry.coords[-1]))
    flows = flows.reset_index(drop=True)
    flows["_original_start"] = list(original_starts)
    flows["_original_end"] = list(original_ends)
    flows = _clip_to_aoi(flows, network_aoi)
    if flows.empty:
        raise RiverProviderNotApplicableError(
            "no_network_flowlines_in_network_aoi",
            "No NHD network flowline intersects the network AOI after clipping",
        )
    flows = flows.explode(index_parts=False, ignore_index=True)
    # A line/box intersection can contain both lines and isolated points.
    flows = flows.explode(index_parts=False, ignore_index=True)
    line_mask = flows.geometry.geom_type.eq("LineString")
    flows = flows.loc[line_mask].copy()
    if flows.empty:
        raise RuntimeError("Local NHD flowlines contain no usable line geometry")
    # Intersection retains the direction of each source line. Test endpoints
    # in the source CRS, before projection introduces rounding differences.
    flows["_keeps_start"] = [
        Point(geometry.coords[0]).equals(start)
        for geometry, start in zip(
            flows.geometry, flows["_original_start"], strict=True
        )
    ]
    flows["_keeps_end"] = [
        Point(geometry.coords[-1]).equals(end)
        for geometry, end in zip(flows.geometry, flows["_original_end"], strict=True)
    ]
    flows = flows.drop(columns=["_original_start", "_original_end"])
    flows = flows.to_crs(projected_crs)
    flows = flows.explode(index_parts=False, ignore_index=True)
    flows["length_m"] = flows.geometry.apply(lambda geometry: float(geometry.length))
    flows = flows.loc[flows["length_m"] > 0.01].copy().reset_index(drop=True)
    source_flowline_count = int(len(flows))
    flows[NHD_AREA_SUPPORTED_COLUMN] = _nhdarea_support_mask(
        flows, stream_river_areas
    ).to_numpy(dtype=bool)
    supported_count = int(flows[NHD_AREA_SUPPORTED_COLUMN].sum())
    if supported_count <= 0:
        raise RiverProviderNotApplicableError(
            "no_nhdarea_supported_flowlines",
            "No NHD flowline reach genuinely traverses a Stream/River NHDArea polygon interior",
        )
    log.info(
        "[RIVER][NETWORK] Hydrographic topology retained=%d; "
        "NHDArea-modeled=%d topology_only=%d",
        source_flowline_count,
        supported_count,
        source_flowline_count - supported_count,
    )

    flows = _assign_endpoint_nodes(flows, snap_m=snap_m)
    flows["component_id"] = _component_ids(
        flows["from_node"].tolist(), flows["to_node"].tolist()
    )

    flows["edge_id"] = [f"edge_{index + 1:07d}" for index in range(len(flows))]
    return station_network(flows)


def station_network(flows: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Derive outlet distances and directed profiles from current edge lengths."""
    # Compute one outlet and shortest-path distances per connected system.
    roots: dict[str, int] = {}
    component_node_distances: dict[str, dict[int, float]] = {}
    station_from: dict[int, float] = {}
    station_to: dict[int, float] = {}
    for component_id, component in flows.groupby("component_id", sort=True):
        root = _choose_component_root(component)
        roots[str(component_id)] = root
        distances = _node_distances(component, root)
        component_node_distances[str(component_id)] = distances
        for index, row in component.iterrows():
            left = int(row["from_node"])
            right = int(row["to_node"])
            station_from[cast(int, index)] = float(distances.get(left, 0.0))
            station_to[cast(int, index)] = float(distances.get(right, 0.0))
    flows["root_node"] = [roots[str(value)] for value in flows["component_id"]]
    flows["s_m_from"] = pd.Series(station_from)
    flows["s_m_to"] = pd.Series(station_to)
    flows["s_m_min"] = np.minimum(flows["s_m_from"], flows["s_m_to"])
    flows["s_m_max"] = np.maximum(flows["s_m_from"], flows["s_m_to"])
    if "length_km" not in flows.columns:
        flows["length_km"] = flows["length_m"] / 1000.0
    if "reach_id" not in flows.columns:
        flows["reach_id"] = [f"reach_{index + 1}" for index in range(len(flows))]
    if "levelpath_id" not in flows.columns:
        flows["levelpath_id"] = flows["component_id"]

    flows = _annotate_directed_topology(
        flows,
        roots=roots,
        component_node_distances=component_node_distances,
    )
    return flows


def _prepare_areas(
    raw: gpd.GeoDataFrame,
    *,
    network_aoi: str,
    projected_crs: Any,
) -> gpd.GeoDataFrame:
    """Normalize and clip area polygons before projecting to the working CRS."""
    areas = _normalize_columns(raw)
    if areas.empty:
        raise RiverProviderNotApplicableError(
            "no_nhdarea_in_network_aoi",
            "Local NHDArea data contains no usable areas for the network AOI",
        )
    areas = _clip_to_aoi(areas, network_aoi)
    areas = areas.explode(index_parts=False, ignore_index=True)
    areas = areas.loc[areas.geometry.geom_type.isin(["Polygon", "MultiPolygon"])].copy()
    if areas.empty:
        raise RiverProviderNotApplicableError(
            "no_usable_nhdarea_geometry",
            "Local NHDArea data contains no usable polygon geometry",
        )
    return areas.to_crs(projected_crs)


def nhd_network_layers(
    *,
    raw_flowlines: gpd.GeoDataFrame,
    raw_areas: gpd.GeoDataFrame,
    network_aoi: str,
    snap_m: float,
) -> list[tuple[str, gpd.GeoDataFrame]]:
    """Build three named GeoDataFrames for the prepared River GeoPackage.

    ``graph_edges`` includes both modeled and topology-only reaches.
    ``nhdarea_aoi`` retains all clipped polygon types; ``nhdarea_clip`` is
    the Stream/River subset used to determine channel support. All three
    layers use the same projected CRS. ``network_aoi`` is geographic WESN
    bounds; ``snap_m`` is used only for missing source endpoint IDs.
    """
    if raw_flowlines.crs is None or raw_areas.crs is None:
        raise ValueError("NHD flowlines and areas must both declare a CRS")
    if not math.isfinite(snap_m) or snap_m <= 0:
        raise ValueError("NHD network snap distance must be positive and finite")
    projected_crs = _projected_crs_for(network_aoi)
    areas_aoi = _prepare_areas(
        raw_areas, network_aoi=network_aoi, projected_crs=projected_crs
    )
    # _prepare_areas already normalized the columns and removed empty geometry.
    if "ftype" not in areas_aoi.columns:
        raise RuntimeError("Local NHDArea data is missing the ftype field")
    ftypes = pd.to_numeric(areas_aoi["ftype"], errors="coerce")
    stream_river_areas = areas_aoi.loc[ftypes.isin(DEFAULT_AREA_FTYPES)].copy()
    # ``_prepare_areas`` has already clipped these polygons to ``network_aoi``
    # before reprojecting them. Re-clipping the projected polygons against a
    # separately transformed AOI can shave tiny boundary slivers and make a
    # supported flowline appear unsupported after the network is written and
    # read. Keep the geometry used for channel support so canonical selection
    # sees the same polygon evidence.
    if stream_river_areas.empty:
        raise RiverProviderNotApplicableError(
            "no_stream_river_nhdarea_in_network_aoi",
            "Local NHDArea data contains no Stream/River polygons (FType 460) for the network AOI",
        )
    graph_edges = _prepare_flowlines(
        raw_flowlines,
        network_aoi=network_aoi,
        snap_m=snap_m,
        stream_river_areas=stream_river_areas,
        projected_crs=projected_crs,
    )
    modeled_edges = graph_edges.loc[
        graph_edges[NHD_AREA_SUPPORTED_COLUMN].fillna(False).astype(bool)
    ].copy()
    if _clip_to_aoi(modeled_edges, network_aoi).empty:
        raise RiverProviderNotApplicableError(
            "no_river_flowlines_in_network_aoi",
            "No NHDArea-supported river flowlines intersect the network AOI",
        )

    # The support flag was computed against these exact polygons before
    # topology annotation, which does not change geometries. Canonical
    # selection validates the supported edges again after reading the file.
    return [
        ("graph_edges", graph_edges),
        ("nhdarea_aoi", areas_aoi),
        ("nhdarea_clip", stream_river_areas),
    ]
