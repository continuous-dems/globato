"""Reconcile the selected NHD main stem with connected, observed water."""

import logging
from dataclasses import replace

import geopandas as gpd
import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.features import geometry_window, rasterize, shapes
from rasterio.windows import Window, subdivide
from scipy.ndimage import distance_transform_edt
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from shapely import (
    LineString,
    Point,
    box,
    force_2d,
    get_coordinates,
    get_parts,
    line_interpolate_point,
    union_all,
)
from shapely.affinity import affine_transform
from shapely.geometry import shape
from shapely.ops import substring, transform

from ..artifact_validation import (
    RIVER_CANONICAL_FLOW_LAYER,
    RIVER_CANONICAL_POLYGON_LAYER,
    validate_river_canonical_network_gpkg,
)
from ..estuary import _select_outlet_mainstem
from ..nhdarea_association import ZONE_COLUMN, associate_flows_to_nhdarea
from .canonical_domain import (
    CANONICAL_NHDAREA_CONTEXT_LAYER,
    _canonical_system_id,
)
from .river_network import station_network

log = logging.getLogger(__name__)

# Metres in the projected network. See the River guide for scope and rationale.
_RADIUS = 120.0
_MAX_GAP = 800.0
_TIE_LIMIT = 150.0
_JOIN_LENGTH = 40.0
# Independent memory budgets for raster reads and sparse path searches.
_TILE = 2048
_MAX_WINDOW = 500_000


class _WaterGrid:
    """Read connected water only around the profile, preserving native pixels."""

    def __init__(self, ds, crs, line):
        self.ds = ds
        self.project = Transformer.from_crs(ds.crs, crs, always_xy=True).transform
        self.inverse = Transformer.from_crs(crs, ds.crs, always_xy=True).transform
        self.bounds = transform(self.inverse, line.buffer(2 * _RADIUS))
        self.window = geometry_window(ds, [self.bounds])
        self.grid = ds.window_transform(self.window)
        self.shape = (int(self.window.height), int(self.window.width))
        xy = rasterio.transform.xy(self.grid, [0, 1, 0], [0, 0, 1])
        p = np.column_stack(self.project(*xy))
        self.spacing = np.linalg.norm(p[1:] - p[0], axis=1)

    def read(self, win):
        data = self.ds.read(1, window=win, masked=True).filled(0) == 1
        if data.any():
            data &= rasterize(
                [self.bounds],
                out_shape=data.shape,
                transform=self.ds.window_transform(win),
            ).astype(bool)
        return data

    def samples(self, xy):
        # Rasterio 1.4.1 returns floored pixel indices as floats.
        rows, cols = rasterio.transform.rowcol(self.grid, *self.inverse(*xy.T))
        rc = np.column_stack((rows, cols)).astype(np.intp, copy=False)
        inside = ((rc >= 0) & (rc < self.shape)).all(axis=1)
        hit = np.zeros(len(rc), bool)
        # Group by tile, so a long diagonal reach never needs its full bounding box.
        indices = np.flatnonzero(inside)
        tile_rows, tile_cols = (rc[indices] // _TILE).T
        keys = tile_rows * (1 + self.shape[1] // _TILE) + tile_cols
        order = np.argsort(keys)
        for use in np.split(indices[order], np.flatnonzero(np.diff(keys[order])) + 1):
            if not len(use):
                continue
            r, c = rc[use].T
            win = Window.from_slices((r.min(), r.max() + 1), (c.min(), c.max() + 1))
            hit[use] = self.read(self.absolute(win))[r - r.min(), c - c.min()]
        return rc, inside, hit

    def absolute(self, win):
        return Window(
            win.col_off + self.window.col_off,
            win.row_off + self.window.row_off,
            win.width,
            win.height,
        )

    def pieces(self, line):
        """Join wet fragments in integer pixel space before projecting tile seams."""
        ribbon = transform(self.inverse, line.buffer(_RADIUS, cap_style="flat"))
        fragments = []
        for win in subdivide(self.window, _TILE, _TILE):
            if not ribbon.intersects(box(*self.ds.window_bounds(win))):
                continue
            wet = self.read(win)
            if not wet.any():
                continue
            wet &= rasterize(
                [ribbon], out_shape=wet.shape, transform=self.ds.window_transform(win)
            ).astype(bool)
            offset = rasterio.Affine.translation(win.col_off, win.row_off)
            fragments.extend(
                shape(g).buffer(0)
                for g, _ in shapes(wet.astype("uint8"), mask=wet, transform=offset)
            )
        for piece in get_parts(union_all(fragments)):
            if piece.area:
                native = affine_transform(
                    piece.simplify(0), self.ds.transform.to_shapely()
                )
                yield transform(self.project, native).buffer(0)


def _wet_path(mask, start, end, spacing):
    """Four-connected shortest path with a preference for bank clearance."""
    r, c = np.nonzero(mask)
    ids = np.full(mask.shape, -1, np.int32)
    ids[r, c] = np.arange(len(r))
    src, dst = ids[start], ids[end]
    if src < 0 or dst < 0 or src == dst:
        return None
    clearance = distance_transform_edt(np.pad(mask, 1), sampling=spacing)[r + 1, c + 1]
    # Finite bank penalty. A cell with 10 m clearance costs twice the open-water limit.
    cost = 1 + 12 / (clearance + 2)
    edges = []
    for a, b in [(ids[:-1], ids[1:]), (ids[:, :-1], ids[:, 1:])]:
        use = (a >= 0) & (b >= 0)
        edges.append(np.stack((a[use], b[use])))
    i, j = np.hstack(edges)
    length = np.where(r[i] == r[j], spacing[1], spacing[0])
    graph = coo_matrix(
        (length * (cost[i] + cost[j]) / 2, (i, j)), shape=(len(r), len(r))
    ).tocsr()
    distances, parent = dijkstra(
        graph, directed=False, indices=src, return_predecessors=True
    )
    if not np.isfinite(distances[dst]):
        return None
    path = [dst]
    while path[-1] != src:
        path.append(parent[path[-1]])
    # Suppress a stair step only when both routes around the corner are wet.
    cells = []
    for i in reversed(path):
        y, x = r[i], c[i]
        if len(cells) > 1:
            a, b = cells[-2]
            if abs(a - y) == abs(b - x) == 1 and mask[y, b] and mask[a, x]:
                cells.pop()
        cells.append((y, x))
    return np.asarray(cells)


def _route(line, water):
    """Replace only local, wet-bracketed dry spans. Record edits in original station coordinates."""
    spacing = water.spacing
    s = np.arange(0, line.length, min(5, min(spacing) / 2))
    xy = get_coordinates(line_interpolate_point(line, s))
    rc, inside, hit = water.samples(xy)
    wet = np.flatnonzero(hit)
    limit = len(s) - 1
    edits = []
    result = line
    # Work backwards so each untouched prefix retains its original stations.
    for g in np.flatnonzero(np.diff(wet) > 1)[::-1]:
        a, b = wet[g : g + 2]
        if not 2 * max(spacing) <= s[b] - s[a] <= _MAX_GAP or not inside[a:b].all():
            continue
        i, j = a, b
        while i > 1 and hit[i - 1] and s[a] - s[i] < _JOIN_LENGTH:
            i -= 1
        while j + 1 < limit and hit[j + 1] and s[j] - s[b] < _JOIN_LENGTH:
            j += 1
        if i == 0 or j >= limit:
            continue
        pad = np.ceil(2 * _RADIUS / spacing).astype(int)
        lo = np.maximum(rc[i : j + 1].min(axis=0) - pad, 0)
        hi = np.minimum(rc[i : j + 1].max(axis=0) + pad + 1, water.shape)
        cells = np.prod(hi - lo)
        if cells > _MAX_WINDOW:
            log.warning(
                "River route skipped at %.1f m along section: %d cells exceed search budget %d",
                s[a],
                cells,
                _MAX_WINDOW,
            )
            continue
        window = water.read(water.absolute(Window.from_slices(*zip(lo, hi))))
        path = _wet_path(window, tuple(rc[i] - lo), tuple(rc[j] - lo), spacing)
        if path is None or len(path) < 3:
            continue
        y, x = (path + lo).T
        points = np.column_stack(
            water.project(*rasterio.transform.xy(water.grid, y, x))
        )
        points[0], points[-1] = xy[i], xy[j]
        segment = LineString(points)
        if not 0.65 * (s[j] - s[i]) <= segment.length <= 1.5 * (s[j] - s[i]):
            continue
        prefix = substring(result, 0, s[i])
        suffix = substring(result, s[j], result.length)
        proposed = LineString(
            [*list(prefix.coords)[:-1], *points, *list(suffix.coords)[1:]]
        )
        if proposed.is_simple:
            result = proposed
            edits.append((s[i], s[j], segment.length))
            limit = i
    return result, edits


def _move_reaches(flows, ids, line, edits, water):
    """Split a routed profile at the original fractional positions of its nodes."""
    cuts = np.r_[0.0, np.cumsum(flows.loc[ids].geometry.length)]
    mapped = cuts.copy()
    moved = np.zeros(len(cuts), bool)
    edited = np.zeros(len(ids), bool)
    for a, b, length in edits:
        mapped += np.clip((cuts - a) / (b - a), 0, 1) * (length - (b - a))
        moved |= (cuts > a) & (cuts < b)
        edited |= (cuts[:-1] < b) & (cuts[1:] > a)
    mapped[-1] = line.length
    changes = {}
    for k in np.flatnonzero(edited):
        i = ids[k]
        coords = list(substring(line, mapped[k], mapped[k + 1]).coords)
        if not moved[k]:
            coords[0] = flows.geometry[i].coords[0]
        if not moved[k + 1]:
            coords[-1] = flows.geometry[i].coords[-1]
        changes[i] = LineString(coords)
    for k in np.flatnonzero(moved):
        node = flows.at[ids[k], "from_node"]
        old = flows.geometry[ids[k]].coords[0]
        new = changes[ids[k]].coords[0]
        sides = flows[(flows.from_node == node) | (flows.to_node == node)].drop(
            [ids[k - 1], ids[k]]
        )
        if sides.empty:
            continue
        if len(sides) != 1 or Point(old).distance(Point(new)) > _TIE_LIMIT:
            return {}
        i = sides.index[0]
        if i in changes or flows.at[i, "downstream_node_id"] != node:
            return {}
        pts = list(flows.geometry[i].coords)
        end = flows.at[i, "to_node"] == node
        if pts[-1 if end else 0] != old:
            return {}
        # A tributary may approach from land but must stay wet after entry.
        tie = LineString([old, new])
        samples = np.linspace(
            0, tie.length, 2 + int(2 * tie.length / min(water.spacing))
        )
        xy = get_coordinates(line_interpolate_point(tie, samples))
        _, inside, wet = water.samples(xy)
        if not inside.all() or not wet[-1] or (wet[:-1] & ~wet[1:]).any():
            return {}
        changes[i] = LineString([*pts, new] if end else [new, *pts])
    # Only actual shared nodes may intersect. No shortcuts into another branch.
    proposed = flows.geometry.copy()
    for i, g in changes.items():
        if not g.is_simple or g.length <= 0:
            return {}
        proposed.at[i] = g
    tree = proposed.sindex
    for i, g in changes.items():
        ends = {
            flows.at[i, "from_node"]: g.coords[0],
            flows.at[i, "to_node"]: g.coords[-1],
        }
        for pos in tree.query(g, predicate="intersects"):
            j = proposed.index[pos]
            if i == j:
                continue
            other = proposed.at[j]
            intersection = g.intersection(other)
            if not any(
                ends.get(n) == p and intersection.equals(Point(p))
                for n, p in [
                    (flows.at[j, "from_node"], other.coords[0]),
                    (flows.at[j, "to_node"], other.coords[-1]),
                ]
            ):
                return {}
    return changes


def _refine_profile(flows, polygons, ds):
    """Follow the outlet profile, extending only its contiguous downstream tail."""
    profile = _select_outlet_mainstem(flows).sort_values(
        "distance_to_outlet_from_m", ascending=False
    )
    if not profile.nhdarea_supported.any():
        return False
    assoc = associate_flows_to_nhdarea(profile, polygons)
    zones = assoc.flows[ZONE_COLUMN].copy()
    supported = profile.nhdarea_supported.astype(bool)
    zones[~supported] = 0
    last = np.flatnonzero(supported)[-1]
    zones.iloc[last + 1 :] = zones.iloc[last]
    parts = assoc.polygon_parts.set_index(ZONE_COLUMN)
    changed = False
    # Never join unrelated branches or continue through an internal ownership gap.
    breaks = (zones != zones.shift()) | (profile.from_node != profile.to_node.shift())
    for _, group in profile.groupby(breaks.cumsum()):
        ids = group.index.tolist()
        zone = zones.loc[ids[0]]
        if (
            not zone
            or not group.nhdarea_supported.iloc[0]
            or not (
                group.network_direction_valid
                & (group.from_node == group.upstream_node_id)
            ).all()
        ):
            continue
        lines = list(group.geometry)
        if any(a.coords[-1] != b.coords[0] for a, b in zip(lines, lines[1:])):
            continue
        coords = [lines[0].coords[0]]
        for reach in lines:
            coords.extend(list(reach.coords)[1:])
        line = LineString(coords)
        if line.is_simple:
            changed |= _refine_section(
                flows, ids, line, parts.geometry.loc[zone], polygons, ds
            )
    return changed


def _refine_section(flows, ids, line, part, polygons, ds):
    owners = polygons.sindex.query(part.representative_point(), predicate="covered_by")
    if len(owners) != 1:
        return False
    owner = polygons.index[owners[0]]
    try:
        water = _WaterGrid(ds, flows.crs, line)
    except rasterio.errors.WindowError:
        return False
    routed, edits = _route(line, water)
    changes = _move_reaches(flows, ids, routed, edits, water) if edits else {}
    if not changes:
        routed = line
    additions = []
    for wet in water.pieces(routed):
        if not wet.intersects(part):
            continue
        others = polygons.iloc[polygons.sindex.query(wet, predicate="intersects")].drop(
            owner, errors="ignore"
        )
        if not others.empty:
            wet = wet.difference(others.geometry.union_all())
        for piece in get_parts(wet):
            if (
                piece.intersection(part).area > 0
                and piece.intersects(routed)
                and not part.covers(piece)
            ):
                additions.append(piece)
    area = polygons.geometry[owner]
    if additions:
        area = union_all([area, *additions])
    if any(
        not area.relate_pattern(g, "1********") for i, g in changes.items() if i in ids
    ):
        return False
    for i, g in changes.items():
        flows.at[i, "geometry"] = g
    if additions:
        polygons.at[owner, "geometry"] = area
    promoted = False
    for i in ids:
        if not flows.at[i, "nhdarea_supported"]:
            if not area.relate_pattern(flows.geometry[i], "1********"):
                break
            flows.at[i, "nhdarea_supported"] = True
            promoted = True
    return bool(changes or additions or promoted)


def refine_domain(domain, water_path, output):
    """Keep the cached NHD network immutable. Derive a run-local wet channel."""
    source = domain.canonical.canonical_network_gpkg
    flows = gpd.read_file(source, layer=RIVER_CANONICAL_FLOW_LAYER)
    polygons = gpd.read_file(source, layer=RIVER_CANONICAL_POLYGON_LAYER)
    flows.geometry = force_2d(flows.geometry)
    with rasterio.open(water_path) as ds:
        if not _refine_profile(flows, polygons, ds):
            return domain
    # A changed channel must retain the original network topology.
    flows["length_m"] = flows.geometry.length
    flows["length_km"] = flows.length_m / 1000
    stable = [
        "edge_id",
        "upstream_node_id",
        "downstream_node_id",
        "profile_group_id",
        "root_node",
    ]
    before = flows[stable].copy()
    flows = station_network(flows)
    if not (before == flows[stable]).all().all():
        log.warning(
            "River retained the original network because refinement changed topology"
        )
        return domain
    path = output / "wet_channel.gpkg"
    flows.to_file(path, layer=RIVER_CANONICAL_FLOW_LAYER)
    polygons.to_file(path, layer=RIVER_CANONICAL_POLYGON_LAYER)
    context = gpd.read_file(source, layer=CANONICAL_NHDAREA_CONTEXT_LAYER)
    context.to_file(path, layer=CANONICAL_NHDAREA_CONTEXT_LAYER)
    validate_river_canonical_network_gpkg(path)
    identity = _canonical_system_id(flows, domain.canonical.canonical_solve_aoi)
    return replace(
        domain,
        canonical=replace(
            domain.canonical, canonical_network_gpkg=path, canonical_system_id=identity
        ),
    )
