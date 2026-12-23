import json

import geopandas as gpd
import pytest

from fetchez.spatial import Region
from globato.elevation.modules import osm_landmask as om

REGION = [0.0, 1.0, 0.0, 1.0]  # w, e, s, n


def _way(way_id, coords, tags):
    return {
        "type": "way",
        "id": way_id,
        "tags": tags,
        "geometry": [{"lon": x, "lat": y} for x, y in coords],
    }


def _ring(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]


def _osm_reply(path):
    """A lake whose outline crosses itself, plus a water relation with an inner
    ring (an island), so the island subtraction runs over the invalid lake."""
    bowtie_lake = [(0.1, 0.1), (0.3, 0.3), (0.3, 0.1), (0.1, 0.3), (0.1, 0.1)]
    relation = {
        "type": "relation",
        "id": 10,
        "tags": {"natural": "water"},
        "members": [
            {
                "type": "way",
                "ref": 2,
                "role": "outer",
                "geometry": [
                    {"lon": x, "lat": y} for x, y in _ring(0.5, 0.5, 0.9, 0.9)
                ],
            },
            {
                "type": "way",
                "ref": 3,
                "role": "inner",
                "geometry": [
                    {"lon": x, "lat": y} for x, y in _ring(0.6, 0.6, 0.7, 0.7)
                ],
            },
        ],
    }
    data = {"elements": [_way(1, bowtie_lake, {"natural": "water"}), relation]}
    path.write_text(json.dumps(data))
    return str(path)


@pytest.fixture
def module(tmp_path, monkeypatch):
    monkeypatch.setattr(
        om.OSMLandmaskModule, "_is_land_by_gmrt", lambda self, geom: True
    )

    def no_fallback(self, dst_file, region):
        raise AssertionError("fell back instead of building the mask")

    monkeypatch.setattr(om.OSMLandmaskModule, "_handle_fallback", no_fallback)
    w, e, s, n = REGION
    return om.OSMLandmaskModule(
        src_region=Region(w=w, e=e, s=s, n=n),
        outdir=str(tmp_path),
        include_lakes=True,
        output_mode="topology",
    )


def test_self_intersecting_water_polygon_is_repaired(module, tmp_path):
    out = tmp_path / "mask.geojson"
    module._polygonize(_osm_reply(tmp_path / "osm.json"), str(out), REGION)

    mask = gpd.read_file(out)
    assert mask.is_valid.all()
    lakes = mask[mask["class"] == "lake"]
    # both lobes of the bowtie survive the repair, next to the relation's lake
    assert lakes.intersects(gpd.points_from_xy([0.15, 0.25], [0.2, 0.2])[0]).any()
    assert lakes.intersects(gpd.points_from_xy([0.25], [0.2])[0]).any()


def test_temp_download_name_uses_north_edge(module, monkeypatch):
    names = []

    class FakeFetch:
        def __init__(self, url, headers=None):
            pass

        def fetch_file(self, dest, **kwargs):
            names.append(dest)
            return 1

    monkeypatch.setattr(om, "Fetch", FakeFetch)
    module._fetch_osm([0.0, 1.0, 0.25, 0.75])
    assert names[0].split("/")[-1].startswith("temp_osm_0.0_0.25_1.0_0.75")


@pytest.mark.parametrize("output_mode", ["topology", "binary"])
def test_multipolygons_with_shared_outer_way(module, tmp_path, output_mode):
    """Shared outer ways must not prevent either water polygon from closing."""
    module.output_mode = output_mode

    def member(ref, coords, role="outer"):
        return {
            "type": "way",
            "ref": ref,
            "role": role,
            "geometry": [{"lon": x, "lat": y} for x, y in coords],
        }

    shared = member(1, [(0.1, 0.2), (0.5, 0.2)])
    relations = []
    # Two overlapping tidal polygons reuse their bottom boundary.
    for ident, top in [(10, 0.7), (20, 0.9)]:
        members = [
            shared,
            member(ident + 1, [(0.5, 0.2), (0.5, top)]),
            member(ident + 2, [(0.5, top), (0.1, top)]),
            member(ident + 3, [(0.1, top), (0.1, 0.2)]),
        ]
        if ident == 10:
            members.append(member(14, _ring(0.2, 0.3, 0.3, 0.4), "inner"))
        relations.append(
            {
                "type": "relation",
                "id": ident,
                "tags": {
                    "type": "multipolygon",
                    "natural": "water",
                    "water": "river",
                    "tidal": "yes",
                },
                "members": members,
            }
        )

    raw = tmp_path / "osm.json"
    raw.write_text(json.dumps({"elements": relations}))
    out = tmp_path / "mask.geojson"
    module._polygonize(str(raw), str(out), REGION)
    mask = gpd.read_file(out)
    assert mask.is_valid.all()

    def classes_at(x, y):
        point = gpd.points_from_xy([x], [y])[0]
        return set(mask.loc[mask.covers(point), "class"])

    water = {"estuary"} if output_mode == "topology" else set()
    assert classes_at(0.4, 0.45) == water
    assert classes_at(0.4, 0.8) == water
    assert classes_at(0.25, 0.35) == {"land"}  # island
    assert classes_at(0.85, 0.55) == {"land"}


def test_strict_topology_does_not_publish_network_fallback(tmp_path, monkeypatch):
    module = om.OSMLandmaskModule(
        src_region=Region.from_list([-71.14, -70.77, 42.73, 42.86]),
        outdir=str(tmp_path),
        output_mode="topology",
        allow_fallback=False,
    )
    monkeypatch.setattr(module, "_fetch_osm", lambda region: None)
    with pytest.raises(RuntimeError, match="fallback is disabled"):
        module.run()
    assert not list(tmp_path.rglob("*.geojson"))


def test_strict_inland_topology(tmp_path, monkeypatch):
    module = om.OSMLandmaskModule(
        src_region=Region.from_list(REGION),
        outdir=str(tmp_path),
        output_mode="topology",
        allow_fallback=False,
    )
    monkeypatch.setattr(om, "gmrt_fetch_point", lambda **kwargs: "50")
    raw = tmp_path / "raw.json"
    raw.write_text(
        json.dumps(
            {
                "elements": [
                    _way(
                        1,
                        _ring(0.1, 0.4, 0.9, 0.6),
                        {"natural": "water", "water": "river"},
                    )
                ]
            }
        )
    )
    out = tmp_path / "mask.geojson"
    module._polygonize(str(raw), str(out), REGION)
    mask = gpd.read_file(out)
    assert set(mask["class"]) == {"land", "river"}
    assert not mask[mask["class"] == "river"].geometry.is_empty.any()
    monkeypatch.setattr(om, "gmrt_fetch_point", lambda **kwargs: None)
    with pytest.raises(RuntimeError, match="background could not be classified"):
        module._polygonize(str(raw), str(tmp_path / "bad.geojson"), REGION)


@pytest.mark.parametrize(
    "payload",
    [
        {"elements": [], "remark": "runtime error"},
        {"elements": [{"type": "way", "id": 1, "tags": {"water": "river"}}]},
    ],
)
def test_strict_osm_rejects_incomplete_response(tmp_path, monkeypatch, payload):
    module = om.OSMLandmaskModule(
        src_region=Region.from_list(REGION),
        outdir=str(tmp_path),
        output_mode="topology",
        allow_fallback=False,
    )
    raw = tmp_path / "raw.json"
    raw.write_text(json.dumps(payload))
    monkeypatch.setattr(om, "gmrt_fetch_point", lambda **kwargs: "50")
    monkeypatch.setattr(module, "_fetch_osm", lambda region: str(raw))
    with pytest.raises(ValueError, match="Incomplete OSM"):
        module.run()
    assert not list(tmp_path.rglob("*.geojson"))


def test_strict_topology_uses_separate_cache(tmp_path):
    args = {
        "src_region": Region.from_list(REGION),
        "outdir": str(tmp_path),
        "output_mode": "topology",
    }
    ordinary = om.OSMLandmaskModule(**args)
    strict = om.OSMLandmaskModule(**args, allow_fallback=False)
    assert ordinary._generate_cache_key() != strict._generate_cache_key()
    assert ordinary._get_filename_suffix() != strict._get_filename_suffix()


def test_strict_topology_uses_exact_extent(tmp_path, monkeypatch):
    monkeypatch.setattr(om, "gmrt_fetch_point", lambda **kwargs: "50")

    def fetch(self, region):
        path = tmp_path / "osm.json"
        path.write_text('{"elements": []}')
        return str(path)

    monkeypatch.setattr(om.OSMLandmaskModule, "_fetch_osm", fetch)
    for east in (1.0, 2.0):
        module = om.OSMLandmaskModule(
            src_region=Region.from_list([0.0, east, 0.0, 1.0]),
            outdir=str(tmp_path),
            output_mode="topology",
            allow_fallback=False,
        )
        module.run()
        assert gpd.read_file(module.results[0]["dst_fn"]).total_bounds[2] == east
