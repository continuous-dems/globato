"""Additional regressions for stack_combine FusionState validation."""

from types import SimpleNamespace

import numpy as np
import pytest
import rasterio
from fetchez.spatial import Region
from rasterio.transform import from_origin

from globato.qc.hooks.stack_qc import StackQC
from globato.elevation.hooks.provenance.fusion_provenance import FusionProvenance
from globato.elevation.hooks.fusion.stack_combine import StackCombine
from globato.elevation.fusion import FusionGrid
from globato.elevation.fusion.schema import (
    FUSION_BANDS,
    FUSION_STATE_VERSION,
)


def _write(path, *, cache_hash=None, version=None, shifted=False, count=1):
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=2,
        height=2,
        count=len(FUSION_BANDS),
        dtype="float64",
        crs="EPSG:4326",
        transform=from_origin(0.5 if shifted else 0, 2, 1, 1),
    ) as dst:
        data = np.zeros((len(FUSION_BANDS), 2, 2), dtype="float64")
        data[FUSION_BANDS.index("count")] = count
        data[FUSION_BANDS.index("weight_sum")] = count > 0
        dst.write(data)
        for idx, name in enumerate(FUSION_BANDS, 1):
            dst.set_band_description(idx, name)
        tags = {
            "GLOBATO_DATATYPE": "FUSION_STATE",
            "GLOBATO_FUSION_VERSION": str(
                FUSION_STATE_VERSION if version is None else version
            ),
        }
        if cache_hash is not None:
            tags["GLOBATO_SIDESTACK_HASH"] = cache_hash
        dst.update_tags(**tags)


def _accumulator():
    return SimpleNamespace(
        grid=FusionGrid(
            width=2,
            height=2,
            transform=from_origin(0, 2, 1, 1),
            crs="EPSG:4326",
        )
    )


def test_new_cache_hash_does_not_affect_assembly_validation(tmp_path):
    path = tmp_path / "test_sidestack.tif"
    _write(path, cache_hash="new-fetchez-dataset-id-digest")
    with rasterio.open(path) as src:
        StackCombine._validate_source(src, str(path), _accumulator())


def test_qc_fusion_artifact_can_lack_original_cache_hash(tmp_path):
    path = tmp_path / "qc.tif"
    _write(path)
    with rasterio.open(path) as src:
        StackCombine._validate_source(src, str(path), _accumulator())


@pytest.mark.parametrize(
    "variant, expected",
    [
        ("version", "FusionState version"),
        ("grid", "Invalid FusionState"),
    ],
)
def test_scientific_incompatibility_still_rejected(tmp_path, variant, expected):
    path = tmp_path / "invalid.tif"
    _write(
        path,
        version=FUSION_STATE_VERSION + 1 if variant == "version" else None,
        shifted=variant == "grid",
    )
    with rasterio.open(path) as src:
        with pytest.raises(ValueError, match=expected):
            StackCombine._validate_source(src, str(path), _accumulator())


@pytest.mark.parametrize(
    "problem, expected",
    [
        ("missing", "missing 'side-stack'"),
        ("unreadable", "not recognized"),
        ("version", "FusionState version mismatch"),
        ("grid", "not on the QC grid"),
        ("positive", "claims zero points"),
        ("negative", "claims zero points"),
        ("nan", "claims zero points"),
    ],
)
def test_stack_qc_checks_declared_empty_grid(tmp_path, problem, expected):
    path = tmp_path / "raw.tif"
    if problem == "unreadable":
        path.write_text("not a raster")
    elif problem != "missing":
        _write(
            path,
            version=0 if problem == "version" else None,
            shifted=problem == "grid",
            count={"positive": 1, "negative": -1, "nan": np.nan}.get(problem, 0),
        )
        with rasterio.open(path, "r+") as dst:
            dst.update_tags(GLOBATO_POINT_COUNT="0")

    qc = StackQC(res="3600s", crs="EPSG:4326", cache_dir=tmp_path / "qc")
    module = SimpleNamespace(name="mbdb", region=Region(0, 2, 0, 2, srs="EPSG:4326"))
    entry = dict(artifacts={"side-stack": str(path)})
    with pytest.raises((ValueError, rasterio.errors.RasterioIOError), match=expected):
        qc.run([(module, entry)])
    assert "qc-side-stack" not in entry["artifacts"]


def test_stack_qc_publishes_verified_empty_grid(tmp_path):
    path = tmp_path / "empty.tif"
    _write(path, count=0)
    with rasterio.open(path, "r+") as dst:
        dst.update_tags(GLOBATO_POINT_COUNT="0")
    module = SimpleNamespace(name="mbdb", region=Region(0, 2, 0, 2, srs="EPSG:4326"))
    entry = dict(
        url="https://example.org/empty.xyz",
        artifacts={"side-stack": str(path)},
        status=0,
    )
    entries = [
        (module, entry),
        (module, {"status": "empty"}),
        (module, {"status": "skipped"}),
    ]
    combine = StackCombine(
        res="1",
        output=tmp_path / "stack.tif",
        missing="error",
        source_artifact="accepted",
    )
    provenance = FusionProvenance(source_artifact="accepted")

    # Without Stack QC's output, strict consumers refuse the side-stack.
    with pytest.raises(ValueError, match="Missing required 'accepted'"):
        combine.run(entries)
    with pytest.raises(ValueError, match="Missing 'accepted'"):
        provenance._selected(entries)

    qc = StackQC(
        res="3600s",
        crs="EPSG:4326",
        output_artifact="accepted",
        cache_dir=tmp_path / "qc",
    )
    qc.run(entries)
    # The verified empty grid is on the DEM grid, so it is published as is:
    # consumers read an ordinary (empty) FusionState and need no QC metadata.
    assert entry["artifacts"]["accepted"] == str(path.resolve())
    assert not any(key.startswith("_stack_qc") for key in entry)
    assert combine.run(entries) is entries
    with rasterio.open(entry["artifacts"]["stack_combine"]) as ds:
        assert not ds.read(1, masked=True).count()
    assert [p for _, _, p, _ in provenance._selected(entries)] == [str(path.resolve())]
    with pytest.raises(ValueError, match="Missing required 'different'"):
        combine._sources(entries, "different", "error")
    assert combine._sources(entries, "different", "skip") == []

    # A published output still goes through full input/grid validation.
    entry["artifacts"]["accepted"] = str(tmp_path / "shifted.tif")
    _write(entry["artifacts"]["accepted"], shifted=True)
    with pytest.raises(ValueError, match="Incompatible FusionState"):
        combine.run(entries)
