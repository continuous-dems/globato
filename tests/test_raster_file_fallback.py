"""Exercise the native file-stage raster filter on a tiny local raster."""

from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.shutil import copy as copy_raster
from rasterio.transform import from_origin

from fetchez.core import HookExecutionError
from fetchez.recipe import Recipe, RecipeContext


TRANSFORM = from_origin(-71, 43, 1, 1)


def _write_source(path, dtype):
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=2,
        height=2,
        count=1,
        dtype=dtype,
        crs="EPSG:4326",
        transform=TRANSFORM,
        nodata=-9999,
    ) as dst:
        dst.write(np.array([[1, 1], [3, 4]], dtype=dtype), 1)
        dst.set_band_description(1, "Elevation")


def _filter_raster(raster, directory, **kwargs):
    hook = {
        "name": "raster_flats",
        "args": {"stage": "file", "size_threshold": 1, **kwargs},
    }
    module = {"module": "local_fs", "args": {"path": str(raster)}, "hooks": [hook]}
    recipe = Recipe.from_dict({"modules": [module]})
    [(_, entry)] = recipe.compile(
        RecipeContext(outdir=directory, tile_dir=directory)
    ).execute()
    return Path(entry["dst_fn"])


@pytest.mark.parametrize(
    ("driver", "dtype"), [("GTiff", "float32"), ("VRT", "float32"), ("VRT", "int16")]
)
def test_file_stage_flats_writes_geotiff(tmp_path, monkeypatch, driver, dtype):
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "source.tif"
    _write_source(source, dtype)
    raster = source
    if driver == "VRT":
        raster = tmp_path / "mosaic.vrt"
        copy_raster(source, raster, driver="VRT")
    original = {path: path.read_bytes() for path in (source, raster)}

    output = _filter_raster(raster, tmp_path)

    assert output != raster
    assert output.suffix == ".tif"
    with rasterio.open(output) as result:
        assert result.driver == "GTiff"
        assert (result.width, result.height, result.count) == (2, 2, 1)
        assert result.crs.to_epsg() == 4326
        assert result.transform == TRANSFORM
        assert result.nodata == -9999
        assert result.dtypes == (dtype,)
        assert result.descriptions == ("Elevation",)
        np.testing.assert_array_equal(result.read(1), [[-9999, -9999], [3, 4]])
    assert {path: path.read_bytes() for path in original} == original


@pytest.mark.parametrize("output_name", ["source.tif", "mosaic.vrt"])
def test_file_stage_vrt_rejects_output_that_would_overwrite_input(
    tmp_path, monkeypatch, output_name
):
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "source.tif"
    _write_source(source, "float32")
    vrt = tmp_path / "mosaic.vrt"
    copy_raster(source, vrt, driver="VRT")
    original = source.read_bytes(), vrt.read_bytes()

    with pytest.raises(
        HookExecutionError, match="output must be separate from its inputs"
    ):
        _filter_raster(vrt, tmp_path, output=str(tmp_path / output_name))

    assert (source.read_bytes(), vrt.read_bytes()) == original
