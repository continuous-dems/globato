from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from globato.hooks.rasters.binary_cudem import BinaryCudemStepDown


FINE_RES = 1 / 3600
COARSE_RES = 3 / 3600
NDV = -9999.0


def _write_multistack(path, weights):
    """Create a synthetic seven-band MultiStack."""

    weights = np.asarray(weights, dtype=np.float32)
    height, width = weights.shape

    transform = from_origin(-120.0, 35.0, FINE_RES, FINE_RES)

    rows, cols = np.indices(weights.shape)

    xs = transform.c + (cols + 0.5) * transform.a
    ys = transform.f + (rows + 0.5) * transform.e

    data = np.zeros((7, height, width), dtype=np.float32)

    data[0] = -100.0  # Elevation
    data[1] = 1.0  # Count
    data[2] = weights  # Weight
    data[3] = 0.1  # Uncertainty
    data[4] = 0.0  # Auxiliary uncertainty/statistic
    data[5] = xs  # X coordinate
    data[6] = ys  # Y coordinate

    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=width,
        height=height,
        count=7,
        dtype="float32",
        crs="EPSG:4326",
        transform=transform,
        nodata=NDV,
    ) as dst:
        dst.write(data)

    return path


@pytest.fixture
def binary_cudem(tmp_path):
    hook = BinaryCudemStepDown(
        steps=3,
        resolutions="1s/3s/9s/27s",
        weights="1.0/0.5/0.25",
        inland_decay_dist=0,
    )

    workdir = tmp_path / "work"
    workdir.mkdir()

    hook.local_tmp = str(workdir)

    return hook


def _output_path(result):
    """Use the actual sink artifact, which may include a region suffix."""
    assert result, "Decimation returned no artifacts"
    assert len(result) == 1, f"Expected one MultiStack artifact, got {result!r}"
    path = Path(result[0])
    assert path.is_file(), f"Returned MultiStack does not exist: {path}"
    return path


def _decimate(binary_cudem, src_path, dst_path):
    binary_cudem._setup_steps(str(src_path))
    result = binary_cudem._decimate_raster(
        str(src_path), str(dst_path), target_res=COARSE_RES
    )
    return _output_path(result)


def _read_coarse_stack(path):
    """Check grid geometry and coverage before testing weight values."""
    with rasterio.open(path) as src:
        assert (src.height, src.width) == (4, 4)
        assert src.count >= 3
        np.testing.assert_allclose(
            src.res, (COARSE_RES, COARSE_RES), rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(
            tuple(src.bounds),
            (-120.0, 35.0 - 12 * FINE_RES, -120.0 + 12 * FINE_RES, 35.0),
            rtol=0,
            atol=1e-9,
        )
        z = src.read(1, masked=True)
        w = src.read(3, masked=True)
        assert not np.ma.getmaskarray(z).any(), "Coarse elevation grid has gaps"
        assert not np.ma.getmaskarray(w).any(), "Coarse weight grid has gaps"
        np.testing.assert_allclose(z.data, -100.0, rtol=0, atol=1e-5)
        return w.data


@pytest.mark.parametrize("weight", [0.25, 0.5, 1.0])
def test_decimation_preserves_uniform_weight(tmp_path, binary_cudem, weight):
    """Decimation must not normalize source weights to 1."""
    src_path = _write_multistack(
        tmp_path / "input_stack.tif", np.full((12, 12), weight)
    )
    dst_path = _decimate(binary_cudem, src_path, tmp_path / "coarse_stack.tif")
    np.testing.assert_allclose(
        _read_coarse_stack(dst_path),
        weight,
        rtol=0,
        atol=1e-6,
        err_msg=f"Decimation failed to preserve source weight {weight}",
    )


def test_decimation_preserves_spatial_weights(tmp_path, binary_cudem):
    """Different aligned weight regions survive decimation."""
    quadrants = np.array([[0.25, 0.5], [0.5, 1.0]], dtype=np.float32)
    weights = np.repeat(np.repeat(quadrants, 6, axis=0), 6, axis=1)
    expected = np.repeat(np.repeat(quadrants, 2, axis=0), 2, axis=1)
    src_path = _write_multistack(tmp_path / "input_stack.tif", weights)
    dst_path = _decimate(binary_cudem, src_path, tmp_path / "coarse_stack.tif")
    np.testing.assert_allclose(
        _read_coarse_stack(dst_path),
        expected,
        rtol=0,
        atol=1e-6,
    )


def test_multistack_roundtrip(tmp_path):
    import fetchez
    from fetchez.spatial import Region

    src_path = tmp_path / "input_stack.tif"
    dst_path = tmp_path / "coarse_stack.tif"

    _write_multistack(
        src_path,
        np.full((12, 12), 0.25),
    )

    with rasterio.open(src_path) as src:
        bounds = src.bounds
        region = Region(
            bounds.left,
            bounds.right,
            bounds.bottom,
            bounds.top,
        )
        region.srs = src.crs.to_string()

    result = fetchez.get(
        "file",
        path=str(src_path),
        outdir=str(tmp_path),
        region=region,
        region_srs="EPSG:4326",
        use_cache=False,
        hooks=[
            "set_datatype:data_type=multi-stack",
            "stream-init",
            {
                "name": "multi_stack",
                "args": {
                    "res": COARSE_RES,
                    "output": str(dst_path),
                    "crs": "EPSG:4326",
                    "mode": "mixed",
                    "weight_threshold": "1.0/0.5/0.25/0.0",
                    "overwrite": True,
                },
            },
            "focus_sink:target=multi_stack",
        ],
    )

    dst_path = _output_path(result)
    np.testing.assert_allclose(
        _read_coarse_stack(dst_path),
        0.25,
        rtol=0,
        atol=1e-6,
    )
