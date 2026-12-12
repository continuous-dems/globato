# tests/test_utils.py

import os
import rasterio
import numpy as np
from fetchez.spatial import Region
from globato.utils import resolve_barrier


def test_resolve_barrier_empty_geojson_yields_blank_raster(tmp_path):
    """Prove that an empty GeoJSON safely rasterizes to a zero-filled mask."""
    # Create a valid but empty GeoJSON
    empty_geojson = tmp_path / "empty_mask.geojson"
    empty_geojson.write_text('{"type": "FeatureCollection", "features": []}')

    # Define a dummy region to provide rasterization bounds
    region = Region(-124.5, -124.25, 41.5, 41.75, srs="EPSG:4326")

    # Resolve the barrier into a raster
    raster_path = resolve_barrier(
        barrier_str=str(empty_geojson),
        region=region,
        outdir=str(tmp_path),
        res="1s",
        output_type="raster",
        target_crs="EPSG:4326",
    )

    # Verify the raster was successfully created
    assert raster_path is not None
    assert os.path.exists(raster_path)

    # Read the output raster and ensure it contains absolutely no land (1s)
    with rasterio.open(raster_path) as src:
        data = src.read(1)
        assert np.max(data) == 0
        assert np.all(data == 0)


def _collect(gen, timeout=60):
    """All lines from a yield_cmd generator; fail instead of hanging."""
    import threading

    out = []
    thread = threading.Thread(target=lambda: out.extend(gen), daemon=True)
    thread.start()
    thread.join(timeout)
    assert not thread.is_alive(), "yield_cmd did not finish (deadlock)"
    return out


def test_yield_cmd_reads_large_output_without_stderr():
    """A command writing far more than a pipe buffer to stdout, and nothing to
    stderr, used to deadlock (as mblist did on real multibeam files)."""
    import sys

    from globato.utils import yield_cmd

    cmd = f'"{sys.executable}" -c "for i in range(200000): print(i)"'
    lines = _collect(yield_cmd(cmd))
    assert len(lines) == 200000
    assert lines[0] == "0\n" and lines[-1] == "199999\n"


def test_yield_cmd_with_heavy_stderr_and_piped_input():
    import sys

    from globato.utils import yield_cmd

    script = (
        "import sys\n"
        "for line in sys.stdin:\n"
        "    sys.stderr.write('x' * 200 + '\\n')\n"
        "    sys.stdout.write(line)\n"
    )
    cmd = f'"{sys.executable}" -c "{script}"'

    def data_fun(port):
        for i in range(50000):
            port.write(f"{i}\n".encode())

    lines = _collect(yield_cmd(cmd, data_fun=data_fun))
    assert len(lines) == 50000 and lines[-1] == "49999\n"
