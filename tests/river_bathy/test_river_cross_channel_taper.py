import numpy as np

from globato.bathy.science.river.science.surface_interpolation import (
    _channel_shape_surface,
)


def test_cross_channel_depth_taper_preserves_lateral_confidence():
    # A nine-cell channel has a fixed midpoint fraction of 0.4 at row 3.
    corridor = np.zeros((11, 31), dtype=bool)
    corridor[1:10, :] = True
    d = np.broadcast_to(np.abs(np.arange(11) - 5)[:, None], corridor.shape)
    bed = np.full(corridor.shape, -8, dtype=np.float32)
    wse = np.zeros_like(bed)
    surface, _, confidence = _channel_shape_surface(
        corridor=corridor,
        bed_centerline=bed,
        wse_centerline=wse,
        distance_to_centerline=d.astype(np.float32),
        centerline_mask=(d == 0) & corridor,
        pixel_size_x_m=1.0,
        pixel_size_y_m=1.0,
        processing_mode="test",
    )

    # At column 15, bank distance is 3 cells and axis distance is 2.
    f = np.float32(2 / 5)
    f3 = f**3
    expected_bed = -8 + 8 * f3 * f3 * (3 - 2 * f3)
    expected_confidence = 1 - f * f * (3 - 2 * f)
    np.testing.assert_allclose(surface[3, 15], expected_bed, atol=1e-6)
    np.testing.assert_allclose(confidence[3, 15], expected_confidence, atol=1e-6)
    assert surface[5, 15] == -8
    assert confidence[5, 15] == 1
    assert surface[0, 15] == -9999
