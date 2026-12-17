"""Check the synthetic four-burst example against its known ramp."""

from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin


def test_burst_overlap_and_motion(tmp_path, monkeypatch):
    """Check the acquisition dates, spatial overlap and stable phase reference."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks import simulate_bursts as demo
    from benchmarks.parallel_bursts import select

    monkeypatch.setattr(demo, "DATES", 2)
    paths = select(demo.simulate(tmp_path), count=2, start=0, stitch=True)
    assert len(paths) == 4
    a, b, c, _ = paths.values()
    assert [Path(f).stem[-8:] for f in a] == ["20240101", "20240113"]
    with rasterio.open(a[0]) as left, rasterio.open(b[0]) as right:
        before = left.read(1)
        assert left.bounds.right - right.bounds.left == 12 * 30
        np.testing.assert_array_equal(before[:, -72:], right.read(1)[:, :72])
    with rasterio.open(c[0]) as south:
        np.testing.assert_array_equal(before[-36:], south.read(1)[:36])
    with rasterio.open(a[1]) as second:
        pixel = (37, 75)
        phase = np.angle(second.read(1)[pixel] / before[pixel])
    rate = 0.05 * (0.55 * 37.5 / 252 + 0.45 * 75.5 / 504)
    expected = 4 * np.pi * rate * 12 / 365.25 / 0.05546576
    assert phase == pytest.approx(expected, abs=1e-6)


def test_check_displacement(tmp_path, monkeypatch):
    """Check dimensions, units, validity and RMS errors independently."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks import simulate_bursts as demo

    monkeypatch.setattr(demo, "DATES", 2)
    y, x = np.indices((84, 84))
    rate = 0.05 * (0.55 * (y - 12) + 0.45 * (x - 12)) / 84
    shift = tmp_path / "20240101_20240113.tif"
    for path, unit, data in [
        (tmp_path / "velocity.tif", "meters / year", rate - 0.00025),
        (shift, "meters", rate * 12 / 365.25 + 0.0005),
    ]:
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            dtype="float32",
            count=1,
            height=84,
            width=84,
            crs=32611,
            transform=from_origin(480000, 3801000, 30, 30),
            nodata=np.nan,
        ) as dst:
            dst.set_band_unit(1, unit)
            dst.write(data, 1)
    result = demo.check(tmp_path)
    assert result["velocity_rmse_mm_year"] == pytest.approx(0.25)
    assert result["max_date_rmse_mm"] == pytest.approx(0.5)
    with rasterio.open(shift, "r+") as dst:
        data[40, 40] = np.nan
        dst.write(data, 1)
    with pytest.raises(ValueError, match="Missing interior"):
        demo.check(tmp_path)
    shift.unlink()
    with pytest.raises(ValueError, match="Incomplete displacement"):
        demo.check(tmp_path)
