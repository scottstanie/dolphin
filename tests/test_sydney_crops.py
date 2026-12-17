"""Check the small Sentinel-1 fixture for the parallel burst demo."""

import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
import rasterio


def test_small_sydney_crops(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Preserve the 30 m looked grid, overlapping seams and complex nodata."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks import sydney_crops as bench

    assert bench.CENTERS.keys() == bench.SMALL_CENTERS.keys()
    rows, cols = bench.SMALL_SHAPE
    for burst, (x, y) in bench.SMALL_CENTERS.items():
        path = tmp_path / f"OPERA_L2_CSLC-S1_{burst}_20240108T190000Z_VV_demo.h5"
        with h5py.File(path, "w") as src:
            data = src.create_group("data")
            data["projection"] = 32756
            data["x_coordinates"] = x + 5 * (np.arange(cols + 2) - cols / 2 - 0.5)
            data["y_coordinates"] = y - 10 * (np.arange(rows + 2) - rows / 2 - 0.5)
            vv = data.create_dataset(
                "VV", (rows + 2, cols + 2), dtype="complex64", fillvalue=1 + 2j
            )
            vv[1, 1] = 0
            vv[rows, cols] = 3j
    output = tmp_path / "sydney"
    monkeypatch.setattr(
        sys, "argv", ["crop", str(tmp_path), str(output), "--dates", "1", "--small"]
    )
    bench.main()
    bounds = []
    for path in sorted(output.glob("*/*.tif")):
        with rasterio.open(path) as ds:
            assert ds.shape == (480, 1056)
            assert ds.crs.to_epsg() == 32756
            assert all(v % 30 == 0 for v in ds.bounds)
            bounds.append(ds.bounds)
            z = ds.read(1)
            assert np.isnan(z[0, 0]) and z[-1, -1] == 3j and z[0, 1] == 1 + 2j
    assert len(bounds) == 4
    for i, j in ((0, 1), (0, 2), (1, 3)):
        a, b = bounds[i], bounds[j]
        assert max(a.left, b.left) < min(a.right, b.right)
        assert max(a.bottom, b.bottom) < min(a.top, b.top)
    with pytest.raises(ValueError, match="does not fit"):
        bench.crop(next(tmp_path.glob("*.h5")), (0, 0), tmp_path / "bad.tif")
