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


def test_replay_burst_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Replay the near-threshold neighbor from the small Sydney IW1 burst."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks import replay_glrt

    with pytest.raises(ValueError, match="Expected spatial bursts"):
        replay_glrt.replay_bursts(tmp_path)

    # Pin the recorded decisions. Rounding of the log statistic can differ
    # across JAX versions and devices at this threshold.
    def neighbors(backend: str, nslc: int, **kwargs: object) -> np.ndarray:
        assert nslc == 25
        masks = np.ones((5, 6, 11, 23), dtype=bool)
        masks[:, :, 5, 11] = False
        masks[2, 2, 2, 3] = backend == "jax"
        return masks

    monkeypatch.setattr(replay_glrt.shp, "estimate_neighbors", neighbors)

    def write(file: Path, arr: np.ndarray) -> None:
        with rasterio.open(
            file,
            "w",
            driver="GTiff",
            width=arr.shape[1],
            height=arr.shape[0],
            count=1,
            dtype=arr.dtype,
            transform=rasterio.transform.from_origin(299580, 6252600, 5, 10),
        ) as dst:
            dst.write(arr, 1)

    mean = np.full((15, 36), 67.75, dtype="f4")
    disp = np.full_like(mean, 0.587890625)
    mean[4, 7] = 136.25
    disp[4, 7] = 0.54931640625
    reference, candidate = tmp_path / "original", tmp_path / "native"
    for root in (reference, candidate):
        burst = root / "t147_314879_iw1"
        ps, phase = burst / "PS", burst / "linked_phase"
        ps.mkdir(parents=True)
        phase.mkdir()
        write(ps / "amp_mean.tif", mean)
        write(ps / "amp_dispersion.tif", disp)
        counts = np.zeros((5, 6), dtype="i4")
        counts[2, 2] = 252 if root == reference else 251
        write(phase / "shp_counts_test.tif", counts)
        for i in range(1, 26):
            (phase / f"202401{i:02}.slc.tif").touch()
        (phase / "compressed_test.tif").touch()
    (result,) = replay_glrt.replay_bursts(reference, candidate, reference)
    assert result["burst"] == "t147_314879_iw1" and result["dates"] == 25
    (change,) = result["changes"]
    assert change["jax"] and not change["rust"] and not change["double"]
    assert (change["neighbor_y"], change["neighbor_x"]) == (-3, -8)
    assert change["threshold_margin"] == pytest.approx(2.19874e-5, abs=1e-10)
    (phase / "20240125.slc.tif").unlink()
    with pytest.raises(ValueError, match="Different dates"):
        replay_glrt.replay_bursts(reference, candidate)
    (phase / "compressed_extra.tif").touch()
    with pytest.raises(ValueError, match="one complete ministack"):
        replay_glrt.replay_bursts(candidate)
