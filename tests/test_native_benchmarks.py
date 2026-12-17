"""Check common-date selection in the multi-burst comparison."""

from pathlib import Path

import pytest


def test_select_common_dates(tmp_path, monkeypatch):
    """Use the acquisition date, ignore processing dates and reject duplicates."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.parallel_bursts import select

    roots = [Path("t147_314879_iw1"), Path("T147-314880-IW2")]
    for i, root in enumerate(roots):
        key = root.name.upper().replace("_", "-")
        suffix = "20250507T000000Z_S1A_VV_v1.1.h5"
        for day in range(i + 1, i + 5):
            path = tmp_path / f"OPERA_L2_CSLC-S1_{key}_2024010{day}T120000Z_{suffix}"
            path.touch()
    chosen = select(roots, count=2, start=1, stitch=True, archive=tmp_path)
    assert list(chosen) == ["t147_314879_iw1", "t147_314880_iw2"]
    for paths in chosen.values():
        assert "20240103T" in paths[0]
        assert "20240104T" in paths[1]
    with pytest.raises(ValueError, match="Too few common dates"):
        select(roots, 4, 0, True, tmp_path)
    path.with_name(path.name.replace("1.1", "1.2")).touch()
    with pytest.raises(ValueError, match="Duplicate dates"):
        select(roots, 2, 0, True, tmp_path)


def test_compare_complex_pixels(tmp_path, monkeypatch):
    """Compute exact tail counts even with subsampled percentiles."""
    import numpy as np

    from dolphin import io

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.compare_workflows import compare

    data = np.full((4, 5), 0.4 + 1.7j, dtype=np.complex64)
    data[1, 0:2] = [-1j, 1j]
    root = tmp_path / "ref"
    other = tmp_path / "new"
    path = Path("test.tif")
    for folder in (root, other):
        folder.mkdir()
        io.write_arr(
            arr=data,
            output_name=folder / path,
            nodata=0,
            geotransform=(500000, 5, 0, 3500000, 0, -5),
            projection=32611,
        )
        data[0, 1] *= 1j
        data[0, 3] = 0
    result = compare(root, other, [path], "phase", percentile_step=3)
    assert result["changed_values"] == 1
    assert result["valid"] == 19
    assert result["mask_changes"] == 1
    assert result["above_1e-2"] == 1
    assert result["percentile_samples"] == 7
    np.testing.assert_allclose(result["median_p99_max"], [0, 0, np.pi / 2])


def test_inventory_uncertainty(tmp_path, monkeypatch):
    """Distinguish rates, displacements, segment joins and jackknife products."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.compare_workflows import inventory

    paths = {
        "phase": "observed/segment_0/burst/linked_phase/20240101.slc.tif",
        "join_residual": "observed/merged_timeseries/joins/segment_1_residual.tif",
        "ensemble_count": "uncertainty/20240101_20240113_count.tif",
        "ensemble_velocity_std": "uncertainty/velocity_std.tif",
        "jackknife_velocity_std": "uncertainty/velocity_jackknife_std.tif",
    }
    for value in paths.values():
        (tmp_path / value).parent.mkdir(exist_ok=True, parents=True)
        (tmp_path / value).touch()
    assert inventory(tmp_path) == {k: [Path(v)] for k, v in paths.items()}
