"""Check common-date selection in the multi-burst comparison."""

from pathlib import Path

import pytest


def test_phase_link_process_time_and_exact_comparison(monkeypatch, capsys):
    """Exclude the first run from both medians and compare nodata bits too."""
    import json
    import sys
    from types import SimpleNamespace

    import numpy as np

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks import phase_link_core as bench

    data = {"temp_coh": np.array([np.nan, 0.0]), "estimator": np.array([0, 1])}
    expected = {"temp_coh": np.array([np.nan, -0.0]), "estimator": data["estimator"]}
    comparison = bench.compare(data, expected)
    assert comparison["estimator"]["bitwise_equal"]
    assert not comparison["temp_coh"]["bitwise_equal"]
    assert comparison["temp_coh"]["mask_changes"] == 0
    assert comparison["temp_coh"]["above_1e-3"] == 0

    result = SimpleNamespace(_asdict=lambda: data, uncertainty=None)
    monkeypatch.setattr(bench, "run_phase_linking", lambda *a, **kw: result)
    monkeypatch.setitem(sys.modules, "dolphin_core", SimpleNamespace(__version__="0"))
    monkeypatch.setattr(sys, "argv", ["bench", "rust", "--repeats", "2"])
    monkeypatch.setattr(
        bench,
        "time",
        SimpleNamespace(
            perf_counter=iter([0, 20, 20, 22, 22, 26]).__next__,
            process_time=iter([0, 90, 90, 96, 96, 104]).__next__,
        ),
    )
    bench.main()
    timing = json.loads(capsys.readouterr().out)
    assert timing["first_s"] == 20 and timing["first_cpu_s"] == 90
    assert timing["warm_s"] == [2, 4] and timing["warm_cpu_s"] == [6, 8]
    assert timing["median_s"] == 3 and timing["median_cpu_s"] == 7


def test_direct_evd_checks_all_non_ps_windows(monkeypatch):
    """Handle a nonzero reference, masks, edge windows and missing observations."""
    import numpy as np

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.phase_link_core import check_evd

    phases = np.exp(1j * np.array([0.0, 0.25, -0.5]))
    stack = np.broadcast_to(phases[:, None, None], (3, 7, 11)).copy()
    stack[1, 1, 3] = np.nan
    phase = np.broadcast_to(
        (phases * phases[2].conj())[:, None, None], (3, 3, 5)
    ).copy()
    phase[1, 2, 4] *= np.exp(0.5j)
    phase[0, 2, 4] *= np.exp(0.002j)
    phase[:, 1, 1] = np.nan
    ps = np.zeros((7, 11), bool)
    ps[0, 0] = True
    weights = np.full((3, 5, 3, 5), 0.5)
    weights[1, 2] = 0
    options = {
        "half_window": (1, 2),
        "strides": (2, 2),
        "reference_idx": -1,
        "use_evd": True,
        "flatten": False,
        "neighbor_arrays": weights,
        "ps_mask": ps,
    }
    result = check_evd(stack, options, phase)
    assert result["ps"] == result["unsupported"] == result["invalid_output"] == 1
    assert result["compared"] == 12 and result["phases"] == 24
    assert result["above_1mrad"] == 2
    assert result["pixels_above_1mrad"] == result["pixels_above_100mrad"] == 1
    assert result["max_rad"] == pytest.approx(0.5)
    assert (result["worst_row"], result["worst_col"], result["worst_date"]) == (2, 4, 1)
    assert result["worst_eigenvalue_ratio"] == pytest.approx(0)
    assert result["worst_amplitude"] == pytest.approx(1 / np.sqrt(3))
    assert result["worst_reference_amplitude"] == pytest.approx(1 / np.sqrt(3))
    assert result["median_rad"] < 1e-12
    weights.fill(0)
    empty = check_evd(stack, options, phase)
    assert empty["max_rad"] is None
    assert empty["worst_row"] is empty["worst_date"] is None
    # With the reference in the middle, the last date shifts in the error array.
    weights.fill(1)
    phase = np.broadcast_to(
        (phases * phases[1].conj())[:, None, None], (3, 3, 5)
    ).copy()
    phase[2, 0, 4] *= np.exp(0.75j)
    middle = check_evd(stack, dict(options, reference_idx=1), phase)
    assert middle["worst_date"] == 2
    assert middle["worst_row"] == 0 and middle["worst_col"] == 4
    assert middle["max_rad"] == pytest.approx(0.75)
    with pytest.raises(ValueError, match="unflattened"):
        check_evd(stack, dict(options, flatten=True), phase)


def test_replay_phase_outliers(monkeypatch):
    """Separate the iteration error from perturbations of the linked phase."""
    import numpy as np

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.phase_link_core import replay_outliers

    phases = np.exp(1j * np.array([0.0, 0.25, -0.5]))
    stack = np.broadcast_to(phases[:, None, None], (3, 6, 10))
    expected = np.broadcast_to(phases[:, None, None], (3, 3, 5))
    actual = expected.copy()
    actual[1:, 2, 4] *= np.exp(0.01j)
    actual[:, 0, 0] = np.nan
    options = {
        "half_window": (1, 2),
        "strides": (2, 2),
        "reference_idx": 0,
        "use_evd": True,
        "beta": 0.0,
        "flatten": False,
        "neighbor_arrays": np.ones((3, 5, 3, 5), dtype=bool),
    }
    options["neighbor_arrays"][2, 4, 0, 0] = False
    (hit,) = replay_outliers(stack, options, actual, expected)
    assert hit["row"] == 2 and hit["col"] == 4 and hit["samples"] == 14
    assert hit["dates"] == [1, 2]
    assert hit["estimator"] == "EVD"
    for error in hit["errors"]:
        assert error["iter_error_rad"] < 1e-12
        assert error["ref_error_rad"] < 1e-12
        assert error["other_error_rad"] == pytest.approx(0.01)
    options["ps_mask"] = np.ones((6, 10), dtype=bool)
    (hit,) = replay_outliers(stack, options, actual, expected)
    assert hit["status"] == "ps-substitution"
    with pytest.raises(ValueError, match="unflattened"):
        replay_outliers(stack, dict(options, flatten=True), actual, expected)


@pytest.mark.parametrize("method", [None, "L1", "L2"])
def test_replay_method(tmp_path, monkeypatch, method):
    """Keep the study's solver and reference unless the method is overridden."""
    import json
    import sys

    import yaml

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks import observed_workflow

    config = tmp_path / "study.yaml"
    output = tmp_path / "trial"
    config.write_text(
        "cslc_file_list: slcs/*.tif\n"
        "phase_linking: {use_evd: true}\n"
        "worker_settings: {threads_per_worker: 2}\n"
        "timeseries_options: {reference_point: [7, 9], method: L2}\n"
    )
    args = [
        "replay",
        str(config),
        str(output),
        "cubecl",
        "--timeseries-backend",
        "rust",
    ]
    if method:
        args.extend(["--method", method])
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setattr(observed_workflow.subprocess, "run", lambda *a, **kw: None)
    observed_workflow.main()
    written = yaml.safe_load((output / "config.yaml").read_text())
    assert written["timeseries_options"] == {
        "reference_point": [7, 9],
        "method": method or "L2",
        "backend": "rust",
    }
    timing = json.loads((output / "timing.json").read_text())
    assert timing["method"] == (method or "L2")
    assert timing["timeseries_backend"] == "rust"


def test_cache_ensemble_input(tmp_path, monkeypatch):
    """Request shared simulation input only for runs with members."""
    import json
    import sys

    import yaml

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks import observed_workflow

    cfg, dest = tmp_path / "study.yaml", tmp_path / "run"
    cfg.write_text(
        "cslc_file_list: slcs/*.tif\n"
        "phase_linking: {}\n"
        "worker_settings: {}\n"
        "ensemble_options: {seed: 2638}\n"
    )
    args = ["run", str(cfg), str(dest), "rust", "--cache-ensemble-input"]
    monkeypatch.setattr(observed_workflow.subprocess, "run", lambda *a, **kw: None)
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit):
        observed_workflow.main()
    assert not dest.exists()
    args.extend(["--members", "3"])
    observed_workflow.main()
    saved = yaml.safe_load((dest / "config.yaml").read_text())
    assert saved["ensemble_options"] == {
        "n_members": 3,
        "cache_input": True,
        "seed": 2638,
    }
    assert json.loads((dest / "timing.json").read_text())["cache_ensemble_input"]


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


def test_verify_products_reports_unreadable_tile(tmp_path, monkeypatch, capsys):
    """Read past a damaged tile in band two and report the exact block."""
    import json
    import sys

    import numpy as np
    import rasterio
    from rasterio.transform import from_origin

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.verify_products import main, verify_products

    with pytest.raises(ValueError, match="No TIFF products"):
        verify_products(tmp_path)

    product = tmp_path / "linked_phase" / "compressed.tif"
    product.parent.mkdir()
    data = np.arange(2 * 16 * 47, dtype="int32").reshape(2, 16, 47)
    with rasterio.open(
        product,
        "w",
        driver="GTiff",
        width=47,
        height=16,
        count=2,
        dtype="int32",
        transform=from_origin(0, 42, 1, 1),
        interleave="band",
        tiled=True,
        blockxsize=16,
        blockysize=16,
        nodata=0,
        compress="deflate",
    ) as dst:
        dst.write(data)
    assert verify_products(tmp_path) == {
        "files": 1,
        "bands": 2,
        "blocks": 6,
        "samples": data.size,
        "failures": [],
    }
    with rasterio.open(product) as src:
        offset = int(src.get_tag_item("BLOCK_OFFSET_1_0", "TIFF", bidx=2))
    with product.open("r+b") as stream:
        stream.seek(offset)
        stream.write(bytes(32))
    (tmp_path / "truncated.tif").write_bytes(b"")
    monkeypatch.setattr(sys, "argv", ["verify", str(tmp_path)])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 1
    result = json.loads(capsys.readouterr().out)
    assert result["files"] == 2
    assert result["blocks"] == 5
    assert result["samples"] == data.size - 16**2
    tile, unopened = result["failures"]
    assert tile["path"] == "linked_phase/compressed.tif"
    assert (tile["band"], tile["block_row"], tile["block_col"]) == (2, 0, 1)
    assert unopened["path"] == "truncated.tif"


@pytest.mark.parametrize(
    ("option", "name", "invalid"),
    [
        ("--check-linked", "20240320.slc.tif", 6),
        ("--check-interferograms", "20240401_20240425.int.tif", 4),
    ],
)
def test_verify_linked_phases(tmp_path, monkeypatch, capsys, option, name, invalid):
    """Detect damaged phasors and accept attenuated interpolated interferograms."""
    import json
    import sys

    import numpy as np
    import rasterio
    from rasterio.transform import from_origin

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.verify_products import main, verify_products

    data = np.ones((16, 32), dtype="complex64")
    data[0, :5] = [0, 1j, -1j, -1, 0.7071533 + 0.7071533j]
    # Two rounded phasors can accumulate more error than a single packed SLC.
    data[2, 16:22] = [5j, 0.7, np.inf, complex(1, np.nan), 1.01, 1.0008]
    for product in (name, "velocity.tif", "20240401_20240425.int.cor.tif"):
        with rasterio.open(
            tmp_path / product,
            "w",
            driver="GTiff",
            width=32,
            height=16,
            count=1,
            dtype="complex64",
            transform=from_origin(0, 42, 1, 1),
            tiled=True,
            blockxsize=16,
            blockysize=16,
            nodata=0,
        ) as f:
            f.write(data, 1)
    assert not verify_products(tmp_path)["failures"]
    monkeypatch.setattr(sys, "argv", ["verify", str(tmp_path), option])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 1
    (tile,) = json.loads(capsys.readouterr().out)["failures"]
    assert tile["path"] == name
    assert (tile["block_row"], tile["block_col"]) == (0, 1)
    assert tile["invalid_phases"] == invalid


def test_verify_decodable_nonfinite_slc(tmp_path, monkeypatch, capsys):
    """Detect corrupt complex values that a lossless codec can still decode."""
    import json
    import sys

    import numpy as np
    import rasterio
    from rasterio.transform import from_origin

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.verify_products import main, verify_products

    name = "compressed_20240108_20240108_20241022.tif"
    data = np.ones((2, 16, 31), dtype="complex64")
    data[0, 3, 0] = np.nan
    data[0, 3, 1] = complex(np.nan, np.nan)
    data[0, 4, 17] = complex(1, np.nan)
    data[0, 7, 29] = np.inf
    data[0, 8, 29] = complex(np.nan, 1)
    data[0, 8, 30] = complex(np.inf, np.nan)
    data[1, 2, 15] = np.nan
    valid = np.ones(data.shape[1:], dtype=bool)
    valid[3, 0] = False
    for product in (name, "velocity.tif"):
        with rasterio.open(
            tmp_path / product,
            "w",
            driver="GTiff",
            width=31,
            height=16,
            count=2,
            dtype=data.dtype,
            transform=from_origin(0, 42, 1, 1),
            tiled=True,
            blockxsize=16,
            blockysize=16,
            compress="deflate",
        ) as dst:
            dst.write(data)
            dst.write_mask(valid)
    assert not verify_products(tmp_path)["failures"]
    monkeypatch.setattr(sys, "argv", ["verify", str(tmp_path), "--check-compressed"])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 1
    result = json.loads(capsys.readouterr().out)
    assert result["samples"] == 2 * data.size
    (failure,) = result["failures"]
    assert failure["path"] == name
    assert failure["band"] == 1
    assert failure["block_row"] == 0
    assert failure["block_col"] == 1
    assert failure["nonfinite_samples"] == 4


def test_verify_ps_detects_missing_amplitude(tmp_path, monkeypatch, capsys):
    """Allow an undefined dispersion but require a mean where it is positive."""
    import json
    import sys

    import numpy as np
    import rasterio
    from rasterio.transform import from_origin

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.verify_products import main, verify_products

    mean = np.full((16, 31), 2, dtype="float32")
    dispersion = np.full_like(mean, 0.2)
    mean[:2, :4] = dispersion[:4, :4] = 0
    mean[8:, 16:] = 0
    for name, data in (("amp_mean", mean), ("amp_dispersion", dispersion)):
        with rasterio.open(
            tmp_path / f"{name}.tif",
            "w",
            driver="GTiff",
            width=31,
            height=16,
            count=1,
            nodata=0,
            dtype=data.dtype,
            transform=from_origin(0, 42, 1, 1),
            tiled=True,
            blockxsize=16,
            blockysize=16,
        ) as dst:
            dst.write(data, 1)
    assert not verify_products(tmp_path)["failures"]
    monkeypatch.setattr(sys, "argv", ["verify", str(tmp_path), "--check-ps"])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 1
    result = json.loads(capsys.readouterr().out)
    assert result["samples"] == 2 * mean.size
    (failure,) = result["failures"]
    assert failure["path"] == "amp_mean.tif"
    assert failure["block_row"] == 0
    assert failure["block_col"] == 1
    assert failure["missing_means"] == 8 * 15
    with rasterio.open(tmp_path / "amp_mean.tif", "r+") as dst:
        dst.transform = from_origin(1, 42, 1, 1)
    (failure,) = verify_products(tmp_path, check_ps=True)["failures"]
    assert failure["error"] == "PS grids differ"


def test_verify_l2_reconstructs_the_censored_network(tmp_path, monkeypatch):
    """Distinguish a missing date, roundoff and a real inversion error."""
    import json
    from itertools import combinations

    import numpy as np
    import rasterio
    from rasterio.transform import from_origin

    from dolphin import io

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.verify_l2 import verify_l2

    cfg = {
        "input_options": {"wavelength": 4 * np.pi * 0.001},
        "timeseries_options": {"method": "L2", "reference_point": [0, 0]},
    }
    (tmp_path / "config.yaml").write_text(json.dumps(cfg))
    folder = tmp_path / "products" / "timeseries"
    folder.mkdir(parents=True)

    def write(name, data):
        path = folder / name
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            count=1,
            height=1,
            width=3,
            dtype="float32",
            transform=from_origin(0, 560, 2, 2),
            nodata=0,
        ) as f:
            f.write(np.array([data], dtype="f4"), 1)
        return path

    unw, labels = [], []
    for i, j in reversed(list(combinations(range(4), 2))):
        pair = f"2026010{i + 1}_2026010{j + 1}"
        unw.append(write(f"{pair}.unw.tif", [10, 10 + j - i, 10 + 2 * (j - i)]))
        # The last pixel retains only a triangle, isolating the final date.
        labels.append(write(f"{pair}.cc.tif", [1, 1, int(j != 3)]))
    for files, prefix in [(unw, "unw"), (labels, "conncomp")]:
        io.VRTStack(files, outfile=folder / f"{prefix}_network.vrt", sort_files=False)
    for j in range(1, 4):
        write(
            f"20260101_2026010{j + 1}.tif",
            [0, -0.001 * j, -0.002 * j if j < 3 else 0],
        )
    result = verify_l2(tmp_path)
    assert (result["connected"], result["disconnected"]) == (2, 1)
    assert result["unobserved"] == 1
    assert result["max_mm"] < 1e-6
    write("20260101_20260104.tif", [0, -0.005, 1e-12])
    result = verify_l2(tmp_path)
    assert result["nonzero_isolates"] == 1
    assert result["millimeter"] == result["connected_above_mm"] == 1
    assert result["max_mm"] == pytest.approx(2.0)


def test_lossless_includes_second_band_and_invalid_samples(tmp_path, monkeypatch):
    """Catch a sign-bit change outside the phase-only comparison."""
    import numpy as np
    import rasterio
    from rasterio.transform import from_origin

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.compare_workflows import check_lossless

    a, b = tmp_path / "ref", tmp_path / "new"
    data = np.zeros((2, 257, 5), dtype="f4")
    for folder, codec in ((a, "lzw"), (b, "deflate")):
        folder.mkdir()
        with rasterio.open(
            folder / "amplitudes.tif",
            "w",
            driver="GTiff",
            width=5,
            height=257,
            dtype="float32",
            count=2,
            transform=from_origin(6, 20, 1, 1),
            nodata=0,
            compress=codec,
        ) as dst:
            dst.write(data)
    assert check_lossless(a, b) == {
        "files": 1,
        "bands": 2,
        "samples": data.size,
        "bytes": data.nbytes,
    }
    data[-1, -1, -1] = -0.0
    with rasterio.open(b / "amplitudes.tif", "r+") as dst:
        dst.write(data)
    with pytest.raises(ValueError, match=r"Different samples.*band 2"):
        check_lossless(a, b)


def test_bit_audit_reports_every_band(tmp_path, monkeypatch, capsys):
    """Diagnose complex changes, invalid pixels and masks across windows."""
    import json
    import sys

    import numpy as np
    import rasterio
    from rasterio.transform import from_origin

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.compare_workflows import main

    a, b = tmp_path / "ref", tmp_path / "new"
    for folder in a, b:
        folder.mkdir()
        data = np.zeros((2, 257, 5), dtype="complex64")
        mask = np.full((257, 5), 255, dtype="u1")
        if folder == b:
            data[0, 20, 4] = 3 + 4j
            data[0, 256, 2] = complex(-0.0, 0.0)
            mask[256, 3] = 0
        with rasterio.open(
            folder / "sample.tif",
            "w",
            driver="GTiff",
            width=5,
            height=257,
            dtype=data.dtype,
            count=2,
            transform=from_origin(6, 20, 1, 1),
        ) as dst:
            dst.write(data)
            dst.write_mask(mask)

    monkeypatch.setattr(sys, "argv", ["compare", str(a), str(b), "--audit-bits"])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 1
    record = json.loads(capsys.readouterr().out)
    assert record["samples"] == data.size
    first, second = record["differences"]
    assert first["first_row_col"] == [20, 4]
    assert first["different_samples"] == 2
    assert first["max_finite_abs"] == 5
    assert second["different_samples"] == 0
    assert second["first_row_col"] == [256, 3]
    assert first["different_masks"] == second["different_masks"] == 1
    monkeypatch.setattr(sys, "argv", ["compare", str(a), str(a), "--audit-bits"])
    main()
    assert json.loads(capsys.readouterr().out)["differences"] == []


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


def test_cross_check_unwrap_cycles(tmp_path, monkeypatch):
    """Separate a common cycle offset from local changes in phase or correlation."""
    import numpy as np

    from dolphin import io

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks import unwrap_cycles

    def unwrap(phase, correlation, looks, cutoff):
        assert (looks, cutoff) == (25, 0.3)
        # An exact zero correlation remains zero in the Whirlwind input.
        return 2 * np.pi * (np.angle(phase) > 0).astype("f4") + 2 * np.pi * (
            correlation == 0
        ).astype("f4")

    monkeypatch.setattr(unwrap_cycles, "_unwrap", unwrap)
    left, right = tmp_path / "a", tmp_path / "b"
    for folder in (left, right):
        phase = np.full((2, 2), -1j, dtype="complex64")
        corr = np.ones((2, 2), dtype="float32")
        if folder == right:
            phase[0, :] = 1j
            corr[1, 0] = 0
        unw = unwrap(phase, corr, 25, 0.3)
        for kind, arr, nodata in [
            ("int", phase, 0),
            ("int.cor", corr, 0),
            ("unw", unw, np.nan),
        ]:
            root = folder / ("unwrapped" if kind == "unw" else "interferograms")
            root.mkdir(parents=True, exist_ok=True)
            io.write_arr(
                arr=arr,
                output_name=root / f"20230102_20230114.{kind}.tif",
                nodata=nodata,
                geotransform=(500000, 5, 0, 3500000, 0, -5),
                projection=32611,
            )

    result = unwrap_cycles.diagnose(left, right, (0, 0), 25, 0.3)
    assert result["pairs"] == 1
    row = result["differences"][0]
    assert row["valid"] == 4
    assert row["cycles"] == 3
    assert row["reference_cycles"] == 1
    assert row["after_reference"] == 1
    assert row["reproduced_with_phase"] == 2
    assert row["reproduced_with_correlation"] == 1
    with pytest.raises(ValueError, match="both"):
        unwrap_cycles.diagnose(left, right, (0, 0), 25)

    def nonlocal_unwrap(phase, correlation, looks, cutoff):
        output = unwrap(phase, correlation, looks, cutoff)
        output[1, 1] += 2 * np.pi * (phase[0, 1].imag > 0)
        return output

    monkeypatch.setattr(unwrap_cycles, "_unwrap", nonlocal_unwrap)
    pair = "unwrapped/20230102_20230114.unw.tif"
    files = left / pair, right / pair
    with pytest.raises(ValueError, match="unchanged valid phasors"):
        unwrap_cycles.trace_pixel(*files, (0, 0), (1, 1), 25, 0.3)
    with pytest.raises(ValueError, match="max-swaps"):
        unwrap_cycles.trace_pixel(*files, (1, 0), (1, 1), 25, 0.3, max_swaps=1)
    # A replay needs to reproduce the saved unwrapped inputs first.
    with pytest.raises(AssertionError):
        unwrap_cycles.trace_pixel(*files, (1, 0), (1, 1), 25, 0.3)
    io.write_block(nonlocal_unwrap(phase, corr, 25, 0.3), right / pair, 0, 0)
    traced = unwrap_cycles.trace_pixel(*files, (1, 0), (1, 1), 25, 0.3)
    assert traced["cycles"] == 0
    assert traced["phase_only"] == 1
    assert traced["correlation_only"] == -1
    assert traced["changed_correlations"] == 1
    other, cause = traced["swaps"]
    assert other["add_with_left_corr"] == 0
    assert cause["add_with_left_corr"] == 1
    assert cause["remove_with_right_corr"] == -1
    assert cause["remove_with_left_corr"] == 0

    # Replay only the query even though another phasor also changed.
    # Moving across the negative real axis changes the wrapped phase by
    # little, while the branch choice below changes by a full cycle.
    monkeypatch.setattr(unwrap_cycles, "_unwrap", lambda z, *args: np.angle(z))
    for directory, angle in [(left, -0.01), (right, 0.01)]:
        z = np.full((2, 2), -1j, dtype="complex64")
        z[0, :] = complex(-1, angle)
        io.write_block(z, directory / "interferograms/20230102_20230114.int.tif", 0, 0)
        io.write_block(np.angle(z), directory / pair, 0, 0)
    local = unwrap_cycles.trace_pixel(
        *files, (1, 1), (0, 1), 25, 0.3, max_swaps=1, swap_at_query=True
    )
    (change,) = local["swaps"]
    assert change["phase_delta_rad"] == pytest.approx(-0.01999933, abs=1e-7)
    assert (change["row"], change["col"]) == (0, 1)
    assert local["cycles"] == 1
    assert change["add_with_right_corr"] == 1
    assert change["remove_with_left_corr"] == 0
    # Both endpoints cross the branch cut. The two changes cancel when
    # referenced, while a swap of only one endpoint still costs a cycle.
    both = unwrap_cycles.trace_pixel(
        *files, (0, 0), (0, 1), 25, 0.3, max_swaps=1, swap_at_query=True
    )
    assert both["reference_delta_rad"] == pytest.approx(-0.01999933, abs=1e-7)
    assert both["cycles"] == 0
    assert both["swaps"][0]["add_with_left_corr"] == 1
    assert both["swaps"][0]["remove_with_right_corr"] == -1
    with pytest.raises(ValueError, match="distinct"):
        unwrap_cycles.trace_pixel(*files, (0, 0), (0, 0), 25, 0.3, swap_at_query=True)
    with pytest.raises(ValueError, match="changed phasor at the query"):
        unwrap_cycles.trace_pixel(*files, (1, 1), (1, 0), 25, 0.3, swap_at_query=True)


def test_replay_glrt(tmp_path, monkeypatch):
    """Verify the score, offsets and saved counts at a known support change."""
    import numpy as np

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks import replay_glrt

    with pytest.raises(ValueError, match="segmented"):
        replay_glrt.replay(tmp_path)
    ref, native = tmp_path / "jax", tmp_path / "rust"
    (ref / "observed/segment_0000_0045").mkdir(parents=True)
    mean = np.full((15, 36), 92.125, dtype="f4")
    disp = np.full_like(mean, 0.55029296875)
    mean[4, 12] = 57.46875
    disp[4, 12] = 0.480224609375
    counts = np.zeros((5, 6), dtype=int)
    counts[2, 2] = 2

    def read(folder, _pattern):
        result = counts.copy()
        if native in folder.parents:
            result[2, 2] -= 1
        return result

    def neighbors(backend, **kwargs):
        mask = np.zeros((5, 6, 11, 23), dtype=bool)
        mask[2, 2, 4, 10] = True
        mask[2, 2, 2, 8] = backend == "jax"
        return mask

    monkeypatch.setattr(replay_glrt, "_moments", lambda _: (mean, disp))
    monkeypatch.setattr(replay_glrt, "_read", read)
    monkeypatch.setattr(replay_glrt.shp, "estimate_neighbors", neighbors)
    (seg,) = replay_glrt.replay(ref, native, ref)
    assert seg["valid"] == seg["stored_changes"] == seg["changed_neighbors"] == 1
    (row,) = seg["changes"]
    assert (row["neighbor_y"], row["neighbor_x"]) == (-3, -3)
    assert row["double"] and row["jax"] and not row["rust"]
    assert row["threshold_margin"] == pytest.approx(-2.7361e-5, abs=1e-9)
    counts[2, 2] += 1
    with pytest.raises(AssertionError):
        replay_glrt.replay(ref, native)


@pytest.mark.parametrize(
    "config_name",
    ["parallel_config.json", "stitched.yaml", "config.yaml", "dolphin_config.yaml"],
)
def test_spatial_summary(tmp_path, monkeypatch, config_name):
    """Separate persistent time series errors from the number of distinct pixels."""
    import numpy as np
    import rasterio
    from rasterio.transform import from_origin

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.unwrap_cycles import diagnose, spatial_summary

    segmented = config_name == "parallel_config.json"
    a, b = tmp_path / "first/products", tmp_path / "second/products"
    for root in a, b:
        observed = root / "observed" if segmented else root
        ref = observed / ("reference" if segmented else "timeseries")
        ref = ref / "reference_point.txt"
        ref.parent.mkdir(parents=True)
        if root == a:
            config = (root if segmented else root.parent) / config_name
            config.write_text('{"timeseries_options":{"reference_point":[0,0]}}')
        else:
            ref.write_text("0,0")
        for file, unit, sample in [
            (
                "segment_0000_0003/unwrapped/20230101_20230102.unw.tif",
                "radians",
                2 * np.pi,
            ),
            ("merged_timeseries/20230101_20230102.tif", "meters", 0.003),
            ("merged_timeseries/20230101_20230103.tif", "meters", 0.002),
            ("merged_timeseries/velocity.tif", "meters / year", 0.01),
        ]:
            path = observed / file
            if not segmented:
                path = root / (
                    file.replace("segment_0000_0003/", "").replace(
                        "merged_timeseries", "timeseries"
                    )
                )
            path.parent.mkdir(parents=True, exist_ok=True)
            values = np.zeros((2, 3), dtype="f4")
            if root == b:
                values[0, 1] = sample
                if unit == "radians":
                    values += 2 * np.pi
            with rasterio.open(
                path,
                "w",
                driver="GTiff",
                width=3,
                height=2,
                dtype="float32",
                count=1,
                transform=from_origin(100, 200, 3, 3),
            ) as ds:
                ds.write(values, 1)
                ds.set_band_unit(1, unit)
    record = diagnose(a, b, (0, 0))
    summary = spatial_summary(a, b, record)
    assert record["differences"][0]["cycles"] == 6
    assert summary["cycle_pixels"] == summary["disp_pixels"] == 1
    assert summary["disp_gt_mm"] == summary["disp_at_cycle_pixels"] == 2
    assert summary["max_disp_mm"] == pytest.approx(3)
    assert summary["velocity_at_cycle_pixels"] == 1
    assert summary["max_elsewhere_mm"] == 0
    assert spatial_summary(a, b, record, audit_masks=True)["mask_pixels"] == 0
    # A previous run may have left an automatically selected reference.
    (a / ref.relative_to(b)).write_text("0,1")
    assert spatial_summary(a, b, record) == summary
    ref.write_text("0,1")
    with pytest.raises(ValueError, match="reference"):
        spatial_summary(a, b, record)


def test_mask_audit(tmp_path, monkeypatch):
    """Separate restored quadrature samples from real changes in the input."""
    import numpy as np
    import rasterio
    from rasterio.transform import from_origin

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.unwrap_cycles import diagnose, spatial_summary

    left, right = tmp_path / "old", tmp_path / "new"
    for root in left, right:
        old = root == left
        data = [
            ("interferograms/p.int.tif", [1, 1j, -1j if old else 1, 0, 1], "rad"),
            ("unwrapped/p.unw.tif", [1, 0, 0, 0, 1] if old else [1, 1, 1, 1, 0], "rad"),
            ("timeseries/1.tif", [1] * 5 if old else [2, 3, 1, 1, 1], "meters"),
            (
                "timeseries/velocity.tif",
                [1] * 5 if old else [1, 2, 1, 1, 2],
                "meters / year",
            ),
        ]
        for name, values, unit in data:
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            band = np.array([values], dtype="c8" if ".int." in name else "f4")
            with rasterio.open(
                path,
                "w",
                driver="GTiff",
                width=5,
                height=1,
                count=1,
                dtype=band.dtype,
                nodata=0,
                transform=from_origin(100, 200, 3, 3),
            ) as ds:
                ds.write(band, 1)
                ds.set_band_unit(1, unit)
                if ".int." in name:
                    ds.write_mask(band.real != 0)
        (root / "timeseries/reference_point.txt").write_text("0,0")

    record = diagnose(left, right, (0, 0))
    summary = spatial_summary(left, right, record, audit_masks=True)
    assert summary["mask_pixels"] == 4
    assert summary["restored"] == 3
    assert summary["removed"] == 1
    assert summary["restored_quadrature"] == 2
    assert summary["identical_quadrature"] == 1
    assert summary["disp_pixels_at_masks"] == summary["disp_gt_mm_at_masks"] == 1
    assert summary["velocity_pixels_at_masks"] == 2
    assert summary["max_disp_outside_masks_mm"] == 1000
    assert summary["max_rate_outside_masks_mm_y"] == 0


@pytest.mark.parametrize("through", [True, False])
def test_burst_stage_resources(monkeypatch, tmp_path, through):
    """Attribute intervals straddling a stage boundary without losing CPU time."""
    import json

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.parallel_bursts import stage_resources

    log = tmp_path / "dolphin.log"
    timers = [("stitching_bursts", "05", 2.5)]
    if through:
        timers.append(("unwrapping", "07", 2.0))
    with log.open("w") as stream:
        for name, end, dt in timers:
            event = {
                "timestamp": f"1970-01-01T00:00:{end}+00:00",
                "message": (
                    f"Total elapsed time for dolphin.workflows.{name}.run "
                    f": 0.04 minutes ({dt} seconds)"
                ),
            }
            stream.write(json.dumps(event) + "\n")
    # The benchmark starts one second after the Unix epoch, so stitching
    # begins 1.5 s in, between two polls with four busy CPUs.
    samples = [
        (0.0, 0.0, 0),
        (1.0, 4.0, 5 << 30),
        (2.0, 8.0, 3 << 30),
        (4.0, 10.0, 6 << 30),
        (6.5, 15.0, 2 << 30),
        (7.0, 15.0, 0),
    ]
    stages = stage_resources(log, 1.0, samples, through)
    assert sum(r["elapsed_s"] for r in stages.values()) == 7
    assert sum(r["sampled_tree_cpu_s"] for r in stages.values()) == 15
    assert stages["bursts"]["sampled_mean_cores"] == 4
    assert stages["bursts"]["peak_sum_rss_gib"] == 5
    assert stages["stitch"]["sampled_tree_cpu_s"] == (4 if through else 9)
    if through:
        assert stages["unwrap"]["sampled_mean_cores"] == 2
        assert stages["unwrap"]["peak_sum_rss_gib"] == 6
        assert stages["velocity"]["sampled_tree_cpu_s"] == 1
    else:
        assert list(stages) == ["bursts", "stitch"]


def test_burst_support_override(monkeypatch, tmp_path):
    """Leave unmodified JAX runs free of the new support field by default."""
    from argparse import Namespace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.parallel_bursts import config

    args = Namespace(
        backend="jaxcpu",
        workers=4,
        threads=1,
        dates=25,
        block=(384, 384),
        stitch=True,
        strides=(3, 6),
        half=(5, 11),
        zstd=False,
        h5_chunks=False,
        ifg_cache_mib=None,
        shp_backend=None,
        through_velocity=None,
        keep_pure_imaginary=False,
    )
    settings = config(args, ["slc.h5"], tmp_path, "jax")["phase_linking"]
    assert "backend" not in settings and "shp_backend" not in settings
    args.shp_backend = "rust"
    settings = config(args, ["slc.h5"], tmp_path, "jax")["phase_linking"]
    assert settings["shp_backend"] == "rust"
    args.ifg_cache_mib = 0
    worker = config(args, ["slc.h5"], tmp_path, "rust")["worker_settings"]
    assert worker["interferogram_cache_mib"] == 0


@pytest.mark.parametrize("backend", ["rust", "cubecl"])
def test_burst_glrt_platform(tmp_path, monkeypatch, backend):
    """Keep the native solver while matching the JAX control's device."""
    import sys

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks import parallel_bursts

    def capture(args):
        cfg = parallel_bursts.config(args, ["slc.h5"], tmp_path, backend)
        assert cfg["phase_linking"]["shp_backend"] == "jax"
        assert cfg["phase_linking"]["backend"] == backend
        assert parallel_bursts._jax_cuda(args) == (args.shp_backend == "jaxgpu")
        assert cfg["worker_settings"]["gpu_enabled"] == (
            backend == "cubecl" or args.shp_backend == "jaxgpu"
        )

    monkeypatch.setattr(parallel_bursts, "benchmark", capture)
    cmd = ["parallel_bursts", backend, "out", "t001", "--shp-backend"]
    for method in ("jax", "jaxgpu"):
        monkeypatch.setattr(sys, "argv", [*cmd, method])
        parallel_bursts.main()
    monkeypatch.setattr(sys, "argv", [cmd[0], "jaxcpu", *cmd[2:], "jaxgpu"])
    with pytest.raises(SystemExit) as err:
        parallel_bursts.main()
    assert err.value.code == 2


@pytest.mark.parametrize("backend", ["jax", "rust", "cubecl"])
def test_burst_velocity_config(tmp_path, monkeypatch, backend):
    """Keep one stitched reference and select the native inversion independently."""
    import sys

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks import parallel_bursts

    command = ["parallel_bursts", "jaxcpu" if backend == "jax" else backend]
    command += ["out", "t001", "t002", "--stitch"]
    settings = {}

    def capture(args):
        settings.update(parallel_bursts.config(args, ["slc.tif"], tmp_path, backend))

    monkeypatch.setattr(parallel_bursts, "benchmark", capture)
    monkeypatch.setattr(sys, "argv", command)
    parallel_bursts.main()
    assert not settings["unwrap_options"]["run_unwrap"]
    assert "keep_pure_imaginary" not in settings["unwrap_options"]
    assert "timeseries_options" not in settings
    command += ["--through-velocity", "16", "32"]
    parallel_bursts.main()
    unwrap = settings["unwrap_options"]
    assert unwrap["unwrap_method"] == "whirlwind"
    assert unwrap["n_parallel_jobs"] == 1
    assert unwrap["whirlwind_options"]["num_threads"] == 2
    ts = settings["timeseries_options"]
    assert ts["reference_point"] == [16, 32]
    assert ts["method"] == "L1" and ts["run_velocity"]
    if backend == "jax":
        assert "backend" not in ts
    else:
        assert ts["backend"] == "rust"
    command += [
        "--unwrap-workers",
        "4",
        "--whirlwind-threads",
        "8",
        "--keep-pure-imaginary",
    ]
    parallel_bursts.main()
    unwrap = settings["unwrap_options"]
    assert unwrap["n_parallel_jobs"] == 4
    assert unwrap["keep_pure_imaginary"]
    assert unwrap["whirlwind_options"]["num_threads"] == 8
    assert settings["worker_settings"]["threads_per_worker"] == 2


@pytest.mark.parametrize(
    "options",
    [
        "--through-velocity 1 2",
        "--stitch --unwrap-workers 2",
        "--stitch --through-velocity 1 2 --whirlwind-threads 0",
        "--stitch --through-velocity 1 2 --unwrap-workers 0",
    ],
)
def test_burst_invalid_concurrency(monkeypatch, options):
    """Reject missing mosaic settings or invalid pool sizes before creating outputs."""
    import sys

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks import parallel_bursts

    command = ["parallel_bursts", "rust", "out", "t001", "t002", *options.split()]
    monkeypatch.setattr(sys, "argv", command)
    monkeypatch.setattr(parallel_bursts, "benchmark", lambda _args: pytest.fail())
    with pytest.raises(SystemExit) as err:
        parallel_bursts.main()
    assert err.value.code == 2


def test_replay_sampling_masks(tmp_path, monkeypatch):
    """Replay support and bound changes on different rows of a tiled stack."""
    import json

    import numpy as np

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks import replay_uncertainty as replay

    cfg = {
        "cslc_file_list": ["0", "1", "2", "3"],
        "worker_settings": {"block_shape": [12, 12]},
        "output_options": {"strides": {"y": 2, "x": 2}},
        "mask_file": None,
        "phase_linking": {
            "backend": "jax",
            "use_evd": True,
            "flatten": False,
            "half_window": {"y": 2, "x": 2},
            "baseline_lag": None,
            "mask_input_ps": False,
            "uncertainty_block_grid": [3, 3],
            "shp_method": "glrt",
            "shp_alpha": 0.001,
        },
    }
    left, right = tmp_path / "left", tmp_path / "right"
    for folder in (left, right):
        (folder / "observed/segment_0000_0004").mkdir(parents=True)
        (folder / "parallel_config.json").write_text(json.dumps(cfg))

    def masks(folder, n):
        rate = np.ones((12, 12), dtype=bool)
        crlb = np.ones((n, 12, 12), dtype=bool)
        crlb[0] = False
        if right in folder.parents:
            rate[2, 2] = False
            crlb[1:, 8, 9] = False
        return rate, crlb

    def one(folder, pattern):
        if "shp_counts" in pattern:
            return np.full((12, 12), 24)
        if "ps_pixels" in pattern:
            ps = np.zeros((24, 24), dtype="u1")
            if right in folder.parents:
                ps[4, 4] = 1
            return ps
        return np.ones((24, 24), dtype="f4")

    rng = np.random.default_rng(32)
    stack = rng.standard_normal((4, 24, 24, 2), dtype="f4").view("c8")[..., 0]
    stack += 4 * stack[:1]
    monkeypatch.setattr(replay, "_read", lambda path, window: stack[int(path)][window])
    monkeypatch.setattr(replay, "_one", one)
    monkeypatch.setattr(replay, "_masks", masks)
    rate, crlb = replay.replay(left, right)
    assert rate["reference"]["replay_rate"]
    assert not rate["candidate"]["replay_rate"]
    assert crlb["changed_bounds"] == 3 and crlb["different_neighbors"] == 0
    assert crlb["candidate"]["neighbors"] == 24 and (crlb["y"], crlb["x"]) == (8, 9)
    weights = np.zeros((24, 24))
    weights[1, 1] = 1
    assert replay._eigenvalue(stack, weights) == pytest.approx(1e-6)


@pytest.mark.parametrize(
    "backend, direct", [("jax", False), ("jax", True), ("cubecl", False)]
)
def test_profile_native_reader(tmp_path, monkeypatch, backend, direct):
    """Track the shared HDF5 decoder even when JAX links the block."""
    import json
    import sys
    from types import ModuleType

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks import profile_workflow as profile

    calls = []
    config = tmp_path / "profile.yaml"
    config.write_text(
        json.dumps(
            {
                "phase_linking": {"backend": backend},
                "worker_settings": {"h5_chunk_reader": direct},
            }
        )
    )
    monkeypatch.setitem(sys.modules, "dolphin_core", ModuleType("dolphin_core"))
    monkeypatch.setattr(
        profile.Recorder,
        "watch",
        lambda _, obj, name: calls.append((obj.__name__, name)),
    )
    monkeypatch.setattr(profile.atexit, "register", lambda *_: None)
    profile.install(config)
    assert ("PhaseStripes", "add") in calls
    assert ("InlinePS", "finish") in calls
    for name in ("decode_h5_chunks", "decode_h5_strip", "is_blank"):
        assert (("dolphin_core", name) in calls) == (direct or backend != "jax")
