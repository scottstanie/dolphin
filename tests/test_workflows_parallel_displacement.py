from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from dolphin import io
from dolphin.workflows import ensemble, parallel_displacement
from dolphin.workflows.config import (
    EnsembleOptions,
    ParallelDisplacementWorkflow,
    SegmentOptions,
)
from dolphin.workflows.segment import merge_timeseries, plan_segments


def _dates(days):
    return [datetime(2020, 12, 30) + timedelta(days=d) for d in days]


def _write(path, data, *, nodata=np.nan, units="meters", offset=0):
    path.parent.mkdir(exist_ok=True, parents=True)
    array = np.asarray(
        data, dtype=np.complex64 if np.iscomplexobj(data) else np.float32
    )
    io.write_arr(
        arr=array,
        output_name=path,
        nodata=nodata,
        units=units,
        geotransform=(100 + offset, 5, 0, 200, 0, -5),
        projection=32611,
    )
    return path


def test_plan_segments():
    days = _dates([0, 5, 6, 7, 10, 19, 20, 28])
    plan = plan_segments(days, SegmentOptions(segment_days=10, overlap_days=4))
    assert [(s.start, s.stop) for s in plan] == [(0, 5), (4, 7), (5, 8)]
    assert plan_segments(days, None)[0].dates == tuple(days)
    counts = SegmentOptions(segment_size=4, overlap_size=1)
    assert [(s.start, s.stop) for s in plan_segments(days, counts)] == [
        (0, 4),
        (3, 7),
        (6, 8),
    ]
    assert len(plan_segments(days[:4], counts)) == 1
    with pytest.raises(ValueError, match="Gap"):
        plan_segments(_dates([0, 1, 500]), SegmentOptions())
    with pytest.raises(ValueError, match="unique"):
        plan_segments(_dates([0, 0]), counts)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"segment_size": 2, "overlap_size": 2},
        {"overlap_size": 0},
        {"segment_size": 4},
        {"segment_days": 7, "overlap_days": 7},
        {"segment_size": 3, "overlap_size": 1, "segment_days": 20},
    ],
)
def test_invalid_options(kwargs):
    with pytest.raises(ValueError):
        SegmentOptions(**kwargs)


def _timeseries(tmp_path, segments, truth, fmt="%Y%m%d"):
    paths = []
    for seg in segments:
        group = []
        for idx, date in enumerate(seg.dates[1:], 1):
            name = f"{seg.dates[0]:{fmt}}_{date:{fmt}}.tif"
            arr = truth[seg.start + idx] - truth[seg.start]
            group.append(_write(tmp_path / seg.label / name, arr))
        paths.append(group[::-1])
    return paths


@pytest.mark.parametrize("overlap", [1, 2, 3])
@pytest.mark.parametrize("method", ["linear_blend", "mean"])
def test_multi_segment_merge(tmp_path, overlap, method):
    dates = _dates(np.arange(11).tolist())
    segments = plan_segments(
        dates, SegmentOptions(segment_size=4, overlap_size=overlap)
    )
    truth = np.arange(11)[:, None, None] ** 2 * np.arange(6).reshape(2, 3)
    fmt = "%Y%m%d%H%M%S"
    inputs = _timeseries(tmp_path, segments, truth, fmt)
    merged = merge_timeseries(inputs, segments, tmp_path / "out", method, fmt, (1, 2))
    assert merged[-1].name == "20201230000000_20210109000000.tif"
    assert_allclose([io.load_gdal(p) for p in merged], truth[1:])
    assert io.get_raster_units(merged[0]) == "meters"
    assert np.isnan(io.get_raster_nodata(merged[0]))


def test_feather_and_missing_ties(tmp_path):
    segs = plan_segments(
        _dates(range(6)), SegmentOptions(segment_size=4, overlap_size=2)
    )
    truth = np.arange(6)[:, None, None] * np.ones((1, 2, 3))
    inputs = _timeseries(tmp_path, segs, truth)
    # Overlap estimates [2,3] and [0,4] imply a 0.5 shift. Second
    # column has only one valid tie, third column none.
    for p in inputs[0][:2]:
        data = io.load_gdal(p)
        data[:, 2] = -999
        if p == inputs[0][0]:
            data[:, 1] = -999
        _write(p, data, nodata=-999)
    _write(inputs[1][-1], np.full((2, 3), 4))
    merged = merge_timeseries(inputs, segs, tmp_path / "out")
    result = np.stack([io.load_gdal(p) for p in merged])
    assert_allclose(result[:, 0, 0], [1, 1.5, 4, 2.5, 3.5])
    assert_allclose(result[:, 0, 1], [1, 2, 6, 4, 5])
    assert_allclose(result[:, 0, 2], [1, np.nan, np.nan, np.nan, np.nan])
    with pytest.raises(ValueError, match="Incomplete"):
        merge_timeseries([inputs[0], inputs[1][1:]], segs, tmp_path / "missing")
    _write(inputs[1][0], np.ones((2, 3)), offset=10)
    with pytest.raises(ValueError, match="grid"):
        merge_timeseries(inputs, segs, tmp_path / "shifted")


def test_sample_singular_scm():
    # A rank-one stack must preserve the exact phase history and amplitudes.
    phases = np.exp(1j * np.arange(11) * 0.49)
    data = phases[:, None, None] * np.arange(1, 36).reshape(5, 7)
    data[:, 2, 2] = np.nan
    rngs = [np.random.default_rng(i) for i in range(3)]
    draws = ensemble._sample_block(data, (1, 1), rngs)
    for member in draws:
        assert_allclose(abs(member), np.nan_to_num(abs(data[:, 1:-1, 1:-1])), rtol=1e-6)
        assert_allclose(member[:, 0, 0] / member[0, 0, 0], phases, atol=1e-6)
    assert not np.allclose(draws[0], draws[1])


def test_gaussian_kernel():
    # The same white-noise vector projected through an explicitly weighted
    # neighborhood must give the same phases for a non-square kernel.
    rng = np.random.default_rng(17)
    stack = rng.normal(size=(5, 3, 7)) + 1j * rng.normal(size=(5, 3, 7))
    sy, sx = 0.6, 1.8
    [draw] = ensemble._sample_block(stack, (1, 3), [np.random.default_rng(2)], (sy, sx))
    y, x = np.indices((3, 7))
    kernel = np.exp(-0.5 * (((y - 1) / sy) ** 2 + ((x - 3) / sx) ** 2))
    z = np.random.default_rng(2).standard_normal((21, 2), dtype=np.float32)
    v = stack.reshape(5, -1) @ (np.sqrt(kernel.ravel()) * (z[:, 0] + 1j * z[:, 1]))
    assert_allclose(draw[:, 0, 0], v / abs(v) * abs(stack[:, 1, 3]), atol=1e-6)


def test_reference_validation(tmp_path, monkeypatch, caplog):
    phase = _write(tmp_path / "phase.tif", [[0, 1]])
    cc = _write(tmp_path / "component.tif", [[0, 1]], nodata=0)
    out = SimpleNamespace(
        unwrapped_paths=[phase],
        timeseries_paths=[phase],
        conncomp_paths=[cc],
        reference_point=(0, 0),
    )
    cfg = SimpleNamespace(work_directory=tmp_path, create_dir_tree=lambda: None)
    monkeypatch.setattr(parallel_displacement.displacement, "run", lambda *a, **k: out)
    assert parallel_displacement._run_segment(cfg, False) is out
    assert "no component label in 1 of 1" in caplog.text
    _write(phase, [[np.nan, 1]])
    with pytest.raises(ValueError, match="Missing reference pixel"):
        parallel_displacement._run_segment(cfg, False)


def test_synthetic_files_halos_and_reproducibility(tmp_path):
    rng = np.random.default_rng(4)
    data = rng.normal(size=(4, 67, 68, 2)).astype("f").view("complex64")[..., 0]
    data[1, 1, 1] = 0
    data[2, 5, 5] = np.nan
    files = [
        _write(tmp_path / f"2024010{i + 1}.tif", s, nodata=0, units=None)
        for i, s in enumerate(data)
    ]
    opts = EnsembleOptions(n_members=2, seed=23, half_window={"x": 2, "y": 1})
    paths = ensemble.simulate_stacks(files, tmp_path / "a", opts)
    again = ensemble.simulate_stacks(
        files, tmp_path / "b", opts.model_copy(update={"n_members": 3})
    )
    [subset] = ensemble.simulate_stacks(
        files, tmp_path / "batch", opts, member_indices=range(1, 2)
    )
    for p, q in zip(subset, paths[1], strict=True):
        assert_allclose(io.load_gdal(p), io.load_gdal(q), atol=2e-5)
    for group, repeated in zip(paths, again[:2], strict=True):
        for orig, p, q in zip(files, group, repeated, strict=True):
            assert_array_equal(io.load_gdal(p), io.load_gdal(q))
            assert_allclose(
                abs(io.load_gdal(p)), np.nan_to_num(abs(io.load_gdal(orig))), rtol=2e-6
            )
            assert io.get_raster_gt(p) == io.get_raster_gt(orig)
    # First pixel of the second tile must use its left-hand neighbors.
    initial = io.load_gdal(paths[0][0])
    data[0, :, 63] += 100
    _write(files[0], data[0], nodata=0, units=None)
    modified = ensemble.simulate_stacks(files, tmp_path / "c", opts)
    new = io.load_gdal(modified[0][0])
    assert_array_equal(initial[:, :61], new[:, :61])
    assert not np.allclose(initial[:, 64], new[:, 64])


def test_synthetic_sample_spread(tmp_path):
    arrays = [
        [[100, 100, 100], [100, 100, 100]],
        [[1, 1, np.nan], [0, 2, np.nan]],
        [[3, np.nan, np.nan], [0, 4, 6]],
        [[5, np.nan, np.nan], [0, np.nan, 9]],
    ]
    observed, *members = [
        [_write(tmp_path / str(i) / "velocity.tif", a, units="meters / year")]
        for i, a in enumerate(arrays)
    ]
    std, count = ensemble.summarize_ensemble(
        observed, members, tmp_path / "out", (1, 2)
    )
    assert_array_equal(io.load_gdal(count[0]), [[3, 1, 0], [3, 2, 2]])
    assert_allclose(
        io.load_gdal(std[0]), [[2, np.nan, np.nan], [0, np.sqrt(2), 3 / np.sqrt(2)]]
    )
    assert io.get_raster_units(std[0]) == "meters / year"


def test_cfg_round_trip_and_child_options(tmp_path, slc_file_list):
    cfg = ParallelDisplacementWorkflow(
        cslc_file_list=slc_file_list,
        work_directory=tmp_path / "out",
        phase_linking={"ministack_size": 3},
        segment_options={"segment_size": 10, "overlap_size": 4},
        ensemble_options={"n_members": 2},
    )
    cfg.to_yaml(tmp_path / "config.yaml")
    restored = ParallelDisplacementWorkflow.from_yaml(tmp_path / "config.yaml")
    assert restored.model_dump() == cfg.model_dump()
    seg = plan_segments(_dates(range(10)), cfg.segment_options)[0]
    child = parallel_displacement._segment_config(
        cfg, seg, slc_file_list, tmp_path / "a", (1, 2), False
    )
    assert child.phase_linking.ministack_size == 10
    assert child.timeseries_options.reference_point == (1, 2)
    assert (
        child.timeseries_options._directory == tmp_path / "a" / seg.label / "timeseries"
    )
    assert cfg.timeseries_options.run_velocity
    cfg.segment_options = None
    child = parallel_displacement._segment_config(
        cfg, seg, slc_file_list, tmp_path / "b", None, True
    )
    assert child.phase_linking.ministack_size == 3


def test_shifted_slc_grid(tmp_path):
    samples = np.ones((3, 4), dtype=np.complex64)
    cfg = ParallelDisplacementWorkflow(
        cslc_file_list=[
            _write(tmp_path / f"2024010{i + 1}.tif", samples, offset=int(i == 1))
            for i in range(3)
        ],
        work_directory=tmp_path / "shifted",
    )
    with pytest.raises(ValueError, match="Input SLC grid"):
        parallel_displacement.run(cfg)
    assert not cfg.work_directory.exists()


def test_whirlwind_end_to_end(tmp_path):
    pytest.importorskip("whirlwind")
    rng = np.random.default_rng(213)
    shape = (72, 80)
    z = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    files = [
        _write(
            tmp_path / f"2024010{i + 1}.tif",
            z
            * np.exp(
                1j * (np.arange(shape[1]) * 0.001 * i + 0.15 * rng.normal(size=shape))
            ),
            nodata=0,
            units=None,
        )
        for i in range(6)
    ]
    cfg = ParallelDisplacementWorkflow(
        cslc_file_list=files,
        work_directory=tmp_path / "parallel",
        input_options={"wavelength": 0.055},
        phase_linking={
            "half_window": {"x": 3, "y": 3},
            "use_evd": True,
            "shp_method": "rect",
            "write_crlb": False,
        },
        ps_options={"amp_dispersion_threshold": 0},
        interferogram_network={"max_bandwidth": 2},
        timeseries_options={"num_parallel_blocks": 1},
        output_options={"add_overviews": False},
        segment_options={"segment_size": 4, "overlap_size": 2},
        ensemble_options={"n_members": 2, "batch_size": 1},
        unwrap_options={
            "unwrap_method": "whirlwind",
            "n_parallel_jobs": 1,
            "whirlwind_options": {"num_threads": 1},
        },
    )
    out = parallel_displacement.run(cfg)
    assert len(out.segments) == 2
    assert len(out.merged_timeseries_paths) == 5
    assert len(out.std_paths) == len(out.count_paths) == 6
    assert out.velocity_path.name == "velocity.tif"
    assert not list(cfg.work_directory.rglob("stack.tif"))
    for i, (std, count) in enumerate(zip(out.std_paths, out.count_paths, strict=True)):
        a, b = [io.load_gdal(paths[i]) for paths in out.member_products]
        valid = np.isfinite(a) & np.isfinite(b)
        assert valid.mean() > 0.65
        assert_allclose(
            io.load_gdal(std)[valid], abs(a[valid] - b[valid]) / np.sqrt(2), rtol=1e-6
        )
        assert io.load_gdal(std)[out.reference_point] == 0
        assert io.load_gdal(count)[out.reference_point] == 2
    cfg.ensemble_options.seed += 1
    with pytest.raises(ValueError, match="Configuration changed"):
        parallel_displacement.run(cfg)


def test_phase_correlation_against_direct_scm():
    # Every 3x3 window has the same complex SCM with off-diagonal
    # coefficient 0.6 exp(-i * 0.8). Compare to draws from its Cholesky
    # factor after the same phase normalization.
    first = np.ones((162, 162), dtype=np.complex64)
    second = (
        np.exp(0.8j) * (0.6 + 0.8 * np.exp(2j * np.pi * np.arange(162) / 3)) * first
    )
    stack = np.stack([first, second])
    [draw] = ensemble._sample_block(stack, (1, 1), [np.random.default_rng(471)])
    z = draw / np.abs(draw)
    estimated = (z[0] * z[1].conj()).mean()
    rng = np.random.default_rng(472)
    b = stack[:, :3, :3].reshape(2, 9)
    b /= np.linalg.norm(b, axis=1, keepdims=True)
    noise = rng.normal(size=(2, 50000, 2)).view(np.complex128)[..., 0]
    check = np.linalg.cholesky(b @ b.conj().T) @ noise
    check /= np.abs(check)
    assert_allclose(estimated, (check[0] * check[1].conj()).mean(), atol=0.02)
    assert abs((z[0, 1:] * z[0, :-1].conj()).mean()) < 0.02


def test_invalid_workflow_options(tmp_path, slc_file_list):
    for option in [
        {"ensemble_options": {"n_members": 1}},
        {"ensemble_options": {"gaussian_sigma": [0, 2]}},
        {"ensemble_options": {"half_window": {"y": 9, "x": 2}}},
        {"unwrap_options": {"run_unwrap": False}},
        {"timeseries_options": {"run_inversion": False}},
        {"output_options": {"extra_reference_date": "2022-01-03"}},
        {"n_workers": 0},
    ]:
        with pytest.raises(ValueError):
            ParallelDisplacementWorkflow(
                cslc_file_list=slc_file_list, work_directory=tmp_path, **option
            )
