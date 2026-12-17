import json
from concurrent.futures import Future
from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from opera_utils import get_dates
from scipy import ndimage

from dolphin import io
from dolphin.workflows import ensemble, parallel_displacement
from dolphin.workflows.config import (
    DisplacementWorkflow,
    EnsembleOptions,
    JackknifeOptions,
    ParallelDisplacementWorkflow,
    SegmentOptions,
    load_workflow,
    workflow_from_dict,
)
from dolphin.workflows.config._common import InputOptions, TimeseriesOptions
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
    merged, ties, residuals = merge_timeseries(
        inputs, segments, tmp_path / "out", method, fmt, (1, 2)
    )
    assert merged[-1].name == "20201230000000_20210109000000.tif"
    assert_allclose([io.load_gdal(p) for p in merged], truth[1:])
    assert io.get_raster_units(merged[0]) == "meters"
    assert np.isnan(io.get_raster_nodata(merged[0]))
    # Consistent segments align exactly on every shared date.
    assert len(ties) == len(residuals) == len(segments) - 1
    for tie, residual in zip(ties, residuals, strict=True):
        assert_array_equal(io.load_gdal(tie), overlap)
        assert_allclose(io.load_gdal(residual), 0, atol=1e-4)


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
    merged, [ties], [residual] = merge_timeseries(inputs, segs, tmp_path / "out")
    result = np.stack([io.load_gdal(p) for p in merged])
    assert_allclose(result[:, 0, 0], [1, 1.5, 4, 2.5, 3.5])
    assert_allclose(result[:, 0, 1], [1, 2, 6, 4, 5])
    assert_allclose(result[:, 0, 2], [1, np.nan, np.nan, np.nan, np.nan])
    # The two ties of the first column imply offsets of 2 and -1, each 1.5
    # from their median. One tie fits exactly and none leaves no residual.
    assert_array_equal(io.load_gdal(ties)[0], [2, 1, 0])
    assert_allclose(io.load_gdal(residual)[0], [1.5, 0, np.nan])
    with pytest.raises(ValueError, match="Incomplete"):
        merge_timeseries([inputs[0], inputs[1][1:]], segs, tmp_path / "missing")
    _write(inputs[1][0], np.ones((2, 3)), offset=10)
    with pytest.raises(ValueError, match="grid"):
        merge_timeseries(inputs, segs, tmp_path / "shifted")


@pytest.mark.parametrize("amplitude", ["matched", "observed"])
@pytest.mark.parametrize("shared", [True, False])
def test_sample_singular_scm(amplitude, shared):
    # A rank-one stack must preserve the exact phase history and amplitudes.
    phases = np.exp(1j * np.arange(11) * 0.49)
    data = phases[:, None, None] * np.arange(1, 36).reshape(5, 7)
    data[:, 2, 2] = np.nan
    rngs = [np.random.default_rng(i) for i in range(3)]
    noise = ensemble.shared_noise(rngs, (1, 1)) if shared else rngs
    draws = ensemble._sample_block(data, (1, 1), noise, amplitude=amplitude)
    for member in draws:
        assert_allclose(abs(member), np.nan_to_num(abs(data[:, 1:-1, 1:-1])), rtol=1e-5)
        assert_allclose(member[:, 0, 0] / member[0, 0, 0], phases, atol=1e-5)
    assert not np.allclose(draws[0], draws[1])


def test_matched_power_keeps_missing_samples():
    rng = np.random.default_rng(3)
    data = rng.normal(size=(6, 9, 9, 2)).view(np.complex128)[..., 0]
    data[2, 4, 4] = 0
    noise = ensemble.shared_noise([rng], (1, 1))
    [draw] = ensemble._sample_block(data, (1, 1), noise)
    assert draw[2, 3, 3] == 0
    inner = data[:, 1:-1, 1:-1]
    assert_allclose((abs(draw) ** 2).sum(0), (abs(inner) ** 2).sum(0), rtol=1e-5)
    # Unlike the observed mode, the amplitude history itself is redrawn.
    assert not np.allclose(abs(draw), abs(inner), rtol=0.05)


def _oversampled_stack(rng, n_dates=8, coherence=0.5, size=300):
    """Acquisitions coherent with the first, with speckle shared by neighbors."""
    white = rng.normal(size=(n_dates, size, size, 2)).view(np.complex128)[..., 0]
    white[1:] = coherence * white[0] + np.sqrt(1 - coherence**2) * white[1:]
    kernel = np.array([0.5, 1.0, 0.5])
    for axis in (1, 2):
        white = ndimage.convolve1d(white, kernel, axis=axis, mode="wrap")
    return white


@pytest.mark.parametrize(
    ("shared", "low", "high"), [(True, 0.85, 1.2), (False, 0, 0.75)]
)
def test_spread_matches_sampling_error(shared, low, high):
    # The phase of a 15 x 15 multilook varies between windows by its true
    # sampling error. A calibrated member spread must match that.
    rng = np.random.default_rng(77)
    stack = _oversampled_stack(rng)

    def phase(z):
        ifg = z[..., 0, :, :] * z[..., 1, :, :].conj()
        looks = ifg.reshape(*ifg.shape[:-2], 20, 15, 20, 15).sum(axis=(-3, -1))
        return np.angle(looks)

    truth = phase(stack).std()
    rngs = list(rng.spawn(24))
    noise = ensemble.shared_noise(rngs, (2, 2)) if shared else rngs
    members = ensemble._sample_block(
        np.pad(stack, ((0, 0), (2, 2), (2, 2))), (2, 2), noise
    )
    spread = np.sqrt(phase(members).var(axis=0, ddof=1).mean())
    # Independent draws at each pixel count every pixel as a look and
    # underestimate the error of oversampled data.
    assert low < spread / truth < high


def test_gaussian_kernel():
    # The same white-noise vector projected through an explicitly weighted
    # neighborhood must give the same phases for a non-square kernel.
    rng = np.random.default_rng(17)
    stack = rng.normal(size=(5, 3, 7)) + 1j * rng.normal(size=(5, 3, 7))
    sy, sx = 0.6, 1.8
    [draw] = ensemble._sample_block(
        stack, (1, 3), [np.random.default_rng(2)], (sy, sx), amplitude="observed"
    )
    y, x = np.indices((3, 7))
    kernel = np.exp(-0.5 * (((y - 1) / sy) ** 2 + ((x - 3) / sx) ** 2))
    z = np.random.default_rng(2).standard_normal((21, 2), dtype=np.float32)
    v = stack.reshape(5, -1) @ (np.sqrt(kernel.ravel()) * (z[:, 0] + 1j * z[:, 1]))
    assert_allclose(draw[:, 0, 0], v / abs(v) * abs(stack[:, 1, 3]), atol=1e-6)


def test_reference_validation(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(parallel_displacement.logger, "propagate", True)
    phase = _write(tmp_path / "phase.tif", [[0, 1]])
    cc = _write(tmp_path / "component.tif", [[0, 1]], nodata=0)
    out = SimpleNamespace(
        unwrapped_paths=[phase],
        timeseries_paths=[phase],
        conncomp_paths=[cc],
        reference_point=(0, 0),
    )
    cfg = SimpleNamespace(
        work_directory=tmp_path,
        create_dir_tree=lambda: None,
        timeseries_options=SimpleNamespace(run_inversion=True),
    )
    monkeypatch.setattr(parallel_displacement.displacement, "run", lambda *a, **k: out)
    assert parallel_displacement._run_segment(cfg, False) is out
    assert "no component label in 1 of 1" in caplog.text
    _write(phase, [[np.nan, 1]])
    with pytest.raises(ValueError, match="Missing reference pixel"):
        parallel_displacement._run_segment(cfg, False)
    # No reference exists yet when a segment stops after unwrapping.
    cfg.timeseries_options.run_inversion = False
    assert parallel_displacement._run_segment(cfg, False) is out


@pytest.mark.parametrize("noise", ["shared", "independent"])
@pytest.mark.parametrize("amplitude", ["observed", "matched"])
def test_synthetic_files_halos_and_reproducibility(tmp_path, noise, amplitude):
    rng = np.random.default_rng(4)
    data = rng.normal(size=(4, 67, 68, 2)).astype("f").view("complex64")[..., 0]
    data[1, 1, 1] = 0
    data[2, 5, 5] = np.nan
    files = [
        _write(tmp_path / f"2024010{i + 1}.tif", s, nodata=0, units=None)
        for i, s in enumerate(data)
    ]
    opts = EnsembleOptions(
        n_members=2,
        seed=23,
        half_window={"x": 2, "y": 1},
        noise=noise,
        amplitude=amplitude,
    )
    paths = ensemble.simulate_stacks(files, tmp_path / "a", opts)
    again = ensemble.simulate_stacks(
        files, tmp_path / "b", opts.model_copy(update={"n_members": 3})
    )
    [subset] = ensemble.simulate_stacks(
        files, tmp_path / "batch", opts, member_indices=[1]
    )
    for p, q in zip(subset, paths[1], strict=True):
        assert_array_equal(io.load_gdal(p), io.load_gdal(q))
    for group, repeated in zip(paths, again[:2], strict=True):
        for orig, p, q in zip(files, group, repeated, strict=True):
            assert_array_equal(io.load_gdal(p), io.load_gdal(q))
            if amplitude == "observed":
                assert_allclose(
                    abs(io.load_gdal(p)),
                    np.nan_to_num(abs(io.load_gdal(orig))),
                    rtol=2e-6,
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


@pytest.mark.parametrize("noise", ["shared", "independent"])
@pytest.mark.parametrize("amplitude", ["matched", "observed"])
def test_cached_draws_match_streamed(tmp_path, noise, amplitude):
    """Keep the masks, seed sequence and halos identical across multiple blocks."""
    import rasterio

    data = np.random.default_rng(19).normal(size=(4, 69, 72, 2)).astype("f")
    data = data.view("complex64")[..., 0]
    data[:, 10, 0] = 1j
    data[0, 64, 64] = np.nan
    data[1, 62, 65] = 0
    files = [
        _write(tmp_path / f"2024020{i + 1}.tif", z, nodata=0, units=None)
        for i, z in enumerate(data)
    ]
    cache = ensemble.cache_input_stack(files, tmp_path)
    assert cache.samples.stat().st_size == data.nbytes
    opts = EnsembleOptions(
        n_members=3,
        seed=2638,
        noise=noise,
        amplitude=amplitude,
        half_window={"y": 2, "x": 1},
        gaussian_sigma=(2.5, 1.5),
    )
    for i in [0, 2]:
        [baseline] = ensemble.simulate_stacks(
            files, tmp_path / "old", opts, member_indices=[i]
        )
        [candidate] = ensemble.simulate_stacks(
            files, tmp_path / "new", opts, member_indices=[i], input_cache=cache
        )
        for a, b in zip(baseline, candidate, strict=True):
            with rasterio.open(a) as left, rasterio.open(b) as right:
                assert left.transform == right.transform
                assert left.crs == right.crs
                assert_array_equal(left.read_masks(1), right.read_masks(1))
                assert_array_equal(left.read(1).view("u1"), right.read(1).view("u1"))
    with pytest.raises(ValueError, match="ordered SLCs"):
        ensemble.simulate_stacks(
            files[::-1], tmp_path / "wrong", opts, input_cache=cache
        )


def test_simulation_cache_survives_batches(tmp_path, monkeypatch):
    """Cache once per workflow, only if a member actually needs a simulation."""
    files = [
        _write(tmp_path / f"2024030{i}.tif", np.ones((4, 5), "complex64"))
        for i in range(1, 5)
    ]
    root = tmp_path / "work"
    cfg = ParallelDisplacementWorkflow(
        cslc_file_list=files,
        work_directory=root,
        ensemble_options={"n_members": 3, "batch_size": 1, "cache_input": True},
        timeseries_options={"reference_point": [0, 0]},
    )
    dates = [get_dates(p)[0] for p in files]
    caches = []
    original = ensemble.simulate_stacks

    def simulate(*args, **kwargs):
        path = kwargs["input_cache"].samples
        assert path.is_file()
        caches.append(path)
        return original(*args, **kwargs)

    def merge(cfg, _segs, _results, directory):
        paths = parallel_displacement._product_paths(cfg, dates, directory)
        for path in paths:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        return paths, parallel_displacement.MergedPaths([], [], [])

    monkeypatch.setattr(ensemble, "simulate_stacks", simulate)
    monkeypatch.setattr(ensemble, "summarize_ensemble", lambda *a: ([], []))
    monkeypatch.setattr(parallel_displacement, "_run_segment", lambda *a: None)
    monkeypatch.setattr(parallel_displacement, "_merge", merge)
    parallel_displacement.run(cfg)
    assert len(caches) == 3 and len(set(caches)) == 1
    assert not caches[0].parent.exists()

    def unexpected(*args, **kwargs):
        pytest.fail("Repeated reads of completed ensemble")

    monkeypatch.setattr(ensemble, "cache_input_stack", unexpected)
    parallel_displacement.run(cfg)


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
    expected = np.array([[2, np.nan, np.nan], [0, np.sqrt(2), 3 / np.sqrt(2)]])
    assert_allclose(io.load_gdal(std[0]), expected)
    assert io.get_raster_units(std[0]) == "meters / year"
    # Delete-a-group replicates: sqrt((n - 1) / n * sum of squared deviations).
    [jk], [jk_count] = ensemble.summarize_ensemble(
        observed, members, tmp_path / "out", (1, 2), jackknife=True
    )
    assert jk.name == "velocity_jackknife_std.tif"
    assert jk_count.name == "velocity_jackknife_count.tif"
    n = np.array([[3, 1, 0], [3, 2, 2]])
    assert_array_equal(io.load_gdal(jk_count), n)
    assert_allclose(
        io.load_gdal(jk), np.where(n == 3, expected * 2 / np.sqrt(3), np.nan)
    )


def test_jackknife_subsets():
    interleaved = parallel_displacement.jackknife_subsets(
        7, JackknifeOptions(n_groups=3)
    )
    assert [list(k) for k in interleaved] == [
        [0, 2, 3, 5, 6],
        [0, 1, 3, 4, 6],
        [0, 1, 2, 4, 5],
    ]
    blocks = parallel_displacement.jackknife_subsets(
        7, JackknifeOptions(n_groups=3, contiguous=True)
    )
    assert [list(k) for k in blocks] == [
        [0, 3, 4, 5, 6],
        [0, 1, 2, 5, 6],
        [0, 1, 2, 3, 4],
    ]


def test_run_honors_parallel_options(tmp_path, slc_file_list, monkeypatch):
    # `dolphin run` once ran ordinary displacement on these files and
    # silently dropped the extra sections.
    import sys

    from dolphin.cli import main

    args = {"cslc_file_list": slc_file_list, "work_directory": tmp_path / "out"}
    plain = tmp_path / "plain.yaml"
    DisplacementWorkflow(**args).to_yaml(plain)
    segmented = tmp_path / "segmented.yaml"
    ParallelDisplacementWorkflow(**args, segment_options={}).to_yaml(segmented)

    assert type(load_workflow(plain)) is DisplacementWorkflow
    cfg = load_workflow(segmented)
    assert type(cfg) is ParallelDisplacementWorkflow
    assert cfg.segment_options.segment_days == 456
    assert type(workflow_from_dict(args)) is DisplacementWorkflow
    assert type(workflow_from_dict(dict(args, segment_options={}))) is type(cfg)
    with pytest.raises(TypeError, match="mapping"):
        workflow_from_dict(None)
    for key in ["segment_options", "ensemble_options", "jackknife_options"]:
        with pytest.raises(ValueError, match="ParallelDisplacementWorkflow"):
            DisplacementWorkflow(**args, **{key: {}})
        DisplacementWorkflow(**args, **{key: None})
    with pytest.raises(ValueError, match="ParallelDisplacementWorkflow"):
        DisplacementWorkflow.from_yaml(segmented)

    calls = []
    monkeypatch.setattr(
        parallel_displacement, "run", lambda *_, **__: calls.append("parallel")
    )
    monkeypatch.setattr(
        parallel_displacement.displacement,
        "run",
        lambda *_, **__: calls.append("ordinary"),
    )
    for path in [plain, segmented]:
        monkeypatch.setattr(sys, "argv", ["dolphin", "run", str(path)])
        main()
    assert calls == ["ordinary", "parallel"]


@pytest.mark.parametrize("n_members", [3, 2])
def test_member_without_reference_is_left_out(
    tmp_path, slc_file_list, monkeypatch, n_members
):
    """One synthetic member that loses the reference must not end the run."""
    cfg = ParallelDisplacementWorkflow(
        cslc_file_list=slc_file_list,
        work_directory=tmp_path / "work",
        timeseries_options={"reference_point": [0, 0]},
        ensemble_options={"n_members": n_members},
    )
    fmt = cfg.input_options.cslc_date_fmt
    dates = [get_dates(p, fmt=fmt)[0] for p in cfg.cslc_file_list]
    solved = []

    def run_segment(child, _debug):
        if "member_001" in child.work_directory.parts:
            raise parallel_displacement.MissingReferenceError("Missing reference pixel")
        solved.append(child.work_directory.parent.name)
        return child.work_directory

    def merge(cfg, _segments, _results, directory):
        products = parallel_displacement._product_paths(cfg, dates, directory)
        for path in products:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        return products, parallel_displacement.MergedPaths([], [], [])

    monkeypatch.setattr(parallel_displacement, "_run_segment", run_segment)
    monkeypatch.setattr(parallel_displacement, "_merge", merge)
    monkeypatch.setattr(parallel_displacement, "_check_input_grid", lambda _: None)
    monkeypatch.setattr(
        parallel_displacement.ensemble,
        "simulate_stacks",
        lambda files, *a, member_indices, **k: [files] * len(member_indices),
    )
    monkeypatch.setattr(
        parallel_displacement.ensemble, "summarize_ensemble", lambda *a, **k: ([], [])
    )
    if n_members == 2:
        with pytest.raises(ValueError, match="fewer than two"):
            parallel_displacement.run(cfg)
        return
    out = parallel_displacement.run(cfg)
    assert out.failed_members == [1]
    assert solved == ["observed", "member_000", "member_002"]
    assert [p[0].parts[-3] for p in out.member_products] == ["member_000", "member_002"]
    note = cfg.work_directory / "member_001" / "failed.txt"
    assert "Missing reference pixel" in note.read_text()
    # A repeat neither solves the finished members nor retries the lost one.
    solved.clear()
    again = parallel_displacement.run(cfg)
    assert solved == ["observed"]
    assert again.failed_members == [1]
    assert len(again.member_products) == 2
    # Interrupted merges can leave a complete set of empty files.
    (again.member_products[0][0].parent / ".complete").unlink()
    solved.clear()
    parallel_displacement.run(cfg)
    assert solved == ["observed", "member_000"]
    manifest = cfg.work_directory / "parallel_config.json"
    prior = json.loads(manifest.read_text())
    del prior["ensemble_options"]["noise"]
    manifest.write_text(json.dumps(prior))
    with pytest.raises(ValueError, match="Legacy ensemble"):
        parallel_displacement.run(cfg)


def test_lost_reference_does_not_hide_other_worker_failure():
    missing, failed = Future(), Future()
    missing.set_exception(parallel_displacement.MissingReferenceError("missing"))
    failed.set_exception(OSError("write failed"))
    with pytest.raises(OSError, match="write failed"):
        parallel_displacement._member_results([missing, failed])


def test_jackknife_temporal_gap_fails_before_solve(tmp_path):
    files = [
        _write(tmp_path / f"2024010{i}.tif", np.ones((3, 3), dtype="complex64"))
        for i in range(1, 7)
    ]
    work = tmp_path / "runs"
    cfg = ParallelDisplacementWorkflow(
        cslc_file_list=files,
        work_directory=work,
        segment_options={"segment_days": 2, "overlap_days": 1},
        jackknife_options={"n_groups": 2, "contiguous": True},
        timeseries_options={"run_velocity": True},
    )
    with pytest.raises(ValueError, match="Gap"):
        parallel_displacement.run(cfg)
    assert not (work / "parallel_config.json").exists()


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
        cfg, seg, slc_file_list, tmp_path / "b", None, True, invert=False
    )
    assert child.phase_linking.ministack_size == 3
    assert not child.timeseries_options.run_inversion
    # Omitting the section keeps the ordinary sequential estimator.
    plain = ParallelDisplacementWorkflow(
        cslc_file_list=slc_file_list,
        work_directory=tmp_path / "out",
        ensemble_options={"n_members": 2},
    )
    assert plain.segment_options is None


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
            "uncertainty_block_grid": (3, 3),
        },
        ps_options={"amp_dispersion_threshold": 0},
        interferogram_network={"max_bandwidth": 2},
        timeseries_options={"num_parallel_blocks": 1},
        output_options={"add_overviews": False},
        segment_options={"segment_size": 4, "overlap_size": 2},
        ensemble_options={"n_members": 2, "batch_size": 1},
        jackknife_options={"n_groups": 2},
        unwrap_options={
            "unwrap_method": "whirlwind",
            "n_parallel_jobs": 1,
            "whirlwind_options": {"num_threads": 1},
        },
    )
    out = parallel_displacement.run(cfg)
    assert len(out.segments) == 2
    assert len(out.merged_timeseries_paths) == 5
    # Both segments were unwrapped before one reference was chosen for all.
    selected = (
        cfg.work_directory / "observed/reference/reference_point.txt"
    ).read_text()
    assert tuple(map(int, selected.split(","))) == tuple(out.reference_point)
    for seg_out in out.segment_outputs:
        assert tuple(seg_out.reference_point) == tuple(out.reference_point)
        local = seg_out.phase_uncertainty_files
        assert len(local) == 10
        factors = [p for p in local if p.name.startswith("phase_factor_")]
        assert io.get_raster_metadata(factors[0])["block_grid"] == "3 3"
        assert np.isnan(io.get_raster_nodata(factors[0]))
        f = np.stack([io.load_gdal(p, band=None) for p in factors])
        assert f.shape == (4, 9, *shape)
        valid = np.isfinite(f).all(axis=(0, 1))
        assert valid.mean() > 0.6
        assert np.all(f[0, :, valid] == 0)
        for i, path in enumerate(p for p in local if p.name.startswith("phase_std_")):
            assert_allclose(io.load_gdal(path), np.linalg.norm(f[i], axis=0), rtol=1e-6)
        [rate] = [p for p in local if p.name.startswith("phase_rate_std_")]
        # The OLS fit excludes the primary. For three daily secondaries its
        # annual slope is the endpoint difference times 365.25/2.
        expected = np.linalg.norm(f[3] - f[1], axis=0) * (365.25 / 2)
        assert_allclose(io.load_gdal(rate), expected, rtol=1e-6)
    assert len(list(cfg.work_directory.rglob("phase_uncertainty"))) == 2
    [ties] = out.join_tie_count_paths
    assert io.load_gdal(ties)[out.reference_point] == 2
    assert io.load_gdal(out.join_residual_paths[0])[out.reference_point] == 0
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
    # Each replicate keeps the first date and half of the other five.
    kept = [len(group) - 1 for group in out.jackknife_products]
    assert sorted(kept) == [2, 3]
    a, b = [io.load_gdal(group[-1]) for group in out.jackknife_products]
    valid = np.isfinite(a) & np.isfinite(b)
    assert valid.mean() > 0.65
    assert out.jackknife_velocity_std_path.name == "velocity_jackknife_std.tif"
    assert_allclose(
        io.load_gdal(out.jackknife_velocity_std_path)[valid],
        abs(a[valid] - b[valid]) / 2,
        rtol=1e-5,
    )
    # A repeat finds every product and solves nothing again.
    stamps = {p: p.stat().st_mtime_ns for p in cfg.work_directory.rglob("*.tif")}
    parallel_displacement.run(cfg)
    changed = [
        p
        for p, t in stamps.items()
        if p.stat().st_mtime_ns != t and "uncertainty" not in p.parts
    ]
    assert not [p for p in changed if "merged_timeseries" not in p.parts], changed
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
        {"jackknife_options": {"n_groups": 1}},
        {"jackknife_options": {}, "timeseries_options": {"run_velocity": False}},
        {"jackknife_options": {"n_groups": len(slc_file_list)}},
        {"ensemble_options": {"noise": "white"}},
    ]:
        with pytest.raises(ValueError):
            ParallelDisplacementWorkflow(
                cslc_file_list=slc_file_list, work_directory=tmp_path, **option
            )


def test_reference_requires_support_in_every_segment(tmp_path):
    quality = [
        _write(tmp_path / "20240101.tif", [[1, 0.91, 0.5, 0.4]]),
        _write(tmp_path / "20240102.tif", [[1, np.nan, 0.7, 0.8]]),
    ]
    # Best pixel has no label, second has no quality in the second segment.
    component = _write(tmp_path / "cc.tif", [[0, 1, 1, 1]], nodata=0)
    outputs = [
        SimpleNamespace(stitched_temp_coh_file=f, conncomp_paths=[component])
        for f in quality
    ]
    cfg = SimpleNamespace(
        timeseries_options=TimeseriesOptions(block_shape=(4, 4), num_parallel_blocks=1),
        input_options=InputOptions(),
    )
    ref = parallel_displacement._select_reference(cfg, outputs, tmp_path / "ref")
    assert tuple(ref) == (0, 2)
    _write(component, [[0, 0, 0, 0]], nodata=0)
    with pytest.raises(parallel_displacement.timeseries.ReferencePointError):
        parallel_displacement._select_reference(cfg, outputs, tmp_path / "empty")


@pytest.mark.parametrize("n, groups", [(3, 2), (4, 2)])
def test_jackknife_needs_two_secondary_dates(slc_file_list, n, groups):
    with pytest.raises(ValueError, match="two non-reference dates"):
        ParallelDisplacementWorkflow(
            cslc_file_list=slc_file_list[:n], jackknife_options={"n_groups": groups}
        )
