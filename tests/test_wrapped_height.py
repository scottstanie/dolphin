"""Test the whirlwind height model on simulated networks with known heights."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from dolphin import io, unwrap
from dolphin.unwrap._constants import WHIRLWIND_HEIGHT_FILENAME
from dolphin.unwrap._height import (
    MIN_DATES,
    _network,
    _regularize,
    _search,
    estimate_height,
)
from dolphin.workflows import UnwrapOptions, WhirlwindHeightOptions, WhirlwindOptions

FMT = "%Y%m%d%H%M%S"
# Phase of each acquisition in radians per meter of height
PHASE_PER_METER = np.array(
    [0, 0.07, 0.26, 0.1, 0.02, -0.28, 0.15, 0.34, -0.17, 0.1, 0.13, 0.41]
)

pytestmark = pytest.mark.filterwarnings(
    "ignore::rasterio.errors.NotGeoreferencedWarning",
)


def _acquisition_dates() -> list[datetime]:
    """Make dates with a repeat interval that drifts by seconds."""
    start = datetime(2020, 1, 27, 13)
    return [
        start + timedelta(seconds=255400 * k + k * k)
        for k in range(len(PHASE_PER_METER))
    ]


def _nearest_two_network(tmp_path: Path):
    """Make the two-nearest-neighbor network and its coefficients and lags."""
    dates = [d.strftime(FMT) for d in _acquisition_dates()]
    files, coefficients, lags = [], [], []
    for i, ref in enumerate(dates):
        for j in range(i + 1, min(i + 3, len(dates))):
            files.append(tmp_path / f"{ref}_{dates[j]}.int.tif")
            coefficients.append(PHASE_PER_METER[i] - PHASE_PER_METER[j])
            # Lag in repeat intervals
            lags.append(j - i)

    options = WhirlwindHeightOptions(
        phase_per_meter=dict(zip(dates, PHASE_PER_METER, strict=True)),
        max_height=90,
        reference_radius=36,
    )
    return files, np.array(coefficients), np.array(lags), options


@pytest.fixture()
def step_network(tmp_path):
    """Write interferograms of a height step with a velocity ramp.

    The step adds up to several cycles between adjacent pixels. The velocity
    changes linearly across the columns.
    """
    files, coefficients, lags, options = _nearest_two_network(tmp_path)
    shape = (96, 98)
    height = np.zeros(shape, np.float32)
    height[31:65, 32:66] = -38
    rate = np.linspace(-0.4, 0.4, shape[1])
    temp_coh_file = tmp_path / "temporal_coherence.tif"
    io.write_arr(arr=np.ones(shape, np.float32), output_name=temp_coh_file)
    phases = []
    for path, coefficient, lag in zip(files, coefficients, lags, strict=True):
        phase = coefficient * height - lag * rate
        phases.append(phase)
        io.write_arr(arr=np.exp(1j * phase).astype("complex64"), output_name=path)
    return files, phases, temp_coh_file, options


def _run(files, temp_coh_file, output_path, unwrap_options):
    return unwrap.run(
        files,
        [temp_coh_file] * len(files),
        output_path,
        temporal_coherence_filename=temp_coh_file,
        unwrap_options=unwrap_options,
        file_date_fmt=FMT,
        nlooks=25,
    )


def test_search_is_independent_of_constant_velocity(tmp_path):
    """Recover each height when each pixel also has a different phase rate."""
    files, coefficients, lags, options = _nearest_two_network(tmp_path)
    true_height = np.array([-66.0, -35.5, 0.0, 17.0, 22.5, 59.0])
    rate = np.array([1.0, -4.0, -6.0, 3.0, -2.0, -0.1])
    phase = coefficients[:, None] * true_height - lags[:, None] * rate
    phasors = np.exp(1j * phase).astype("complex64")

    coef, groups = _network(files, options, FMT)
    np.testing.assert_allclose(coef, coefficients)
    height, supported = _search(phasors, coef, groups, options)

    assert supported.all()
    np.testing.assert_allclose(height, true_height, atol=0.025)


def test_network_needs_minimum_number_of_dates(tmp_path):
    """Reject a network with fewer dates than the minimum."""
    files, _, _, options = _nearest_two_network(tmp_path)
    # The first six interferograms use four dates
    with pytest.raises(ValueError, match=f"at least {MIN_DATES} dates"):
        _network(files[:6], options, FMT)


def test_network_needs_phase_per_meter_of_each_date(tmp_path):
    """Reject a network when a date has no value in `phase_per_meter`."""
    files, _, _, options = _nearest_two_network(tmp_path)
    options.phase_per_meter.popitem()
    with pytest.raises(ValueError, match="no value for"):
        _network(files, options, FMT)


def test_network_needs_equal_lags(tmp_path):
    """Reject a single-reference network, in which all lags are different."""
    _, _, _, options = _nearest_two_network(tmp_path)
    dates = [d.strftime(FMT) for d in _acquisition_dates()]
    files = [tmp_path / f"{dates[0]}_{sec}.int.tif" for sec in dates[1:]]
    with pytest.raises(ValueError, match="equal lags"):
        _network(files, options, FMT)


def test_equal_coefficients_are_not_identifiable(tmp_path):
    """Reject lag groups in which all interferograms have one coefficient."""
    files, coefficients, _, options = _nearest_two_network(tmp_path)
    _, groups = _network(files, options, FMT)
    phasors = np.ones((len(files), 1), dtype="complex64")
    with pytest.raises(ValueError, match="not identifiable"):
        _search(phasors, np.zeros_like(coefficients), groups, options)


def test_phase_per_meter_proportional_to_time_is_not_identifiable(tmp_path):
    """Reject baselines that grow linearly, which have the phase of a velocity."""
    files, _, _, _ = _nearest_two_network(tmp_path)
    dates = _acquisition_dates()
    seconds = [(d - dates[0]).total_seconds() for d in dates]
    options = WhirlwindHeightOptions(
        phase_per_meter={
            d.strftime(FMT): 1e-6 * s for d, s in zip(dates, seconds, strict=True)
        },
        max_height=90,
    )
    coef, groups = _network(files, options, FMT)
    phasors = np.ones((len(files), 1), dtype="complex64")
    with pytest.raises(ValueError, match="not identifiable"):
        _search(phasors, coef, groups, options)


def test_regularize_rejects_isolated_heights_and_keeps_steps():
    """Remove a small patch above one fringe, and keep a large step and its corner."""
    height = np.zeros((120, 100), dtype=np.float32)
    height[9:14, 9:14] = 80
    height[40:82, 30:71] = -45
    supported = np.ones(height.shape, dtype=bool)
    # One fringe is 2 pi / 0.5 = 12.6 m
    coef = np.array([-0.5, 0.2])

    result = _regularize(height, supported, coef, neighbor_height_tolerance=3.5)

    assert result[11, 11] == 0
    assert result[65, 55] == -45
    assert result[40, 30] == -45


def test_estimate_height_does_not_depend_on_block_size(step_network):
    """Estimate the step height, with the same result for each block size."""
    files, _, temp_coh_file, options = step_network

    height, coefficients = estimate_height(files, temp_coh_file, options, FMT)
    tiled, _ = estimate_height(files, temp_coh_file, options, FMT, block_size=37)

    np.testing.assert_allclose(tiled, height, atol=1e-4)
    assert np.median(height[35:60, 35:60]) == pytest.approx(-38, abs=0.5)
    assert set(coefficients) == set(files)


def test_run_requires_whirlwind_and_temporal_coherence(step_network, tmp_path):
    """Reject a height model for another unwrapper or without temporal coherence."""
    files, _, temp_coh_file, options = step_network
    whirlwind_options = WhirlwindOptions(height_model=options)

    snaphu = UnwrapOptions(unwrap_method="snaphu", whirlwind_options=whirlwind_options)
    with pytest.raises(ValueError, match="requires the whirlwind unwrap method"):
        _run(files, temp_coh_file, tmp_path, snaphu)

    whirlwind = UnwrapOptions(
        unwrap_method="whirlwind", whirlwind_options=whirlwind_options
    )
    with pytest.raises(ValueError, match="requires the temporal coherence"):
        unwrap.run(
            files,
            [temp_coh_file] * len(files),
            tmp_path,
            unwrap_options=whirlwind,
            file_date_fmt=FMT,
        )


def test_unwrap_requires_matching_height_correction(step_network, tmp_path):
    """Reject one interferogram when the model and the correction do not agree."""
    files, _, temp_coh_file, options = step_network
    out_file = tmp_path / "out.unw.tif"
    correction = (np.zeros((96, 98), np.float32), 0.1)

    with_model = UnwrapOptions(
        unwrap_method="whirlwind",
        whirlwind_options=WhirlwindOptions(height_model=options),
    )
    with pytest.raises(ValueError, match="needs all interferograms"):
        unwrap.unwrap(files[0], temp_coh_file, out_file, 25, unwrap_options=with_model)

    snaphu = UnwrapOptions(unwrap_method="snaphu")
    with pytest.raises(ValueError, match="requires the whirlwind unwrap method"):
        unwrap.unwrap(
            files[0],
            temp_coh_file,
            out_file,
            25,
            unwrap_options=snaphu,
            height_correction=correction,
        )


def test_run_unwraps_height_steps(step_network, tmp_path):
    """Unwrap to the simulated phase, with the height phase in the outputs."""
    pytest.importorskip("whirlwind")
    files, phases, temp_coh_file, options = step_network
    unwrap_options = UnwrapOptions(
        unwrap_method="whirlwind",
        n_parallel_jobs=2,
        whirlwind_options=WhirlwindOptions(height_model=options),
    )
    output_path = tmp_path / "unwrapped"
    output_path.mkdir()

    unw_paths, _ = _run(files, temp_coh_file, output_path, unwrap_options)

    for path, expected in zip(unw_paths, phases, strict=True):
        unw = io.load_gdal(path)
        np.testing.assert_allclose(
            unw - unw[0, 0], expected - expected[0, 0], atol=1e-4
        )
    height = io.load_gdal(output_path / WHIRLWIND_HEIGHT_FILENAME)
    assert np.median(height[35:60, 35:60]) == pytest.approx(-38, abs=0.5)


def test_run_restart_needs_the_same_height_settings(step_network, tmp_path):
    """Repeat a removed output exactly, and reject a restart with other settings."""
    pytest.importorskip("whirlwind")
    files, _, temp_coh_file, options = step_network
    unwrap_options = UnwrapOptions(
        unwrap_method="whirlwind",
        n_parallel_jobs=2,
        whirlwind_options=WhirlwindOptions(height_model=options),
    )
    output_path = tmp_path / "unwrapped"
    output_path.mkdir()

    unw_paths, _ = _run(files, temp_coh_file, output_path, unwrap_options)
    first = io.load_gdal(unw_paths[0])
    unw_paths[0].unlink()
    _run(files, temp_coh_file, output_path, unwrap_options)
    np.testing.assert_array_equal(first, io.load_gdal(unw_paths[0]))

    unwrap_options.whirlwind_options.height_model = options.model_copy(
        update={"max_height": 80.0}
    )
    with pytest.raises(ValueError, match="settings differ"):
        _run(files, temp_coh_file, output_path, unwrap_options)

    unwrap_options.whirlwind_options.height_model = None
    with pytest.raises(ValueError, match="settings differ"):
        _run(files, temp_coh_file, output_path, unwrap_options)


@pytest.mark.parametrize("mask_band", [False, True])
def test_input_nodata_is_kept_with_height_correction(tmp_path, monkeypatch, mask_band):
    """Take validity from the input interferogram, not from the one without height.

    The solver must get the interferogram without the height phase. The output
    must be congruent with the input phase at valid pixels and must be nodata
    where the input is nodata, also when removal of the height phase makes
    those pixels nonzero.
    """
    import rasterio

    whirlwind = pytest.importorskip("whirlwind")
    data = np.full((48, 53), 1 + 1j, dtype="complex64")
    # GDAL uses the real part to find the nodata pixels of a complex raster
    data[10, :4] = [0, 1j, -1j, -1]
    ifg_file = tmp_path / "input.int.tif"
    corr_file = tmp_path / "input.cor.tif"
    io.write_arr(arr=data, output_name=ifg_file, nodata=0)
    io.write_arr(arr=np.ones(data.shape, "float32"), output_name=corr_file)
    if mask_band:
        valid = data != 0
        valid[10, 1] = False
        valid[10, 4] = False
        with rasterio.open(ifg_file, "r+") as src:
            src.write_mask(valid)
    else:
        with rasterio.open(ifg_file) as src:
            valid = src.read_masks(1).astype(bool)

    height = np.full(data.shape, 32, "float32")
    coefficient = 0.25
    residual = data * np.exp(-1j * height * coefficient)

    def solve(igram, corr, nlooks, **kwargs):
        assert nlooks == 8
        assert corr.shape == data.shape
        np.testing.assert_allclose(igram, residual, atol=1e-6)
        return np.angle(igram), np.full(data.shape, 7, "uint16")

    monkeypatch.setattr(whirlwind, "unwrap", solve)
    unw_file, conncomp_file = unwrap.unwrap(
        ifg_file,
        corr_file,
        tmp_path / "output.unw.tif",
        8,
        unwrap_options=UnwrapOptions(unwrap_method="whirlwind"),
        height_correction=(height, coefficient),
        unw_nodata=-99.0,
        ccl_nodata=321,
    )

    with rasterio.open(unw_file) as src:
        np.testing.assert_array_equal(src.read_masks(1).astype(bool), valid)
        unw = src.read(1)
    expected = np.angle(residual) + height * coefficient
    np.testing.assert_allclose(unw[valid], expected[valid], atol=1e-5)
    cycles = (unw[valid] - np.angle(data[valid])) / (2 * np.pi)
    np.testing.assert_allclose(cycles, np.round(cycles), atol=1e-5)
    np.testing.assert_array_equal(unw[~valid], -99)
    with rasterio.open(conncomp_file) as src:
        np.testing.assert_array_equal(src.read(1), np.where(valid, 7, 321))
