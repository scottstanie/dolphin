"""Exercise the height prior using a known stepped surface and a varying rate."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from dolphin import io, unwrap
from dolphin.unwrap._height import _network, _regularize, _search, estimate_height
from dolphin.workflows import UnwrapOptions, WhirlwindOptions
from dolphin.workflows.config._unwrap_options import WhirlwindHeightOptions

FMT = "%Y%m%d%H%M%S"


def _inputs(tmp_path: Path):
    dates = [
        (datetime(2020, 1, 27, 13) + timedelta(seconds=255400 * k + k * k)).strftime(
            FMT
        )
        for k in range(12)
    ]
    q = np.array([0, 0.07, 0.26, 0.1, 0.02, -0.28, 0.15, 0.34, -0.17, 0.1, 0.13, 0.41])
    files, coefficients, lags = [], [], []
    for i, ref in enumerate(dates):
        for j in range(i + 1, min(i + 3, len(dates))):
            files.append(tmp_path / f"{ref}_{dates[j]}.int.tif")
            coefficients.append(q[i] - q[j])
            lags.append(j - i)

    opts = WhirlwindHeightOptions(
        phase_per_meter=dict(zip(dates, q, strict=True)),
        max_height=90,
        reference_radius=36,
    )
    return files, np.array(coefficients), np.array(lags), opts


def test_height_independent_of_linear_motion(tmp_path):
    files, coeff, lags, opts = _inputs(tmp_path)
    true_height = np.array([-66.0, -35.5, 0.0, 17.0, 22.5, 59.0])
    rate = np.array([1.0, -4.0, -6.0, 3.0, -2.0, -0.1])
    z = np.exp(1j * (coeff[:, None] * true_height - lags[:, None] * rate)).astype("c8")
    q, groups = _network(files, opts, FMT)
    np.testing.assert_allclose(q, coeff)
    h, ok = _search(z, q, groups, opts)
    assert ok.all()
    np.testing.assert_allclose(h, true_height, atol=0.025)


def test_unidentifiable_network(tmp_path):
    files, coeff, _, opts = _inputs(tmp_path)
    with pytest.raises(ValueError, match="eight dates"):
        _network(files[:6], opts, FMT)
    q, groups = _network(files, opts, FMT)
    with pytest.raises(ValueError, match="baseline diversity"):
        _search(np.ones((len(coeff), 1), complex), q * 0, groups, opts)
    opts.phase_per_meter.popitem()
    with pytest.raises(ValueError, match="Missing height"):
        _network(files, opts, FMT)


def test_isolated_aliases_are_not_propagated():
    h = np.zeros((120, 100), dtype=np.float32)
    h[9:14, 9:14] = 80
    h[40:82, 30:71] = -45
    corrected = _regularize(h, np.ones_like(h, dtype=bool), np.array([-0.5, 0.2]))
    assert corrected[11, 11] == 0
    assert corrected[65, 55] == -45


def test_restore_observed_phase_and_partial_restart(tmp_path):
    pytest.importorskip("whirlwind")
    files, coeff, lags, options = _inputs(tmp_path)
    shape = (96, 98)
    height = np.zeros(shape, np.float32)
    height[31:65, 32:66] = -38
    rate = np.linspace(-0.4, 0.4, shape[1])
    tc = tmp_path / "temporal_coherence.tif"
    io.write_arr(arr=np.ones(shape, np.float32), output_name=tc)
    phases = []
    for path, q, lag in zip(files, coeff, lags, strict=True):
        phase = q * height - lag * rate
        phases.append(phase)
        io.write_arr(arr=np.exp(1j * phase).astype("c8"), output_name=path)
    reference, _ = estimate_height(files, tc, options, FMT)
    tiled, _ = estimate_height(files, tc, options, FMT, block_size=37)
    np.testing.assert_allclose(tiled, reference, atol=1e-4)
    assert np.median(reference[35:60, 35:60]) == pytest.approx(-38, abs=0.5)
    settings = UnwrapOptions(
        unwrap_method="whirlwind",
        n_parallel_jobs=2,
        whirlwind_options=WhirlwindOptions(height_model=options),
    )
    out = tmp_path / "unwrapped"
    out.mkdir()

    def run():
        return unwrap.run(
            files,
            [tc] * len(files),
            out,
            temporal_coherence_filename=tc,
            unwrap_options=settings,
            file_date_fmt=FMT,
            nlooks=25,
        )

    result, _ = run()
    for p, expected in zip(result, phases, strict=True):
        saved = io.load_gdal(p)
        np.testing.assert_allclose(
            saved - saved[0, 0], expected - expected[0, 0], atol=1e-4
        )
    first = io.load_gdal(result[0])
    result[0].unlink()
    run()
    np.testing.assert_array_equal(first, io.load_gdal(result[0]))
    settings.keep_pure_imaginary = True
    with pytest.raises(ValueError, match="settings changed"):
        run()
    settings.keep_pure_imaginary = False
    settings.whirlwind_options.height_model = None
    with pytest.raises(ValueError, match="settings changed"):
        run()


@pytest.mark.parametrize("keep", [False, True])
@pytest.mark.parametrize("external", [False, True])
def test_input_mask_precedes_height_rotation(tmp_path, monkeypatch, keep, external):
    """Use the original phasors and masks when restoring height and labels."""
    import rasterio

    whirlwind = pytest.importorskip("whirlwind")
    data = np.full((48, 53), 1 + 1j, dtype="complex64")
    data[10, :4] = [0, 1j, -1j, -1]
    image = tmp_path / "input.int.tif"
    corr = tmp_path / "input.cor.tif"
    io.write_arr(arr=data, output_name=image, nodata=0)
    io.write_arr(arr=np.ones(data.shape, "f4"), output_name=corr)
    if external:
        valid = data != 0
        valid[10, 1] = False
        valid[10, 4] = False
        with rasterio.open(image, "r+") as src:
            src.write_mask(valid)
    elif keep:
        valid = data != 0
    else:
        with rasterio.open(image) as src:
            valid = src.read_masks(1).astype(bool)

    height = np.full(data.shape, 32, "f4")
    sensitivity = 0.25

    def solve(residual, coherence, nlooks, **kwargs):
        assert nlooks == 8 and coherence.shape == data.shape
        np.testing.assert_allclose(
            residual, data * np.exp(-1j * height * sensitivity), atol=1e-6
        )
        return np.angle(residual), np.full(data.shape, 7, "u2")

    monkeypatch.setattr(whirlwind, "unwrap", solve)
    phase, labels = unwrap.unwrap(
        image,
        corr,
        tmp_path / "map.unw.tif",
        8,
        unwrap_options=UnwrapOptions(
            unwrap_method="whirlwind", keep_pure_imaginary=keep
        ),
        height_correction=(height, sensitivity),
        unw_nodata=-99.0,
        ccl_nodata=321,
    )
    with rasterio.open(phase) as src:
        np.testing.assert_array_equal(src.read_masks(1).astype(bool), valid)
        values = src.read(1)
    expected = (
        np.angle(data * np.exp(-1j * height * sensitivity)) + height * sensitivity
    )
    np.testing.assert_allclose(values[valid], expected[valid], atol=1e-5)
    np.testing.assert_array_equal(values[~valid], -99)
    with rasterio.open(labels) as src:
        np.testing.assert_array_equal(src.read(1), np.where(valid, 7, 321))
