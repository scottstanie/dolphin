from pathlib import Path

import numpy as np
import numpy.testing as npt
import pytest

from dolphin._types import Strides
from dolphin.phase_link import simulate
from dolphin.phase_link._ps_filling import fill_ps_pixels, get_max_idxs

RNG = np.random.default_rng()


@pytest.mark.parametrize("use_max_ps", [True, False])
@pytest.mark.parametrize("strides", [1, 2, 3, 4])
@pytest.mark.parametrize("rows", list(range(10, 16)))
@pytest.mark.parametrize("cols", list(range(10, 12)))
def test_ps_fill(C_truth, use_max_ps, strides, rows, cols):
    """Test substituting the PS pixel phases into the phase linking result."""
    num_acq = 9
    C = C_truth[0][:num_acq, :num_acq]

    slc_stack = simulate.simulate_neighborhood_stack(C, rows * cols).reshape(
        num_acq, rows, cols
    )

    # Fake an all zero-phase solution that will get filled with the PS pixel phases
    pl_est = np.ones((num_acq, rows // strides, cols // strides), dtype=np.complex64)
    temp_coh = np.zeros(pl_est.shape[1:])

    ps_idx = 2
    ps_mask = np.zeros((rows, cols), dtype=bool)
    ps_mask[ps_idx, ps_idx] = True

    fill_ps_pixels(
        pl_est,
        temp_coh,
        slc_stack,
        ps_mask,
        Strides(strides, strides),
        None,  # avg_mag
        use_max_ps=use_max_ps,
    )

    ps_phase = slc_stack[:, ps_idx, ps_idx]
    ps_phase *= ps_phase[0].conj()  # Reference to first acquisition

    out_idx = ps_idx // strides
    npt.assert_array_almost_equal(
        np.angle(ps_phase), np.angle(pl_est[:, out_idx, out_idx])
    )

    assert temp_coh[out_idx, out_idx] == 1


def test_get_max_idxs_no_look():
    arr = np.array([[5, 1, 3], [4, 9, 2], [8, 7, 6]])
    row_looks = 1
    col_looks = 1
    expected_rows, expected_cols = np.where(arr == arr)
    actual_rows, actual_cols = get_max_idxs(arr, row_looks, col_looks)
    assert np.array_equal(actual_rows, expected_rows)
    assert np.array_equal(actual_cols, expected_cols)


def test_get_max_idxs_2x2_window():
    arr = np.array([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]])
    row_looks = 2
    col_looks = 2
    expected_rows = np.array([1, 1, 3, 3])
    expected_cols = np.array([1, 3, 1, 3])
    actual_rows, actual_cols = get_max_idxs(arr, row_looks, col_looks)
    assert np.array_equal(actual_rows, expected_rows)
    assert np.array_equal(actual_cols, expected_cols)


def test_get_max_idxs_3x3_mixed_values():
    arr = np.array([[1, 5, 3], [4, 20, 2], [8, 0, 6]])
    row_looks = 2
    col_looks = 2
    expected_rows = np.array([1])
    expected_cols = np.array([1])
    actual_rows, actual_cols = get_max_idxs(arr, row_looks, col_looks)
    assert np.array_equal(actual_rows, expected_rows)
    assert np.array_equal(actual_cols, expected_cols)


def generate_manual_expected_indices(n, looks):
    # For the simple reshaping of arange to a rectangle, the max values are
    # the bottom right corners of each window.
    step = looks
    num_windows = n // looks
    end_idx = looks - 1
    rows = np.repeat(np.arange(end_idx, step * num_windows, step), num_windows)
    cols = np.tile(np.arange(end_idx, step * num_windows, step), num_windows)
    return rows, cols


@pytest.mark.parametrize("n", list(range(10, 15)))
@pytest.mark.parametrize("looks", [2, 3])
def test_get_max_idxs_param(n, looks):
    arr = np.arange(n * n).reshape(n, n)
    expected = generate_manual_expected_indices(n, looks)
    actual_rows, actual_cols = get_max_idxs(arr, looks, looks)
    assert np.array_equal(actual_rows, expected[0])
    assert np.array_equal(actual_cols, expected[1])


def test_get_max_idxs_uneven_shape():
    arr = np.arange(9 * 11).reshape(9, 11)
    rows, cols = get_max_idxs(arr, 2, 3)
    expected = np.array([[13, 16, 19], [35, 38, 41], [57, 60, 63], [79, 82, 85]])
    npt.assert_array_equal(arr[rows, cols], expected.ravel())


def test_failing_ps_size():
    data = np.load(Path(__file__).parent / "data/ps-fix/failing_data_idxs.npz")
    shape2d = (522, 534)
    slc_stack = RNG.normal(size=(15, *shape2d)) + 1j * RNG.normal(size=(15, *shape2d))
    slc_stack = slc_stack.astype("complex64")
    slc_stack[data["slc_nan_t"], data["slc_nan_y"], data["slc_nan_x"]] = np.nan
    reference_idx = 0

    mags = RNG.normal(size=shape2d) ** 2
    avg_mag = np.full_like(mags, np.nan)
    rows, cols = data["not_nan_rows"], data["not_nan_cols"]
    avg_mag[rows, cols] = mags[rows, cols]
    ps_mask = np.zeros(shape2d, dtype=bool)
    ps_mask[rows, cols] = True

    small_shape2d = (174, 89)
    temp_coh = RNG.random(size=small_shape2d)
    strides = Strides(3, 6)
    cpx_phase = RNG.normal(size=(15, *small_shape2d)) + 1j * RNG.normal(
        size=(15, *small_shape2d)
    )

    fill_ps_pixels(
        cpx_phase=cpx_phase,
        temp_coh=temp_coh,
        slc_stack=slc_stack,
        strides=strides,
        avg_mag=avg_mag,
        ps_mask=ps_mask,
        reference_idx=reference_idx,
    )


@pytest.mark.parametrize("backend", ["jax", "rust"])
def test_missing_ps_magnitude_does_not_copy_another_cell(backend):
    """Limit the replacement to cells with a valid winning scatterer."""
    if backend == "rust":
        pytest.importorskip("dolphin_core")
    data = np.ones((3, 2, 5), dtype="c8")
    data[:, 0, 2] = [1j, -1, -1j]
    mask = np.zeros((2, 5), dtype=bool)
    mask[0, [0, 2, 4]] = True
    mag = np.full((2, 5), np.nan, dtype="f4")
    mag[0, 2:] = 1
    phase = np.ones((3, 1, 2), dtype="c8")
    coh = np.zeros((1, 2), dtype="f4")
    bound = np.full(phase.shape, 0.5, dtype="f4")
    fill_ps_pixels(
        phase,
        coh,
        data,
        mask,
        Strides(2, 2),
        mag,
        reference_idx=1,
        crlb_std_dev=bound,
        backend=backend,
    )
    npt.assert_array_equal(coh, [[0, 1]])
    npt.assert_array_equal(phase[:, 0, 0], 1)
    npt.assert_allclose(phase[:, 0, 1], [-1j, 1, 1j], atol=2e-7)
    npt.assert_array_equal(bound[:, 0, 0], 0.5)
    npt.assert_array_equal(bound[:, 0, 1], 0)


@pytest.mark.parametrize("backend", ["jax", "rust"])
@pytest.mark.parametrize("batch_size", [1, 2, 10])
def test_brightest_phase_and_proxy_share_the_same_winners(
    monkeypatch, backend, batch_size
):
    """Preserve the full-grid reduction and the winning phase across batches."""
    if backend == "rust":
        pytest.importorskip("dolphin_core")
    from dolphin.phase_link import _ps_filling

    rng = np.random.default_rng(81)
    n = 33
    monkeypatch.setattr(_ps_filling, "_PS_BATCH_SAMPLES", batch_size * n)
    data = rng.standard_normal((n, 5, 14), dtype="f4").view("c8")
    mask = np.zeros((5, 7), dtype=bool)
    mask[[0, 1, 2, 3, 4], [0, 1, 0, 5, 6]] = True
    # A pair in the first cell, a single in each bottom cell and a fringe PS.
    mag = np.zeros(mask.shape, dtype="f4")
    mag[mask] = [1, 3, 1, 2, 8]
    data[3, 2, 0] = np.nan
    phase = np.full((n, 2, 2), 2j, dtype="c8")
    phase[4, 0, 0] = np.nan
    bound = np.full(phase.shape, 0.7, dtype="f4")
    coh = np.zeros((2, 2), dtype="f4")
    ref = 6
    fill_ps_pixels(
        phase,
        coh,
        data,
        mask,
        Strides(2, 3),
        mag,
        reference_idx=ref,
        crlb_std_dev=bound,
        backend=backend,
    )
    npt.assert_array_equal(coh, [[1, 0], [1, 1]])
    npt.assert_array_equal(phase[:, 0, 1], 2j)
    npt.assert_array_equal(bound[:, 0, 1], np.float32(0.7))
    amp = np.abs(data)
    proxy = np.nanstd(amp, axis=0) / np.nanmean(amp, axis=0)
    for row, col in [(1, 1), (2, 0), (3, 5)]:
        r, c = row // 2, col // 3
        angles = np.angle(data[:, row, col])
        expected = np.exp(1j * angles) * np.exp(-1j * angles[ref])
        expected *= 2
        if r == 0:
            expected[4] /= 2
        npt.assert_allclose(phase[:, r, c], expected, atol=3e-7)
        std = np.full(n, proxy[row, col])
        std[ref] = 0
        npt.assert_array_equal(bound[:, r, c], std)


@pytest.mark.parametrize("order", ["C", "F"])
def test_winning_dispersion_preserves_input_order(order):
    """Retain NumPy's reduction order even with a contiguous date axis."""
    rng = np.random.default_rng(282)
    data = rng.normal(size=(52, 43, 2)).astype("f4").view("c8").transpose(1, 0, 2)
    data = data.copy(order=order)
    amp = np.abs(data)
    proxy = np.nanstd(amp, axis=0) / np.nanmean(amp, axis=0)
    phase = np.ones_like(data)
    coh = np.zeros(data.shape[1:], dtype="f4")
    bound = np.full(data.shape, np.nan, dtype="f4")
    fill_ps_pixels(
        phase,
        coh,
        data,
        np.ones_like(coh, dtype=bool),
        Strides(1, 1),
        np.nanmean(amp, axis=0),
        crlb_std_dev=bound,
    )
    npt.assert_array_equal(bound[0], 0)
    npt.assert_array_equal(bound[1:], np.broadcast_to(proxy, bound[1:].shape))
