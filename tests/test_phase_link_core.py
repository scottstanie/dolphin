import os

import numpy as np
import numpy.testing as npt
import pytest

from dolphin import shp
from dolphin._types import HalfWindow, Strides
from dolphin.phase_link import _core, covariance, simulate
from dolphin.shp._gaussian import estimate_neighbors as gaussian_estimate_neighbors
from dolphin.utils import gpu_is_available

GPU_AVAILABLE = gpu_is_available() and os.environ.get("NUMBA_DISABLE_JIT") != "1"
NUM_ACQ = 30
simulate._seed(1234)


@pytest.fixture(scope="module")
def slc_samples(C_truth):
    C, _ = C_truth
    ns = 11 * 11
    return simulate.simulate_neighborhood_stack(C, ns)


@pytest.mark.parametrize("baseline_lag", [None, 5])
@pytest.mark.parametrize("use_evd", [False, True])
def test_estimation(C_truth, slc_samples, use_evd, baseline_lag):
    _, truth = C_truth

    C_hat = np.array(covariance.coh_mat_single(slc_samples))
    # Make the single-pixel comparisons with simple implementation
    est_mle_verify = np.angle(simulate.mle(C_hat))
    est_evd_verify = np.angle(simulate.evd(C_hat))

    # Check that the estimates are close to the truth
    err_deg = 10
    assert np.degrees(simulate.rmse(truth, est_evd_verify)) < err_deg
    assert np.degrees(simulate.rmse(truth, est_mle_verify)) < err_deg

    slc_stack = slc_samples.reshape(NUM_ACQ, 11, 11)

    # cpx_phase, temp_coh, eigs, _ = _core.run_cpl(
    pl_out = _core.run_cpl(
        slc_stack,
        HalfWindow(x=5, y=5),
        Strides(x=1, y=1),
        use_evd=use_evd,
        baseline_lag=baseline_lag,
    )
    assert pl_out.cpx_phase.shape == (len(est_mle_verify), 11, 11)
    assert pl_out.temp_coh.shape == (11, 11)
    assert pl_out.eigenvalues.shape == (11, 11)
    if use_evd:
        expected_min_eig = baseline_lag if baseline_lag else NUM_ACQ / 3
        assert np.all(pl_out.eigenvalues > expected_min_eig)
        assert pl_out
    else:
        # should be 1, but floating point rounding sometimes drops
        assert np.all(pl_out.eigenvalues > 0.99)

    # The middle pixel should be the same, since it had the full window
    est_phase = np.angle(pl_out.cpx_phase[:, 5, 5])
    npt.assert_array_almost_equal(est_mle_verify, est_phase, decimal=1)


def test_masked(slc_samples, C_truth):
    slc_stack = slc_samples.copy().reshape(NUM_ACQ, 11, 11)
    mask = np.zeros((11, 11), dtype=bool)
    # Mask the top row
    mask[0, :] = True
    # slc_samples_masked = slc_stack[:, 1:, :].reshape(NUM_ACQ, -1)
    slc_samples_masked = slc_stack[:, ~mask]

    _, truth = C_truth
    C_hat1 = covariance.coh_mat_single(slc_samples_masked)
    est_mle = np.angle(simulate.mle(np.array(C_hat1)))

    err_deg = 10
    assert np.degrees(simulate.rmse(truth, est_mle)) < err_deg

    slc_stack_masked = slc_stack.copy()
    slc_stack_masked[:, mask] = np.nan

    C_hat2 = covariance.estimate_stack_covariance(
        slc_stack_masked, half_window=HalfWindow(5, 5)
    )
    est_full = _core.process_coherence_matrices(C_hat2)[0]
    # Middle pixel should be the same
    npt.assert_array_almost_equal(est_mle, np.angle(est_full[5, 5, :]), decimal=1)


def test_run_phase_linking(slc_samples):
    slc_stack = slc_samples.copy().reshape(NUM_ACQ, 11, 11)
    pl_out = _core.run_phase_linking(
        slc_stack,
        half_window=HalfWindow(5, 5),
    )

    C_hat = covariance.coh_mat_single(slc_samples)
    expected_phase = np.angle(simulate.mle(np.array(C_hat)))

    # Middle pixel should be the same
    npt.assert_array_almost_equal(
        expected_phase, np.angle(pl_out.cpx_phase[:, 5, 5]), decimal=1
    )


@pytest.mark.parametrize("use_slc_amp", [False, True])
@pytest.mark.parametrize("use_max_ps", [False, True])
def test_run_phase_linking_use_slc_amp(slc_samples, use_slc_amp, use_max_ps):
    slc_stack = slc_samples.copy().reshape(NUM_ACQ, 11, 11)
    ps_mask = np.zeros((11, 11), dtype=bool)
    # Specify at least 1 ps
    ps_mask[1, 1] = True
    pl_out = _core.run_phase_linking(
        slc_stack,
        half_window=HalfWindow(5, 5),
        ps_mask=ps_mask,
        use_slc_amp=use_slc_amp,
        use_max_ps=use_max_ps,
    )

    expected = np.abs(slc_stack) if use_slc_amp else 1
    assert np.allclose(np.abs(pl_out.cpx_phase), expected)


def test_run_phase_linking_with_shift(slc_samples):
    slc_stack = slc_samples.copy().reshape(NUM_ACQ, 11, 11)
    # Pretend there's a shift which should lead to nodata at the intersection
    # First row of the first image
    slc_stack[0, 0, :] = np.nan
    # last row of the second image
    slc_stack[1, -1, :] = np.nan
    pl_out = _core.run_phase_linking(
        slc_stack,
        half_window=HalfWindow(5, 5),
    )

    assert np.isnan(pl_out.cpx_phase[:, [0, -1], :]).all()
    assert np.isnan(pl_out.temp_coh[[0, -1], :]).all()

    assert np.all(~np.isnan(pl_out.cpx_phase[:, 1:-1, :]))
    assert np.all(~np.isnan(pl_out.temp_coh[1:-1, :]))


@pytest.mark.parametrize("with_ps", [False, True])
@pytest.mark.parametrize("use_max_ps", [False, True])
def test_run_phase_linking_no_shp_neighbors_at_edge(slc_samples, with_ps, use_max_ps):
    """Mark an unsupported burst edge as nodata unless a PS fills it."""
    slc_stack = slc_samples.copy().reshape(NUM_ACQ, 11, 11)
    strides = Strides(3, 3)
    # The first 3x3 looked cell keeps only its corner pixel: not all nodata, so the
    # looked nodata mask keeps it, but its center pixel (1, 1) is nodata
    nodata_mask = np.zeros((11, 11), dtype=bool)
    nodata_mask[:3, :3] = True
    nodata_mask[0, 0] = False
    slc_stack[:, nodata_mask] = np.nan
    ps_mask = np.zeros((11, 11), dtype=bool)
    ps_mask[0, 0] = with_ps

    amp = np.abs(slc_stack)
    neighbor_arrays = shp.estimate_neighbors(
        halfwin_rowcol=(5, 5),
        alpha=0.001,
        strides=strides,
        mean=np.mean(amp, axis=0),
        var=np.var(amp, axis=0),
        nslc=NUM_ACQ,
    )
    assert not neighbor_arrays[0, 0].any()

    pl_out = _core.run_phase_linking(
        slc_stack,
        half_window=HalfWindow(5, 5),
        strides=strides,
        ps_mask=ps_mask,
        use_max_ps=use_max_ps,
        neighbor_arrays=neighbor_arrays,
    )
    if with_ps:
        ps_phase = slc_stack[:, 0, 0] * slc_stack[0, 0, 0].conj()
        npt.assert_array_almost_equal(
            np.angle(ps_phase), np.angle(pl_out.cpx_phase[:, 0, 0])
        )
        npt.assert_allclose(np.abs(pl_out.cpx_phase[:, 0, 0]), 1, atol=1e-6)
        assert pl_out.temp_coh[0, 0] == 1
    else:
        assert np.isnan(pl_out.cpx_phase[:, 0, 0]).all()
        assert np.isnan(pl_out.temp_coh[0, 0])
        assert np.isnan(pl_out.crlb_std_dev[:, 0, 0]).all()
    # The fully covered cells are unaffected
    assert np.isfinite(pl_out.cpx_phase[:, 1:, 1:]).all()
    assert np.isfinite(pl_out.temp_coh[1:, 1:]).all()


def test_run_cpl_missing_acquisition_and_valid_zero_phase():
    """Keep supported zero phase while rejecting a zero-power acquisition."""
    slc_stack = np.ones((4, 5, 5), dtype=np.complex64)
    slc_stack[1, 2, 2] = 0
    neighbors = np.zeros((5, 5, 3, 3), dtype=bool)
    neighbors[:, :, 1, 1] = True

    result = _core.run_cpl(
        slc_stack,
        half_window=HalfWindow(1, 1),
        strides=Strides(1, 1),
        neighbor_arrays=neighbors,
        compute_crlb=False,
    )

    assert np.isnan(result.cpx_phase[:, 2, 2]).all()
    assert np.isnan(result.temp_coh[2, 2])
    assert np.isnan(result.crlb_std_dev[:, 2, 2]).all()
    npt.assert_allclose(result.cpx_phase[:, 1, 1], 1, atol=1e-6)
    npt.assert_allclose(result.temp_coh[1, 1], 1, atol=1e-6)


@pytest.mark.parametrize("strides", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("half_window", [5, 11])
@pytest.mark.parametrize("shape", [(10, 11), (15, 20), (50, 75)])
def test_strides_window_sizes(strides, half_window, shape):
    """Test that window and stride sizes don't cause errors for many input shapes."""
    data = np.random.normal(0, 1, size=(4, *shape)).astype(np.complex64)
    if 2 * half_window + 1 > shape[0]:
        # TODO: We should raise an appropriate error, then catch here
        pytest.skip("Window size is too large for input shape")
    _core.run_phase_linking(
        data,
        half_window=HalfWindow(half_window, half_window),
        strides=Strides(strides, strides),
    )


@pytest.mark.parametrize("use_max_ps", [True, False])
@pytest.mark.parametrize("strides", [1, 2, 3])
def test_run_phase_linking_ps_fill(slc_samples, use_max_ps, strides):
    slc_stack = slc_samples.copy().reshape(NUM_ACQ, 11, 11)
    ps_idx = 2
    ps_mask = np.zeros((11, 11), dtype=bool)
    ps_mask[ps_idx, ps_idx] = True
    # Ignore RuntimeWarning
    pl_out = _core.run_phase_linking(
        slc_stack,
        half_window=HalfWindow(5, 5),
        strides=Strides(strides, strides),
        ps_mask=ps_mask,
        use_max_ps=use_max_ps,
    )
    ps_phase = slc_stack[:, ps_idx, ps_idx]
    ps_phase *= ps_phase[0].conj()  # Reference to first acquisition

    out_idx = ps_idx // strides
    npt.assert_array_almost_equal(
        np.angle(ps_phase), np.angle(pl_out.cpx_phase[:, out_idx, out_idx])
    )

    assert pl_out.temp_coh[out_idx, out_idx] == 1


def test_run_phase_linking_gaussian_vs_rect(C_truth):
    """Test that Gaussian multilooking gives similar results to RECT for synthetic data.

    For homogeneous synthetic data (all from same distribution), Gaussian and RECT
    should give similar phase estimates since both methods use the full window
    (just with different weighting).
    """
    C, truth = C_truth
    ns = 11 * 11
    slc_samples = simulate.simulate_neighborhood_stack(C, ns)
    slc_stack = slc_samples.reshape(NUM_ACQ, 11, 11)

    half_window = HalfWindow(x=5, y=5)
    strides = Strides(x=1, y=1)

    # Run phase linking with RECT (no neighbor_arrays = uniform weighting)
    pl_out_rect = _core.run_phase_linking(
        slc_stack,
        half_window=half_window,
        strides=strides,
        neighbor_arrays=None,  # RECT method
    )

    # Run phase linking with Gaussian weights
    gaussian_weights = gaussian_estimate_neighbors(
        halfwin_rowcol=(half_window.y, half_window.x),
        input_shape=(11, 11),
        strides=(strides.y, strides.x),
    )
    pl_out_gaussian = _core.run_phase_linking(
        slc_stack,
        half_window=half_window,
        strides=strides,
        neighbor_arrays=np.array(gaussian_weights),
    )

    # Both methods should recover the truth reasonably well
    # Compare at the center pixel (full window available)
    rect_phase = np.angle(pl_out_rect.cpx_phase[:, 5, 5])
    gaussian_phase = np.angle(pl_out_gaussian.cpx_phase[:, 5, 5])

    # Check both methods are close to truth
    err_deg_threshold = 15  # degrees
    assert np.degrees(simulate.rmse(truth, rect_phase)) < err_deg_threshold
    assert np.degrees(simulate.rmse(truth, gaussian_phase)) < err_deg_threshold

    # Gaussian and RECT should give similar results for homogeneous data
    # Allow some tolerance since weighting differs
    phase_diff = np.angle(np.exp(1j * (rect_phase - gaussian_phase)))
    assert np.degrees(np.std(phase_diff)) < err_deg_threshold

    # Temporal coherence should be similar
    npt.assert_allclose(
        pl_out_rect.temp_coh[5, 5],
        pl_out_gaussian.temp_coh[5, 5],
        atol=0.1,
    )


def test_crlb_is_nan_at_nodata():
    """Mask the CRLB at the nodata pixels where the linked phase is masked."""
    rng = np.random.default_rng(0)
    shape = (6, 12, 12)
    slc_stack = (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype("c8")
    nodata_mask = np.zeros(shape[1:], dtype=bool)
    nodata_mask[:, 8:] = True
    slc_stack[:, nodata_mask] = np.nan

    out = _core.run_phase_linking(
        slc_stack, HalfWindow(2, 2), Strides(1, 1), nodata_mask=nodata_mask.copy()
    )
    assert np.isnan(out.cpx_phase[:, nodata_mask]).all()
    assert np.isnan(out.crlb_std_dev[:, nodata_mask]).all()
    assert np.isfinite(out.crlb_std_dev[:, ~nodata_mask]).all()


def test_crlb_reference_matches_phase_reference():
    """The zero-uncertainty entry must sit at the requested reference index."""
    from dolphin.phase_link._core import process_coherence_matrices

    n = 7
    idxs = np.abs(np.arange(n)[:, None] - np.arange(n)[None, :])
    gamma = 0.65 * 0.8**idxs + 0.2
    np.fill_diagonal(gamma, 1.0)
    phases = np.linspace(0, 0.8, n)
    coh = gamma * np.exp(1j * (phases[:, None] - phases[None, :]))
    coh = coh[None, None].astype(np.complex64)
    for use_evd in (False, True):
        cpx, _, _, std = process_coherence_matrices(
            coh, use_evd=use_evd, reference_idx=2, num_looks=100, compute_crlb=True
        )
        est = np.angle(np.asarray(cpx)[0, 0])
        std = np.asarray(std)[0, 0]
        assert abs(est[2]) < 1e-6
        assert std[2] == 0.0
        assert np.all(std[np.arange(n) != 2] > 0)
        # Negative references count from the end, like the phase output
        _, _, _, std_neg = process_coherence_matrices(
            coh, use_evd=use_evd, reference_idx=-1, num_looks=100, compute_crlb=True
        )
        assert np.asarray(std_neg)[0, 0, -1] == 0.0


def test_two_hop_and_split_half_outputs(slc_samples):
    slc_stack = slc_samples.reshape(NUM_ACQ, 11, 11)
    out = _core.run_cpl(
        slc_stack,
        HalfWindow(x=3, y=3),
        Strides(x=1, y=1),
        two_hop_scales=[1, 2, 40],
        split_half=True,
    )
    two_hop = np.asarray(out.two_hop_closure)
    assert two_hop.shape == (11, 11, 3)
    # 40 hops need more than 80 acquisitions; the band is NaN
    assert np.all(np.isnan(two_hop[..., 2]))
    # Scale 1 is the nearest-triplet closure, averaged as a phasor
    nearest_mean = np.angle(np.mean(np.exp(1j * np.asarray(out.closure_phases)), -1))
    npt.assert_allclose(two_hop[..., 0], nearest_mean, atol=1e-5)
    # Rank-one truth: mean closures are small
    assert np.nanmedian(np.abs(two_hop[..., :2])) < 0.2

    ratio = np.asarray(out.split_half_ratio)
    assert ratio.shape == (11, 11)
    interior = ratio[3:-3, 3:-3]
    assert np.all(np.isfinite(interior))
    # Gaussian speckle: the two half windows disagree at about the CRLB level
    assert 0.5 < np.median(interior) < 2.5
    assert 0.0 < out.effective_looks_fraction <= 1.0


def test_crlb_looks_methods(slc_samples):
    slc_stack = slc_samples.reshape(NUM_ACQ, 11, 11)
    kw = {"half_window": HalfWindow(x=3, y=3), "strides": Strides(x=1, y=1)}
    legacy = _core.run_cpl(slc_stack, crlb_looks="sqrt_half_window", **kw)
    by_count = _core.run_cpl(slc_stack, crlb_looks="shp_count", **kw)
    effective = _core.run_cpl(slc_stack, crlb_looks="effective", **kw)
    # Rectangular window: the count method uses all 49 pixels, the legacy
    # constant was sqrt(3 * 3) = 3 looks for every pixel
    npt.assert_allclose(
        np.asarray(by_count.crlb_std_dev),
        np.asarray(legacy.crlb_std_dev) * np.sqrt(3.0 / 49.0),
        rtol=1e-4,
        atol=1e-6,
    )
    frac = effective.effective_looks_fraction
    assert 0.0 < frac <= 1.0
    npt.assert_allclose(
        np.asarray(effective.crlb_std_dev),
        np.asarray(by_count.crlb_std_dev) / np.sqrt(frac),
        rtol=1e-4,
        atol=1e-6,
    )
    assert legacy.effective_looks_fraction == 1.0
    assert legacy.split_half_ratio.shape == (11, 11)
    assert legacy.two_hop_closure.shape == (11, 11, 0)


def test_given_effective_looks_fraction_is_used(slc_samples):
    slc_stack = slc_samples.reshape(NUM_ACQ, 11, 11)
    kw = {"half_window": HalfWindow(x=3, y=3), "strides": Strides(x=1, y=1)}
    by_count = _core.run_cpl(slc_stack, crlb_looks="shp_count", **kw)
    given = _core.run_cpl(
        slc_stack, crlb_looks="effective", effective_looks_fraction=0.25, **kw
    )
    assert given.effective_looks_fraction == 0.25
    npt.assert_allclose(
        np.asarray(given.crlb_std_dev),
        np.asarray(by_count.crlb_std_dev) * 2.0,
        rtol=1e-4,
        atol=1e-6,
    )


def test_effective_crlb_matches_scatter_of_linked_phase():
    """The per-pixel CRLB predicts the scatter of the linked phase.

    Uncorrelated pixels and a coherence of 0.5 between all three dates. Windows of
    23 x 23 pixels that do not overlap give independent estimates. The legacy
    constant of sqrt(11 * 11) looks overstates the scatter by sqrt(529 / 11).
    """
    rng = np.random.default_rng(0)
    n, gamma, size = 3, 0.5, 23
    phase = np.array([0.0, 0.4, -0.7])
    C = (gamma * np.ones((n, n)) + (1 - gamma) * np.eye(n)) * np.exp(
        1j * (phase[:, None] - phase[None, :])
    )
    rows = cols = size * 24
    real, imag = rng.normal(size=(2, n, rows * cols))
    noise = (real + 1j * imag) / np.sqrt(2)
    slc_stack = (np.linalg.cholesky(C) @ noise).reshape(n, rows, cols)
    slc_stack = slc_stack.astype(np.complex64)
    kw = {
        "half_window": HalfWindow(y=11, x=11),
        "strides": Strides(y=size, x=size),
        "flatten": False,
    }
    effective = _core.run_phase_linking(slc_stack, crlb_looks="effective", **kw)
    legacy = _core.run_phase_linking(slc_stack, crlb_looks="sqrt_half_window", **kw)

    linked = np.angle(effective.cpx_phase)
    error = np.angle(np.exp(1j * (linked - phase[:, None, None])))
    scatter = error[1:].reshape(n - 1, -1).std(axis=1)
    crlb_effective = np.median(effective.crlb_std_dev[1:].reshape(n - 1, -1), axis=1)
    crlb_legacy = np.median(legacy.crlb_std_dev[1:].reshape(n - 1, -1), axis=1)

    assert 0.9 < effective.effective_looks_fraction <= 1.0
    npt.assert_allclose(crlb_effective / scatter, 1.0, rtol=0.3)
    npt.assert_allclose(crlb_legacy / scatter, np.sqrt(529 / 11), rtol=0.3)
