import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from dolphin._types import HalfWindow, Strides
from dolphin.phase_link import (
    estimate_phase_uncertainty,
    phase_link_sandwich,
    run_phase_linking,
)
from dolphin.phase_link._core import process_coherence_matrices
from dolphin.phase_link._eigenvalues import EMI_SHIFT, GAMMA_JITTER
from dolphin.phase_link.crlb import compute_crlb
from dolphin.phase_link.uncertainty import _differentiate, _solve


def _model(n=7):
    """Make a real coherence matrix: exponential decay plus a constant."""
    lag = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    return 0.65 * 0.8**lag + 0.2 + 0.15 * np.eye(n)


def _window(n=7, seed=42, shape=(11, 13)):
    """Simulate SLCs with coherence `_model`, a phase ramp and unequal power."""
    rng = np.random.default_rng(seed)
    white = rng.normal(size=(n, *shape, 2)).view("complex128")[..., 0]
    phase = np.exp(1j * np.linspace(-2, 2, n))
    power = np.linspace(0.3, 1.4, n)
    return (phase * power)[:, None, None] * np.einsum(
        "ij,jab->iab", np.linalg.cholesky(_model(n)), white
    )


def _dense_phase(samples, weights, reference_idx, use_evd, beta, threshold, lag):
    """Compute the linked phase of one window with dense NumPy operations."""
    z = samples.reshape(len(samples), -1)
    s = (z * weights.ravel()) @ z.conj().T
    p = np.sqrt(s.diagonal().real)
    c = s / p[None, :] / p[:, None]
    if lag:
        i = np.arange(len(samples))
        c[np.abs(i[:, None] - i[None, :]) >= lag] = 0
    if use_evd:
        matrix = c * abs(c)
    else:
        eye = np.eye(len(samples))
        gamma = (1 - beta) * abs(c) + beta * eye
        gamma[gamma < threshold] = 0
        matrix = np.linalg.inv(gamma + GAMMA_JITTER * eye) * c
    values, vectors = np.linalg.eigh(matrix)
    idx = abs(values).argmax() if use_evd else abs(values - EMI_SHIFT).argmin()
    v = vectors[:, idx]
    return v * v[reference_idx].conj()


def _gaussian_phase_covariance(
    coherence, num_looks, *, use_evd=False, beta=0.0, reference_idx=0, gamma_jitter=0.0
):
    """Compute the first-order phase covariance for circular Gaussian looks.

    `coherence` is a real population coherence matrix `R` (all phases zero)
    and the sample coherence comes from `num_looks` independent looks.
    """
    sol = _solve(coherence, use_evd, beta, 0.0, reference_idx, gamma_jitter)
    # For a real R, the phase change is u_i = sum_j B_ij imag(dS_ij) with
    # B_ij = W_ij v_j, and
    # cov(imag dS_ij, imag dS_kl) = (R_ik R_jl - R_il R_jk) / (2 L)
    b = sol.weights * sol.vector[..., None, :]
    br = b @ coherence
    meat = coherence * (br @ b.swapaxes(-1, -2)) - br * br.swapaxes(-1, -2)
    cov = sol.response @ meat @ sol.response.swapaxes(-1, -2) / (2 * num_looks)
    assert sol.valid.all()
    return cov.real


@pytest.mark.parametrize(
    "evd, beta, threshold, lag",
    [
        (True, 0.2, 0.4, None),
        (True, 0, 0, 3),
        (False, 0, 0, None),
        (False, 0.4, 0.23, None),
        (False, 0.55, 0, 3),
    ],
)
def test_factor_is_derivative_of_block_weights(evd, beta, threshold, lag):
    """Column g of the factor is the phase derivative for the weight of block g."""
    samples = _window()
    weights = np.random.default_rng(2).uniform(0, 2, size=samples.shape[-2:])
    weights[0, :2] = 0
    ref = -2
    result = phase_link_sandwich(
        samples,
        block_grid=(2, 3),
        weights=weights,
        use_evd=evd,
        beta=beta,
        zero_correlation_threshold=threshold,
        reference_idx=ref,
        baseline_lag=lag,
    )
    assert result.estimator == int(not evd)
    assert result.block_count == 6

    def link(w):
        return _dense_phase(samples, w, ref, evd, beta, threshold, lag)

    assert_allclose(result.phase, np.angle(link(weights)), atol=1e-11)

    # Central finite difference for a relative change of the weights in a block
    eps = 1e-5
    derivs = []
    for y in np.array_split(np.arange(11), 2):
        for x in np.array_split(np.arange(13), 3):
            delta = np.zeros_like(weights)
            idx = np.ix_(y, x)
            delta[idx] = weights[idx] * eps
            derivs.append(
                np.angle(link(weights + delta) * link(weights - delta).conj())
                / (2 * eps)
            )
    num_blocks = 6
    scale = np.sqrt(num_blocks / (num_blocks - 1))
    assert_allclose(result.factor, np.array(derivs).T * scale, atol=2e-8)

    # The phase does not depend on the scale of the data: the columns sum to 0
    assert_allclose(result.factor.sum(-1), 0, atol=1e-12)
    assert_allclose(result.covariance[ref], 0, atol=1e-15)
    assert_allclose(result.std**2, np.diag(result.covariance))
    assert np.min(np.linalg.eigvalsh(result.covariance)) >= -1e-12
    assert np.linalg.matrix_rank(result.covariance) <= num_blocks - 1


@pytest.mark.parametrize("use_evd", [True, False])
def test_change_of_reference_and_scale(use_evd):
    """A new reference subtracts one row. The power of a date has no effect."""
    z = np.stack([_window(seed=i) for i in range(3)])
    a = phase_link_sandwich(z, use_evd=use_evd)
    rescaled = z * np.linspace(0.2, 3.0, 7)[None, :, None, None]
    b = phase_link_sandwich(rescaled, use_evd=use_evd, reference_idx=4)
    assert_allclose(b.factor, a.factor - a.factor[:, 4:5], atol=1e-12)


@pytest.mark.parametrize("use_evd", [True, False])
def test_contrast_std(use_evd):
    est = phase_link_sandwich(
        np.stack([_window(seed=i) for i in range(3)]), use_evd=use_evd
    )
    # The coefficients sum to zero: the contrast does not depend on the reference
    coeffs = np.array([0.0, -5, -3, -1, 1, 3, 5])
    expected_var = np.einsum("i,bij,j->b", coeffs, est.covariance, coeffs)
    assert_allclose(est.contrast_std(coeffs) ** 2, expected_var)
    # The dates are correlated: the marginal variances do not give the result
    assert not np.allclose(expected_var, est.std**2 @ coeffs**2)

    other_ref = est.factor - est.factor[:, 4:5]
    assert_allclose(
        np.linalg.norm(coeffs @ other_ref, axis=-1), est.contrast_std(coeffs)
    )
    with pytest.raises(ValueError, match="coefficient"):
        est.contrast_std([1.0])
    with pytest.raises(ValueError, match="real"):
        est.contrast_std(1j * coeffs)


@pytest.mark.parametrize("use_evd", [True, False])
def test_mean_estimate_matches_spread_of_phase(use_evd):
    """For independent pixels, the estimate matches the scatter of the phase."""
    n, shape, num_windows = 5, (9, 9), 4000
    rng = np.random.default_rng(12)
    white = rng.normal(size=(num_windows, n, *shape, 2)).view("complex128")[..., 0]
    samples = np.einsum("ij,wjab->wiab", np.linalg.cholesky(_model(n)), white)

    est = phase_link_sandwich(samples, block_grid=(3, 3), use_evd=use_evd)

    assert np.isfinite(est.factor).all()
    predicted = est.covariance.mean(axis=0)[1:, 1:]
    # The true phase is zero at all dates, and the errors are far below pi
    observed = np.cov(est.phase[:, 1:], rowvar=False)
    assert_allclose(np.diag(predicted), np.diag(observed), rtol=0.08)
    assert_allclose(predicted, observed, atol=0.08 * np.diag(observed).max())


def test_emi_gaussian_covariance_equals_crlb():
    """Without jitter, the first-order EMI covariance is the CRLB."""
    rng = np.random.default_rng(912)
    for ref in [0, 2, -1]:
        for _ in range(10):
            a = rng.uniform(size=(5, 5))
            r = a @ a.T + np.eye(5)
            r /= np.sqrt(np.outer(r.diagonal(), r.diagonal()))
            covariance = _gaussian_phase_covariance(r, 23.5, reference_idx=ref)
            keep = np.delete(np.arange(5), ref)
            assert_allclose(
                covariance[np.ix_(keep, keep)],
                compute_crlb(r, 23.5, 0, ref),
                rtol=5e-11,
                atol=1e-12,
            )
            assert_array_equal(covariance[ref], 0)


@pytest.mark.parametrize("evd", [False, True])
def test_derivative_matches_gaussian_covariance(evd):
    """The derivative along a basis of Wishart directions gives the covariance."""
    r = _model()
    # The outer products of the columns of a square root of R, made Hermitian,
    # are a square root of the covariance of the sample matrix of one look.
    root = np.linalg.cholesky(r)
    directions = []
    for i in range(len(root)):
        for j in range(i + 1):
            outer = np.outer(root[:, i], root[:, j])
            if i == j:
                directions.append(outer)
            else:
                directions.extend(
                    [
                        (outer + outer.T) / np.sqrt(2),
                        1j * (outer - outer.T) / np.sqrt(2),
                    ]
                )
    kwargs = {
        "use_evd": evd,
        "beta": 0.2,
        "reference_idx": 3,
        "gamma_jitter": GAMMA_JITTER,
    }
    _, jac, _ = _differentiate(
        r,
        np.stack(directions),
        baseline_lag=None,
        zero_correlation_threshold=0.0,
        **kwargs,
    )
    cov = _gaussian_phase_covariance(r, 77, **kwargs)
    assert_allclose(cov, jac @ jac.T / 77, atol=1e-13)


def test_evd_covariance_is_above_crlb():
    """The EVD covariance is the CRLB for equal coherences only."""
    r = 0.6 * np.ones((6, 6)) + 0.4 * np.eye(6)
    evd = _gaussian_phase_covariance(r, 50, use_evd=True)
    assert_allclose(evd[1:, 1:], compute_crlb(r, 50, 0), atol=1e-12)

    evd = _gaussian_phase_covariance(_model(), 50, use_evd=True)
    assert np.all(np.diag(evd)[1:] > np.diag(compute_crlb(_model(), 50, 0)))


def test_missing_data_in_batch():
    """A window with no estimate is NaN and does not change the other windows."""
    data = np.stack([_window()] * 5)
    data[0, 2] = 0  # one date with no data
    data[1] = np.nan  # empty window
    data[2, 2, 0, 0] = np.nan  # one missing sample
    data[3, :, 1:, :] = 0  # data in one block only
    data[3, :, :, 1:] = 0

    res = phase_link_sandwich(data)

    assert np.isnan(res.factor[[0, 1, 3]]).all()
    assert np.isnan(res.phase[[0, 1]]).all()
    # One block gives a phase, but no estimate of its variance
    assert np.isfinite(res.phase[3]).all()
    assert_array_equal(res.block_count, [9, 0, 9, 1, 9])
    assert np.isfinite(res.factor[[2, 4]]).all()
    assert_array_equal(res.factor[4], phase_link_sandwich(data[4]).factor)

    # A missing sample at one date is the same as a zero weight for the pixel
    mask = np.ones(data.shape[-2:], dtype=bool)
    mask[0, 0] = False
    assert_allclose(phase_link_sandwich(data[4], weights=mask).factor, res.factor[2])


@pytest.mark.parametrize("use_evd", [True, False])
def test_repeated_eigenvalue_gives_nan(use_evd):
    """The eigenvector has no derivative when its eigenvalue is not unique."""
    samples = np.eye(4, dtype=complex).reshape(4, 2, 2)
    result = phase_link_sandwich(samples, block_grid=(2, 2), use_evd=use_evd)
    assert np.isnan(result.std).all()


def test_emi_fallback_to_evd():
    """The estimator matches `process_coherence_matrices` where EMI fails."""
    # 9 samples for 12 dates: the coherence magnitude is not always invertible
    rng = np.random.default_rng(4)
    samples = rng.normal(size=(8, 12, 3, 3, 2)).view("complex128")[..., 0]
    z = samples.reshape(8, 12, 9)
    z /= np.linalg.norm(z, axis=-1, keepdims=True)
    c = z @ z.conj().swapaxes(-1, -2)
    linked, _, estimator, _ = process_coherence_matrices(
        c[None].astype("complex64"), compute_crlb=False
    )

    result = phase_link_sandwich(samples)

    assert_array_equal(result.estimator, np.asarray(estimator)[0])
    fallback = result.estimator == 0
    assert np.any(fallback)
    evd = phase_link_sandwich(samples, use_evd=True)
    assert_allclose(result.factor[fallback], evd.factor[fallback])
    assert_allclose(np.angle(linked[0])[fallback], result.phase[fallback], atol=0.005)


@pytest.mark.parametrize("grid", [(1, 1), (0, 1), (12, 3), (1.5, 2)])
def test_invalid_block_grid(grid):
    with pytest.raises(ValueError, match="block_grid"):
        phase_link_sandwich(_window(), block_grid=grid)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"weights": -1}, "weights"),
        ({"weights": 1j}, "real spatial weights"),
        ({"reference_idx": 7}, "reference_idx"),
        ({"beta": 1.5}, "beta"),
        ({"zero_correlation_threshold": -0.1}, "zero_correlation_threshold"),
        ({"baseline_lag": 0}, "baseline_lag"),
        ({"gamma_jitter": -1.0}, "gamma_jitter"),
    ],
)
def test_invalid_options(kwargs, match):
    with pytest.raises(ValueError, match=match):
        phase_link_sandwich(_window(), **kwargs)


def test_invalid_samples():
    with pytest.raises(ValueError, match="complex SLCs"):
        phase_link_sandwich(np.abs(_window()))
    with pytest.raises(ValueError, match="complex SLCs"):
        phase_link_sandwich(_window()[0])


def _stack_inputs(use_evd, mask_input_ps=True):
    """Make a stack with nodata, a PS, SHP weights and a window with no SHP."""
    slcs = _window().astype("complex64")
    rng = np.random.default_rng(315)
    weights = rng.uniform(0.1, 1.2, (3, 6, 7, 9)).astype("float32")
    weights[0, 3] = 0
    ps = np.zeros(slcs.shape[1:], dtype=bool)
    ps[3, 3] = True
    nodata = np.zeros_like(ps)
    nodata[-5:-2, -3:-1] = True
    options = {
        "half_window": HalfWindow(3, 4),
        "strides": Strides(3, 2),
        "use_evd": use_evd,
        "beta": 0.2,
        "reference_idx": 3,
        "neighbor_arrays": weights,
        "ps_mask": ps,
        "nodata_mask": nodata,
        "mask_input_ps": mask_input_ps,
    }
    return slcs, options


@pytest.mark.parametrize("mask_input_ps", [True, False])
@pytest.mark.parametrize("use_evd", [True, False])
def test_stack_factor_matches_window_factor(use_evd, mask_input_ps):
    slcs, options = _stack_inputs(use_evd, mask_input_ps)
    linked = run_phase_linking(slcs, flatten=False, **options)
    result = estimate_phase_uncertainty(
        slcs, linked.cpx_phase, linked.estimator, block_grid=(2, 3), **options
    )

    assert result.factor.shape == (3, 6, 7, 6)
    assert result.factor.dtype == np.float32
    assert_array_equal(result.estimator, linked.estimator)
    assert_allclose(result.phase, np.moveaxis(np.angle(linked.cpx_phase), 0, -1))
    # Output pixel (1, 1) contains the PS, the looks of (2, 5) are all nodata
    # and (0, 3) has no SHP neighbors.
    for pixel in [(1, 1), (2, 5), (0, 3)]:
        assert np.isnan(result.std[pixel]).all()
    assert result.block_count[1, 1] == 0
    assert result.block_count[2, 5] == 0

    weights, ps, nodata = (
        options[k] for k in ("neighbor_arrays", "ps_mask", "nodata_mask")
    )
    slcs[:, (nodata | ps) if mask_input_ps else nodata] = np.nan
    num_equal = 0
    for i, j in np.ndindex(3, 6):
        if (i, j) in [(1, 1), (2, 5), (0, 3)]:
            continue
        # Stride (3, 2), half window (3, 4): the first window center is (1, 1).
        # The 7 x 9 window stays inside the 11 x 13 stack.
        row = np.clip(3 * i + 1 - 3, 0, 4)
        col = np.clip(2 * j + 1 - 4, 0, 4)
        single = phase_link_sandwich(
            slcs[:, row : row + 7, col : col + 9],
            block_grid=(2, 3),
            weights=weights[i, j],
            use_evd=use_evd,
            beta=0.2,
            reference_idx=3,
        )
        assert result.block_count[i, j] == single.block_count
        difference = np.angle(linked.cpx_phase[:, i, j] * np.exp(-1j * single.phase))
        if np.max(np.abs(difference)) > 1e-3:
            # The iteration of the phase linking step did not converge
            assert np.isnan(result.factor[i, j]).all()
        else:
            num_equal += 1
            assert_allclose(result.factor[i, j], single.factor, atol=2e-7)
    assert num_equal >= 5


def test_stack_factor_needs_same_phase_and_estimator():
    slcs, options = _stack_inputs(use_evd=True)
    linked = run_phase_linking(slcs, flatten=False, **options)
    kwargs = {"block_grid": (2, 3)} | options
    result = estimate_phase_uncertainty(
        slcs, linked.cpx_phase, linked.estimator, **kwargs
    )
    assert np.isfinite(result.std[0, 0]).all()

    # Rotate one date by more than the tolerance of 0.001 radians
    different_phase = linked.cpx_phase.copy()
    different_phase[5] *= np.exp(0.002j)
    rotated = estimate_phase_uncertainty(
        slcs, different_phase, linked.estimator, **kwargs
    )
    assert np.isnan(rotated.factor).all()
    assert_array_equal(rotated.block_count, result.block_count)

    other_estimator = estimate_phase_uncertainty(
        slcs, linked.cpx_phase, 1 - linked.estimator, **kwargs
    )
    assert np.isnan(other_estimator.factor).all()


def test_stack_invalid_block_grid():
    slcs, options = _stack_inputs(use_evd=True)
    linked = run_phase_linking(slcs, flatten=False, **options)
    with pytest.raises(ValueError, match="block_grid"):
        estimate_phase_uncertainty(
            slcs, linked.cpx_phase, linked.estimator, block_grid=(8, 1), **options
        )
