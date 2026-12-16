"""Checks against finite differences, Wishart moments and Dolphin's solver."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from dolphin.phase_link import (
    gaussian_phase_covariance,
    phase_link_sandwich,
    spatial_sampling_model,
)
from dolphin.phase_link._core import process_coherence_matrices
from dolphin.phase_link.crlb import compute_crlb


def _model(n=7):
    lag = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    return 0.65 * 0.8**lag + 0.2 + 0.15 * np.eye(n)


def _window(n=7, seed=42):
    rng = np.random.default_rng(seed)
    white = rng.normal(size=(n, 11, 13, 2)).view("complex128")[..., 0]
    phase = np.exp(1j * np.linspace(-2, 2, n))
    power = np.linspace(0.3, 1.4, n)
    return (phase * power)[:, None, None] * np.einsum(
        "ij,jab->iab", np.linalg.cholesky(_model(n)), white
    )


def _dense_phase(samples, weights, reference_idx, use_evd, beta, threshold, lag):
    """Independently recompute a phase after perturbing the pixel weights."""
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
        matrix = np.linalg.inv(gamma + 1e-6 * eye) * c
    values, vectors = np.linalg.eigh(matrix)
    idx = abs(values).argmax() if use_evd else abs(values - 0.99).argmin()
    v = vectors[:, idx]
    return v * v[reference_idx].conj()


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
    assert_allclose(result.factor, np.array(derivs).T * np.sqrt(6 / 5), atol=2e-8)
    assert_allclose(result.factor.sum(-1), 0, atol=1e-12)
    assert_allclose(result.covariance[ref], 0, atol=1e-15)
    assert_allclose(result.std**2, np.diag(result.covariance))
    assert np.min(np.linalg.eigvalsh(result.covariance)) >= -1e-12
    assert np.linalg.matrix_rank(result.covariance) <= 5


@pytest.mark.parametrize("use_evd", [True, False])
def test_referencing_contrasts_and_scaling(use_evd):
    z = np.stack([_window(seed=i) for i in range(3)])
    a = phase_link_sandwich(z, use_evd=use_evd)
    rescaled = z * np.linspace(0.2, 3.0, 7)[None, :, None, None]
    b = phase_link_sandwich(rescaled, use_evd=use_evd, reference_idx=4)
    assert_allclose(b.factor, a.factor - a.factor[:, 4:5], atol=1e-12)
    weights = np.array([0.0, -5, -3, -1, 1, 3, 5])
    assert_allclose(a.contrast_std(weights), b.contrast_std(weights))
    assert_allclose(b.contrast_std(weights) ** 2, weights @ b.covariance @ weights)
    assert not np.allclose(b.contrast_std(weights) ** 2, b.std**2 @ weights**2)
    with pytest.raises(ValueError, match="coefficient"):
        a.contrast_std([1.0])


def test_gaussian_emi_equals_referenced_information():
    rng = np.random.default_rng(912)
    for ref in [0, 2, -1]:
        for _ in range(10):
            a = rng.uniform(size=(5, 5))
            r = a @ a.T + np.eye(5)
            r /= np.sqrt(np.outer(r.diagonal(), r.diagonal()))
            covariance = gaussian_phase_covariance(
                r, 23.5, gamma_jitter=0, reference_idx=ref
            )
            keep = np.delete(np.arange(5), ref)
            assert_allclose(
                covariance[np.ix_(keep, keep)],
                compute_crlb(r, 23.5, 0, ref),
                rtol=5e-11,
                atol=1e-12,
            )
            assert_array_equal(covariance[ref], 0)


@pytest.mark.parametrize("evd", [False, True])
def test_gaussian_matches_empirical_wishart_directions(evd):
    # A Hermitian orthonormal basis pushed through a square root is an
    # exact square root of the real-coordinate proper Wishart covariance.
    from dolphin.phase_link.uncertainty import _differentiate

    r = _model()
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
        "zero_correlation_threshold": 0.0,
        "reference_idx": 3,
        "gamma_jitter": 1e-6,
    }
    _, jac, _ = _differentiate(r, np.stack(directions), baseline_lag=None, **kwargs)
    cov = gaussian_phase_covariance(r, 77, **kwargs)
    assert_allclose(cov, jac @ jac.T / 77, atol=1e-13)
    more = gaussian_phase_covariance(np.stack([r, r]), 154, **kwargs)
    assert_allclose(more, np.stack([cov, cov]) / 2, atol=1e-13)


def test_weighted_evd_equal_to_bound_for_exchangeable_looks_only_in_example():
    r = 0.6 * np.ones((6, 6)) + 0.4 * np.eye(6)
    evd = gaussian_phase_covariance(r, 50, use_evd=True)
    assert_allclose(evd[1:, 1:], compute_crlb(r, 50, 0), atol=1e-12)
    evd = gaussian_phase_covariance(_model(), 50, use_evd=True)
    assert np.all(np.diag(evd)[1:] > np.diag(compute_crlb(_model(), 50, 0)))


def test_masks_and_singular_windows_do_not_contaminate_batch():
    data = np.stack([_window()] * 5)
    data[0, 2] = 0
    data[1] = np.nan
    data[2, 2, 0, 0] = np.nan
    data[3, :, 1:, :] = 0
    data[3, :, :, 1:] = 0
    res = phase_link_sandwich(data)
    assert np.isnan(res.factor[[0, 1, 3]]).all()
    assert_array_equal(res.block_count, [9, 0, 9, 1, 9])
    assert np.isfinite(res.factor[[2, 4]]).all()
    mask = np.ones(data.shape[-2:], dtype=bool)
    mask[0, 0] = False
    assert_allclose(phase_link_sandwich(data[-1], weights=mask).factor, res.factor[2])
    for evd in [True, False]:
        tied = np.eye(4, dtype=complex).reshape(4, 2, 2)
        assert np.isnan(
            phase_link_sandwich(tied, block_grid=(2, 2), use_evd=evd).std
        ).all()


def test_emi_fallback_matches_dolphin():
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
def test_invalid_inputs(grid):
    with pytest.raises(ValueError, match="block_grid"):
        phase_link_sandwich(_window(), block_grid=grid)
    with pytest.raises(ValueError, match="weights"):
        phase_link_sandwich(_window(), weights=-1)
    with pytest.raises(ValueError, match="reference_idx"):
        phase_link_sandwich(_window(), reference_idx=7)
    with pytest.raises(ValueError, match="unit diagonal"):
        gaussian_phase_covariance(_model() + 1, 5)
    with pytest.raises(ValueError, match="positive"):
        gaussian_phase_covariance(_model(), 0)


@pytest.mark.parametrize("evd", [True, False])
def test_stack_windows_masks_and_ps(evd):
    from dolphin._types import HalfWindow, Strides
    from dolphin.phase_link import run_phase_linking

    z = _window().astype("complex64")
    rng = np.random.default_rng(315)
    weights = rng.uniform(0.1, 1.2, (3, 6, 7, 9)).astype("float32")
    ps = np.zeros(z.shape[1:], dtype=bool)
    ps[3, 3] = True
    nodata = np.zeros_like(ps)
    nodata[-5:-2, -3:-1] = True
    weights[0, 3] = 0
    opts = {
        "half_window": HalfWindow(3, 4),
        "strides": Strides(3, 2),
        "use_evd": evd,
        "beta": 0.2,
        "reference_idx": 3,
        "flatten": False,
        "neighbor_arrays": weights,
        "ps_mask": ps,
        "nodata_mask": nodata,
        "mask_input_ps": True,
        "crlb_num_looks": 22.5,
    }
    base = run_phase_linking(z, **opts)
    output = run_phase_linking(z, **opts, uncertainty_block_grid=(2, 3))
    assert base.uncertainty is None
    assert_array_equal(output.cpx_phase, base.cpx_phase)
    assert_array_equal(output.crlb_std_dev, base.crlb_std_dev)
    result = output.uncertainty
    assert result.factor.shape == (3, 6, 7, 6)
    assert np.isnan(result.std[1, 1]).all()  # PS substitution
    assert np.isnan(result.std[2, 5]).all()  # nodata
    assert np.isnan(result.std[0, 3]).all()  # no neighbors
    # The look count belongs only to the Gaussian diagnostic. A fourfold
    # increase halves its SD and leaves both the block and PS estimates alone.
    more = run_phase_linking(
        z, **(opts | {"crlb_num_looks": 90.0}), uncertainty_block_grid=(2, 3)
    )
    assert np.isfinite(output.crlb_std_dev[:, 0, 0]).all()
    assert output.crlb_std_dev[0, 0, 0] > 0
    assert_allclose(
        more.crlb_std_dev[:, 0, 0], output.crlb_std_dev[:, 0, 0] / 2, rtol=1e-5
    )
    assert_array_equal(more.crlb_std_dev[:, 1, 1], output.crlb_std_dev[:, 1, 1])
    assert_array_equal(more.uncertainty.factor, result.factor)
    z[:, ps | nodata] = np.nan
    accepted = 0
    for i, j in [(0, 0), (1, 3), (2, 4), (0, 5)]:
        y = np.clip(3 * i + 1 - 3, 0, 4)
        x = np.clip(2 * j + 1 - 4, 0, 4)
        single = phase_link_sandwich(
            z[:, y : y + 7, x : x + 9],
            block_grid=(2, 3),
            weights=weights[i, j],
            use_evd=evd,
            reference_idx=3,
            beta=0.2,
        )
        # Some low-gap EMI iterations reach the iteration limit on this
        # window before they converge to the stationary solution.
        delta = np.angle(output.cpx_phase[:, i, j] * np.exp(-1j * single.phase))
        if np.max(np.abs(delta)) > 1e-3:
            assert np.isnan(result.factor[i, j]).all()
        else:
            accepted += 1
            assert_allclose(result.factor[i, j], single.factor, atol=2e-7)
    assert accepted >= 2
    with pytest.raises(ValueError, match="flatten"):
        run_phase_linking(z, HalfWindow(3, 4), uncertainty_block_grid=(2, 3))


def test_uncertainty_config():
    from dolphin.workflows.config import PhaseLinkingOptions

    assert PhaseLinkingOptions().uncertainty_block_grid is None
    assert PhaseLinkingOptions(
        uncertainty_block_grid=[3, 3]
    ).uncertainty_block_grid == (3, 3)
    for kwargs in [
        {"flatten": True},
        {"uncertainty_block_grid": (0, 1)},
        {"uncertainty_block_grid": (1, 1)},
        {"uncertainty_block_grid": (99, 1)},
        {"crlb_num_looks": 0},
    ]:
        with pytest.raises(ValueError):
            PhaseLinkingOptions(**({"uncertainty_block_grid": (2, 2)} | kwargs))


@pytest.mark.parametrize("evd,cap", [(True, 1), (False, 2)])
def test_sequential_derivative_includes_recompression(evd, cap):
    from dolphin.phase_link import compress, sequential_phase_link_sandwich

    z = _window(9, seed=111)[:, :10, :12]
    sy, sx = 5, 4
    grid = (2, 3)
    # The same six perturbations affect every solve, including overlapping
    # windows and the recompression of all non-final ministacks.
    labels = (np.arange(10)[:, None] // 5) * 3 + np.arange(12)[None, :] // 4
    result = sequential_phase_link_sandwich(
        z,
        half_window=(3, 3),
        strides=(sy, sx),
        ministack_size=4,
        max_num_compressed=cap,
        block_grid=grid,
        use_evd=evd,
        beta=0.15,
    )

    def relink(weights):
        compressed = []
        history = []
        for start in [0, 4, 8]:
            k = len(compressed)
            ref = max(k - 1, 0)
            data = np.stack([*compressed, *z[start : start + 4]])
            linked = np.empty((len(data), 2, 3), dtype=complex)
            for i, j in np.ndindex((2, 3)):
                y = np.clip(sy * i + sy // 2 - 3, 0, 3)
                x = np.clip(sx * j + sx // 2 - 3, 0, 5)
                window = data[:, y : y + 7, x : x + 7]
                values = _dense_phase(
                    window, weights[y : y + 7, x : x + 7], ref, evd, 0.15, 0, None
                )
                linked[:, i, j] = np.exp(1j * np.angle(values))
            history.extend(linked[k:])
            compressed.append(
                compress(data, linked, first_real_slc_idx=k, reference_idx=ref)
            )
            compressed = compressed[-cap:]
        return np.stack(history, axis=-1)

    original = relink(np.ones_like(labels))
    assert_allclose(np.exp(1j * result.phase), original, atol=1e-12)
    eps = 2e-5
    gradients = []
    for group in range(6):
        perturb = eps * (labels == group)
        gradients.append(
            np.angle(relink(1 + perturb) * relink(1 - perturb).conj()) / (2 * eps)
        )
    assert_allclose(
        result.factor, np.stack(gradients, axis=-1) * np.sqrt(6 / 5), atol=1e-8
    )
    assert_allclose(result.factor.sum(axis=-1), 0, atol=1e-12)
    assert result.estimator.shape == (2, 3, 3)
    # Compare two nearby positions whose clamped windows overlap. The
    # covariance of the difference uses their shared block coordinates.
    a, b = result.factor[0, :2]
    assert np.linalg.norm(a @ b.T) > 1e-3
    assert_allclose(
        (a - b) @ (a - b).T,
        result.covariance[0, 0] + result.covariance[0, 1] - a @ b.T - b @ a.T,
        atol=1e-14,
    )


def test_sequential_single_stack_and_invalid_support():
    from dolphin.phase_link import sequential_phase_link_sandwich

    z = _window()
    opts = {"half_window": (5, 6), "strides": (11, 13), "ministack_size": 8}
    result = sequential_phase_link_sandwich(z, **opts)
    assert_allclose(result.factor[0, 0], phase_link_sandwich(z).factor, atol=1e-12)
    with pytest.raises(ValueError, match="complete"):
        sequential_phase_link_sandwich(z * np.nan, **opts)
    with pytest.raises(ValueError, match="multiples"):
        sequential_phase_link_sandwich(z, **(opts | {"strides": (3, 4)}))
    with pytest.raises(ValueError, match="intersect"):
        sequential_phase_link_sandwich(z, **(opts | {"half_window": (0, 0)}))


def test_spatial_sampling_equal_blocks():
    model = spatial_sampling_model(np.eye(36), (6, 6))
    assert_allclose(model, [36.0, 1.0, 8.0])
    texture = spatial_sampling_model(np.eye(36), (6, 6), texture_variance=0.4)
    assert_allclose(texture, [36.0 / 1.4, 1.0, 8.0])
    w = np.ones((6, 6))
    w[:2, :2] = 0
    subset = spatial_sampling_model(np.eye(36), (6, 6), weights=w)
    assert_allclose(subset, [32.0, 1.0, 7.0])


def test_spatial_sampling_effective_looks():
    # Normalized [0.5,1,0.5] in both directions, including the finite edges.
    k = np.arange(15)
    lag = np.abs(k[None, :] - k[:, None])
    axis = np.where(
        lag == 0, 1.0, np.where(lag == 1, 2 / 3, np.where(lag == 2, 1 / 6, 0.0))
    )
    rho = np.kron(axis, axis)
    expected = (
        225 / (1 + 2 * (14 / 15) * (2 / 3) ** 2 + 2 * (13 / 15) * (1 / 6) ** 2) ** 2
    )
    m = spatial_sampling_model(rho, (15, 15))
    assert_allclose(m.effective_looks, expected)
    assert 1.08 < m.block_std_scale < 1.10
    assert 7 < m.effective_df < 8
    # The arbitrary phases of the spatial correlation cancel.
    v = np.exp(1j * np.arange(225) / 100)
    m2 = spatial_sampling_model(v[:, None] * rho * v.conj()[None, :], (15, 15))
    assert_allclose(m, m2)


def test_spatial_sampling_weighted_centering():
    # An independent contraction using individual look fluctuations.
    n = 15
    rho = 0.6 ** np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    weights = np.arange(n, dtype=float).reshape(3, 5)
    weights[1, :3] = 0
    w = weights.ravel() / weights.sum()
    noise = np.linalg.cholesky(rho**2)
    total = w @ noise
    pixel = w[:, None] * (noise - total)
    groups = pixel.reshape(3, 5, n)
    blocks = np.stack([groups[:, :3].sum(1), groups[:, 3:].sum(1)], axis=1).reshape(
        -1, n
    )
    model = spatial_sampling_model(rho, (3, 5), block_grid=(3, 2), weights=weights)
    assert_allclose(model.effective_looks, 1 / (total @ total))
    # One empty block leaves five groups.
    assert_allclose(
        model.block_std_scale * np.sqrt(5 / 4) * np.linalg.norm(blocks),
        np.linalg.norm(total),
    )
    assert 1 <= model.effective_df <= 4


@pytest.mark.parametrize(
    "rho,options",
    [
        (np.eye(3), {}),
        (np.ones((4, 4)), {}),
        (np.eye(4), {"texture_variance": -1}),
        (np.eye(4), {"weights": np.zeros((2, 2))}),
        (np.eye(4), {"weights": np.ones((2, 2), complex)}),
        (np.eye(4), {"weights": np.full((2, 2), -1)}),
        (np.full((4, 4), np.nan), {}),
        (np.ones((4, 4)) * 2 - np.eye(4), {}),
    ],
)
def test_invalid_spatial_sampling(rho, options):
    with pytest.raises(ValueError):
        spatial_sampling_model(rho, (2, 2), block_grid=(2, 2), **options)
