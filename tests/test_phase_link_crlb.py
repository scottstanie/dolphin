# tests/test_crlb.py
from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from dolphin.phase_link.covariance import coh_mat_single
from dolphin.phase_link.crlb import (
    _examples,
    compute_crlb,
    compute_crlb_jax,
    compute_lower_bound_std,
)
from dolphin.phase_link.simulate import simulate_coh, simulate_neighborhood_stack


def _get_example(name: str, N: int = 10) -> np.ndarray:
    C_ar1, C_const = _examples(N=N)
    mapping = {"ar1": C_ar1, "const": C_const}
    try:
        return mapping[name]
    except KeyError as exc:
        raise ValueError(f"Unknown example '{name}'.") from exc


@pytest.mark.parametrize("example", ["ar1", "const"])
def test_crlb_and_std_consistency(example: str) -> None:
    N = 8
    C = _get_example(example, N)
    num_looks = 7
    aps_var = 0.0

    # Full FIM-inverse (Σ) and std-dev vector
    sigma = compute_crlb(C, num_looks, aps_var)
    std_vec = compute_lower_bound_std(C, num_looks, aps_var)

    # Shape checks
    assert sigma.shape == (N - 1, N - 1)
    assert std_vec.shape == (N,)

    # Consistency:  std_vec[1:] == sqrt(diag(sigma)); std_vec[0] is the reference epoch
    np.testing.assert_allclose(
        std_vec[1:], np.sqrt(np.diag(sigma)), rtol=1e-8, atol=1e-10
    )
    assert std_vec[0] == 0.0


@pytest.mark.parametrize("example", ["ar1", "const"])
@pytest.mark.parametrize("aps_var", [0.0, 1e-2])
def test_numpy_vs_jax(example: str, aps_var: float) -> None:
    """`compute_crlb_jax` should match `compute_lower_bound_std` (numpy)"""
    N = 9
    C = _get_example(example, N)
    num_looks = 10
    ref_idx = 0

    # NumPy “truth”
    std_np = compute_lower_bound_std(C, num_looks, aps_var)

    # JAX implementation
    std_jax = np.asarray(
        compute_crlb_jax(
            jnp.asarray(C),
            num_looks=num_looks,
            reference_idx=ref_idx,
            aps_variance=aps_var,
            gamma_jitter=0.0,  # disable extra regularization for fair comparison
            fim_jitter=0.0,
        )
    )

    np.testing.assert_allclose(std_np, std_jax, rtol=5e-4, atol=1e-6)


@pytest.mark.parametrize("aps_var", [0.0, 1e-2])
def test_batched_jax(aps_var: float) -> None:
    """Batched CRLB solves should avoid deprecated batched-vector solves."""
    matrices = np.stack(_examples(N=9))
    num_looks = 10
    expected = np.stack(
        [compute_lower_bound_std(C, num_looks, aps_var) for C in matrices]
    )

    actual = np.asarray(
        compute_crlb_jax(
            jnp.asarray(matrices),
            num_looks=num_looks,
            reference_idx=0,
            aps_variance=aps_var,
            gamma_jitter=0.0,
            fim_jitter=0.0,
            mask_zero_blocks=False,
        )
    )

    np.testing.assert_allclose(expected, actual, rtol=5e-4, atol=1e-6)


def test_large_n_no_nans() -> None:
    """Test regularized stability and unregularized agreement for large N."""
    N = 100
    C = _get_example("ar1", N)
    num_looks = 10
    aps_var = 1e-3

    # Test NumPy implementation
    std_np = compute_lower_bound_std(C, num_looks, aps_var)
    assert not np.any(np.isnan(std_np)), "NumPy implementation produced NaNs"
    assert std_np.shape == (N,), f"Expected shape ({N},), got {std_np.shape}"
    assert std_np[0] == 0.0, "Reference epoch should have zero std"
    assert np.all(std_np[1:] > 0), "All non-reference epochs should have positive std"

    # Test the regularized JAX implementation for numerical stability
    std_jax_regularized = np.asarray(
        compute_crlb_jax(
            jnp.asarray(C),
            num_looks=num_looks,
            reference_idx=0,
            aps_variance=aps_var,
            gamma_jitter=1e-6,  # Small jitter for numerical stability
            fim_jitter=1e-6,
        )
    )
    assert not np.isnan(std_jax_regularized).any()
    assert std_jax_regularized.shape == (N,)
    assert std_jax_regularized[0] == 0.0
    assert np.all(std_jax_regularized[1:] > 0)

    # Compare equivalent unregularized calculations
    std_jax_unregularized = np.asarray(
        compute_crlb_jax(
            jnp.asarray(C),
            num_looks=num_looks,
            reference_idx=0,
            aps_variance=aps_var,
            gamma_jitter=0.0,
            fim_jitter=0.0,
        )
    )
    np.testing.assert_allclose(std_np, std_jax_unregularized, rtol=5e-4, atol=1e-5)


@pytest.mark.parametrize("num_acq", [10, 25])
@pytest.mark.parametrize("neighbor_samples", [100, 500])
def test_crlb_with_empirical_coherence(num_acq: int, neighbor_samples: int) -> None:
    """Test CRLB computation using empirical coherence matrices from simulations.

    This tests different properties than theoretical matrices, especially
    with regard to positive definiteness and numerical stability.
    """
    np.random.seed(42)  # For reproducible results

    # Generate a theoretical coherence matrix using simulate_coh
    C_true, _ = simulate_coh(
        num_acq=num_acq,
        gamma_inf=0.2,
        gamma0=0.9,
        Tau0=100,
        acq_interval=12,
        add_signal=False,
    )

    # Generate empirical samples using simulate_neighborhood_stack
    samples = simulate_neighborhood_stack(C_true, neighbor_samples=neighbor_samples)

    # Compute empirical coherence matrix
    C_empirical = coh_mat_single(samples)

    # Test parameters
    num_looks = int(np.sqrt(neighbor_samples))  # Effective looks
    aps_var = 1e-3
    ref_idx = 0

    # Test that CRLB computation doesn't fail with empirical matrix
    std_np = compute_lower_bound_std(C_empirical, num_looks, aps_var)
    std_jax = np.asarray(
        compute_crlb_jax(
            jnp.asarray(C_empirical),
            num_looks=num_looks,
            reference_idx=ref_idx,
            aps_variance=aps_var,
            gamma_jitter=1e-5,
            fim_jitter=1e-5,
        )
    )

    # Basic sanity checks
    assert not np.any(
        np.isnan(std_np)
    ), "NumPy implementation produced NaNs with empirical matrix"
    assert not np.any(
        np.isnan(std_jax)
    ), "JAX implementation produced NaNs with empirical matrix"
    assert std_np.shape == (
        num_acq,
    ), f"Expected shape ({num_acq},), got {std_np.shape}"
    assert std_jax.shape == (
        num_acq,
    ), f"Expected shape ({num_acq},), got {std_jax.shape}"
    assert std_np[0] == 0.0, "Reference epoch should have zero std"
    assert std_jax[0] == 0.0, "Reference epoch should have zero std"
    assert np.all(
        std_np[1:] > 0
    ), "All non-reference epochs should have positive std (NumPy)"
    assert np.all(
        std_jax[1:] > 0
    ), "All non-reference epochs should have positive std (JAX)"

    # The empirical and theoretical should be reasonably close, but differ
    # due to sampling variation and potential positive definiteness issues
    np.testing.assert_allclose(std_np, std_jax, rtol=1e-2, atol=1e-4)

    # Test that empirical results are reasonable compared to theoretical
    std_theoretical = compute_lower_bound_std(C_true, num_looks, aps_var)

    # Empirical should be in the same ballpark as theoretical, but may differ
    # due to sampling effects and different matrix properties
    assert np.all(std_np[1:]) > 0
    assert np.all(std_theoretical[1:]) > 0
    # Allow some tolerance since empirical can vary substantially from theoretical
    assert 0.1 < np.median(std_np[1:]) / np.median(std_theoretical[1:]) < 10.0


@pytest.mark.parametrize("use_evd", [True, False])
@pytest.mark.parametrize("ref,first_real", [(2, 0), (-1, 2), (0, 2)])
def test_crlb_follows_phase_reference(ref, first_real, use_evd):
    from dolphin.phase_link._core import process_coherence_matrices

    gamma = _get_example("ar1", 6)
    phase = np.linspace(-0.3, 0.6, len(gamma))
    coh = gamma * np.exp(1j * (phase[:, None] - phase[None, :]))
    linked, _, _, sd = process_coherence_matrices(
        jnp.asarray(coh)[None, None],
        use_evd=use_evd,
        reference_idx=ref,
        first_real_slc_idx=first_real,
        num_looks=60,
    )
    np.testing.assert_allclose(np.angle(linked[0, 0]), phase - phase[ref], atol=1e-4)
    # The NumPy calculation references its first date. Put ref there and
    # undo the permutation to check every marginal in the original order.
    order = np.roll(np.arange(len(gamma)), -ref)
    expected = compute_lower_bound_std(gamma[np.ix_(order, order)], 60, 0)
    assert sd[0, 0, ref] == 0
    np.testing.assert_allclose(np.asarray(sd)[0, 0, order], expected, rtol=1e-4)


@pytest.mark.parametrize("ref", [0, 2, -1])
@pytest.mark.parametrize("aps_var", [0.0, 0.04])
def test_reference_idx_numpy_vs_jax(ref: int, aps_var: float) -> None:
    """Both implementations give 0 at `reference_idx` and agree elsewhere."""
    gamma = _get_example("ar1", 6)
    phase = np.linspace(-0.3, 0.6, len(gamma))
    coh = gamma * np.exp(1j * (phase[:, None] - phase[None, :]))

    std_np = compute_lower_bound_std(coh, 20, aps_var, reference_idx=ref)
    std_jax = compute_crlb_jax(jnp.asarray(coh), 20, ref, aps_var)

    assert std_np.shape == (len(gamma),)
    assert std_np[ref] == 0
    assert np.all(np.delete(std_np, ref) > 0)
    # The bound depends on the coherence magnitudes only
    assert not np.iscomplexobj(std_jax)
    np.testing.assert_allclose(std_jax, std_np, rtol=1e-4)


def test_change_of_reference_and_aps() -> None:
    """The bound for a new reference is a linear transform of the first one."""
    n, ref, aps_var = 5, 2, 0.04
    gamma = _get_example("ar1", n)
    # Covariance of all phases relative to date 0 (zero row and column at 0)
    cov_ref0 = np.pad(compute_crlb(gamma, 20, 0), ((1, 0), (1, 0)))
    # Subtract the phase at `ref` from each date, then drop the `ref` row.
    # The screen is independent between dates: add it before the transform.
    transform = np.delete(np.eye(n) - np.eye(n)[ref], ref, axis=0)
    expected = transform @ (cov_ref0 + aps_var * np.eye(n)) @ transform.T

    np.testing.assert_allclose(compute_crlb(gamma, 20, aps_var, ref), expected)
    np.testing.assert_allclose(
        compute_crlb_jax(jnp.asarray(gamma), 20, ref, aps_var),
        np.insert(np.sqrt(np.diag(expected)), ref, 0),
        rtol=1e-5,
    )


@pytest.mark.parametrize("example", ["ar1", "const"])
def test_aps_matches_hybrid_bound(example: str) -> None:
    """`compute_crlb` equals Eq. (22) of Tebaldini and Monti Guarnieri (2010)."""
    n, num_looks, aps_var = 6, 12, 0.02
    gamma = _get_example(example, n)
    X = 2 * num_looks * (gamma * np.linalg.inv(gamma) - np.eye(n))
    theta = np.eye(n)[:, 1:]
    R_inv = np.eye(n) / aps_var
    hybrid_fim = theta.T @ (X - X @ np.linalg.inv(X + R_inv) @ X) @ theta

    np.testing.assert_allclose(
        compute_crlb(gamma, num_looks, aps_var), np.linalg.inv(hybrid_fim), rtol=1e-9
    )


def test_indefinite_magnitude_matrix() -> None:
    """A magnitude matrix that is not positive definite has no bound."""
    gamma = np.array([[1, 0.9, 0.9], [0.9, 1, 0.1], [0.9, 0.1, 1]])
    assert np.linalg.eigvalsh(gamma)[0] < 0

    with pytest.raises(np.linalg.LinAlgError):
        compute_crlb(gamma, 10)
    assert np.isnan(compute_crlb_jax(jnp.asarray(gamma), 10, 0)).all()


def test_disconnected_acquisitions() -> None:
    """Two groups of dates with zero coherence between them have no bound."""
    pairs = np.eye(4) + np.diag([0.4, 0, 0.2], 1) + np.diag([0.4, 0, 0.2], -1)
    connected = pairs.copy()
    connected[2, 1] = connected[1, 2] = 0.1

    with pytest.raises(np.linalg.LinAlgError, match="identifiable"):
        compute_crlb(pairs, 12)

    batch = jnp.asarray([pairs, connected, np.eye(4)])
    sig = np.asarray(compute_crlb_jax(batch, 12, 0))
    assert np.isnan(sig[[0, 2]]).all()
    # The matrices with no bound do not change the result of the valid one
    expected = compute_lower_bound_std(connected, 12, aps_variance=0)
    np.testing.assert_allclose(sig[1], expected, rtol=1e-5)

    # A ridge on the Fisher matrix does not make the offset identifiable
    ridge = np.asarray(compute_crlb_jax(batch, 12, 0, fim_jitter=1e-6))
    assert np.isnan(ridge[[0, 2]]).all()


def test_asymmetric_magnitude_matrix() -> None:
    gamma = _get_example("ar1", 4).copy()
    gamma[0, 1] = 0.5

    with pytest.raises(ValueError, match="symmetric"):
        compute_crlb(gamma, 10)
    assert np.isnan(compute_crlb_jax(jnp.asarray(gamma), 10, 0)).all()


def test_weak_correlation() -> None:
    """The bound for two dates is `sqrt((1 - rho^2) / (2 L rho^2))` for small rho."""
    from dolphin.phase_link._core import process_coherence_matrices

    rho, num_looks = 1e-5, 5
    expected = np.sqrt((1 - rho**2) / (2 * num_looks * rho**2))
    gamma = jnp.asarray([[1.0, rho], [rho, 1.0]], dtype=jnp.float32)

    sigma = compute_crlb_jax(gamma, num_looks, 0)
    np.testing.assert_allclose(sigma[1], expected, rtol=1e-5)

    _, _, _, phase_sd = process_coherence_matrices(
        gamma.astype(jnp.complex64)[None, None], use_evd=True, num_looks=num_looks
    )
    np.testing.assert_allclose(phase_sd[0, 0, 1], expected, rtol=1e-5)

    # A ridge adds `fim_jitter` to the Fisher information of the difference
    ridge = compute_crlb_jax(gamma, num_looks, 0, fim_jitter=1e-6)
    np.testing.assert_allclose(ridge[1], (1 / expected**2 + 1e-6) ** -0.5)


@pytest.mark.parametrize("use_evd", [True, False])
def test_clipped_correlation_gives_nan(use_evd: bool) -> None:
    """`zero_correlation_threshold` can disconnect the dates of one pixel."""
    from dolphin.phase_link._core import process_coherence_matrices

    # Two pairs of dates: strong coherence in a pair, weak between the pairs
    gamma = np.full((4, 4), 0.1)
    gamma[:2, :2] = gamma[2:, 2:] = 0.8
    np.fill_diagonal(gamma, 1)
    C = jnp.asarray(gamma, dtype=jnp.complex64)[None, None]

    _, _, _, sd = process_coherence_matrices(C, use_evd=use_evd, num_looks=10)
    expected = compute_lower_bound_std(gamma, 10, 0)
    np.testing.assert_allclose(sd[0, 0], expected, rtol=1e-4)

    _, _, _, sd_clipped = process_coherence_matrices(
        C, use_evd=use_evd, num_looks=10, zero_correlation_threshold=0.2
    )
    assert np.isnan(sd_clipped).all()


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"num_looks": 0}, "num_looks"),
        ({"num_looks": -1}, "num_looks"),
        ({"num_looks": np.nan}, "num_looks"),
        ({"aps_variance": -0.1}, "aps_variance"),
        ({"reference_idx": 4}, "reference_idx"),
        ({"reference_idx": -5}, "reference_idx"),
    ],
)
def test_invalid_parameters(kwargs: dict, match: str) -> None:
    gamma = _get_example("ar1", 4)
    np_kwargs = {"num_looks": 10, "aps_variance": 0.0, "reference_idx": 0} | kwargs
    with pytest.raises(ValueError, match=match):
        compute_crlb(gamma, **np_kwargs)
    with pytest.raises(ValueError, match=match):
        compute_crlb_jax(jnp.asarray(gamma), **np_kwargs)


def test_invalid_jitter() -> None:
    gamma = jnp.asarray(_get_example("ar1", 4))
    with pytest.raises(ValueError, match="finite and nonnegative"):
        compute_crlb_jax(gamma, 5, 0, fim_jitter=-1)
    with pytest.raises(ValueError, match="finite and nonnegative"):
        compute_crlb_jax(gamma, 5, 0, gamma_jitter=np.inf)
    with pytest.raises(ValueError, match="square"):
        compute_crlb(np.ones((3, 4)), 5)
    with pytest.raises(ValueError, match="square"):
        compute_crlb_jax(jnp.ones((3, 4)), 5, 0)
