from __future__ import annotations

from functools import partial

import jax.numpy as jnp
import numpy as np
from jax import Array, jit, lax
from jax.scipy.linalg import cho_factor, cho_solve
from numpy.linalg import inv
from numpy.typing import ArrayLike


def compute_crlb(
    coherence_matrix: ArrayLike,
    num_looks: float,
    aps_variance: float = 0.01,
    reference_idx: int = 0,
) -> np.ndarray:
    r"""Compute the Cramer-Rao Lower Bound (CRLB) for phase linking estimation.

    Uses notation from [@Tebaldini2010MethodsPerformancesMultiPass], such that
    the Fisher information matrix, $X$, is computed as

    \begin{equation}
        X = 2L (\Gamma \circ \Gamma^{-1} - I)
    \end{equation}

    where $\Gamma$ is the matrix of coherence magnitudes of a circular complex
    Gaussian model with zero closure phase, $L$ is the number of independent
    looks, and $I$ is the identity matrix.

    The CRLB is then computed as

    \begin{equation}
        \mathrm{CRLB} = \mathrm{inv}(\mathrm{\Theta}^T X \mathrm{\Theta})
    \end{equation}

    where $\mathrm{\Theta}$ is a matrix of partial derivatives, which, for direct
    phase estimation, is the identity with the reference column removed.

    If the APS variance is non-zero, the CRLB is modified as

    \begin{equation}
        \mathrm{CRLB} =
        [\Theta^T (X - X(X + R_\mathrm{APS}^{-1})^{-1}X) \Theta]^{-1}
    \end{equation}

    where $R_\mathrm{APS} = \alpha I$. This is equal to the decorrelation
    bound plus the covariance of the atmospheric differences,
    $\alpha (I + \mathbf{1}\mathbf{1}^T)$.

    See Equations (21) and (22) in [@Tebaldini2010MethodsPerformancesMultiPass].

    Parameters
    ----------
    coherence_matrix : ArrayLike
        Complex coherence matrix (N x N)
    num_looks : float
        Number of independent looks.
    aps_variance : float
        Variance of the atmospheric phase screen, in radians squared.
        If 0, the bound contains phase decorrelation only.
    reference_idx : int
        Index of the reference acquisition. Negative values count from the end.

    Returns
    -------
    np.ndarray
        Covariance bound in radians squared, shape (N-1, N-1), with the
        reference acquisition omitted.

    Raises
    ------
    ValueError
        If the matrix is not square, finite and symmetric in magnitude, or if
        `num_looks`, `aps_variance` or `reference_idx` is out of range.
    np.linalg.LinAlgError
        If the magnitude matrix is not positive definite, or if the coherence
        does not connect every acquisition to the reference.

    """
    gamma = np.abs(coherence_matrix).astype(np.float64)
    if gamma.ndim != 2 or gamma.shape[0] != gamma.shape[1]:
        raise ValueError("Expected a square coherence matrix")
    n = len(gamma)
    _validate_parameters(n, reference_idx, num_looks, aps_variance)
    if not np.isfinite(gamma).all() or not np.allclose(gamma, gamma.T):
        raise ValueError("Expected a finite symmetric magnitude matrix")
    keep = np.delete(np.arange(n), reference_idx)
    # The elementwise magnitude of a coherence matrix is not always positive
    # definite. `cholesky` raises for a matrix that is not a valid model.
    np.linalg.cholesky(gamma)
    product = gamma * inv(gamma)
    # Each row of X sums to zero. Summing the off-diagonals avoids the
    # cancellation in `product - I` when the correlation is small.
    np.fill_diagonal(product, 0)
    fisher = 2 * num_looks * (product - np.diag(product.sum(axis=1)))
    reduced = fisher[np.ix_(keep, keep)]
    if np.linalg.matrix_rank(reduced) < n - 1:
        raise np.linalg.LinAlgError("Phase differences are not identifiable")
    return inv(reduced) + aps_variance * (np.eye(n - 1) + 1)


def _validate_parameters(
    n: int, reference_idx: int, num_looks: float, aps_variance: float
) -> None:
    if n < 2 or not -n <= reference_idx < n:
        raise ValueError("Need at least two dates and a valid reference_idx")
    if not np.isfinite(num_looks) or num_looks <= 0:
        raise ValueError("num_looks must be finite and positive")
    if not np.isfinite(aps_variance) or aps_variance < 0:
        raise ValueError("aps_variance must be finite and nonnegative")


def compute_lower_bound_std(
    coherence_matrix: ArrayLike,
    num_looks: float,
    aps_variance: float = 0.01,
    reference_idx: int = 0,
) -> np.ndarray:
    """Compute the Cramer Rao lower bound on the phase linking estimator variance.

    Returns the result as a standard deviation (in radians) per epoch.

    Parameters
    ----------
    coherence_matrix : ArrayLike
        Complex coherence matrix (N x N)
    num_looks : float
        Number of independent looks.
    aps_variance : float
        Variance of the APS, in radians squared.
        If 0, The bound only considers the variance due to phase decorrelation, not
        atmospheric noise.
        Default is 0.01.
    reference_idx : int
        Index of the reference acquisition. Negative values count from the end.

    Returns
    -------
    lower_bound_std : np.ndarray
        Lower bound on the standard deviation of the phase linking estimator,
        shape (N,). The value at `reference_idx` is 0.

    """
    crlb = compute_crlb(
        coherence_matrix=coherence_matrix,
        num_looks=num_looks,
        aps_variance=aps_variance,
        reference_idx=reference_idx,
    )

    estimator_stddev = np.sqrt(np.diag(crlb))
    return np.insert(estimator_stddev, reference_idx % (len(crlb) + 1), 0.0)


def _theta_indices(n: int, ref: int) -> Array:
    return jnp.concatenate([jnp.arange(ref), jnp.arange(ref + 1, n)])


def _build_fisher_from_abs_gamma(
    abs_G: Array, abs_G_inv: Array, num_looks: float
) -> Array:
    """Create the Fisher Information Matrix from |coherence matrix|.

    Useful when |coherence matrix| is already computed and inverted.

    Parameters
    ----------
    abs_G : Array
        Absolute value of the coherence matrix
    abs_G_inv : Array
        Inverse of the absolute value of the coherence matrix
    num_looks : float
        Number of looks used in the coherence matrix

    Returns
    -------
    Array
        Fisher Information Matrix

    """
    eye = jnp.eye(abs_G.shape[-1], dtype=abs_G.dtype)
    # Each row sums to zero. Summing the off-diagonals avoids the cancellation
    # in `abs_G * abs_G_inv - I` when the correlation is small.
    offdiag = jnp.where(eye, 0, abs_G * abs_G_inv)
    return 2.0 * num_looks * (offdiag - eye * offdiag.sum(axis=-1, keepdims=True))


def _connected(X: Array, reference_idx: int) -> Array:
    """Check that the nonzero entries of `X` link every date to the reference.

    Clipped correlations or a lag limit can split the dates into groups with
    no information between them. The phase offset between two groups has no
    finite bound.
    """
    edges = X != 0
    start = edges[..., reference_idx, :] | (jnp.arange(X.shape[-1]) == reference_idx)

    def expand(state):
        seen, _ = state
        reached = seen | jnp.any(edges & seen[..., None, :], axis=-1)
        return reached, jnp.any(reached != seen)

    seen, _ = lax.while_loop(lambda state: state[1], expand, (start, ~jnp.all(start)))
    return jnp.all(seen, axis=-1, keepdims=True)


def _crlb_from_x(
    X: Array, reference_idx: int, aps_variance: float, fim_jitter: float
) -> Array:
    N = X.shape[-1]
    idx = _theta_indices(N, reference_idx)

    # Θᵀ X Θ  by indexing
    fisher = X[..., idx[:, None], idx]
    if fim_jitter:
        fisher = fisher + fim_jitter * jnp.eye(N - 1, dtype=X.dtype)
    # The Cholesky factorization gives NaN for a matrix that is not positive
    # definite. An LU inverse would return finite values with no meaning.
    inverse = cho_solve(
        cho_factor(fisher),
        jnp.broadcast_to(jnp.eye(N - 1, dtype=X.dtype), fisher.shape),
    )
    variance = jnp.diagonal(inverse, axis1=-2, axis2=-1)
    # Independent screens at the date and at the reference each add
    # `aps_variance` to the variance of their difference.
    sigma = jnp.sqrt(variance + 2 * aps_variance)
    result = jnp.insert(sigma, reference_idx, 0.0, axis=-1)
    return jnp.where(
        _connected(X, reference_idx)
        & jnp.all(jnp.isfinite(sigma), axis=-1, keepdims=True),
        result,
        jnp.nan,
    )


@partial(jit, static_argnums=(1, 2, 3, 4, 5, 6, 7))
def compute_crlb_jax(
    coherence_matrices: Array,
    num_looks: float,
    reference_idx: int,
    aps_variance: float = 0.0,
    gamma_jitter: float = 0.0,
    fim_jitter: float = 0.0,
    mask_zero_blocks: bool = True,
    zero_tol: float = 1e-7,
) -> Array:
    """Compute CRLB for a batch of coherence matrices.

    The output is NaN for every date of a matrix which has no finite bound:
    a magnitude matrix that is not symmetric or not positive definite, or a
    coherence that does not connect every acquisition to the reference.

    Parameters
    ----------
    coherence_matrices : Array
        Coherence matrices, shape (..., N, N)
    num_looks : float
        Number of independent looks, `L`.
    reference_idx : int
        Reference epoch index (time index of 0 output).
        Negative values count from the end.
    aps_variance : float
        Atmospheric phase screen variance.
        If 0, APS term is skipped.
    gamma_jitter : float
        Jitter added to regularize the inversion of |Γ|.
    fim_jitter : float
        Jitter added to the diagonal of the reduced Fisher Information Matrix.
        A positive value adds information about each phase difference that is
        not in the data: the output is then smaller than the bound, most of
        all for weak correlations. Default is 0.
    mask_zero_blocks : bool
        Set output to nan where |Γ| is (near) zero.
        Default is True.
    zero_tol : float
        Tolerance for zero-blocks

    Returns
    -------
    Array
        Standard deviations in radians, shape (..., N).
        The value at `reference_idx` is 0.

    """
    if (
        coherence_matrices.ndim < 2
        or coherence_matrices.shape[-2] != coherence_matrices.shape[-1]
    ):
        raise ValueError("Expected square coherence matrices")
    N = coherence_matrices.shape[-1]
    _validate_parameters(N, reference_idx, num_looks, aps_variance)
    if any(x < 0 or not np.isfinite(x) for x in (gamma_jitter, fim_jitter, zero_tol)):
        raise ValueError("Jitter and zero_tol must be finite and nonnegative")
    reference_idx %= N

    abs_G = jnp.abs(coherence_matrices)
    eyeN = jnp.eye(N, dtype=abs_G.dtype)
    eyeNb = jnp.broadcast_to(eyeN, abs_G.shape)

    block_max = jnp.max(abs_G, axis=(-2, -1), keepdims=True)
    is_zero_block = block_max < zero_tol  # (..., 1, 1)

    # Keep the solve from crashing: replace zero-blocks by I *for the solve only*
    abs_G_safe = abs_G + gamma_jitter * eyeNb
    abs_G_safe = jnp.where(is_zero_block, eyeNb, abs_G_safe)

    # The Cholesky factorization gives NaN for a magnitude matrix that is not
    # positive definite.
    abs_G_inv = cho_solve(cho_factor(abs_G_safe), eyeNb)
    X = _build_fisher_from_abs_gamma(abs_G_safe, abs_G_inv, num_looks)
    sig = _crlb_from_x(X, reference_idx, aps_variance, fim_jitter)

    if mask_zero_blocks:
        mask = jnp.squeeze(is_zero_block, axis=(-2, -1))
        sig = jnp.where(mask[..., None], jnp.nan, sig)
    symmetric = jnp.all(jnp.isclose(abs_G, abs_G.swapaxes(-1, -2)), axis=(-2, -1))
    return jnp.where(symmetric[..., None], sig, jnp.nan)


def _examples(N=10, gamma0=0.6, rho=0.8):
    """Make example covariance matrices used in Tebaldini, 2010."""
    idxs = np.abs(np.arange(N).reshape(-1, 1) - np.arange(N).reshape(1, -1))
    # {Γ}nm = ρ^|n−m|; ρ = 0.8  # noqa: RUF003
    C_ar1 = rho**idxs
    # {Γ}nm = γ0 + (1 - γ0) δ{n-m};  # noqa: RUF003
    C_const_gamma = (1 - gamma0) * np.eye(N) + gamma0 * np.ones((N, N))
    return C_ar1, C_const_gamma


def demo_from_slc_stack(  # noqa: D103
    slc_vrt_filename: str = "slc_stack.vrt",
    hw: tuple[int, int] = (5, 5),
    center_pixel: tuple[int, int] = (50, 50),
    aps_variance: float = 0,
) -> tuple[np.ndarray, np.ndarray]:
    from dolphin import io
    from dolphin.phase_link import covariance

    hwr, hwc = hw
    reader = io.VRTStack.from_vrt_file(slc_vrt_filename)
    r0, c0 = center_pixel
    samples = reader[:, r0 - hwr : r0 + hwr, c0 - hwc : c0 + hwc].reshape(
        len(reader), -1
    )
    C = covariance.coh_mat_single(samples)
    # num_looks = (2 * hwr + 1) * (2 * hwc + 1)
    num_looks = np.sqrt(hwr * hwc)
    return C, compute_lower_bound_std(C, num_looks, aps_variance=aps_variance)
