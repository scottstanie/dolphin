import jax
import jax.numpy as jnp
from jax import Array


@jax.jit
def compute_nearest_closure_phases(
    cov_matrix: Array,
) -> Array:
    """Compute the nearest-neighbor closure phases for a single covariance matrix."""
    # Extract the diagonals we need
    # First super-diagonal: Used for (i, i+1), then (i+1, i+2)
    diag_1 = jnp.diag(cov_matrix, k=1)  # length N-1
    # Second super-diagonal (i, i+2). Used for the bandwidth-2 interferograms
    diag_2 = jnp.diag(cov_matrix, k=2)  # length N-2

    # Compute closure phases as complex numbers, then take the angle
    closure_complex = diag_1[:-1] * diag_1[1:] * jnp.conj(diag_2)
    return jnp.angle(closure_complex)


# Vectorized version for multiple covariance matrices (e.g., different pixels)
@jax.jit
def compute_nearest_closure_phases_batch(
    cov_matrices: Array,
) -> Array:
    """Compute nearest-neighbor closure phases for a batch of covariance matrices.

    Parameters
    ----------
    cov_matrices : Array
        Complex (..., R, C, N, N) array of M covariance matrices

    Returns
    -------
    Array
        Closure phases: (..., R, C, N-2) array of closure phases

    """
    return jax.vmap(jax.vmap(compute_nearest_closure_phases))(cov_matrices)


@jax.jit
def closure_phase_coefficient(C: Array) -> Array:
    r"""Weighted closure-phase coefficient :math:`\gamma_{CPw}`.

    A method-independent reliability indicator computed directly from the sample
    coherence matrix, defined in [@Heimpel2026Heuristic] as

    .. math::

        \gamma_{CPw} = \max\!\Bigl(
            \frac{\sum_{i<j<k} |T_{ij} T_{jk} T_{ki}| \cos\phi^{\Delta}_{ijk}}
                 {\sum_{i<j<k} |T_{ij} T_{jk} T_{ki}|},
            \; 0 \Bigr)

    where :math:`\phi^{\Delta}_{ijk} = \angle(T_{ij} T_{jk} T_{ki})` is the triplet
    closure phase. Equals 1 for a rank-1 outer product :math:`T = vv^H` (exact
    linkage) and 0 when :math:`T = I_N` (no coherence).

    Set the diagonal of :math:`T` to zero to form :math:`B`. Each term of
    :math:`\mathrm{tr}(B^3)` then contains three distinct dates or vanishes.
    Each unordered triplet appears six times, with opposite orientations
    contributing complex conjugates. The numerator and denominator are
    therefore :math:`\mathrm{Re}(\mathrm{tr}(B^3)) / 6` and
    :math:`\mathrm{tr}(|B|^3) / 6`. This also holds for missing dates
    represented by all-zero rows and columns. Return zero when no triangle
    has positive weight.

    Parameters
    ----------
    C : Array
        Complex Hermitian sample coherence matrix, shape (..., n, n), with
        zero rows and columns for any missing dates.

    Returns
    -------
    Array
        :math:`\gamma_{CPw}` values with shape equal to the leading dims of `C`,
        in [0, 1].

    References
    ----------
    .. [1] Heimpel et al., "Heuristic quality coefficients for interferometric
       phase linking", ISPRS J. Photogramm. Remote Sens. 237 (2026) 1-21.
       doi:10.1016/j.isprsjprs.2026.04.015

    """
    # Remove repeated indices before multiplication. Subtracting their trace
    # afterwards assumes a full unit diagonal and loses weak triplets to roundoff.
    B = jnp.where(jnp.eye(C.shape[-1], dtype=bool), 0, C)
    A = jnp.abs(B)
    num = jnp.real(jnp.sum((B @ B) * jnp.conj(B), axis=(-2, -1)))
    den = jnp.sum((A @ A) * A, axis=(-2, -1))
    safe_den = jnp.where(den > 0, den, 1.0)
    return jnp.clip(jnp.where(den > 0, num / safe_den, 0.0), 0.0, 1.0)
