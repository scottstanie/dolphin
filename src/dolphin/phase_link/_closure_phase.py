from functools import partial

import jax
import jax.numpy as jnp
from jax import Array


@jax.jit
def compute_nearest_closure_phases(
    cov_matrix: Array,
) -> Array:
    """Compute nearest-neighbor triplet closure phases from a covariance matrix.

    Use the convention ``C[i, j] = mean(s[i] * conj(s[j]))``. The result contains
    ``N - 2`` wrapped phases in radians for triplets ``(i, i+1, i+2)``. For
    ``N > 3``, these do not span all independent cycles of the complete graph.

    Compute this diagnostic on the sample covariance, before reconstructing
    interferograms from linked phases (which close by construction). Nonzero
    closure can reflect heterogeneous displacement, dielectric effects, or
    finite-look noise; it does not identify the physical source by itself.

    Interpret the result together with pair coherences. A zero triplet product
    has undefined physical phase, although ``jnp.angle(0)`` returns zero.
    """
    # Extract the diagonals we need
    # First super-diagonal: Used for (i, i+1), then (i+1, i+2)
    diag_1 = jnp.diag(cov_matrix, k=1)  # length N-1
    # Second super-diagonal (i, i+2). Used for the bandwidth-2 interferograms
    diag_2 = jnp.diag(cov_matrix, k=2)  # length N-2

    # Compute closure phases as complex numbers, then take the angle
    closure_complex = diag_1[:-1] * diag_1[1:] * jnp.conj(diag_2)
    return jnp.angle(closure_complex)


@partial(jax.jit, static_argnames=["scale"])
def compute_two_hop_closure_phases(cov_matrix: Array, scale: int = 1) -> Array:
    """Compute two-hop closure phases of triplets ``(i, i+k, i+2k)``, ``k = scale``.

    This is the equal-hop "two hops" closure basis of [1]_ evaluated at time scale
    ``2 * scale`` sampling intervals. ``scale=1`` reproduces
    `compute_nearest_closure_phases`. The result has ``N - 2 * scale`` wrapped
    phases in radians, using the convention ``C[i, j] = mean(s[i] * conj(s[j]))``.

    Comparing scales separates two regimes that bias phase linking in opposite
    ways (see the displacement-heterogeneity tutorial, Section 7): a transient
    nuisance such as soil moisture gives closure that decays with ``scale``,
    while unresolved persistent differential motion gives closure that grows
    with ``scale`` (as its cube while small).

    Parameters
    ----------
    cov_matrix : Array
        Complex Hermitian (N, N) sample coherence or covariance matrix.
    scale : int
        Hop length ``k`` in acquisitions. Must satisfy ``2 * scale < N``.

    Returns
    -------
    Array
        Wrapped closure phases, shape (N - 2 * scale,).

    References
    ----------
    .. [1] Zwieback and Biessel (2024), "Temporal Closure Signatures in Radar
       Interferometry," IEEE TGRS 62, doi:10.1109/TGRS.2024.3471712.

    """
    diag_k = jnp.diag(cov_matrix, k=scale)
    diag_2k = jnp.diag(cov_matrix, k=2 * scale)
    return jnp.angle(diag_k[:-scale] * diag_k[scale:] * jnp.conj(diag_2k))


@partial(jax.jit, static_argnames=["scale"])
def compute_two_hop_closure_phases_batch(cov_matrices: Array, scale: int = 1) -> Array:
    """Compute two-hop closure phases for a (..., R, C, N, N) batch of matrices.

    See `compute_two_hop_closure_phases`. Output shape is (..., R, C, N - 2 * scale).
    """
    fn = partial(compute_two_hop_closure_phases, scale=scale)
    return jax.vmap(jax.vmap(fn))(cov_matrices)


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

    The triplet sums are evaluated in closed form to avoid materializing the
    :math:`O(n^3)` tensor of triplet products per pixel. Let :math:`B` be
    :math:`T` with its diagonal set to zero. Each term of
    :math:`\mathrm{tr}(B^3)` then has three distinct indices. Each unordered
    triplet appears six times, three times in each orientation, and the two
    orientations are complex conjugates. Therefore

    .. math::

        \sum_{i<j<k} \mathrm{Re}(T_{ij} T_{jk} T_{ki})
          = \mathrm{Re}(\mathrm{tr}(B^3)) / 6

        \sum_{i<j<k} |T_{ij} T_{jk} T_{ki}|
          = \mathrm{tr}(|B|^3) / 6

    The factor of :math:`1/6` cancels in the ratio, leaving two :math:`n \times n`
    matrix multiplications per pixel. The identities do not use the diagonal of
    :math:`T`, so a missing date (an all-zero row and column) adds no triplet.
    The result is 0 when no triplet has a positive weight.

    Parameters
    ----------
    C : Array
        Complex Hermitian sample coherence matrix, shape (..., n, n).
        A missing date is an all-zero row and column.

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
    # Zero the diagonal before the products. The triplet sums then need no
    # unit diagonal, and weak triplets are not lost to roundoff against the
    # repeated-index terms.
    B = jnp.where(jnp.eye(C.shape[-1], dtype=bool), 0, C)
    A = jnp.abs(B)
    num = jnp.real(jnp.sum((B @ B) * jnp.conj(B), axis=(-2, -1)))
    den = jnp.sum((A @ A) * A, axis=(-2, -1))
    safe_den = jnp.where(den > 0, den, 1.0)
    return jnp.clip(jnp.where(den > 0, num / safe_den, 0.0), 0.0, 1.0)
