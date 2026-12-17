"""Optimize batches of coherence matrices with JAX."""

from __future__ import annotations

import math
from functools import partial

import jax.numpy as jnp
from jax import Array, jit, lax
from jax.scipy.linalg import cho_factor, cho_solve

from . import crlb
from ._constants import EMI_SHIFT, GAMMA_JITTER
from ._eigenvalues import eigh_largest_stack, eigh_smallest_stack


@partial(
    jit,
    static_argnames=(
        "use_evd",
        "beta",
        "reference_idx",
        "num_looks",
        "first_real_slc_idx",
        "compute_crlb",
        "evd_max_updates",
        "evd_tolerance",
    ),
)
def process_coherence_matrices(
    C_arrays,
    use_evd: bool = False,
    beta: float = 0.0,
    zero_correlation_threshold: float = 0.0,
    reference_idx: int = 0,
    num_looks: float = 1,
    first_real_slc_idx: int = 0,
    compute_crlb: bool = True,
    evd_max_updates: int = 49,
    evd_tolerance: float = 1e-5,
) -> tuple[Array, Array, Array, Array]:
    """Solve the JAX reference problem for a batch of coherence matrices."""
    rows, cols, n, _ = C_arrays.shape
    if not -n <= reference_idx < n:
        raise ValueError("reference_idx out of range")
    if compute_crlb and (not math.isfinite(num_looks) or num_looks <= 0):
        raise ValueError("num_looks must be finite and positive")
    reference_idx %= n
    del first_real_slc_idx  # Compressed and real dates use the same phase gauge.

    evd_eig_vals, evd_eig_vecs = eigh_largest_stack(
        C_arrays * jnp.abs(C_arrays),
        max_updates=evd_max_updates,
        tolerance=evd_tolerance,
    )

    Gamma = jnp.abs(C_arrays)

    # Identity used for regularization and for solving
    Id = jnp.eye(n, dtype=Gamma.dtype)
    # repeat the identity matrix for each pixel
    Id = jnp.broadcast_to(Id, (rows, cols, n, n))

    if beta > 0:
        # Perform regularization
        Gamma = (1 - beta) * Gamma + beta * Id
    # Assume correlation below `zero_correlation_threshold` is 0
    Gamma = jnp.where(Gamma < zero_correlation_threshold, 0, Gamma)

    # Attempt to invert Gamma
    Gamma = Gamma + GAMMA_JITTER * Id
    cho, is_lower = cho_factor(Gamma)

    # Check: If it fails the cholesky factor, it's close to singular and
    # we should just fall back to EVD
    # Use the already- factored |Gamma|^-1, solving Ax = I gives the inverse
    Gamma_inv = cho_solve((cho, is_lower), Id)
    if use_evd:
        # EVD
        eig_vals, eig_vecs = evd_eig_vals, evd_eig_vecs
        estimator = jnp.zeros(eig_vals.shape, dtype=bool)
    else:
        # EMI
        # estimate the wrapped phase based on the EMI paper
        # *smallest* eigenvalue decomposition of the (|Gamma|^-1  *  C) matrix
        # We're looking for the lambda nearest to 1. So shift by 0.99
        emi_eig_vals, emi_eig_vecs = eigh_smallest_stack(
            Gamma_inv * C_arrays, EMI_SHIFT
        )
        # From the EMI paper, normalize the eigenvectors to have norm sqrt(n)
        emi_eig_vecs = (
            jnp.sqrt(n)
            * emi_eig_vecs
            / jnp.linalg.norm(emi_eig_vecs, axis=-1, keepdims=True)
        )
        # is the output is the inverse of the eigenvectors? or inverse conj?

        # Use https://jax.readthedocs.io/en/latest/_autosummary/jax.lax.select.html
        # Note that `if` would fail the jit tracing
        # https://jax.readthedocs.io/en/latest/notebooks/Common_Gotchas_in_JAX.html#cond
        inv_has_nans = jnp.any(jnp.isnan(Gamma_inv), axis=(-1, -2))

        # Must broadcast the 2D boolean array so it's the same size as the outputs
        inv_has_nans_3d = jnp.tile(inv_has_nans[:, :, None], (1, 1, n))

        # For EVD, or places where inverting |Gamma| failed: fall back to computing EVD
        eig_vecs = lax.select(
            inv_has_nans_3d,
            # Run this on True: EVD, since we failed to invert:
            evd_eig_vecs,
            # Otherwise, on False, we're fine to use EMI
            emi_eig_vecs,
        )

        eig_vals = lax.select(inv_has_nans, evd_eig_vals, emi_eig_vals)
        # Make array of ints to indicate which estimator was used for each pixel
        # 0 means EVD, 1 mean EMI
        evd_used = jnp.zeros(emi_eig_vals.shape, dtype=jnp.int8)
        emi_used = jnp.ones(emi_eig_vals.shape, dtype=jnp.int8)
        estimator = lax.select(inv_has_nans, evd_used, emi_used)

    # Compute CRLB for each pixel
    if compute_crlb:
        # Reuse the magnitude inverse. A ridge on X itself would cap
        # reported uncertainty even as the data lose all information.
        X = crlb._build_fisher_from_abs_gamma(Gamma, Gamma_inv, num_looks)
        crlb_std_dev = crlb._crlb_from_x(X, reference_idx, 0, 0)

    else:
        crlb_std_dev = jnp.zeros(C_arrays.shape[:-1], dtype=jnp.float32)

    # Now the shape of eig_vecs is (rows, cols, nslc)
    # at pixel (r, c), eig_vecs[r, c] is the largest (smallest) eigenvector if
    # we picked EVD (EMI)
    # The phase estimate on the reference day will be size (rows, cols)
    ref = eig_vecs[:, :, reference_idx]
    # Make sure each still has 3 dims, then reference all phases to `ref`
    evd_estimate = eig_vecs * jnp.exp(-1j * jnp.angle(ref[:, :, None]))

    return evd_estimate, eig_vals, estimator.astype("uint8"), crlb_std_dev
