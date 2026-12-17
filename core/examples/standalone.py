"""Run a small phase-linking and covariance example with only NumPy installed."""

import argparse
from time import perf_counter
from typing import Literal

import dolphin_core as core
import numpy as np


def main() -> None:
    """Link a synthetic stack and check the result against a known phase ramp."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true", help="Use CubeCL")
    args = parser.parse_args()
    backend: Literal["rust", "cubecl"] = "cubecl" if args.gpu else "rust"
    device = core.gpu_backend() if args.gpu else "cpu"
    rng = np.random.default_rng(42)
    phase = np.linspace(0, 2.5, 16, dtype="f4")
    shape = (len(phase), 64, 64)
    z = rng.standard_normal((*shape, 2), dtype="f4").view("c8")[..., 0]
    slcs = (z[:1] + 0.25 * z) * np.exp(1j * phase[:, None, None])
    half, step = (5, 5), (4, 4)
    start = perf_counter()
    result = core.run_cpl(
        slcs,
        half,
        step,
        use_evd=True,
        flatten=False,
        compute_crlb=False,
        backend=backend,
    )
    elapsed = perf_counter() - start
    angles = np.moveaxis(np.angle(result.cpx_phase), 0, -1)
    factors, count = core.sampling_factors(
        slcs,
        angles,
        result.estimator,
        np.zeros(result.temp_coh.shape, bool),
        half,
        step,
        (3, 3),
        use_evd=True,
    )
    delta = np.angle(np.exp(1j * (angles - phase)))
    rmse = np.sqrt(np.mean(delta**2))
    last_std = np.linalg.norm(factors[..., -1, :], axis=-1)
    if not np.isfinite(last_std).all() or not np.all(count == 9) or not rmse < 0.05:
        raise ValueError("Unexpected error or incomplete covariance support")
    print(
        f"{device} linked {shape} in {elapsed:.3f} s including startup. "
        f"Phase RMSE {rmse:.4f} rad. "
        f"Median last-date standard deviation {np.median(last_std):.4f} rad."
    )


if __name__ == "__main__":
    main()
