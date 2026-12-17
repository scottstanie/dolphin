"""Measure L1 inversion, including per-date and total absolute residuals.

Run `python benchmarks/invert_core.py jax --save <directory>`, then
`python benchmarks/invert_core.py rust --compare <directory>` in a separate
process. Inputs are noisy synthetic phases with sparse cycle slips.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np


def problem(
    rng: np.random.Generator, dates: int, shape: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a bandwidth-three network with 2 pi errors on a spatial grid."""
    pairs = [(i, j) for i in range(dates) for j in range(i + 1, min(i + 4, dates))]
    matrix = np.zeros((len(pairs), dates - 1), dtype="f4")
    for k, (i, j) in enumerate(pairs):
        if i:
            matrix[k, i - 1] = -1
        matrix[k, j - 1] = 1
    phase = np.cumsum(rng.standard_normal((dates, *shape), dtype="f4"), axis=0)
    data = np.stack([phase[j] - phase[i] for i, j in pairs])
    data += 0.1 * rng.standard_normal(data.shape, dtype="f4")
    data[::20, ::3, ::3] += np.float32(2 * np.pi)
    return matrix, data


def main() -> None:
    """Time the first solve and five warm solves of each problem."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("jax", "rust"))
    dest = parser.add_mutually_exclusive_group()
    dest.add_argument("--save", type=Path)
    dest.add_argument("--compare", type=Path)
    args = parser.parse_args()
    if args.save:
        args.save.mkdir(parents=True)
    solve: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, ...]]
    if args.backend == "rust":
        from dolphin_core import invert_l1

        solve = invert_l1
    else:
        from dolphin.timeseries import _get_residuals_per_date, invert_stack_l1

        def jax_solve(matrix: np.ndarray, data: np.ndarray) -> tuple[np.ndarray, ...]:
            phase, total = invert_stack_l1(matrix, data)
            residual = _get_residuals_per_date(matrix, data, phase)
            return np.asarray(phase), np.asarray(residual), np.asarray(total)

        solve = jax_solve

    rng = np.random.default_rng(4114)
    cases = [(22, (64, 128)), (25, (128, 128)), (45, (160, 192)), (78, (254, 181))]
    report = []
    for dates, shape in cases:
        matrix, data = problem(rng, dates, shape)
        timings = []
        for _ in range(6):
            start = time.perf_counter()
            result = solve(matrix, data)
            timings.append(time.perf_counter() - start)
        stats = {
            "dates": dates,
            "shape": shape,
            "first_s": timings[0],
            "median_s": float(np.median(timings[1:])),
            "warm_s": timings[1:],
        }
        arrays = dict(zip(("phase", "per_date", "total"), result, strict=True))
        if args.save:
            np.savez(args.save / f"{dates}.npz", **arrays)
        if args.compare:
            with np.load(args.compare / f"{dates}.npz") as ref:
                stats["p99_max"] = {
                    k: np.percentile(np.abs(v - ref[k]), [99, 100]).tolist()
                    for k, v in arrays.items()
                }
        report.append(stats)
    print(json.dumps({"backend": args.backend, "cases": report}, allow_nan=False))


if __name__ == "__main__":
    main()
