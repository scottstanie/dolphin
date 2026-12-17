"""Time the public phase linking API, including materialization of all outputs.

Use one process per backend. SLC reads, neighbor selection, and comparisons are
outside the timer. The optional reference file holds arrays locally, so two
backends need not share GPU memory or a Python process. CPU seconds sum time
across all threads of the process and exclude device execution.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np

import dolphin
from dolphin import HalfWindow, Strides
from dolphin.phase_link import run_phase_linking


def inputs(args: argparse.Namespace) -> tuple[np.ndarray, dict]:
    """Load the requested chip or generate a repeatable correlated stack."""
    if args.slcs:
        import rasterio
        from rasterio.windows import Window

        paths = sorted(args.slcs.glob("*.tif"))[args.start :][: args.dates]
        if not paths or (args.dates and len(paths) != args.dates):
            raise ValueError("SLC selection does not match --dates")
        with rasterio.open(paths[0]) as src:
            h, w = args.shape or src.shape
            if h > src.height or w > src.width:
                raise ValueError("Requested chip exceeds SLC dimensions")
            window = Window((src.width - w) // 2, (src.height - h) // 2, w, h)
        stack = np.empty((len(paths), h, w), np.complex64)
        for target, path in zip(stack, paths, strict=False):
            with rasterio.open(path) as src:
                src.read(1, window=window, out=target)
    else:
        rng = np.random.default_rng(82)
        shape = (args.dates or 20, *(args.shape or (96, 96)))
        z = rng.standard_normal((*shape, 2), dtype=np.float32).view("complex64")[..., 0]
        stack = (z + z[:1]) * np.exp(
            1j * np.linspace(0, 2, len(z), dtype="f4")[:, None, None]
        )

    half = HalfWindow(*args.half)
    strides = Strides(*args.strides)
    kwargs = {
        "half_window": half,
        "strides": strides,
        "use_evd": not args.emi,
        "compute_crlb": args.crlb,
        "flatten": args.flatten,
        "nearest_n_coherence": args.nearest,
        "beta": args.beta,
        "reference_idx": args.reference_idx,
        "uncertainty_block_grid": tuple(args.grid) if args.grid else None,
    }
    if args.glrt or args.ps:
        amp = np.abs(stack)
        mean = amp.mean(axis=0)
        var = amp.var(axis=0)
        if args.glrt:
            from dolphin.shp import estimate_neighbors

            # Fix the selected support for the phase-only timing.
            # The reference checkout has no backend keyword.
            options: dict[str, Any] = {}
            if args.shp_backend == "jax":
                import jax

                device = jax.default_device(jax.devices("cpu")[0])
            else:
                device = nullcontext()
                options["backend"] = "rust"
            with device:
                kwargs["neighbor_arrays"] = np.asarray(
                    estimate_neighbors(
                        mean=mean,
                        var=var,
                        strides=strides,
                        halfwin_rowcol=(half.y, half.x),
                        nslc=len(stack),
                        alpha=0.001,
                        **options,
                    )
                )
        if args.ps:
            kwargs["avg_mag"] = mean
            kwargs["ps_mask"] = np.sqrt(var) < args.ps * mean
    return stack, kwargs


def _complete_factors(factor: np.ndarray) -> np.ndarray:
    """Mark pixels with finite sampling factors for every date and block."""
    return np.isfinite(factor).all(axis=(-2, -1))


def compare(actual: dict, expected: dict) -> dict:
    """Check all stored bits as well as numerical errors on common valid pixels."""
    if actual.keys() != expected.keys():
        raise ValueError("Output fields differ")
    report = {}
    for name, x in actual.items():
        y = expected[name]
        if x.shape != y.shape:
            raise ValueError(f"Inconsistent shape for {name}")
        good = np.isfinite(x) & np.isfinite(y)
        a, b = x[good], y[good]
        if name == "cpx_phase":
            err = np.abs(np.angle(np.multiply(a, b.conj(), dtype=np.complex128)))
        elif name == "closure_phases":
            err = np.abs(np.angle(np.exp(1j * (a - b))))
        else:
            err = np.abs(a.astype(float) - b.astype(float))
        report[name] = {
            "bitwise_equal": (
                x.dtype == y.dtype
                and np.array_equal(
                    np.ascontiguousarray(x).view(np.uint8),
                    np.ascontiguousarray(y).view(np.uint8),
                )
            ),
            "valid": int(good.sum()),
            "mask_changes": int(np.sum(np.isfinite(x) != np.isfinite(y))),
            "median_p99_max": (
                np.percentile(err, [50, 99, 100]).tolist() if err.size else None
            ),
            "above_1e-3": int(np.sum(err > 1e-3)),
        }
        if name == "factor":
            report[name]["pixel_mask_changes"] = int(
                np.count_nonzero(_complete_factors(x) != _complete_factors(y))
            )
    return report


def _phase_error(a: complex, b: complex) -> float:
    return float(abs(np.angle(a * np.conj(b))))


def _iterate(
    matrix: np.ndarray,
    emi: bool,
    evd_max_updates: int = 49,
    evd_tolerance: float = 1e-5,
) -> tuple[np.ndarray, int, np.ndarray]:
    """Replay Dolphin's stopping rule and a longer run in double precision."""
    from dolphin.phase_link._constants import EMI_SHIFT

    n = len(matrix)
    if emi:
        matrix = np.linalg.inv(matrix - EMI_SHIFT * np.eye(n))
    v = np.full(n, 1 / np.sqrt(n), dtype=np.complex128)
    limit, tolerance = (49, 1e-5) if emi else (evd_max_updates, evd_tolerance)
    step = 0
    while step < limit:
        step += 1
        previous = v
        v = matrix @ v
        v /= np.linalg.norm(v)
        if np.linalg.norm(v - previous) <= tolerance:
            break
    longer = v
    for _ in range(step, 1000):
        longer = matrix @ longer
        longer /= np.linalg.norm(longer)
    return v, step, longer


def replay_outliers(
    stack: np.ndarray, options: dict, actual: np.ndarray, expected: np.ndarray
) -> list[dict[str, Any]]:
    """Compare phases differing by over 1 mrad to the direct eigenvector.

    This is a diagnostic for unflattened benchmark blocks with fixed support.
    The direct solution uses the same double-precision model as the sampling
    factors. It measures numerical convergence, without implying physical accuracy.
    """
    from dolphin.phase_link._constants import GAMMA_JITTER
    from dolphin.phase_link.uncertainty import _solve

    if options["flatten"]:
        raise ValueError("The outlier replay requires an unflattened block")
    _, rows, cols = stack.shape
    sy, sx = options["strides"]
    hy, hx = options["half_window"]
    h, w = 2 * hy + 1, 2 * hx + 1
    ref = options["reference_idx"]
    delta = np.abs(np.angle(np.multiply(actual, expected.conj(), dtype=np.complex128)))
    records: list[dict[str, Any]] = []
    for y, x in np.argwhere((delta > 1e-3).any(axis=0)).tolist():
        dates = np.flatnonzero(delta[:, y, x] > 1e-3).tolist()
        window: dict[str, Any] = {"row": y, "col": x, "dates": dates}
        records.append(window)
        if "ps_mask" in options and np.any(
            options["ps_mask"][y * sy : (y + 1) * sy, x * sx : (x + 1) * sx]
        ):
            window["status"] = "ps-substitution"
            continue
        top = min(max(y * sy + sy // 2 - hy, 0), rows - h)
        left = min(max(x * sx + sx // 2 - hx, 0), cols - w)
        z = stack[:, top : top + h, left : left + w]
        valid = np.isfinite(z).all(axis=0)
        if "neighbor_arrays" in options:
            valid &= options["neighbor_arrays"][y, x].astype(bool)
        samples = z[:, valid].astype(np.complex128)
        window["samples"] = samples.shape[1]
        scatter = samples @ samples.conj().T
        power = scatter.diagonal().real
        if np.any(power <= 1e-6):
            window["status"] = "no-support"
            continue
        c = scatter / np.sqrt(power[:, None] * power[None, :])
        sol = _solve(c, options["use_evd"], options["beta"], 0, ref, GAMMA_JITTER)
        if not sol.valid:
            window["status"] = "indeterminate"
            continue
        v, steps, longer = _iterate(
            c * sol.weights,
            bool(sol.emi),
            options.get("evd_max_updates", 49),
            options.get("evd_tolerance", 1e-5),
        )
        window.update(status="ok", estimator="EMI" if sol.emi else "EVD", steps=steps)
        details = []
        for date in dates:
            a, b = complex(actual[date, y, x]), complex(expected[date, y, x])
            target = sol.vector[date] * sol.vector[ref].conjugate()
            short = v[date] * v[ref].conjugate()
            long = longer[date] * longer[ref].conjugate()
            details.append(
                {
                    "date": date,
                    "delta_rad": float(delta[date, y, x]),
                    "ref_error_rad": _phase_error(b, target),
                    "other_error_rad": _phase_error(a, target),
                    "iter_error_rad": _phase_error(short, target),
                    "extended_error_rad": _phase_error(long, target),
                    "ref_to_iter_rad": _phase_error(b, short),
                    "other_to_iter_rad": _phase_error(a, short),
                }
            )
        window["errors"] = details
    return records


def check_evd(
    stack: np.ndarray, options: dict, phase: np.ndarray
) -> dict[str, int | float | None]:
    """Compare unflattened weighted EVD to a direct complex128 Hermitian solve.

    Exclude PS substitutions, unsupported dates and nonunique leading vectors.
    Exclude the phase reference from error statistics. Locate the worst phase
    by zero-based output row, column and input date index. Report the ratio
    of the two largest eigenvalues and both relevant component magnitudes of
    the unit-norm direct eigenvector there. No part of this diagnostic runs
    inside the phase-linking timer.
    """
    if not options["use_evd"] or options["flatten"]:
        raise ValueError("The direct check requires unflattened EVD")
    sy, sx = options["strides"]
    hy, hx = options["half_window"]
    h, w = 2 * hy + 1, 2 * hx + 1
    n, rows, cols = stack.shape
    ny, nx = rows // sy, cols // sx
    if phase.shape != (n, ny, nx):
        raise ValueError("Unexpected output shape")
    ref = options["reference_idx"] % n
    dates = np.arange(n) != ref
    keep = np.ones((ny, nx), dtype=bool)
    missing = np.isnan(stack).any(axis=0)
    if "ps_mask" in options:
        ps = options["ps_mask"] & ~missing
        keep &= ~ps[: ny * sy, : nx * sx].reshape(ny, sy, nx, sx).any(axis=(1, 3))
    weights = options.get("neighbor_arrays")
    skipped = int((~keep).sum())
    unsupported = ambiguous = invalid = 0
    errors = []
    worst: dict[str, int | float | None] = dict.fromkeys(
        (
            "worst_row",
            "worst_col",
            "worst_date",
            "worst_eigenvalue_ratio",
            "worst_amplitude",
            "worst_reference_amplitude",
        )
    )
    max_error = -1.0
    windows = np.lib.stride_tricks.sliding_window_view(stack, (h, w), axis=(1, 2))
    holes = np.lib.stride_tricks.sliding_window_view(missing, (h, w))
    ys, xs = np.nonzero(keep)
    # Bound the working set even on long ministacks.
    batch = max(1, min(128, 2**20 // (n * (n + h * w))))
    for start in range(0, ys.size, batch):
        y, x = ys[start : start + batch], xs[start : start + batch]
        oy = np.clip(y * sy + sy // 2 - hy, 0, rows - h)
        ox = np.clip(x * sx + sx // 2 - hx, 0, cols - w)
        samples = windows[:, oy, ox].swapaxes(0, 1).astype("c16")
        samples = np.where(holes[oy, ox][:, None], 0, samples)
        if weights is not None:
            samples *= np.sqrt(weights[y, x].astype("f8"))[:, None]
        samples = samples.reshape(len(y), n, h * w)
        c = samples @ samples.conj().swapaxes(1, 2)
        power = c.diagonal(axis1=1, axis2=2).real.copy()
        good = (power > 1e-6).all(axis=1)
        unsupported += int((~good).sum())
        if not good.any():
            continue
        power = power[good]
        c = c[good] / np.sqrt(power[:, :, None] * power[:, None, :])
        values, vectors = np.linalg.eigh(c * np.abs(c))
        v = vectors[:, :, -1]
        unique = (values[:, -1] - values[:, -2] > 1e-10 * values[:, -1]) & (
            np.abs(v).min(axis=1) > 1e-12
        )
        ambiguous += int((~unique).sum())
        observed = phase[:, y[good], x[good]].T
        valid = np.isfinite(observed).all(axis=1) & (np.abs(observed) > 0).all(axis=1)
        invalid += int((unique & ~valid).sum())
        target = v * v[:, [ref]].conj()
        delta = np.angle(observed * target.conj())
        accepted = unique & valid
        if not accepted.any():
            continue
        err = np.abs(delta[accepted][:, dates])
        errors.append(err)
        if err.max() > max_error:
            i, j = np.unravel_index(err.argmax(), err.shape)
            max_error = float(err[i, j])
            k = np.flatnonzero(accepted)[i]
            date = np.flatnonzero(dates)[j]
            worst.update(
                worst_row=int(y[good][k]),
                worst_col=int(x[good][k]),
                worst_date=int(date),
                worst_eigenvalue_ratio=float(values[k, -2] / values[k, -1]),
                worst_amplitude=float(abs(v[k, date])),
                worst_reference_amplitude=float(abs(v[k, ref])),
            )
    err = np.concatenate(errors) if errors else np.empty((0, n - 1))
    return {
        "windows": ny * nx,
        "ps": skipped,
        "unsupported": unsupported,
        "ambiguous": ambiguous,
        "invalid_output": invalid,
        "compared": len(err),
        "phases": err.size,
        "above_1mrad": int((err > 1e-3).sum()),
        "above_100mrad": int((err > 0.1).sum()),
        "pixels_above_1mrad": int((err > 1e-3).any(axis=1).sum()),
        "pixels_above_100mrad": int((err > 0.1).any(axis=1).sum()),
        "median_rad": float(np.median(err)) if err.size else None,
        "p99_rad": float(np.quantile(err, 0.99)) if err.size else None,
        "max_rad": float(err.max()) if err.size else None,
        **worst,
    }


def main() -> None:
    """Benchmark a single backend on a fixed set of inputs."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("backend", choices=["jax", "rust", "cubecl"])
    p.add_argument(
        "--expect-source",
        type=Path,
        help="Require imports from this Dolphin src directory.",
    )
    p.add_argument("--slcs", type=Path)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--dates", type=int)
    p.add_argument("--shape", type=int, nargs=2)
    p.add_argument("--half", type=int, nargs=2, default=(7, 7))
    p.add_argument("--strides", type=int, nargs=2, default=(2, 2))
    p.add_argument("--grid", type=int, nargs=2)
    p.add_argument("--ps", type=float)
    p.add_argument("--glrt", action="store_true")
    p.add_argument(
        "--shp-backend",
        choices=("jax", "rust"),
        default="jax",
        help="Select the common GLRT support outside the timer.",
    )
    p.add_argument("--emi", action="store_true")
    p.add_argument("--crlb", action="store_true")
    p.add_argument("--flatten", action="store_true")
    p.add_argument("--evd-max-updates", type=int, default=49)
    p.add_argument("--evd-tolerance", type=float, default=1e-5)
    p.add_argument(
        "--check-evd",
        action="store_true",
        help="Compare to a direct complex128 solve outside the timer.",
    )
    p.add_argument("--nearest", type=int, default=0)
    p.add_argument("--reference-idx", type=int, default=0)
    p.add_argument("--beta", type=float, default=0.0)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--save", type=Path)
    p.add_argument("--compare", type=Path)
    p.add_argument(
        "--diagnose",
        action="store_true",
        help="Replay differences above 1 mrad against a direct eigendecomposition.",
    )
    args = p.parse_args()
    if args.expect_source and (
        Path(dolphin.__file__).resolve().parents[1] != args.expect_source.resolve()
    ):
        p.error(f"Expected Dolphin from {args.expect_source}, got {dolphin.__file__}")
    if args.diagnose and (args.flatten or not args.compare):
        p.error("--diagnose requires --compare and an unflattened block")
    if args.repeats < 1:
        p.error("--repeats must be positive")
    if args.check_evd and (args.emi or args.flatten):
        p.error("--check-evd requires unflattened EVD")
    stack, kwargs = inputs(args)
    # The unmodified uncertainty branch accepts only the original stopping rule.
    if args.evd_max_updates != 49 or args.evd_tolerance != 1e-5:
        kwargs.update(
            evd_max_updates=args.evd_max_updates, evd_tolerance=args.evd_tolerance
        )
    digest = hashlib.sha256(stack)
    for v in kwargs.values():
        digest.update(v if isinstance(v, np.ndarray) else repr(v).encode())
    if args.backend == "jax":
        import jax

        device = jax.devices()[0].device_kind
        version = jax.__version__
    else:
        import dolphin_core

        device = "cpu" if args.backend == "rust" else dolphin_core.gpu_backend()
        version = dolphin_core.__version__
        kwargs["backend"] = args.backend

    def run() -> dict:
        out = run_phase_linking(stack, **kwargs)
        data = {
            k: np.asarray(v) for k, v in out._asdict().items() if k != "uncertainty"
        }
        if out.uncertainty is not None:
            data.update(
                factor=out.uncertainty.factor, block_count=out.uncertainty.block_count
            )
        return data

    times = []
    cpu_times = []
    for _ in range(args.repeats + 1):
        cpu_start = time.process_time()
        start = time.perf_counter()
        result = run()
        times.append(time.perf_counter() - start)
        cpu_times.append(time.process_time() - cpu_start)
    report = {
        "dolphin_version": dolphin.__version__,
        "backend": args.backend,
        "device": device,
        "version": version,
        "machine": platform.machine(),
        "cpu_count": (
            len(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else os.cpu_count()
        ),
        "rayon_threads": os.environ.get("RAYON_NUM_THREADS"),
        "shape": stack.shape,
        "settings": {
            k: v
            for k, v in vars(args).items()
            if k
            not in {
                "save",
                "compare",
                "slcs",
                "shape",
                "backend",
                "diagnose",
                "expect_source",
            }
        },
        "sha256": digest.hexdigest(),
        "first_s": times[0],
        "first_cpu_s": cpu_times[0],
        "warm_s": times[1:],
        "warm_cpu_s": cpu_times[1:],
        "median_s": float(np.median(times[1:])),
        "median_cpu_s": float(np.median(cpu_times[1:])),
        "pixels": result["temp_coh"].size,
        "valid_pixels": int(np.isfinite(result["temp_coh"]).sum()),
        "emi_pixels": int(result["estimator"].sum()),
    }
    if "factor" in result:
        report["factor_pixels"] = int(_complete_factors(result["factor"]).sum())
    if args.check_evd:
        report["direct_evd"] = check_evd(stack, kwargs, result["cpx_phase"])
    if args.save:
        np.savez(args.save, sha256=digest.hexdigest(), **result)
    if args.compare:
        with np.load(args.compare) as ref:
            if ref["sha256"].item() != digest.hexdigest():
                raise ValueError("Input stack, support or settings differ")
            report["errors"] = compare(
                result, {k: ref[k] for k in ref if k != "sha256"}
            )
            if args.diagnose:
                report["outliers"] = replay_outliers(
                    stack, kwargs, result["cpx_phase"], ref["cpx_phase"]
                )
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
