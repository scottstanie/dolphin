"""Trace changes of a whole cycle in a pair of Whirlwind workflows.

Use the same reference pixel for both runs. Input directories are the products
folders from observed_workflow.py, Sarlet's bench_dolphin_core.py or a
stitched parallel_bursts.py run.
The default comparison only reads results.
Supplying --looks and --interp-cutoff additionally replays the affected pairs
with the phase and correlation interchanged. Only use this for the unmasked
single-tile runs with Whirlwind interpolation and otherwise default options.
A mismatch with either original solve aborts the replay.
With --spatial --audit-masks, count valid observations restored at purely
imaginary phasors and locate downstream changes at the same pixels.
For --trace-pixel pass two individual unwrapped TIFFs from one pair. This
mode is for small changes to an unmasked, single-tile Whirlwind input.
Use --swap-at-query to test just the queried phasor in a larger set of
changes. Subtract the wrapped changes at both the reference and the query.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
import yaml


def _read(path: Path) -> np.ndarray:
    with rasterio.open(path) as src:
        data = src.read(1)
        if src.nodata is not None and path.name.endswith(".unw.tif"):
            data[data == src.nodata] = np.nan
        return data


def _interferogram(path: Path) -> Path:
    pair = path.name.removesuffix(".unw.tif")
    folder = path.parent.parent / "interferograms"
    return folder / f"{pair}.int.tif"


def _inputs(path: Path) -> tuple[np.ndarray, np.ndarray]:
    image = _interferogram(path)
    return _read(image), _read(image.with_suffix(".cor.tif"))


def _unwrap(
    interferogram: np.ndarray, correlation: np.ndarray, looks: float, cutoff: float
) -> np.ndarray:
    import whirlwind

    phase, _ = whirlwind.unwrap(
        interferogram,
        correlation,
        looks,
        interpolate=True,
        interp_cutoff=cutoff,
        interp_num_neighbors=20,
        interp_max_radius=51,
        conncomp_algorithm="snaphu",
        conncomp_thicken=True,
    )
    return phase


def _counts(
    first: np.ndarray, second: np.ndarray, point: tuple[int, int]
) -> tuple[dict[str, Any], np.ndarray]:
    good = np.isfinite(first) & np.isfinite(second)
    delta = second - first
    changed = good & (np.abs(delta) > np.pi)
    return {
        "valid": int(good.sum()),
        "mask_changes": int(
            np.count_nonzero(np.isfinite(first) != np.isfinite(second))
        ),
        "cycles": int(changed.sum()),
        "reference_cycles": (
            int(np.rint(delta[point] / (2 * np.pi))) if good[point] else None
        ),
        "after_reference": (
            int(np.count_nonzero(good & (np.abs(delta - delta[point]) > np.pi)))
            if good[point]
            else None
        ),
    }, changed


def diagnose(
    left: Path,
    right: Path,
    point: tuple[int, int],
    looks: float | None = None,
    cutoff: float | None = None,
) -> dict[str, Any]:
    """Identify one-cycle differences before and after spatial referencing."""
    if (looks is None) != (cutoff is None):
        raise ValueError("Provide both looks and cutoff to replay a solve")
    if min(point) < 0:
        raise ValueError("Reference pixel must be nonnegative")
    pattern = (
        "observed/segment_*/unwrapped/*.unw.tif"
        if (left / "observed").is_dir()
        else "unwrapped/*.unw.tif"
    )
    files = sorted(p.relative_to(left) for p in left.glob(pattern))
    if not files or files != sorted(p.relative_to(right) for p in right.glob(pattern)):
        raise ValueError("Need matching, nonempty sets of unwrapped pairs")
    rows = []
    valid = 0
    for file in files:
        a, b = _read(left / file), _read(right / file)
        if a.shape != b.shape:
            raise ValueError(f"Shape changed for {file}")
        if point[0] >= a.shape[0] or point[1] >= a.shape[1]:
            raise ValueError(f"Reference pixel outside {file}")
        info, changed = _counts(a, b, point)
        valid += info["valid"]
        if not (info["mask_changes"] or info["cycles"]):
            continue
        info["pair"] = str(file)
        rows.append(info)
        if not info["cycles"] or looks is None or cutoff is None:
            continue
        ia, ca = _inputs(left / file)
        ib, cb = _inputs(right / file)
        for phase, corr, truth in ((ia, ca, a), (ib, cb, b)):
            replay = _unwrap(phase, corr, looks, cutoff)
            ok = np.isfinite(truth)
            np.testing.assert_allclose(
                replay[ok], truth[ok], atol=1e-5, rtol=0, err_msg=str(file)
            )
        for key, phase, corr in (("phase", ib, ca), ("correlation", ia, cb)):
            mixed = _unwrap(phase, corr, looks, cutoff)
            info[f"reproduced_with_{key}"] = int(
                np.count_nonzero(changed & (np.abs(mixed - b) < np.pi))
            )
    return {
        "pairs": len(files),
        "valid": valid,
        "reference_pixel": point,
        "differences": rows,
    }


def _mask_changes(
    left: Path,
    right: Path,
    result: dict[str, Any],
    grid: tuple,
) -> tuple[np.ndarray, dict[str, int]]:
    """Check each change against the snapshot's GDAL mask on the original pair."""
    affected = np.zeros(grid[0], dtype=bool)
    restored = removed = quadrature = identical = 0
    for record in result["differences"]:
        if not record["mask_changes"]:
            continue
        path = Path(record["pair"])
        old, new = (np.isfinite(_read(root / path)) for root in (left, right))
        gained = ~old & new
        affected |= old != new
        restored += int(gained.sum())
        removed += int((old & ~new).sum())
        if not gained.any():
            continue
        image = _interferogram(path)
        with rasterio.open(left / image) as a, rasterio.open(right / image) as b:
            for src in (a, b):
                if (src.shape, src.crs, src.transform) != grid:
                    raise ValueError(f"Different grid for {image}")
            x = a.read(1)[gained]
            y = b.read(1)[gained]
            flagged = a.read_masks(1)[gained] == 0
            pure = flagged & np.isfinite(x) & (x.real == 0) & (x.imag != 0)
            quadrature += int(pure.sum())
            identical += int((pure & (x == y)).sum())
    return affected, {
        "mask_pixels": int(affected.sum()),
        "restored": restored,
        "removed": removed,
        "restored_quadrature": quadrature,
        "identical_quadrature": identical,
    }


def _reference_pixel(folder: Path) -> tuple[int, ...]:
    """Read the explicit workflow reference or the automatically selected pixel."""
    if (folder / "observed").is_dir():
        configs = [folder / "parallel_config.json"]
        reference = folder / "observed/reference/reference_point.txt"
    else:
        configs = [
            folder.parent / name
            for name in ("stitched.yaml", "config.yaml", "dolphin_config.yaml")
        ]
        reference = folder / "timeseries/reference_point.txt"
    for path in configs:
        if path.is_file():
            load = json.loads if path.suffix == ".json" else yaml.safe_load
            config = load(path.read_text())
            point = config["timeseries_options"].get("reference_point")
            if point is not None:
                return tuple(point)
            break
    # Dolphin writes this file only for automatic selection. A second run
    # with an explicit reference can leave the old file in place.
    return tuple(map(int, reference.read_text().strip().split(",")))


def spatial_summary(
    left: Path, right: Path, result: dict[str, Any], *, audit_masks: bool = False
) -> dict[str, Any]:
    """Locate displacement and velocity outliers relative to local cycle changes.

    Compare a pair of workflows on a shared grid in meters.
    Count distinct pixels separately from pixel-date observations.
    """
    segmented = (left / "observed").is_dir()
    prefix = Path("observed/merged_timeseries" if segmented else "timeseries")
    point = tuple(result["reference_pixel"])
    for folder in left, right:
        if _reference_pixel(folder) != point:
            raise ValueError("Expected matching reference pixels")

    with rasterio.open(left / prefix / "velocity.tif") as ds:
        grid = (ds.shape, ds.crs, ds.transform)

    def delta(path: Path, unit: str) -> np.ndarray:
        def load(root: Path) -> np.ndarray:
            with rasterio.open(root / path) as src:
                if grid != (src.shape, src.crs, src.transform):
                    raise ValueError(f"Different grid for {path}")
                if unit and src.units[0] != unit:
                    raise ValueError(f"Expected {unit} for {path}")
                return src.read(1, masked=True).astype("float64").filled(np.nan)

        return load(right) - load(left)

    velocity = np.abs(delta(prefix / "velocity.tif", "meters / year"))
    cycles = np.zeros(velocity.shape, dtype=int)
    for record in result["differences"]:
        if not record["cycles"]:
            continue
        change = delta(Path(record["pair"]), "")
        if not np.isfinite(change[point]):
            raise ValueError("Missing reference pixel for a changed pair")
        cycles += np.abs(change - change[point]) > np.pi
    mask = cycles > 0
    hits = np.zeros(velocity.shape, dtype=int)
    peak = np.zeros_like(velocity)
    paths = sorted((left / prefix).glob("[0-9]*.tif"))
    if not paths or [p.name for p in paths] != sorted(
        p.name for p in (right / prefix).glob("[0-9]*.tif")
    ):
        raise ValueError("Expected matching displacements")
    for path in paths:
        values = np.abs(delta(prefix / path.name, "meters"))
        hits += values > 1e-3
        np.fmax(peak, values, out=peak)

    def maximum(values: np.ndarray) -> float | None:
        valid = values[np.isfinite(values)]
        return 1000 * float(valid.max()) if valid.size else None

    summary = {
        "dates": len(paths),
        "valid_pixels": int(np.isfinite(velocity).sum()),
        "changed_pairs": sum(bool(r["cycles"]) for r in result["differences"]),
        "cycles": int(cycles.sum()),
        "cycle_pixels": int(mask.sum()),
        "disp_gt_mm": int(hits.sum()),
        "disp_pixels": int((hits > 0).sum()),
        "disp_at_cycle_pixels": int(hits[mask].sum()),
        "max_disp_mm": maximum(peak),
        "max_elsewhere_mm": maximum(peak[~mask]),
        "velocity_pixels": int((velocity > 1e-3).sum()),
        "velocity_at_cycle_pixels": int((velocity[mask] > 1e-3).sum()),
        "max_rate_elsewhere_mm_y": maximum(velocity[~mask]),
        "max_dates_over_mm": int(hits.max()),
    }
    if audit_masks:
        affected, counts = _mask_changes(left, right, result, grid)
        summary.update(counts)
        summary.update(
            disp_pixels_at_masks=int((hits[affected] > 0).sum()),
            disp_gt_mm_at_masks=int(hits[affected].sum()),
            velocity_pixels_at_masks=int((velocity[affected] > 1e-3).sum()),
            max_disp_outside_masks_mm=maximum(peak[~affected]),
            max_rate_outside_masks_mm_y=maximum(velocity[~affected]),
            max_rate_mm_y=maximum(velocity),
        )
    return summary


def trace_pixel(
    left: Path,
    right: Path,
    reference: tuple[int, int],
    pixel: tuple[int, int],
    looks: float,
    cutoff: float,
    max_swaps: int = 32,
    *,
    swap_at_query: bool = False,
) -> dict[str, Any]:
    """Swap one or more changed phasors separately with either correlation raster.

    By default the reference and query phasors must agree between runs. An
    integer change at the query then measures nonlocal unwrapping effects.
    With `swap_at_query` measure the effect of the query phasor alone,
    subtracting the wrapped changes at both points before counting cycles.
    Each swap costs four complete unwraps.
    """
    if left.name != right.name or not left.name.endswith(".unw.tif"):
        raise ValueError("Expected matching unwrapped pair filenames")
    with rasterio.open(left) as a, rasterio.open(right) as b:
        if (a.shape, a.transform, a.crs) != (b.shape, b.transform, b.crs):
            raise ValueError("Unwrapped grids must agree")
        for i, j in (reference, pixel):
            if not (0 <= i < a.height and 0 <= j < a.width):
                raise ValueError("Point outside the pair grid")
    first, second = _read(left), _read(right)
    (x, cx), (y, cy) = _inputs(left), _inputs(right)
    if any(arr.shape != first.shape for arr in (x, y, cx, cy)):
        raise ValueError("Input dimensions do not match the unwrapped pair")
    for point in (reference, pixel):
        if (
            not np.isfinite([first[point], second[point], x[point], y[point]]).all()
            or x[point] == 0
            or y[point] == 0
        ):
            raise ValueError(
                "Expected valid phasors and unwrapped phases at both points"
            )
        if not swap_at_query and x[point] != y[point]:
            raise ValueError(f"Expected unchanged valid phasors at {point}")
    if reference == pixel:
        raise ValueError("Reference and query pixels must be distinct")
    changed = (x != y) & ~(np.isnan(x) & np.isnan(y))
    if swap_at_query and not changed[pixel]:
        raise ValueError("Expected a changed phasor at the query pixel")
    count = 1 if swap_at_query else changed.sum()
    if count > max_swaps:
        raise ValueError(f"More than {max_swaps} changes. Increase --max-swaps.")
    if (
        not (np.isfinite(x[changed]) & np.isfinite(y[changed])).all()
        or ((x[changed] == 0) | (y[changed] == 0)).any()
    ):
        raise ValueError("Expected the same valid interferogram footprint")
    for image, corr, truth in ((x, cx, first), (y, cy, second)):
        replay = _unwrap(image, corr, looks, cutoff)
        valid = np.isfinite(truth)
        np.testing.assert_allclose(replay[valid], truth[valid], atol=1e-5, rtol=0)
    phase = float(first[pixel]) - float(first[reference])

    def wrapped_change(image: np.ndarray, point: tuple[int, int]) -> float:
        return float(np.angle(np.complex128(image[point]) * x[point].conj()))

    def cycles(image: np.ndarray, corr: np.ndarray) -> int:
        result = _unwrap(image, corr, looks, cutoff)
        delta = float(result[pixel]) - float(result[reference]) - phase
        if swap_at_query:
            delta -= wrapped_change(image, pixel) - wrapped_change(image, reference)
        return int(np.rint(delta / (2 * np.pi)))

    swaps = []
    points = [pixel] if swap_at_query else np.argwhere(changed).tolist()
    for row, col in points:
        p = row, col
        forward, reverse = x.copy(), y.copy()
        forward[p], reverse[p] = y[p], x[p]
        swaps.append(
            {
                "row": row,
                "col": col,
                "phase_delta_rad": wrapped_change(y, p),
                "add_with_left_corr": cycles(forward, cx),
                "add_with_right_corr": cycles(forward, cy),
                "remove_with_left_corr": cycles(reverse, cx),
                "remove_with_right_corr": cycles(reverse, cy),
            }
        )
    return {
        "pair": left.name,
        "pixel": pixel,
        "reference": reference,
        "reference_delta_rad": wrapped_change(y, reference),
        "changed_correlations": int(
            ((cx != cy) & ~(np.isnan(cx) & np.isnan(cy))).sum()
        ),
        "cycles": cycles(y, cy),
        "phase_only": cycles(y, cx),
        "correlation_only": cycles(x, cy),
        "swaps": swaps,
    }


def main() -> None:
    """Report differing pairs and optional cross checks as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    parser.add_argument("--reference-pixel", type=int, required=True, nargs=2)
    parser.add_argument("--looks", type=float)
    parser.add_argument("--interp-cutoff", type=float)
    parser.add_argument(
        "--trace-pixel",
        type=int,
        nargs=2,
        metavar=("ROW", "COL"),
        help="Swap phasors for two matching .unw.tif files and measure cycles here.",
    )
    parser.add_argument("--max-swaps", type=int, default=32)
    parser.add_argument(
        "--swap-at-query",
        action="store_true",
        help="Swap only the query phasor and account for changes at the reference.",
    )
    parser.add_argument(
        "--spatial",
        action="store_true",
        help="Also check displacements and velocity in meters and meters per year.",
    )
    parser.add_argument(
        "--audit-masks",
        action="store_true",
        help="Trace unwrapped mask changes to the input interferograms.",
    )
    args = parser.parse_args()
    if args.swap_at_query and not args.trace_pixel:
        parser.error("--swap-at-query needs --trace-pixel")
    if args.trace_pixel:
        if (
            args.looks is None
            or args.interp_cutoff is None
            or args.spatial
            or args.audit_masks
        ):
            parser.error(
                "--trace-pixel needs both replay parameters and no spatial options"
            )
        result = trace_pixel(
            args.left,
            args.right,
            tuple(args.reference_pixel),
            tuple(args.trace_pixel),
            args.looks,
            args.interp_cutoff,
            args.max_swaps,
            swap_at_query=args.swap_at_query,
        )
        print(json.dumps(result, allow_nan=False))
        return
    if args.audit_masks and not args.spatial:
        parser.error("--audit-masks requires --spatial")
    output = diagnose(
        args.left,
        args.right,
        tuple(args.reference_pixel),
        args.looks,
        args.interp_cutoff,
    )
    if args.spatial:
        output["spatial"] = spatial_summary(
            args.left, args.right, output, audit_masks=args.audit_masks
        )
    print(json.dumps(output, allow_nan=False))


if __name__ == "__main__":
    main()
