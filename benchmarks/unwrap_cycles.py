"""Trace changes of a whole cycle in a pair of Whirlwind workflows.

Use the same reference pixel for both runs. Input directories are the products
folders from observed_workflow.py. The default comparison only reads results.
Supplying --looks and --interp-cutoff additionally replays the affected pairs
with the phase and correlation interchanged. Only use this for the unmasked
single-tile runs with Whirlwind interpolation and otherwise default options.
A mismatch with either original solve aborts the replay.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import rasterio


def _read(path: Path) -> np.ndarray:
    with rasterio.open(path) as src:
        data = src.read(1)
        if src.nodata is not None and path.name.endswith(".unw.tif"):
            data[data == src.nodata] = np.nan
        return data


def _inputs(path: Path) -> tuple[np.ndarray, np.ndarray]:
    pair = path.name.removesuffix(".unw.tif")
    folder = path.parent.parent / "interferograms"
    return _read(folder / f"{pair}.int.tif"), _read(folder / f"{pair}.int.cor.tif")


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


def main() -> None:
    """Report differing pairs and optional cross checks as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    parser.add_argument("--reference-pixel", type=int, required=True, nargs=2)
    parser.add_argument("--looks", type=float)
    parser.add_argument("--interp-cutoff", type=float)
    args = parser.parse_args()
    output = diagnose(
        args.left,
        args.right,
        tuple(args.reference_pixel),
        args.looks,
        args.interp_cutoff,
    )
    print(json.dumps(output, allow_nan=False))


if __name__ == "__main__":
    main()
