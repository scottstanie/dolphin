"""Compare matching observed products from two fresh Dolphin runs.

Pass the two work directories (the `products` folders created by
`observed_workflow.py`). This also handles parallel displacement's observed
segments, merged time series and ensemble summaries. All errors are absolute
on the common valid footprint. Phase differences are in radians. Other products retain
their file units. Zero-magnitude linked phasors are excluded as nodata.
Read every band of phase factors. For a compressed SLC, compare the phase
of the first band only. For large archives, --percentile-step k uses every
k-th common sample per file to estimate median and p99. Counts and maxima
always use every sample.

For codec and scheduling checks use --lossless to stop at the first
mismatch or --audit-bits to report all affected bands before failing.
Both include invalid pixels and preserve the sign bit of zero.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import MaskFlags
from rasterio.windows import Window


def check_lossless(left: Path, right: Path) -> dict[str, int]:
    """Require identical decoded TIFF samples on the same grid, including nodata.

    Check every band and stored mask in bounded windows. Allow different
    tiling, compression and file metadata such as creation time.
    """
    return _compare_bits(left, right, differences=None)


def _compare_bits(
    left: Path, right: Path, differences: list[dict] | None
) -> dict[str, int]:
    """Stop at the first difference unless collecting a full diagnostic."""
    paths = sorted(p.relative_to(left) for p in left.rglob("*.tif"))
    if not paths or paths != sorted(p.relative_to(right) for p in right.rglob("*.tif")):
        raise ValueError("Expected matching, nonempty TIFF inventories")
    bands = samples = nbytes = 0
    for path in paths:
        with rasterio.open(left / path) as a, rasterio.open(right / path) as b:
            for attr in (
                "crs",
                "transform",
                "shape",
                "dtypes",
                "units",
                "scales",
                "offsets",
                "mask_flag_enums",
            ):
                if getattr(a, attr) != getattr(b, attr):
                    raise ValueError(f"Different {attr} for {path}")
            for x_nd, y_nd in zip(a.nodatavals, b.nodatavals, strict=True):
                if x_nd != y_nd and (
                    x_nd is None
                    or y_nd is None
                    or not (np.isnan(x_nd) and np.isnan(y_nd))
                ):
                    raise ValueError(f"Different nodata for {path}")
            # Equal samples and nodata imply equal implicit masks.
            explicit = any(
                not flags or MaskFlags.per_dataset in flags
                for flags in a.mask_flag_enums
            )
            bands += a.count
            for band in a.indexes:
                bit_changes = mask_changes = 0
                max_abs = 0.0
                first = None
                for row in range(0, a.height, 256):
                    window = Window(0, row, a.width, min(256, a.height - row))
                    x, y = a.read(band, window=window), b.read(band, window=window)
                    same = np.array_equal(x.view("u1"), y.view("u1"))
                    if not same and differences is None:
                        raise ValueError(
                            f"Different samples in {path}, band {band}, {window}"
                        )
                    samples += x.size
                    nbytes += x.nbytes
                    if same and not explicit:
                        continue
                    mask_diff = a.read_masks(band, window=window) != b.read_masks(
                        band, window=window
                    )
                    if same and not mask_diff.any():
                        continue
                    if differences is None:
                        raise ValueError(
                            f"Different mask in {path}, band {band}, {window}"
                        )
                    # Count pixels, including changed NaN payloads, without
                    # counting a different real and imaginary part twice.
                    scalar = np.dtype(f"V{x.itemsize}")
                    diff = x.view(scalar) != y.view(scalar)
                    bit_changes += int(diff.sum())
                    mask_changes += int(mask_diff.sum())
                    finite = diff & np.isfinite(x) & np.isfinite(y)
                    if finite.any():
                        err = np.abs(x[finite].astype(np.complex128) - y[finite])
                        max_abs = max(max_abs, float(err.max()))
                    if first is None:
                        index = int(np.argmax(diff | mask_diff))
                        first = (row + index // a.width, index % a.width)
                if differences is not None and first is not None:
                    differences.append(
                        {
                            "path": str(path),
                            "band": band,
                            "first_row_col": first,
                            "samples": a.width * a.height,
                            "different_samples": bit_changes,
                            "different_masks": mask_changes,
                            "max_finite_abs": max_abs,
                        }
                    )
    return {"files": len(paths), "bands": bands, "samples": samples, "bytes": nbytes}


def inventory(root: Path) -> dict[str, list[Path]]:
    """Collect native-grid phase files, stitched quality and final products."""
    observed = root / "observed"
    segmented = observed.is_dir()
    parts = sorted(observed.glob("segment_*")) if segmented else [root]
    groups: dict[str, list[Path]] = {}

    def collect(name: str, folder: Path, pattern: str) -> None:
        groups.setdefault(name, []).extend(
            path.relative_to(root) for path in sorted(folder.glob(pattern))
        )

    for part in parts:
        collect("phase", part, "*/linked_phase/[0-9]*.slc.tif")
        collect("compressed", part, "*/linked_phase/compressed_*.tif")
        collect("ps", part, "*/PS/ps_pixels.tif")
        for k in ("estimator", "eigenvalues"):
            collect(k, part, f"*/linked_phase/*/{k}_*.tif")
        for k in ("phase_factor", "phase_std", "block_count", "phase_rate_std"):
            collect(k, part, f"*/linked_phase/*/phase_uncertainty/{k}_*.tif")
        collect("interferogram", part / "interferograms", "*.int.tif")
        collect("correlation", part / "interferograms", "*.int.cor.tif")
        for k in (
            "crlb",
            "temporal_coherence",
            "multilooked_coherence",
            "closure_phase_coh",
            "similarity",
            "shp_counts",
        ):
            collect(k, part / "interferograms", f"{k}_*.tif")
        collect("closure_phase", part / "interferograms", "closure_phase_[0-9]*.tif")
        collect("unwrapped", part / "unwrapped", "*.unw.tif")
        collect("components", part / "unwrapped", "*.unw.conncomp.tif")

    timeseries = observed / "merged_timeseries" if segmented else root / "timeseries"
    collect("displacement", timeseries, "[0-9]*.tif")
    collect("velocity", timeseries, "velocity.tif")
    if segmented:
        for kind in ("tie_count", "residual"):
            collect(f"join_{kind}", timeseries / "joins", f"*_{kind}.tif")
        for kind in ("count", "std"):
            folder = root / "uncertainty"
            collect(f"ensemble_{kind}", folder, f"[0-9]*_{kind}.tif")
            collect(f"ensemble_velocity_{kind}", folder, f"velocity_{kind}.tif")
            collect(
                f"jackknife_velocity_{kind}", folder, f"velocity_jackknife_{kind}.tif"
            )
    if not groups.get("phase"):
        raise ValueError(f"No linked SLCs under {root}")
    return {key: paths for key, paths in groups.items() if paths}


def _read(
    src: rasterio.DatasetReader, indexes: int | None
) -> tuple[np.ndarray, np.ndarray]:
    """Return finite samples and their validity, including quadrature phasors."""
    if (
        src.dtypes[0] in ("complex64", "complex128")
        and src.nodata == 0
        and src.mask_flag_enums[0] == [MaskFlags.nodata]
    ):
        # Avoid GDAL's real-component-only nodata mask.
        data = src.read(indexes)
        return data, (data != 0) & np.isfinite(data)
    arr = src.read(indexes, masked=True)
    valid = ~np.ma.getmaskarray(arr) & np.isfinite(arr.data)
    if np.iscomplexobj(arr):
        valid &= arr.data != 0
    return arr.data, valid


def compare(
    left: Path,
    right: Path,
    paths: list[Path],
    family: str,
    percentile_step: int = 1,
) -> dict:
    """Compare one product family, including CRS, grid, masks and units."""
    changes = total = changed = above_1e3 = above_1e2 = 0
    maximum = 0.0
    differences = []
    for path in paths:
        with rasterio.open(left / path) as a, rasterio.open(right / path) as b:
            if (a.crs, a.transform, a.shape, a.units, a.count) != (
                b.crs,
                b.transform,
                b.shape,
                b.units,
                b.count,
            ):
                raise ValueError(f"Grid or band metadata mismatch for {path}")
            indexes = None if family == "phase_factor" else 1
            x, valid_x = _read(a, indexes)
            y, valid_y = _read(b, indexes)
            unit = a.units[0]
        changes += int((valid_x != valid_y).sum())
        good = valid_x & valid_y
        u, v = x[good], y[good]
        if np.iscomplexobj(x):
            # Exact products of the f32 components avoid spurious nonzero
            # angles from fused multiply-add for identical complex64 arrays.
            err = np.angle(np.multiply(u, v.conj(), dtype=np.complex128))
            unit = "radian"
        else:
            err = u.astype(np.float32) - v
            if family == "closure_phase":
                err = np.angle(np.exp(1j * err))
        total += u.size
        changed += int(np.count_nonzero(u != v))
        np.abs(err, out=err)
        maximum = max(maximum, float(err.max(initial=0)))
        above_1e3 += int(np.count_nonzero(err > 1e-3))
        above_1e2 += int(np.count_nonzero(err > 1e-2))
        differences.append(err[::percentile_step].astype(np.float32, copy=True))
    sample = np.concatenate(differences)
    stats = None
    if total:
        stats = np.percentile(sample, [50, 99], overwrite_input=True).tolist()
        stats.append(maximum)
    return {
        "files": len(paths),
        "unit": unit,
        "valid": total,
        "changed_values": changed,
        "mask_changes": changes,
        "above_1e-3": above_1e3,
        "above_1e-2": above_1e2,
        "percentile_samples": int(sample.size),
        "median_p99_max": stats,
    }


def main() -> None:
    """Check both inventories and emit a JSON summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--lossless",
        action="store_true",
        help="Require byte-for-byte equality after decoding every TIFF band.",
    )
    mode.add_argument(
        "--audit-bits",
        action="store_true",
        help="Finish the decoded comparison and report every mismatched band.",
    )
    parser.add_argument("--percentile-step", type=int, default=1)
    args = parser.parse_args()
    if args.percentile_step < 1:
        parser.error("The percentile sampling step must be positive")
    if args.lossless:
        print(json.dumps(check_lossless(args.reference, args.candidate)))
        return
    if args.audit_bits:
        differences: list[dict] = []
        counts = _compare_bits(args.reference, args.candidate, differences)
        print(json.dumps({**counts, "differences": differences}, allow_nan=False))
        if differences:
            raise SystemExit(1)
        return
    groups = inventory(args.reference)
    if groups != inventory(args.candidate):
        raise ValueError("The two runs did not produce matching inventories")
    report = {
        name: compare(args.reference, args.candidate, files, name, args.percentile_step)
        for name, files in groups.items()
    }
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
