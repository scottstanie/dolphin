"""Read back all TIFF bands and masks in a single Dolphin product directory.

Run after timing to catch unreadable files, tiles and strips without a reference
run. Counts refer to successfully decoded blocks, including nodata samples.
Use --check-compressed to flag invalid complex values in compressed SLCs
and compare both bands against the writer's CRC32 values when present.
Use --require-checksums to also reject compressed SLCs without checksums.
Use --check-ps to look for missing amplitudes where dispersion was computed.
Use --check-linked to check packed unit phases in workflow *.slc.tif outputs.
Use --check-interferograms for normalized *.int.tif products with magnitude
at most one, allowing for packing error and attenuation during interpolation.
Use compare_workflows.py to compare with a reference.
"""

from __future__ import annotations

import argparse
import json
import re
from contextlib import ExitStack
from pathlib import Path
from zlib import crc32

import numpy as np
import rasterio
from rasterio.errors import RasterioIOError
from rasterio.windows import Window


def _check_stripes(
    src: rasterio.DatasetReader, relative: str, *, required: bool
) -> list[dict[str, str | int]]:
    """Compare unmasked complex samples with the writer's original checksums."""
    tags = src.tags(ns="DOLPHIN_INTEGRITY")
    if not tags and not required:
        return []
    if not tags:
        return [{"path": relative, "error": "Missing compressed SLC checksums"}]

    invalid: list[dict[str, str | int]] = [
        {"path": relative, "error": "Invalid compressed SLC checksums"}
    ]
    rows = tags.get("STRIPE_ROWS", "")
    if not re.fullmatch(r"[1-9][0-9]{0,3}", rows):
        return invalid
    step = int(rows)
    bands = [tags.get(f"CRC32_LE_{band}", "").split() for band in (1, 2)]
    if (
        src.dtypes != ("complex64", "complex64")
        or any(len(values) != len(range(0, src.height, step)) for values in bands)
        or any(not re.fullmatch("[0-9a-f]{8}", c) for values in bands for c in values)
    ):
        return invalid

    failures: list[dict[str, str | int]] = []
    # Feed whole rows to CRC32, bounding the scratch array on large rasters.
    batch = max(1, (32 * 1024**2) // (8 * src.width))
    for band, values in enumerate(bands, start=1):
        for i, expected in enumerate(values):
            start = i * step
            stop = min(start + step, src.height)
            actual = 0
            try:
                for row in range(start, stop, batch):
                    window = Window(0, row, src.width, min(stop - row, batch))
                    data = src.read(band, window=window)
                    actual = crc32(data.astype("<c8", copy=False), actual)
            except RasterioIOError as exc:
                # A later per-block read can succeed even when this read failed.
                failures.append(
                    {
                        "path": relative,
                        "band": band,
                        "row": start,
                        "error": f"Checksum read failed: {exc.__cause__ or exc}",
                    }
                )
                continue
            if f"{actual:08x}" != expected:
                failures.append(
                    {
                        "path": relative,
                        "band": band,
                        "row": start,
                        "error": "Compressed SLC CRC32 mismatch",
                        "expected": expected,
                        "actual": f"{actual:08x}",
                    }
                )
    return failures


def _invalid_phases(data: np.ndarray, *, interferogram: bool) -> int:
    """Count implausible phasors before applying the scalar nodata mask."""
    # GDAL's scalar nodata comparison can also hide pure imaginary samples.
    # Inspect both components, allowing for 12-bit mantissa packing.
    if not np.iscomplexobj(data):
        return data.size
    with np.errstate(over="ignore", invalid="ignore"):
        magnitude = np.abs(data)
    invalid = ~np.isfinite(magnitude)
    if interferogram:
        # The product of two packed unit phases can reach (1 + 2**-11)**2.
        # A spatial average can have any smaller magnitude, including zero.
        invalid |= magnitude > 1.001
    else:
        invalid |= (magnitude != 0) & (np.abs(magnitude - 1) > 2**-11)
    return int(np.count_nonzero(invalid))


def verify_products(
    root: Path,
    *,
    check_compressed: bool = False,
    check_ps: bool = False,
    check_linked: bool = False,
    check_interferograms: bool = False,
    require_checksums: bool = False,
) -> dict:
    """Decode products in bounded windows and locate bad blocks.

    Optionally check the complex data in band one of each compressed SLC.
    Respect both the validity mask and the paired NaNs that Dolphin uses
    for missing complex data. The ancillary band may contain undefined
    dispersion estimates even where the SLC is valid.
    Verify unmasked samples of both bands if integrity metadata is present.
    `require_checksums` also requires at least one compressed SLC and
    integrity metadata on each compressed SLC.
    For amplitude-dispersion PS runs, a positive dispersion requires a
    positive mean. Missing dates can invalidate dispersion alone.
    Limit `check_linked` to workflow products with unit-amplitude linked
    phases. Raw SLCs can have arbitrary amplitudes.
    Use `check_interferograms` only for normalized interferograms. Omit it
    for amplitude-bearing products or interpolation that can overshoot.
    """
    files = sorted(root.rglob("*.tif"))
    if not files:
        raise ValueError(f"No TIFF products found under {root}")
    failures: list[dict[str, str | int]] = []
    bands = blocks = samples = 0
    compressed = 0
    for path in files:
        relative = str(path.relative_to(root))
        with ExitStack() as stack:
            dispersion = None
            other = path.with_name("amp_dispersion.tif")
            try:
                src = stack.enter_context(rasterio.open(path))
                if check_ps and path.name == "amp_mean.tif" and other.is_file():
                    dispersion = stack.enter_context(rasterio.open(other))
            except RasterioIOError as exc:
                failures.append({"path": relative, "error": str(exc)})
                continue
            if dispersion is not None and (
                src.shape != dispersion.shape
                or src.transform != dispersion.transform
                or src.crs != dispersion.crs
            ):
                failures.append({"path": relative, "error": "PS grids differ"})
                dispersion = None
            check_slc = (check_compressed or require_checksums) and path.match(
                "compressed_*.tif"
            )
            linked = check_linked and path.match("*.slc.tif")
            interferogram = check_interferograms and path.match("*.int.tif")
            if check_slc:
                compressed += 1
                failures.extend(
                    _check_stripes(src, relative, required=require_checksums)
                )
            bands += src.count
            for band in src.indexes:
                check_values = check_slc and band == 1
                for (row, col), window in src.block_windows(band):
                    try:
                        data = src.read(band, window=window, masked=True)
                        if dispersion is not None and band == 1:
                            values = dispersion.read(1, window=window, masked=True)
                            missing_mean = (values > 0).filled(False) & (
                                (data <= 0) | ~np.isfinite(data)
                            ).filled(True)
                            if missing_mean.any():
                                failures.append(
                                    {
                                        "path": relative,
                                        "band": band,
                                        "block_row": row,
                                        "block_col": col,
                                        "error": "Missing mean for positive dispersion",
                                        "missing_means": int(missing_mean.sum()),
                                    }
                                )
                    except RasterioIOError as exc:
                        failures.append(
                            {
                                "path": relative,
                                "band": band,
                                "block_row": row,
                                "block_col": col,
                                "error": str(exc.__cause__ or exc),
                            }
                        )
                        continue
                    blocks += 1
                    samples += data.size
                    if (linked or interferogram) and (
                        bad := _invalid_phases(data.data, interferogram=interferogram)
                    ):
                        failures.append(
                            {
                                "path": relative,
                                "band": band,
                                "block_row": row,
                                "block_col": col,
                                "error": (
                                    "Expected finite interferogram magnitude <= 1.001"
                                    if interferogram
                                    else "Expected unit phase or zero"
                                ),
                                "invalid_phases": bad,
                            }
                        )
                    if check_values:
                        invalid = (~np.isfinite(data)).filled(False)
                        if np.iscomplexobj(data):
                            missing = np.isnan(data.data.real) & np.isnan(
                                data.data.imag
                            )
                            invalid &= ~missing
                        if invalid.any():
                            failures.append(
                                {
                                    "path": relative,
                                    "band": band,
                                    "block_row": row,
                                    "block_col": col,
                                    "error": "Unexpected nonfinite compressed SLC",
                                    "nonfinite_samples": int(invalid.sum()),
                                }
                            )
    if require_checksums and not compressed:
        failures.append({"path": ".", "error": "No compressed SLCs found"})
    return {
        "files": len(files),
        "bands": bands,
        "blocks": blocks,
        "samples": samples,
        "failures": failures,
    }


def main() -> None:
    """Print a JSON report and fail if any products could not be decoded."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("products", type=Path)
    parser.add_argument(
        "--check-compressed",
        action="store_true",
        help="Check complex SLC values and verify any stored CRC32 checksums.",
    )
    parser.add_argument(
        "--require-checksums",
        action="store_true",
        help="Require compressed SLCs with checksums. Includes --check-compressed.",
    )
    parser.add_argument(
        "--check-ps",
        action="store_true",
        help="Require a positive mean amplitude where dispersion is positive.",
    )
    parser.add_argument(
        "--check-linked",
        action="store_true",
        help="Require unit amplitude or zero for linked *.slc.tif outputs.",
    )
    parser.add_argument(
        "--check-interferograms",
        action="store_true",
        help="Require normalized *.int.tif magnitudes to be finite and <= 1.001.",
    )
    args = parser.parse_args()
    report = verify_products(
        args.products,
        check_compressed=args.check_compressed,
        check_ps=args.check_ps,
        check_linked=args.check_linked,
        check_interferograms=args.check_interferograms,
        require_checksums=args.require_checksums,
    )
    print(json.dumps(report))
    if report["failures"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
