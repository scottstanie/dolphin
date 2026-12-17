"""Read back all TIFF bands and masks in a single Dolphin product directory.

Run after timing to catch unreadable files, tiles and strips without a reference
run. Counts refer to successfully decoded blocks, including nodata samples.
Use --check-compressed to flag invalid complex values in compressed SLCs.
Use --check-ps to look for missing amplitudes where dispersion was computed.
Use compare_workflows.py to compare with a reference.
"""

from __future__ import annotations

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import rasterio
from rasterio.errors import RasterioIOError


def verify_products(
    root: Path, *, check_compressed: bool = False, check_ps: bool = False
) -> dict:
    """Decode products in bounded windows and locate bad blocks.

    Optionally check the complex data in band one of each compressed SLC.
    Respect both the validity mask and the paired NaNs that Dolphin uses
    for missing complex data. The ancillary band may contain undefined
    dispersion estimates even where the SLC is valid.
    For amplitude-dispersion PS runs, a positive dispersion requires a
    positive mean. Missing dates can invalidate dispersion alone.
    """
    files = sorted(root.rglob("*.tif"))
    if not files:
        raise ValueError(f"No TIFF products found under {root}")
    failures: list[dict[str, str | int]] = []
    bands = blocks = samples = 0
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
            bands += src.count
            for band in src.indexes:
                check_values = (
                    check_compressed and band == 1 and path.match("compressed_*.tif")
                )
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
        help="Reject infinities and single-component NaNs in compressed SLCs.",
    )
    parser.add_argument(
        "--check-ps",
        action="store_true",
        help="Require a positive mean amplitude where dispersion is positive.",
    )
    args = parser.parse_args()
    report = verify_products(
        args.products, check_compressed=args.check_compressed, check_ps=args.check_ps
    )
    print(json.dumps(report))
    if report["failures"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
