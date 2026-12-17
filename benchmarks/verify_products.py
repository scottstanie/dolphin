"""Read back all TIFF bands and masks in a single Dolphin product directory.

Run after timing to catch unreadable files, tiles and strips without a reference
run. Counts refer to successfully decoded blocks, including nodata samples.
Use --check-compressed to flag invalid complex values in compressed SLCs.
Use compare_workflows.py to compare with a reference.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.errors import RasterioIOError


def verify_products(root: Path, *, check_compressed: bool = False) -> dict:
    """Decode products in bounded windows and locate bad blocks.

    Optionally check the complex data in band one of each compressed SLC.
    Respect both the validity mask and the paired NaNs that Dolphin uses
    for missing complex data. The ancillary band may contain undefined
    dispersion estimates even where the SLC is valid.
    """
    files = sorted(root.rglob("*.tif"))
    if not files:
        raise ValueError(f"No TIFF products found under {root}")
    failures: list[dict[str, str | int]] = []
    bands = blocks = samples = 0
    for path in files:
        relative = str(path.relative_to(root))
        try:
            dataset = rasterio.open(path)
        except RasterioIOError as exc:
            failures.append({"path": relative, "error": str(exc)})
            continue
        with dataset as src:
            bands += src.count
            for band in src.indexes:
                check_values = (
                    check_compressed and band == 1 and path.match("compressed_*.tif")
                )
                for (row, col), window in src.block_windows(band):
                    try:
                        data = src.read(band, window=window, masked=True)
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
    args = parser.parse_args()
    report = verify_products(args.products, check_compressed=args.check_compressed)
    print(json.dumps(report))
    if report["failures"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
