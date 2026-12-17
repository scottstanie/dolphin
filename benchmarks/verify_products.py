"""Read back all TIFF bands and masks in a single Dolphin product directory.

Run after timing to catch unreadable files, tiles and strips without a reference
run. Counts refer to successfully decoded blocks, including nodata samples.
Use compare_workflows.py for numerical checks or an exact comparison.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import rasterio
from rasterio.errors import RasterioIOError


def verify_products(root: Path) -> dict:
    """Decode the products in bounded windows and locate any read failures."""
    files = sorted(root.rglob("*.tif"))
    if not files:
        raise ValueError(f"No TIFF products found under {root}")
    failures = []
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
    report = verify_products(parser.parse_args().products)
    print(json.dumps(report))
    if report["failures"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
