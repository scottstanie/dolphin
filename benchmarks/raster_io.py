"""Compare Python and Rust on the same GDAL library, VRT, tiles and cache.

On Linux, build the independent Rust control in a GDAL environment with

    rustc --edition=2024 -O benchmarks/gdal_windows.rs -L "$(gdal-config --prefix)/lib"
    LD_LIBRARY_PATH="$(gdal-config --prefix)/lib:$LD_LIBRARY_PATH" \
        python benchmarks/raster_io.py path/to/slc_stack.vrt ./gdal_windows

Each sample reads every complex band of every tile. Open and close are inside
the timer. Compilation and process startup are outside. Compare a few values
per band bit-for-bit, including missing samples, before accepting timings.
"""

import argparse
import json
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np
from osgeo import gdal


def python_read(path: str, step: int, reuse: bool) -> tuple[float, list[int]]:
    """Run GDAL's Python binding with either handle lifetime."""
    ds = gdal.Open(path)
    rows, cols, dates = ds.RasterYSize, ds.RasterXSize, ds.RasterCount
    ds = None
    samples = []
    start = perf_counter()
    for y in range(0, rows, step):
        for x in range(0, cols, step):
            w, h = min(cols - x, step), min(rows - y, step)
            if ds is None:
                ds = gdal.Open(path)
            data = np.zeros((dates, h, w), dtype="complex64")
            ds.ReadAsArray(x, y, w, h, buf_obj=data)
            band = data.reshape(dates, -1)
            take = np.ascontiguousarray(band[:, [0, w * h // 2, -1]])
            samples.extend(take.view("uint32").ravel().tolist())
            del data, band
            if not reuse:
                ds = None
    ds = None
    return perf_counter() - start, samples


def main() -> None:
    """Run paired trials in alternating order."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vrt")
    parser.add_argument("control", type=Path)
    parser.add_argument("--step", type=int, default=384)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.step < 1 or args.repeats < 1:
        parser.error("step and repeats must be positive")
    gdal.UseExceptions()
    ds = gdal.Open(args.vrt)
    shape = [ds.RasterCount, ds.RasterYSize, ds.RasterXSize]
    ds = None
    cases = ["python_reopen", "rust_reuse", "rust_reopen", "python_reuse"]
    times: dict[str, list[float]] = {k: [] for k in cases}
    reference = None
    for trial in range(args.repeats + 1):
        for key in cases if trial % 2 == 0 else reversed(cases):
            lang, mode = key.split("_")
            if lang == "rust":
                text = subprocess.check_output(
                    [args.control.resolve(), args.vrt, str(args.step), mode], text=True
                )
                seconds, result = text.splitlines()
                elapsed, samples = float(seconds), json.loads(result)
            else:
                elapsed, samples = python_read(args.vrt, args.step, mode == "reuse")
            if reference is None:
                reference = samples
            if samples != reference:
                raise ValueError(f"Read mismatch for {key}")
            if trial:
                times[key].append(elapsed)
    assert reference is not None
    print(
        json.dumps(
            {
                "gdal": gdal.VersionInfo(),
                "shape": shape,
                "step": args.step,
                "samples": len(reference) // 2,
                "seconds": times,
                "median_s": {k: float(np.median(t)) for k, t in times.items()},
            }
        )
    )


if __name__ == "__main__":
    main()
