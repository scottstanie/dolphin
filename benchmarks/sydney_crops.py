"""Prepare four overlapping track-147 Sentinel-1 chips on 25 common dates.

Read the local OPERA CSLC-S1 VV archive without resampling. The centers in UTM
56S follow the two adjacent bursts in each subswath. All corners share the
same 30 m posting after multilooking. Use the resulting four directories as
inputs to `parallel_bursts.py --stitch`. Use `--small` for four laptop-sized
windows that still overlap between both subswaths and consecutive bursts.
"""

import argparse
from pathlib import Path

import h5py
import numpy as np
import rasterio
from rasterio.transform import from_origin

CENTERS = {
    "T147-314879-IW1": (305340, 6255480),
    "T147-314879-IW2": (297060, 6251250),
    "T147-314880-IW1": (305340, 6242760),
    "T147-314880-IW2": (297060, 6238530),
}
SHAPE = (1536, 2304)
# Keep the southern edge of 314879 and the northern edge of 314880. The
# extra westward offset in IW2 follows the valid overlap down the swath.
SMALL_CENTERS = {
    "T147-314879-IW1": (302220, 6250200),
    "T147-314879-IW2": (297780, 6245970),
    "T147-314880-IW1": (302220, 6248040),
    "T147-314880-IW2": (293940, 6243810),
}
SMALL_SHAPE = (480, 1056)


def crop(
    path: Path,
    center: tuple[int, int],
    output: Path,
    shape: tuple[int, int] = SHAPE,
) -> float:
    """Read one CSLC window and return its valid fraction."""
    rows, cols = shape
    left, top = center[0] - 5 * (cols // 2), center[1] + 10 * (rows // 2)
    with h5py.File(path) as src:
        data = src["data"]
        xs = data["x_coordinates"][:]
        ys = data["y_coordinates"][:]
        crs = int(data["projection"][()])
        if crs != 32756 or not (
            np.all(np.diff(xs) == 5) and np.all(np.diff(ys) == -10)
        ):
            raise ValueError(f"Expected UTM zone 56S with 5 by 10 m posting in {path}")
        col = int(np.searchsorted(xs, left))
        row = int(np.searchsorted(-ys, -top))
        if col + cols > len(xs) or row + rows > len(ys):
            raise ValueError(f"Window does not fit in {path}")
        if (xs[col], ys[row]) != (left + 2.5, top - 5):
            raise ValueError(f"Input raster is off the common grid in {path}")
        chip = data["VV"][row : row + rows, col : col + cols]
    if chip.shape != shape:
        raise ValueError(f"Window does not fit in {path}")
    chip[chip == 0] = np.nan
    with rasterio.open(
        output,
        "w",
        driver="GTiff",
        width=cols,
        height=rows,
        count=1,
        dtype="complex64",
        nodata=np.nan,
        tiled=True,
        crs=f"EPSG:{crs}",
        transform=from_origin(left, top, 5, 10),
    ) as dst:
        dst.write(chip, 1)
    return float(np.isfinite(chip).mean())


def main() -> None:
    """Write a date-matched crop of each burst."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dates", type=int, default=25)
    parser.add_argument(
        "--small", action="store_true", help="Use 480 by 1056 pixels per burst."
    )
    args = parser.parse_args()
    centers = SMALL_CENTERS if args.small else CENTERS
    shape = SMALL_SHAPE if args.small else SHAPE
    sources = {}
    for burst in centers:
        files = sorted(args.archive.glob(f"OPERA_L2_CSLC-S1_{burst}_*_VV_*.h5"))
        sources[burst] = {p.name.split("_")[4][:8]: p for p in files}
        if len(sources[burst]) != len(files):
            raise ValueError(f"Multiple versions of one acquisition for {burst}")
    dates = sorted(set.intersection(*(set(d) for d in sources.values())))[: args.dates]
    if not dates or len(dates) != args.dates:
        raise ValueError("Insufficient common dates")
    args.output.mkdir(parents=True, exist_ok=False)
    for burst, center in centers.items():
        folder = args.output / burst.lower().replace("-", "_")
        folder.mkdir()
        fractions = [
            crop(sources[burst][dt], center, folder / f"{folder.name}_{dt}.tif", shape)
            for dt in dates
        ]
        print(burst, dates[0], dates[-1], min(fractions), max(fractions), flush=True)


if __name__ == "__main__":
    main()
