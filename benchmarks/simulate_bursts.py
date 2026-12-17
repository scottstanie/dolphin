"""Link and stitch four synthetic radar bursts and recover a known velocity ramp.

The 25 dates share the same scatterers and have independent complex noise.
Each date is generated on a single grid before cropping the bursts. This lets
us check the grid alignment as well as displacement in the stitched result.
"""

import argparse
import json
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin

WAVELENGTH = 0.05546576
DATES = 25
DAYS = 12
REFERENCE = (12, 12)
STRIDES = (3, 6)
SHAPE = (84, 84)
POSTING = 30
WEST, NORTH = 480000, 3801000
CRS = 32611


def velocity(shape: tuple[int, int]) -> np.ndarray:
    """Sample a 50 mm/year line-of-sight ramp at the pixel centers in m/year."""
    y, x = np.ogrid[: shape[0], : shape[1]]
    return 0.05 * (0.55 * (y + 0.5) / shape[0] + 0.45 * (x + 0.5) / shape[1])


def simulate(directory: Path) -> list[Path]:
    """Generate 48 by 48 output cells per burst with 12 cells of overlap."""
    rng = np.random.default_rng(423)
    sy, sx = STRIDES
    shape = (SHAPE[0] * sy, SHAPE[1] * sx)
    rate = velocity(shape)
    bursts = {
        directory / f"t001_{row + 1:06d}_iw{col + 1}": (36 * row, 36 * col)
        for row in range(2)
        for col in range(2)
    }
    for folder in bursts:
        folder.mkdir(parents=True)

    def speckle() -> np.ndarray:
        return rng.standard_normal((*shape, 2), dtype="f4").view("c8")[..., 0]

    base = speckle()
    for i in range(DATES):
        stamp = date(2024, 1, 1) + timedelta(days=DAYS * i)
        phase = 4 * np.pi * rate * (DAYS * i / 365.25) / WAVELENGTH
        noise = 0.40 * speckle()
        # Leave stable scatterers near the common reference.
        row, col = REFERENCE
        noise[(row - 2) * sy : (row + 3) * sy, (col - 2) * sx : (col + 3) * sx] = 0
        slc = ((base + noise) * np.exp(1j * phase)).astype("c8")
        for folder, (row, col) in bursts.items():
            subset = slc[row * sy : (row + 48) * sy, col * sx : (col + 48) * sx]
            transform = from_origin(
                WEST + col * POSTING, NORTH - row * POSTING, POSTING / sx, POSTING / sy
            )
            with rasterio.open(
                folder / f"{folder.name}_{stamp:%Y%m%d}.tif",
                "w",
                driver="GTiff",
                count=1,
                height=subset.shape[0],
                width=subset.shape[1],
                dtype="complex64",
                crs=CRS,
                transform=transform,
                nodata=0,
            ) as dst:
                dst.write(subset, 1)
    return list(bursts)


def check(folder: Path) -> dict[str, float]:
    """Check the velocity, displacement, grid and coverage against the input."""
    grid = from_origin(WEST, NORTH, POSTING, POSTING)
    ramp = velocity(SHAPE)
    rate = ramp - ramp[REFERENCE]

    # The phase window extends two output pixels beyond its center.
    # Exact zero at the reference also matches the GeoTIFF nodata value.
    interior = np.zeros(SHAPE, dtype=bool)
    interior[2:-2, 2:-2] = True
    interior[REFERENCE] = False
    crs = rasterio.crs.CRS.from_epsg(CRS)

    def measure(path: Path, expected: np.ndarray, unit: str) -> tuple[float, float]:
        with rasterio.open(path) as src:
            if src.shape != SHAPE or src.transform != grid or src.crs != crs:
                raise ValueError(f"Unexpected stitched grid in {path}")
            if src.units != (unit,):
                raise ValueError(f"Expected {unit} in {path}, got {src.units}")
            values = src.read(1, masked=True).filled(np.nan)
        valid = np.isfinite(values)
        if not valid[interior].all():
            raise ValueError(f"Missing interior samples in {path}")
        errors = 1000 * (values[valid] - expected[valid])
        return float(np.sqrt(np.mean(errors**2))), float(valid.mean())

    rmse, coverage = measure(folder / "velocity.tif", rate, "meters / year")
    files = sorted(folder.glob("[0-9]*.tif"))
    if len(files) != DATES - 1:
        raise ValueError("Incomplete displacement series")
    series = [
        measure(path, rate * (i * DAYS / 365.25), "meters")
        for i, path in enumerate(files, 1)
    ]
    return {
        "velocity_rmse_mm_year": rmse,
        "max_date_rmse_mm": max(d for d, _ in series),
        "min_grid_coverage": min(coverage, *(c for _, c in series)),
    }


def main() -> None:
    """Run the standard multi-burst benchmark on a fresh synthetic stack."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("rust", "cubecl", "jaxcpu", "jaxgpu"))
    parser.add_argument("output", type=Path, help="New example directory")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    args = parser.parse_args()
    folder = args.output.resolve()
    folder.mkdir(parents=True)
    bursts = simulate(folder / "slcs")
    out = folder / "run"
    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("parallel_bursts.py")),
            args.backend,
            out,
            *bursts,
            "--stitch",
            "--dates",
            str(DATES),
            "--workers",
            str(args.workers),
            "--threads",
            "2",
            "--strides",
            *map(str, STRIDES),
            "--through-velocity",
            *map(str, REFERENCE),
            "--unwrap-workers",
            "2",
            "--whirlwind-threads",
            "4",
        ],
        check=True,
    )
    metrics = check(out / "products/timeseries")
    report = json.dumps(metrics, indent=2)
    (folder / "accuracy.json").write_text(report + "\n")
    print(report)
    if metrics["velocity_rmse_mm_year"] > 1 or metrics["max_date_rmse_mm"] > 1.5:
        raise ValueError("The recovered ramp exceeds the error limit")


if __name__ == "__main__":
    main()
