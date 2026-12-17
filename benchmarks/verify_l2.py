"""Check an ordinary observed L2 run against independent double-precision fits.

Pass the output directory of `observed_workflow.py --method L2`. This diagnostic
targets small single-stack studies with a fixed reference, connected-component
censoring, zero nodata, and no external mask. It reads the entire stack into
memory. Grouping by valid edges allows one NumPy factorization per pattern.
"""

from __future__ import annotations

import argparse
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import rasterio
import yaml


def _pairs(path: Path) -> list[tuple[str, str]]:
    """Read the actual VRT band order, including nonchronological edges."""
    pairs = []
    for i, band in enumerate(ET.parse(path).findall("VRTRasterBand"), 1):
        (source,) = band.findall(".//SourceFilename")
        name = Path(source.text or "").name
        match = re.match(r"^(\d{8})_(\d{8})\.", name)
        if match is None or band.get("band") != str(i):
            raise ValueError(f"Unexpected band {i} in {path}")
        pairs.append((match[1], match[2]))
    if not pairs:
        raise ValueError(f"No interferograms in {path}")
    return pairs


def _measure(
    design: np.ndarray,
    support: np.ndarray,
    observations: np.ndarray,
    actual: np.ndarray,
) -> dict[str, int | float]:
    """Check stored displacements in meters, including unconstrained dates."""
    m, n = design.shape
    patterns, index = np.unique(
        np.packbits(support.T, axis=1), axis=0, return_inverse=True
    )
    index = index.ravel()
    groups = np.split(np.argsort(index), np.cumsum(np.bincount(index))[:-1])
    expected = np.zeros_like(actual, dtype=np.float64)
    rank = np.zeros(actual.shape[1], dtype=int)
    for pixels in groups:
        keep = support[:, pixels[0]]
        # Dolphin censors the whole pixel if it has fewer than n observations.
        if keep.sum() < n:
            continue
        y = observations[np.ix_(keep, pixels)]
        fit, _, r, _ = np.linalg.lstsq(design[keep], y, rcond=None)
        expected[:, pixels] = fit
        rank[pixels] = r

    considered = rank > 0
    if not np.isfinite(actual).all() or np.any(actual[:, ~considered] != 0):
        raise ValueError("Nonfinite output or unexpected values on censored pixels")
    # A zero column has exactly zero minimum-norm coefficient. Even tiny
    # roundoff here can alter validity when the nodata sentinel is zero.
    isolated = (np.abs(design).T @ support == 0) & considered
    error = np.abs(expected - actual) * 1e3
    affected = (error > 1).any(axis=0)
    return {
        "dates": n + 1,
        "edges": m,
        "pixels": actual.shape[1],
        "considered": int(considered.sum()),
        "connected": int((rank == n).sum()),
        "disconnected": int(((rank < n) & considered).sum()),
        "patterns": len(patterns),
        "samples": int(considered.sum()) * n,
        "unobserved": int(isolated.sum()),
        "nonzero_isolates": int((actual[isolated] != 0).sum()),
        "max_isolated_mm": float(np.abs(actual[isolated]).max(initial=0)) * 1e3,
        "millimeter": int((error > 1).sum()),
        "pixels_above_mm": int(affected.sum()),
        "connected_above_mm": int((affected & (rank == n)).sum()),
        "micron": int((error > 0.001).sum()),
        "max_mm": float(error.max()),
        "max_connected_mm": float(error[:, rank == n].max(initial=0)),
    }


def verify_l2(run: Path) -> dict[str, int | float]:
    """Reconstruct the censored network and compare each output to its own data."""
    config = yaml.safe_load((run / "config.yaml").read_text())
    options = config["timeseries_options"]
    if (
        options["method"] != "L2"
        or not options.get("reference_point")
        or config.get("mask_file")
    ):
        raise ValueError("Expected L2 with an explicit reference and no external mask")
    row, col = options["reference_point"]
    wavelength = config["input_options"]["wavelength"]
    folder = run / "products" / "timeseries"
    phases = folder / "unw_network.vrt"
    labels = folder / "conncomp_network.vrt"
    pairs = _pairs(phases)
    if pairs != _pairs(labels):
        raise ValueError("Unwrapped and component band order differs")
    dates = sorted({d for pair in pairs for d in pair})
    design = np.zeros((len(pairs), len(dates)))
    for k, (start, stop) in enumerate(pairs):
        design[k, dates.index(start)] = -1
        design[k, dates.index(stop)] = 1

    with rasterio.open(phases) as src:
        if src.nodata != 0:
            raise ValueError("Expected zero nodata for this study")
        raw = src.read(masked=True)
    ref = raw[:, row, col]
    if np.ma.getmaskarray(ref).any():
        raise ValueError("A reference phase is masked")
    values = (raw - ref[:, None, None]).filled(0).reshape(len(pairs), -1)
    meters = values.astype(np.float64) * (-wavelength / (4 * np.pi))
    if not np.isfinite(meters).all():
        raise ValueError("Nonfinite referenced phase")
    with rasterio.open(labels) as src:
        if src.shape != raw.shape[1:]:
            raise ValueError("Unwrapped and component grids differ")
        keep = (src.read(masked=True).filled(0) != 0) & ~np.ma.getmaskarray(raw)
    actual = np.empty((len(dates) - 1, values.shape[1]), dtype="f4")
    for i, date in enumerate(dates[1:]):
        with rasterio.open(folder / f"{dates[0]}_{date}.tif") as src:
            if src.nodata != 0 or src.shape != raw.shape[1:]:
                raise ValueError(f"Unexpected output grid or nodata on {date}")
            actual[i] = src.read(1).ravel()
    return _measure(design[:, 1:], keep.reshape(values.shape), meters, actual)


def main() -> None:
    """Report errors and flag millimeter differences or unsupported nonzero dates."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    result = verify_l2(parser.parse_args().run)
    print(json.dumps(result, indent=2))
    if result["millimeter"] or result["nonzero_isolates"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
