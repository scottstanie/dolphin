"""Replay neighbor selection on the Sentinel-1 uncertainty and burst crops.

Use the products directories from observed_workflow.py. The reference uses
JAX CPU, an optional candidate uses native GLRT and an optional control uses
JAX CPU for GLRT with a native phase solver. This checks the rounded on-disk
moments, positive counts and interior windows of a single ministack per
segment or spatial burst. For `parallel_bursts.py --stitch` use `--bursts`
on the small Sydney crops. Both experiments use the same GLRT settings.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from scipy.stats import chi2

from dolphin import Strides, shp
from dolphin._types import PhaseLinkBackend, ShpMethod

_HALF = (5, 11)
_STRIDES = Strides(3, 6)
_ALPHA = 0.001


def _read(folder: Path, pattern: str) -> np.ndarray:
    (path,) = folder.glob(pattern)
    with rasterio.open(path) as src:
        return src.read(1)


def _moments(folder: Path) -> tuple[np.ndarray, np.ndarray]:
    mean = _read(folder, "**/PS/amp_mean.tif")
    dispersion = _read(folder, "**/PS/amp_dispersion.tif")
    mean[mean == 0] = np.nan
    dispersion[dispersion == 0] = np.nan
    return mean, dispersion


def _margin(mean: list[float], disp: list[float], dates: int) -> float:
    a, b = (m * m * (1 + d * d) / 2 for m, d in zip(mean, disp, strict=True))
    score = dates * np.log1p((a - b) ** 2 / (4 * a * b))
    return float(score - chi2.isf(_ALPHA, 1))


def _segment(
    folder: Path, candidate: Path | None, control: Path | None, dates: int | None = None
) -> dict[str, Any]:
    key = "burst" if dates is not None else "segment"
    if dates is None:
        first, last = folder.name.split("_")[-2:]
        dates = int(last) - int(first)
    mean, dispersion = _moments(folder)
    counts = "**/linked_phase/shp_counts_*.tif"
    reference = _read(folder, counts)
    valid = reference > 0
    for root in candidate, control:
        if root is not None:
            m, d = _moments(root / folder.name)
            np.testing.assert_array_equal(mean, m)
            np.testing.assert_array_equal(dispersion, d)
    if candidate is not None:
        observed = _read(candidate / folder.name, counts)
        valid &= observed > 0

    def neighbors(backend: PhaseLinkBackend) -> np.ndarray:
        return np.asarray(
            shp.estimate_neighbors(
                halfwin_rowcol=_HALF,
                mean=mean,
                var=(mean * dispersion) ** 2,
                alpha=_ALPHA,
                nslc=dates,
                strides=_STRIDES,
                method=ShpMethod.GLRT,
                backend=backend,
            )
        )

    jax = neighbors("jax")
    rust = neighbors("rust")
    np.testing.assert_array_equal(jax.sum(axis=(2, 3))[valid], reference[valid])
    if candidate is not None:
        np.testing.assert_array_equal(rust.sum(axis=(2, 3))[valid], observed[valid])
    if control is not None:
        shared = _read(control / folder.name, counts)
        np.testing.assert_array_equal(shared[valid], reference[valid])

    changes = []
    sy, sx = _STRIDES
    hy, hx = _HALF
    for row, col, i, k in np.argwhere((jax != rust) & valid[..., None, None]):
        y, x = row * sy + sy // 2, col * sx + sx // 2
        if not (hy <= y < mean.shape[0] - hy and hx <= x < mean.shape[1] - hx):
            raise ValueError("Expected complete windows at all changes")
        points = [(y, x), (y + i - hy, x + k - hx)]
        m = [float(mean[t]) for t in points]
        d = [float(dispersion[t]) for t in points]
        dist = _margin(m, d, dates)
        changes.append(
            {
                key: folder.name,
                "row": int(row),
                "col": int(col),
                "neighbor_y": int(i - hy),
                "neighbor_x": int(k - hx),
                "threshold_margin": dist,
                "jax": bool(jax[row, col, i, k]),
                "rust": bool(rust[row, col, i, k]),
                "double": bool(dist < 0),
                "mean": m,
                "dispersion": d,
            }
        )
    return {
        key: folder.name,
        "dates": dates,
        "valid": int(valid.sum()),
        "stored_changes": (
            int(np.count_nonzero((observed != reference) & valid))
            if candidate is not None
            else None
        ),
        "changed_neighbors": len(changes),
        "changes": changes,
    }


def replay(
    reference: Path, candidate: Path | None = None, control: Path | None = None
) -> list[dict[str, Any]]:
    """Check stored counts and return double precision scores at changes."""
    folders = sorted((reference / "observed").glob("segment_*"))
    if not folders:
        raise ValueError("Expected a segmented run in the reference directory")
    return [
        _segment(
            seg,
            candidate / "observed" if candidate else None,
            control / "observed" if control else None,
        )
        for seg in folders
    ]


def replay_bursts(
    reference: Path, candidate: Path | None = None, control: Path | None = None
) -> list[dict[str, Any]]:
    """Check matching burst and date inventories before replaying each crop."""
    expected = sorted(p.parent.name for p in reference.glob("t*/linked_phase"))
    if not expected:
        raise ValueError("Expected spatial bursts under the products directory")
    dates: list[str] | None = None
    for root in reference, candidate, control:
        if root is None:
            continue
        if sorted(p.parent.name for p in root.glob("t*/linked_phase")) != expected:
            raise ValueError(f"Different burst inventory in {root}")
        for burst in expected:
            folder = root / burst / "linked_phase"
            observed = sorted(p.name for p in folder.glob("[0-9]*.slc.tif"))
            if len(observed) < 2 or len(list(folder.glob("compressed_*.tif"))) != 1:
                raise ValueError(f"Expected one complete ministack in {folder}")
            if dates is None:
                dates = observed
            elif dates != observed:
                raise ValueError(f"Different dates in {folder}")
    assert dates is not None
    return [_segment(reference / b, candidate, control, len(dates)) for b in expected]


def main() -> None:
    """Write a JSON summary for the supplied Sentinel-1 products."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--control", type=Path)
    parser.add_argument(
        "--bursts", action="store_true", help="Use the cropped Sydney burst layout."
    )
    args = parser.parse_args()
    check = replay_bursts if args.bursts else replay
    print(
        json.dumps(check(args.reference, args.candidate, args.control), allow_nan=False)
    )


if __name__ == "__main__":
    main()
