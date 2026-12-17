"""Replay changed uncertainty masks on the segmented Sentinel-1 EVD case.

Use the two products directories from observed_workflow.py with GLRT, CRLB
and a 3 by 3 sampling grid. Each segment must have a single ministack. Keep
the original CPU affinity and JAX platform. Even resizing a block can change
a float32 power iteration near the phase agreement threshold.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import rasterio

from dolphin import HalfWindow, Strides, shp, utils
from dolphin._types import ShpMethod
from dolphin.io import StridedBlockManager
from dolphin.phase_link import run_phase_linking
from dolphin.phase_link._constants import GAMMA_JITTER
from dolphin.phase_link.uncertainty import phase_link_sandwich


def _read(path: Path, window: tuple[slice, slice] | None = None) -> np.ndarray:
    with rasterio.open(path) as src:
        return src.read(1, window=window)


def _one(folder: Path, pattern: str) -> np.ndarray:
    (path,) = folder.glob(pattern)
    return _read(path)


def _masks(folder: Path, n: int) -> tuple[np.ndarray, np.ndarray]:
    rate = _one(folder, "t*/linked_phase/*/phase_uncertainty/phase_rate_std*.tif")
    files = sorted(folder.glob("t*/linked_phase/*/crlb/crlb*.tif"))
    if len(files) != n:
        raise ValueError(f"Expected one CRLB per date in {folder}")
    bound = np.stack([_read(f) for f in files])
    # The reference bound is zero and has the same stored value as nodata.
    return np.isfinite(rate), np.isfinite(bound) & (bound > 0)


def _eigenvalue(chip: np.ndarray, weights: np.ndarray) -> float:
    """Check the jittered magnitude model independently in complex128."""
    z = np.where(np.isfinite(chip).all(axis=0), chip, 0).astype(np.complex128)
    z = (z * np.sqrt(weights.astype(float))).reshape(len(z), -1)
    mag = np.abs(z @ z.conj().T)
    scale = np.sqrt(np.outer(mag.diagonal(), mag.diagonal()))
    gamma = np.divide(mag, scale, out=np.zeros_like(mag), where=scale > 1e-6)
    return float(np.linalg.eigvalsh(gamma)[0] + GAMMA_JITTER)


def _replay(
    folder: Path,
    cfg: dict[str, Any],
    cells: dict[tuple[int, int], dict],
    label: str,
) -> None:
    first, last = map(int, folder.name.split("_")[-2:])
    files = cfg["cslc_file_list"][first:last]
    plan = cfg["phase_linking"]
    if (
        not plan["use_evd"]
        or plan["flatten"]
        or plan["baseline_lag"]
        or plan["shp_method"] != "glrt"
        or plan["mask_input_ps"]
        or plan["uncertainty_block_grid"] != [3, 3]
        or cfg["mask_file"]
    ):
        raise ValueError("Expected unflattened GLRT EVD and a 3 by 3 sampling grid")
    mean = _one(folder, "t*/PS/amp_mean.tif")
    disp = _one(folder, "t*/PS/amp_dispersion.tif")
    mean[mean == 0] = np.nan
    disp[disp == 0] = np.nan
    ps = _one(folder, "t*/PS/ps_pixels.tif") == 1
    counts = _one(folder, "t*/linked_phase/shp_counts_*.tif")
    st = Strides(**cfg["output_options"]["strides"])
    half = HalfWindow(**plan["half_window"])
    blocks = StridedBlockManager(
        mean.shape, tuple(cfg["worker_settings"]["block_shape"]), st, half
    )
    for (oy, ox), _, (row, col), _, _ in blocks.iter_blocks():
        chosen = [
            (y, x)
            for y, x in cells
            if oy.start <= y < oy.stop and ox.start <= x < ox.stop
        ]
        if not chosen:
            continue
        data = np.stack([_read(path, (row, col)) for path in files])
        m, d = mean[row, col], disp[row, col]
        support = shp.estimate_neighbors(
            halfwin_rowcol=half,
            mean=m,
            var=(m * d) ** 2,
            alpha=plan["shp_alpha"],
            nslc=len(files),
            strides=st,
            method=ShpMethod.GLRT,
            backend=plan.get("shp_backend") or plan["backend"],
        )
        result = run_phase_linking(
            data,
            half,
            st,
            use_evd=True,
            flatten=False,
            compute_crlb=True,
            ps_mask=ps[row, col],
            neighbor_arrays=support,
            avg_mag=m,
            backend=plan["backend"],
        )
        for y, x in chosen:
            i, j = y - row.start // st.y, x - col.start // st.x
            r, c = i * st.y + st.y // 2, j * st.x + st.x // 2
            chip = data[:, r - half.y : r + half.y + 1, c - half.x : c + half.x + 1]
            weights = np.asarray(support)[i, j]
            if weights.sum() != counts[y, x]:
                raise ValueError(
                    f"Neighbor count did not replay at {(y, x)} in {folder}"
                )
            exact = phase_link_sandwich(chip, weights=weights, use_evd=True)
            phase = np.angle(result.cpx_phase[:, i, j])
            error = float(np.abs(np.angle(np.exp(1j * (phase - exact.phase)))).max())
            cell = cells[y, x]
            selected = ps[y * st.y : (y + 1) * st.y, x * st.x : (x + 1) * st.x].any()
            supported = bool(np.isfinite(exact.factor).all())
            valid = not selected and supported and error <= 1e-3
            cell[label].update(
                neighbors=int(weights.sum()),
                phase_error_rad=error,
                exact_supported=supported,
                replay_rate=valid,
                min_gamma_eigenvalue=_eigenvalue(chip, weights),
                replay_bounds=int(np.count_nonzero(result.crlb_std_dev[:, i, j] > 0)),
            )
            if label == "reference":
                cell["support"] = weights.copy()
            else:
                cell["different_neighbors"] = int(
                    np.count_nonzero(cell.pop("support") != weights)
                )


def replay(reference: Path, candidate: Path) -> list[dict[str, Any]]:
    """Locate changed masks and replay full input blocks at those positions."""
    roots = reference, candidate
    config = [json.loads((root / "parallel_config.json").read_text()) for root in roots]
    if config[0]["cslc_file_list"] != config[1]["cslc_file_list"]:
        raise ValueError("Expected the same input stack")
    names = [
        sorted(p.name for p in (root / "observed").glob("segment_*")) for root in roots
    ]
    if not names[0] or names[0] != names[1]:
        raise ValueError("Expected the same segmented run")
    changes: list[dict[str, Any]] = []
    for name in names[0]:
        folders = [root / "observed" / name for root in roots]
        first, last = map(int, name.split("_")[-2:])
        (ra, ca), (rb, cb) = [_masks(f, last - first) for f in folders]
        different = (ca != cb).sum(0)
        cells = {}
        for y, x in zip(*np.nonzero((ra != rb) | (different > 0)), strict=True):
            cells[int(y), int(x)] = {
                "segment": name,
                "y": int(y),
                "x": int(x),
                "changed_bounds": int(different[y, x]),
                "reference": {"rate": bool(ra[y, x]), "bounds": int(ca[:, y, x].sum())},
                "candidate": {"rate": bool(rb[y, x]), "bounds": int(cb[:, y, x].sum())},
            }
        if not cells:
            continue
        for path, cfg, label in zip(
            folders, config, ("reference", "candidate"), strict=True
        ):
            _replay(path, cfg, cells, label)
        if any("different_neighbors" not in c for c in cells.values()):
            raise ValueError(f"Changed cells outside the processed blocks in {name}")
        changes.extend(cells.values())
    return changes


def main() -> None:
    """Print per-window mask diagnostics as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    cfg = json.loads((args.reference / "parallel_config.json").read_text())
    utils.set_num_threads(
        cfg["worker_settings"]["threads_per_worker"], limit_numba=False
    )
    print(json.dumps(replay(args.reference, args.candidate), allow_nan=False))


if __name__ == "__main__":
    main()
