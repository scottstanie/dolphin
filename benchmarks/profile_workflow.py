"""Record inclusive stage and GDAL timings for a fresh multi-burst workflow.

Invoke through `parallel_bursts.py --stitch --profile`. Each spawned worker
writes a separate file beside the YAML. Calls from different worker threads
can overlap, so report the union of their intervals alongside the sum.
The Python dispatch benchmark measures empty calls on this same interpreter.
"""

from __future__ import annotations

import atexit
import json
import os
import subprocess
import sys
from collections import defaultdict
from functools import wraps
from pathlib import Path
from time import perf_counter_ns as now
from timeit import timeit
from typing import Any

import yaml
from osgeo import gdal

from dolphin import io, ps, shp, similarity, stitching
from dolphin.cli import run_cli
from dolphin.io import _core, _h5_chunks
from dolphin.io._phase_tiles import PhaseTileCache
from dolphin.workflows import single, stitching_bursts
from dolphin.workflows._inline_ps import InlinePS
from dolphin.workflows._phase_stripes import PhaseStripes


class Recorder:
    """Collect function-level timings in this process, including I/O threads."""

    def __init__(self) -> None:
        self.calls: dict[str, list[tuple[int, int]]] = defaultdict(list)

    def watch(self, module: Any, name: str) -> None:
        """Record intervals for a named method or function."""
        original = getattr(module, name)
        label = f"{module.__name__}.{name}"

        @wraps(original)
        def timed(*args, **kwargs):
            start = now()
            try:
                return original(*args, **kwargs)
            finally:
                self.calls[label].append((start, now()))

        setattr(module, name, timed)

    def save(self, target: Path) -> None:
        """Save counts and inclusive elapsed time per process."""
        stats = {}
        for key, intervals in sorted(self.calls.items()):
            busy = 0
            last = 0
            for start, end in sorted(intervals):
                busy += max(0, end - max(last, start))
                last = max(last, end)
            stats[key] = {
                "calls": len(intervals),
                "sum_s": sum(b - a for a, b in intervals) * 1e-9,
                "active_s": busy * 1e-9,
            }
        if stats:
            target.write_text(json.dumps(stats, indent=2) + "\n")


def install(config: Path) -> None:
    """Profile Dolphin's raster, compute and stitching calls in one process."""
    rec = Recorder()
    for obj, names in [
        (gdal, ["Open", "Translate"]),
        (gdal.Dataset, ["ReadAsArray", "FlushCache"]),
        (gdal.Band, ["ReadAsArray", "WriteArray", "FlushCache"]),
        (io, ["load_gdal", "write_block", "write_arr", "round_mantissa"]),
        (_core, ["_write_gdal", "_create_dataset"]),
        (_h5_chunks, ["_read_payloads"]),
        (PhaseTileCache, ["read"]),
        (io.VRTStack, ["read_stack"]),
        (ps, ["create_ps"]),
        (InlinePS, ["process", "finish"]),
        (PhaseStripes, ["add", "finish"]),
        (shp, ["estimate_neighbors"]),
        (single, ["run_phase_linking", "compress", "calc_ps_block"]),
        (similarity, ["create_similarities"]),
        (stitching_bursts, ["run", "estimate_interferometric_correlations"]),
        (stitching, ["merge_images"]),
        (subprocess, ["check_call"]),
    ]:
        for name in names:
            rec.watch(obj, name)
    settings = yaml.safe_load(config.read_text())
    # JAX can also opt into the shared native HDF5 reader and PS pass.
    if settings["phase_linking"].get("backend", "jax") != "jax" or settings.get(
        "worker_settings", {}
    ).get("h5_chunk_reader"):
        import dolphin_core

        for name in (
            "_link",
            "compress_block",
            "conjugate_product",
            "similarity",
            "phase_correlation",
            "decode_h5_chunks",
            "decode_h5_strip",
            "is_blank",
        ):
            rec.watch(dolphin_core, name)
    atexit.register(rec.save, config.with_suffix(f".{os.getpid()}.json"))


if __name__ in ("__main__", "__mp_main__"):
    install(Path(sys.argv[1]))

if __name__ == "__main__":
    run_cli(sys.argv[1])
    # Compare to a simple PyO3 call and a SWIG call with no disk I/O.
    probes = {"gdal_version": gdal.VersionInfo}
    if (
        yaml.safe_load(Path(sys.argv[1]).read_text())["phase_linking"].get(
            "backend", "jax"
        )
        == "cubecl"
    ):
        probes["pyo3_backend"] = sys.modules["dolphin_core"].gpu_backend
    n = 100_000
    Path(sys.argv[1]).with_suffix(".calls.json").write_text(
        json.dumps({name: timeit(f, number=n) / n for name, f in probes.items()}) + "\n"
    )
